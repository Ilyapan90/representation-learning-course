"""run_retrieval: mode "retrieval" - the nearest pool images of a few test images under several encoders."""

# =============================================================================
# SECTION 1: Imports
# What: os, numpy, torch, the datamodule and three helpers.
# Why:  the neighbour search is the k-NN search of knn_evaluate, so the grid
#       shows exactly the neighbours that vote in the k-NN evaluation.
# =============================================================================
import os

import numpy as np
import torch

from datamodule import ImageDataModule
from helpers.build_encoder import build_encoder
from helpers.extract_features import extract_features
from helpers.knn_evaluate import knn_evaluate


# =============================================================================
# SECTION 2: Query images, neighbours under each encoder
# What: chooses RETRIEVAL_NUM_QUERIES test images with RETRIEVAL_SEED; for
#       each encoder in ENCODER_PATHS (display name -> file, relative to
#       OUTPUT_ROOT) finds the RETRIEVAL_NUM_NEIGHBORS most similar pool images
#       by cosine similarity of h. Returns
#       {"query_index", "query_label",
#        "encoders": {name: {"neighbor_index", "neighbor_label", "neighbor_similarity"}}}.
#       Every encoder is built as the run's ENCODER, and features are
#       extracted in batches of FEATURE_BATCH_SIZE.
#       query_index counts rows of the dataset's test_images.npy cache and
#       neighbor_index rows of its train_images.npy cache, so the figure can
#       look the images up directly, with or without CLASS_LIMIT.
# Why:  extra evidence (A5d): individual neighbours show what the
#       representation treats as similar. The same queries are used for every
#       encoder, so the rows of the grid can be compared.
# =============================================================================
def run_retrieval(cfg, device) -> dict:
    # --- Step 1: data, and the cache rows of the pool and the test split -------
    # What: the datamodule (USE_TEST_SPLIT must be set, or it has no test
    #       images); the row numbers in the caches that its pool and test
    #       tensors were copied from, found by the same rule it uses
    #       (split file, then CLASS_LIMIT). The labels are compared as a check.
    # Why:  positions inside the datamodule's tensors would only be meaningful
    #       to code that rebuilds the same tensors; cache rows are meaningful
    #       on their own.
    dm = ImageDataModule(cfg, task="classify", batch_size=cfg["BATCH_SIZE"])
    dm.prepare_data()
    dm.setup("fit")
    if dm.test_images is None:
        raise ValueError("retrieval needs USE_TEST_SPLIT: true (the queries are test images)")
    data_dir = os.path.join(cfg["DATA_DIR"], cfg["DATASET"])
    train_labels = np.load(os.path.join(data_dir, "train_labels.npy"))
    test_labels = np.load(os.path.join(data_dir, "test_labels.npy"))
    pool_rows = np.load(os.path.join(cfg["SPLITS_DIR"], f"{cfg['DATASET']}.npz"))["train_idx"]
    test_rows = np.arange(len(test_labels))
    if cfg["CLASS_LIMIT"] is not None:
        pool_rows = pool_rows[train_labels[pool_rows] < cfg["CLASS_LIMIT"]]
        test_rows = test_rows[test_labels < cfg["CLASS_LIMIT"]]
    if not (np.array_equal(train_labels[pool_rows], dm.bank_labels.numpy())
            and np.array_equal(test_labels[test_rows], dm.test_labels.numpy())):
        raise RuntimeError("cache rows do not match the datamodule's pool or test split")

    # --- Step 2: the query images ------------------------------------------------
    # What: RETRIEVAL_NUM_QUERIES distinct test images, drawn with a fixed
    #       seed and sorted.
    rng = np.random.default_rng(cfg["RETRIEVAL_SEED"])
    positions = np.sort(rng.choice(len(test_rows), size=cfg["RETRIEVAL_NUM_QUERIES"], replace=False))
    query_images = dm.test_images[torch.from_numpy(positions)]
    query_labels = dm.test_labels[torch.from_numpy(positions)]
    summary = {
        "query_index": [int(test_rows[p]) for p in positions],
        "query_label": [int(label) for label in query_labels],
        "encoders": {},
    }

    # --- Step 3: neighbours under each encoder --------------------------------------
    # What: h of the pool and of the queries, the nearest pool images, their
    #       cache rows, labels and similarities (most similar first).
    # Why:  every encoder of the list is of the run's ENCODER; features are
    #       extracted in batches of FEATURE_BATCH_SIZE.
    for name, path in cfg["ENCODER_PATHS"].items():
        encoder = build_encoder(cfg["LATENT_DIM"], cfg["ENCODER"])
        encoder_path = os.path.normpath(os.path.join(cfg["OUTPUT_ROOT"], path))
        encoder.load_state_dict(torch.load(encoder_path, map_location="cpu", weights_only=True))
        bank = extract_features(encoder, dm.bank_images, dm.mean, dm.std, device, batch_size=cfg["FEATURE_BATCH_SIZE"])
        queries = extract_features(encoder, query_images, dm.mean, dm.std, device, batch_size=cfg["FEATURE_BATCH_SIZE"])
        result = knn_evaluate(bank, dm.bank_labels, queries, query_labels, dm.num_classes,
                              k=cfg["RETRIEVAL_NUM_NEIGHBORS"], temperature=cfg["KNN_TEMPERATURE"],
                              device=device, chunk_size=cfg["KNN_CHUNK_SIZE"])
        neighbor_positions = result["neighbor_index"].numpy()
        summary["encoders"][name] = {
            "neighbor_index": pool_rows[neighbor_positions].tolist(),
            "neighbor_label": dm.bank_labels[result["neighbor_index"]].tolist(),
            "neighbor_similarity": result["neighbor_similarity"].tolist(),
        }
        del bank
    return summary
