"""run_knn_evaluation: mode "knn" - k-NN accuracy of one saved encoder on the hold-out and, if unlocked, the test split."""

# =============================================================================
# SECTION 1: Imports
# What: os, numpy, torch, the datamodule and three helpers.
# Why:  the k-NN run uses the same data loading, feature extraction and
#       neighbour vote as the k-NN monitor of pretraining, so the two give
#       the same number for the same encoder.
# =============================================================================
import os

import numpy as np
import torch

from datamodule import ImageDataModule
from helpers.build_encoder import build_encoder
from helpers.extract_features import extract_features
from helpers.knn_evaluate import knn_evaluate


# =============================================================================
# SECTION 2: Hold-out and test k-NN for one encoder
# What: loads the dataset (bank = the whole pool), builds the encoder of
#       ENCODER and loads the file named by ENCODER_PATH (relative to
#       OUTPUT_ROOT), extracts h for the pool and the hold-out (in batches of
#       FEATURE_BATCH_SIZE) and runs k-NN with both votes. The file is used as
#       it is: an encoder with batch-norm is measured with the statistics the
#       file holds (re-estimated ones in <name>.pt, the ones as trained in
#       <name>_rawbn.pt). If USE_TEST_SPLIT is set,
#       it does the same for the test split and saves the five best classes
#       of the headline vote for every test image as
#       <OUTPUT_ROOT>/results/<GROUP>/<RUN_NAME>_test_top5.npy.
#       Returns the summary (plain Python numbers).
# Why:  the k-NN evaluation of the assignment needs no training, so it runs
#       outside the Trainer. The hold-out number is computed too, so it can be
#       compared with the pretraining monitor. The saved predictions feed the
#       paired bootstrap in make_tables_v2.py.
# =============================================================================
def run_knn_evaluation(cfg, device) -> dict:
    # --- Step 1: data and encoder ---------------------------------------------
    # What: the classification datamodule (it holds the pool as the bank, the
    #       hold-out, and the test split only when unlocked) and the encoder.
    # Why:  the datamodule applies CLASS_LIMIT and the test lock in one place.
    dm = ImageDataModule(cfg, task="classify", batch_size=cfg["BATCH_SIZE"])
    dm.prepare_data()
    dm.setup("fit")
    encoder = build_encoder(cfg["LATENT_DIM"], cfg["ENCODER"])
    encoder_path = os.path.normpath(os.path.join(cfg["OUTPUT_ROOT"], cfg["ENCODER_PATH"]))
    encoder.load_state_dict(torch.load(encoder_path, map_location="cpu", weights_only=True))

    # --- Step 2: hold-out k-NN --------------------------------------------------
    # What: h of the pool (the bank) and of the hold-out, then both votes.
    batch_size = cfg["FEATURE_BATCH_SIZE"]
    bank = extract_features(encoder, dm.bank_images, dm.mean, dm.std, device, batch_size=batch_size)
    knn_settings = {"num_classes": dm.num_classes, "k": cfg["KNN_K"], "temperature": cfg["KNN_TEMPERATURE"],
                    "device": device, "chunk_size": cfg["KNN_CHUNK_SIZE"]}
    queries = extract_features(encoder, dm.val_images, dm.mean, dm.std, device, batch_size=batch_size)
    val = knn_evaluate(bank, dm.bank_labels, queries, dm.val_labels, **knn_settings)
    summary = {}
    for vote in ("cosine", "exp"):
        summary[f"val_{vote}_top1"] = float(val[f"{vote}_top1"])
        summary[f"val_{vote}_top5"] = float(val[f"{vote}_top5"])

    # --- Step 3: test k-NN, only when the test split is unlocked -----------------
    # What: the same for the test split; the headline vote's top-5 classes are
    #       saved for the bootstrap. Without the test split the test numbers
    #       are None (null in the results file).
    # Why:  the test split is read only by a run whose config unlocks it
    #       (USE_TEST_SPLIT); a hold-out run never sees it.
    test_predictions_path = None
    for vote in ("cosine", "exp"):
        summary[f"test_{vote}_top1"] = None
        summary[f"test_{vote}_top5"] = None
    if cfg["USE_TEST_SPLIT"]:
        test_queries = extract_features(encoder, dm.test_images, dm.mean, dm.std, device, batch_size=batch_size)
        test = knn_evaluate(bank, dm.bank_labels, test_queries, dm.test_labels, **knn_settings)
        for vote in ("cosine", "exp"):
            summary[f"test_{vote}_top1"] = float(test[f"{vote}_top1"])
            summary[f"test_{vote}_top5"] = float(test[f"{vote}_top5"])
        test_predictions_path = os.path.normpath(os.path.join(
            cfg["OUTPUT_ROOT"], "results", cfg["GROUP"], f"{cfg['RUN_NAME']}_test_top5.npy"))
        os.makedirs(os.path.dirname(test_predictions_path), exist_ok=True)
        np.save(test_predictions_path, test[f"predictions_{cfg['KNN_HEADLINE_WEIGHTING']}"].numpy())

    summary["headline_weighting"] = cfg["KNN_HEADLINE_WEIGHTING"]
    summary["test_predictions_path"] = test_predictions_path
    return summary
