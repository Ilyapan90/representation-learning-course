"""run_layer_check: mode "layer_check" - hold-out k-NN of one encoder at each candidate layer."""

# =============================================================================
# SECTION 1: Imports
# What: os, torch, the datamodule and three helpers.
# Why:  the same feature extraction and k-NN code as everywhere else, so the
#       "latent" row equals the k-NN run's hold-out number.
# =============================================================================
import os

import torch

from datamodule import ImageDataModule
from helpers.build_encoder import build_encoder
from helpers.extract_features import extract_features
from helpers.knn_evaluate import knn_evaluate


# =============================================================================
# SECTION 2: k-NN on every layer in LAYER_CANDIDATES
# What: loads the dataset, builds the encoder of ENCODER and loads the file
#       named by ENCODER_PATH (relative to OUTPUT_ROOT); for each candidate
#       layer of LAYER_CANDIDATES (the first version's names for the small
#       encoders, the ResNet-18 names of plan section 5.2 otherwise) extracts
#       the features of the pool and the hold-out, in batches of
#       FEATURE_BATCH_SIZE, and runs k-NN with both votes.
#       Returns {"layers": {name: {"dimension", "val_cosine_top1",
#       "val_cosine_top5", "val_exp_top1", "val_exp_top5"}}}.
# Why:  this is the evidence for taking the encoder output as h. It uses the
#       hold-out only and drives no decision, so it never touches the test
#       split. One layer at a time keeps only one feature bank in memory
#       (the largest is 90,000 x 1,024 floats = 369 MB).
# =============================================================================
def run_layer_check(cfg, device) -> dict:
    # --- Step 1: data and encoder ---------------------------------------------
    dm = ImageDataModule(cfg, task="classify", batch_size=cfg["BATCH_SIZE"])
    dm.prepare_data()
    dm.setup("fit")
    encoder = build_encoder(cfg["LATENT_DIM"], cfg["ENCODER"])
    encoder_path = os.path.normpath(os.path.join(cfg["OUTPUT_ROOT"], cfg["ENCODER_PATH"]))
    encoder.load_state_dict(torch.load(encoder_path, map_location="cpu", weights_only=True))

    # --- Step 2: one layer at a time ---------------------------------------------
    # What: features of the pool and the hold-out at this layer, both votes,
    #       and the feature dimension.
    layers = {}
    batch_size = cfg["FEATURE_BATCH_SIZE"]
    for layer in cfg["LAYER_CANDIDATES"]:
        bank = extract_features(encoder, dm.bank_images, dm.mean, dm.std, device, layer=layer, batch_size=batch_size)
        queries = extract_features(encoder, dm.val_images, dm.mean, dm.std, device, layer=layer, batch_size=batch_size)
        result = knn_evaluate(bank, dm.bank_labels, queries, dm.val_labels, dm.num_classes, k=cfg["KNN_K"],
                              temperature=cfg["KNN_TEMPERATURE"], device=device, chunk_size=cfg["KNN_CHUNK_SIZE"])
        layers[layer] = {"dimension": int(bank.shape[1])}
        for vote in ("cosine", "exp"):
            layers[layer][f"val_{vote}_top1"] = float(result[f"{vote}_top1"])
            layers[layer][f"val_{vote}_top5"] = float(result[f"{vote}_top5"])
        del bank, queries
    return {"layers": layers}
