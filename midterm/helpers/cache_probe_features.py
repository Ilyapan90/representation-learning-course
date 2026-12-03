"""cache_probe_features: h of every training and hold-out image of a linear probe, computed once."""

# =============================================================================
# SECTION 1: Imports
# What: os, torch, and the two helpers that build an encoder and extract its
#       features.
# Why:  the cached features are computed exactly as the probe's own forward
#       pass would compute them: the same encoder file, the same
#       preprocessing, the encoder in evaluation mode.
# =============================================================================
import os

import torch

from helpers.build_encoder import build_encoder
from helpers.extract_features import extract_features


# =============================================================================
# SECTION 2: Build the frozen encoder and extract h once
# What: builds the encoder of ENCODER, loads ENCODER_PATH (relative to
#       OUTPUT_ROOT), and extracts h for the datamodule's training images and
#       hold-out images, in batches of FEATURE_BATCH_SIZE on `device`.
#       Returns {"train": [N_train, D], "val": [N_val, D], "mean": [D],
#       "std": [D]}: CPU tensors in the datamodule's order; mean and std are
#       those of the training features, std floored at 1e-6 as in the first
#       version's probe scaling.
# Why:  a linear probe trains only its head, so h of an image is the same in
#       every epoch and for every learning rate. Computing it once turns a
#       14-second epoch into under a second (plan section 5.9). The datamodule
#       must already be set up; it is not changed here (train.py switches it
#       to the cache with use_feature_cache).
# =============================================================================
def cache_probe_features(cfg: dict, datamodule, device: str) -> dict:
    encoder = build_encoder(cfg["LATENT_DIM"], cfg["ENCODER"])
    encoder_path = os.path.normpath(os.path.join(cfg["OUTPUT_ROOT"], cfg["ENCODER_PATH"]))
    encoder.load_state_dict(torch.load(encoder_path, map_location="cpu", weights_only=True))
    batch_size = cfg["FEATURE_BATCH_SIZE"]
    train = extract_features(encoder, datamodule.train_images, datamodule.mean, datamodule.std, device,
                             batch_size=batch_size)
    val = extract_features(encoder, datamodule.val_images, datamodule.mean, datamodule.std, device,
                           batch_size=batch_size)
    return {"train": train, "val": val, "mean": train.mean(dim=0), "std": train.std(dim=0).clamp_min(1e-6)}
