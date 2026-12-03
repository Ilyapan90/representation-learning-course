"""recalibrate_batchnorm: re-estimate the running statistics of every batch-norm layer of an encoder."""

# =============================================================================
# SECTION 1: Imports
# What: torch, its neural-network module, and the preprocessing helper.
# Why:  the images are prepared exactly as for training and evaluation, with
#       no augmentation.
# =============================================================================
import torch
from torch import nn

from helpers.preprocess_images import preprocess_images


# =============================================================================
# SECTION 2: Reset, pass the images once, restore
# What: finds the batch-norm layers; resets their running mean and variance;
#       sets their momentum to None, which makes them keep a plain cumulative
#       average; passes the images once through the encoder in training mode,
#       without gradients, in batches of batch_size; then gives every layer
#       its old momentum back and the encoder its old mode and device.
#       Returns the number of batch-norm layers (0: nothing was done).
# Why:  a frozen encoder is evaluated with statistics of clean, un-augmented
#       images (plan section 5.7). A denoising autoencoder collects its
#       statistics on corrupted images during training, and an untrained
#       encoder has none at all, so both would otherwise be tested on inputs
#       whose statistics do not match. Training mode is needed because only
#       then do batch-norm layers update their running statistics; no weight
#       changes, because there are no gradients and no optimiser step. A
#       cumulative average weighs every image equally, whatever the batch
#       order.
# =============================================================================
def recalibrate_batchnorm(encoder: nn.Module, images_uint8: torch.Tensor, mean, std, device: str,
                          batch_size: int = 500) -> int:
    # --- Step 1: the batch-norm layers ------------------------------------------
    layers = [m for m in encoder.modules() if isinstance(m, nn.modules.batchnorm._BatchNorm)]
    if not layers:
        return 0

    # --- Step 2: remember the state, reset the statistics -------------------------
    was_training = encoder.training
    original_device = next(encoder.parameters()).device
    old_momenta = [layer.momentum for layer in layers]
    for layer in layers:
        layer.reset_running_stats()
        layer.momentum = None
    encoder.to(device)
    encoder.train()

    # --- Step 3: one pass over the images -------------------------------------------
    with torch.no_grad():
        for start in range(0, len(images_uint8), batch_size):
            encoder(preprocess_images(images_uint8[start : start + batch_size].to(device), mean, std))

    # --- Step 4: restore -----------------------------------------------------------
    for layer, momentum in zip(layers, old_momenta):
        layer.momentum = momentum
    encoder.to(original_device)
    encoder.train(was_training)
    return len(layers)
