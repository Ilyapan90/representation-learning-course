"""extract_features: the encoder's features of many images, computed batch by batch."""

# =============================================================================
# SECTION 1: Imports
# What: torch, its functional module (for pooling) and the preprocessing helper.
# Why:  features are computed from images prepared exactly as in training.
# =============================================================================
import torch
import torch.nn.functional as F

from helpers.preprocess_images import preprocess_images


# =============================================================================
# SECTION 2: Features of one layer, for all images
# What: runs the images through the encoder in batches, with no gradients and
#       the encoder in eval mode, and returns the chosen layer's features as
#       one CPU tensor [N, D]. Layers:
#       "conv1_pool4"  first conv block, average-pooled to 4x4   (512 numbers)
#       "conv2_pool4"  second conv block, average-pooled to 4x4  (1,024 numbers)
#       "conv2_gap"    second conv block, global average pool    (64 numbers)
#       "latent"       the encoder's output h                    (64 numbers)
# Why:  k-NN, the linear probe's scaling and the layer check all need features
#       of thousands of images. Batches keep memory small: only one batch is
#       ever held as floats. The earlier layers are slices of the encoder's
#       nn.Sequential (encoder[:2] and encoder[:4]), so they need no new code.
#       The features are returned raw; whoever uses them normalises them.
# =============================================================================
def extract_features(encoder, images_uint8, mean, std, device, layer="latent", batch_size=1024) -> torch.Tensor:
    # --- Step 1: remember the encoder's state, then prepare it ----------------
    # What: note its train/eval mode and device, switch to eval on `device`.
    # Why:  the k-NN callback calls this in the middle of training; the
    #       encoder must be left exactly as it was found.
    was_training = encoder.training
    original_device = next(encoder.parameters()).device
    encoder.eval()
    encoder.to(device)

    # --- Step 2: one batch at a time --------------------------------------------
    # What: preprocess a batch on the device, run the needed part of the
    #       encoder, pool if asked, flatten, and move the result to the CPU.
    # Why:  pooling keeps the earlier layers' features small enough for a
    #       k-NN bank of 90,000 images.
    features = []
    with torch.no_grad():
        for start in range(0, len(images_uint8), batch_size):
            x = preprocess_images(images_uint8[start : start + batch_size].to(device), mean, std)
            if layer == "latent":
                out = encoder(x)
            elif layer == "conv1_pool4":
                out = F.adaptive_avg_pool2d(encoder[:2](x), 4).flatten(1)
            elif layer == "conv2_pool4":
                out = F.adaptive_avg_pool2d(encoder[:4](x), 4).flatten(1)
            elif layer == "conv2_gap":
                out = F.adaptive_avg_pool2d(encoder[:4](x), 1).flatten(1)
            else:
                raise ValueError(f"unknown layer {layer!r}")
            features.append(out.float().cpu())

    # --- Step 3: restore the encoder and join the batches -----------------------
    # What: back to its original device and mode; one tensor for all images.
    encoder.to(original_device)
    encoder.train(was_training)
    return torch.cat(features)
