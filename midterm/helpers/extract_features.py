"""extract_features: the encoder's features of many images, computed batch by batch."""

# =============================================================================
# SECTION 1: Imports
# What: torch, the preprocessing helper and the layer helper.
# Why:  features are computed from images prepared exactly as in training;
#       what a layer name means is decided in one place, encoder_layer_output.
# =============================================================================
import torch

from helpers.encoder_layer_output import encoder_layer_output
from helpers.preprocess_images import preprocess_images


# =============================================================================
# SECTION 2: Features of one layer, for all images
# What: runs the images through the encoder in batches, with no gradients and
#       the encoder in eval mode, and returns the chosen layer's features as
#       one CPU tensor [N, D]. The layer names are those of
#       encoder_layer_output: for the small encoders "conv1_pool4",
#       "conv2_pool4", "conv2_gap" and "latent"; for ResNet-18 "stage1_gap",
#       "stage2_gap", "stage3_gap", "stage4_pool2" and "latent".
# Why:  k-NN, the linear probe's scaling and cache, and the layer check all
#       need features of thousands of images. Batches keep memory small: only
#       one batch is ever held as floats. For "small" the layers are the first
#       version's slices of the encoder, so its numbers are unchanged. The
#       features are returned raw; whoever uses them normalises them.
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
    # What: preprocess a batch on the device, take the named layer's
    #       flattened output (encoder_layer_output), and move it to the CPU.
    # Why:  the layer helper pools the earlier layers, which keeps their
    #       features small enough for a k-NN bank of 90,000 images.
    features = []
    with torch.no_grad():
        for start in range(0, len(images_uint8), batch_size):
            x = preprocess_images(images_uint8[start : start + batch_size].to(device), mean, std)
            features.append(encoder_layer_output(encoder, x, layer).float().cpu())

    # --- Step 3: restore the encoder and join the batches -----------------------
    # What: back to its original device and mode; one tensor for all images.
    encoder.to(original_device)
    encoder.train(was_training)
    return torch.cat(features)
