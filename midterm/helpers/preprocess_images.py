"""preprocess_images: uint8 images to normalised float images (the only preprocessing in the project)."""

# =============================================================================
# SECTION 1: Imports
# What: torch, for the tensor arithmetic.
# Why:  the conversion runs on the device the batch is already on.
# =============================================================================
import torch


# =============================================================================
# SECTION 2: Scale to [0, 1] and normalise per channel
# What: turns a uint8 batch [B, 3, H, W] into float32, divides by 255, then
#       subtracts the channel mean and divides by the channel standard
#       deviation.
# Why:  the images are kept as bytes in memory (four times smaller than
#       floats) and converted only here, batch by batch. Every model and both
#       datasets use the same Tiny-ImageNet statistics, so a frozen encoder
#       always sees inputs scaled the way it was trained.
# =============================================================================
def preprocess_images(images_uint8, mean, std) -> torch.Tensor:
    x = images_uint8.float() / 255.0
    # The statistics may live on the CPU; move them to the batch's device and
    # shape them [1, 3, 1, 1] so they apply to every pixel of each channel.
    mean = torch.as_tensor(mean, dtype=torch.float32, device=x.device).view(1, -1, 1, 1)
    std = torch.as_tensor(std, dtype=torch.float32, device=x.device).view(1, -1, 1, 1)
    return (x - mean) / std
