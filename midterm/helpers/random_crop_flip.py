"""random_crop_flip: per-image random shift and horizontal flip, on the device (the padded random crop and flip)."""

# =============================================================================
# SECTION 1: Imports
# What: torch and its functional module (for the padding).
# Why:  the augmentation runs on whole batches on the device, so the data
#       loader can stay a plain in-memory loader with no worker processes.
# =============================================================================
import torch
import torch.nn.functional as F


# =============================================================================
# SECTION 2: Pad, crop at a random offset, flip half of the images
# What: pads each normalised image with zeros, cuts out an image of the
#       original size at a random offset chosen per image, and mirrors each
#       image left-right with probability one half.
# Why:  this is the standard crop-and-flip augmentation of small-image
#       classification (pad 4, crop 64). Zero is the mean colour in
#       normalised space, so the padding adds no new colour. Drawing an
#       offset per image, not per batch, gives every image its own shift.
# =============================================================================
def random_crop_flip(x, padding) -> torch.Tensor:
    batch_size, channels, height, width = x.shape
    device = x.device

    # --- Step 1: random crop ---------------------------------------------
    # What: pad, draw one offset per image, and gather each image's window
    #       with index arithmetic.
    # Why:  one indexing operation crops the whole batch at once; a Python
    #       loop over images would be slow on the GPU.
    padded = F.pad(x, (padding, padding, padding, padding))
    top = torch.randint(0, 2 * padding + 1, (batch_size,), device=device)
    left = torch.randint(0, 2 * padding + 1, (batch_size,), device=device)
    rows = top[:, None] + torch.arange(height, device=device)[None, :]  # [B, H]
    cols = left[:, None] + torch.arange(width, device=device)[None, :]  # [B, W]
    image_index = torch.arange(batch_size, device=device)[:, None, None, None]
    channel_index = torch.arange(channels, device=device)[None, :, None, None]
    cropped = padded[image_index, channel_index, rows[:, None, :, None], cols[:, None, None, :]]

    # --- Step 2: random horizontal flip ---------------------------------------
    # What: each image is mirrored along its width with probability 0.5.
    # Why:  a mirrored object is still the same class, so the classifier
    #       learns not to depend on left and right.
    flip = torch.rand(batch_size, device=device) < 0.5
    return torch.where(flip[:, None, None, None], cropped.flip(3), cropped)
