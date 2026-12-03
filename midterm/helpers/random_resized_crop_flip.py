"""random_resized_crop_flip: per-image random resized crop and horizontal flip, on the device (the "strong" augmentation)."""

# =============================================================================
# SECTION 1: Imports
# What: math, torch and its functional module (affine grids and sampling).
# Why:  the whole batch is cropped, resized and mirrored in two tensor
#       operations on the device, so the data loader stays a plain in-memory
#       loader, as with random_crop_flip.
# =============================================================================
import math

import torch
import torch.nn.functional as F


# =============================================================================
# SECTION 2: Draw a box per image, then resample it to the full size
# What: for each image: the share a of the image area, uniform in
#       [scale_min, scale_max]; the aspect ratio r, log-uniform in
#       [ratio_min, ratio_max]; the box's width share w = min(1, sqrt(a * r))
#       and height share h = min(1, sqrt(a / r)); a centre drawn uniformly so
#       that the box stays inside the image; and a mirror with probability
#       one half. One affine grid with theta = [[s * w, 0, cx], [0, h, cy]]
#       (s is +1 or -1) and one bilinear grid_sample read the box back at the
#       input's size.
# Why:  this is the "random resized crop and flip" of standard ImageNet
#       training, used as the strong alternative to crop-and-flip (plan
#       section 5.6). In grid coordinates the image spans -1 to 1, so a box
#       of width share w has half-width w and its centre may lie anywhere in
#       [-(1 - w), 1 - w]. A box wider than the image is clipped to it, not
#       drawn again (simpler than torchvision's retry loop). The random
#       numbers are drawn on the input's device, as random_crop_flip does.
#       With scale and ratio fixed at 1 every box is the whole image, and the
#       output is the image itself or its mirror (check V1.9).
# =============================================================================
def random_resized_crop_flip(x: torch.Tensor, scale_min: float, scale_max: float,
                             ratio_min: float = 0.75, ratio_max: float = 4 / 3) -> torch.Tensor:
    # --- Step 1: the random numbers of every image ----------------------------------
    batch_size = x.shape[0]
    device = x.device
    area = scale_min + (scale_max - scale_min) * torch.rand(batch_size, device=device)
    log_low, log_high = math.log(ratio_min), math.log(ratio_max)
    ratio = torch.exp(log_low + (log_high - log_low) * torch.rand(batch_size, device=device))
    width = torch.sqrt(area * ratio).clamp(max=1.0)
    height = torch.sqrt(area / ratio).clamp(max=1.0)
    centre_x = (1 - width) * (2 * torch.rand(batch_size, device=device) - 1)
    centre_y = (1 - height) * (2 * torch.rand(batch_size, device=device) - 1)
    sign = torch.where(torch.rand(batch_size, device=device) < 0.5, -1.0, 1.0)

    # --- Step 2: one affine transform per image, then resampling ----------------------
    # What: theta maps output coordinates to input coordinates; a negative x
    #       scale mirrors the box.
    zeros = torch.zeros(batch_size, device=device)
    theta = torch.stack([
        torch.stack([sign * width, zeros, centre_x], dim=1),
        torch.stack([zeros, height, centre_y], dim=1),
    ], dim=1)  # [B, 2, 3]
    grid = F.affine_grid(theta, list(x.shape), align_corners=False)
    return F.grid_sample(x, grid, mode="bilinear", padding_mode="zeros", align_corners=False)
