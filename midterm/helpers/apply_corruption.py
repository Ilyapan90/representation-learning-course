"""apply_corruption: the damaged copy of a batch that a denoising autoencoder's encoder sees."""

# =============================================================================
# SECTION 1: Imports
# What: torch.
# Why:  the corruption runs on whole batches, on the device of the batch.
# =============================================================================
import torch


# =============================================================================
# SECTION 2: Corrupt a batch of normalised images
# What: returns a corrupted copy of x. Four kinds:
#       "none"        the image itself (the plain autoencoder);
#       "gaussian"    adds noise with standard deviation `strength` (pixel units);
#       "mask"        cuts the image into patch_size x patch_size patches and sets
#                     each patch, with probability `strength`, to the mean colour;
#       "salt_pepper" sets each pixel, with probability `strength`, to black or
#                     white (a fair coin).
# Why:  these are the corruptions the assignment names, defined as in Vincent
#       et al. (2010). Strengths are in pixel units (pixels in [0, 1]), so they
#       mean the same thing for every channel; the channel statistics convert
#       them to the normalised space the batch lives in. With a CPU generator
#       the random numbers are drawn on the CPU and moved, so a seeded call
#       gives the same result on any device (used at validation time).
# =============================================================================
def apply_corruption(x, kind, strength, patch_size, mean, std, generator=None) -> torch.Tensor:
    # --- Step 1: where the random numbers are drawn ----------------------------
    # What: on the CPU when a generator is given, otherwise on x's device.
    # Why:  a torch.Generator is tied to one device; drawing on the device
    #       without one is faster during training.
    draw_device = "cpu" if generator is not None else x.device
    batch_size, _, height, width = x.shape
    mean = torch.as_tensor(mean, dtype=x.dtype, device=x.device).view(1, -1, 1, 1)
    std = torch.as_tensor(std, dtype=x.dtype, device=x.device).view(1, -1, 1, 1)

    # --- Step 2: the four kinds ---------------------------------------------
    # What: one branch per kind. Every random draw for a pixel or a patch is
    #       shared by the three channels (shape [B, 1, ...]).
    # Why:  a masked patch or a salt-and-pepper pixel is damaged as a whole,
    #       in all three colours at once. Gaussian noise is drawn per value.
    if kind == "none":
        return x

    if kind == "gaussian":
        noise = torch.randn(x.shape, generator=generator, device=draw_device).to(x.device)
        # Noise of sigma pixel units is sigma / std in normalised units, per channel.
        return x + noise * strength / std

    if kind == "mask":
        grid = (batch_size, 1, height // patch_size, width // patch_size)
        masked = torch.rand(grid, generator=generator, device=draw_device).to(x.device) < strength
        # Repeat each patch decision over its patch_size x patch_size pixels.
        masked = masked.repeat_interleave(patch_size, dim=2).repeat_interleave(patch_size, dim=3)
        # Zero is the mean colour in normalised space.
        return torch.where(masked, torch.zeros_like(x), x)

    if kind == "salt_pepper":
        hit = torch.rand((batch_size, 1, height, width), generator=generator, device=draw_device).to(x.device) < strength
        white = torch.rand((batch_size, 1, height, width), generator=generator, device=draw_device).to(x.device) < 0.5
        # Black is pixel value 0 and white is 1; both converted to normalised units.
        value = (white.to(x.dtype) - mean) / std
        return torch.where(hit, value, x)

    raise ValueError(f"unknown corruption {kind!r}: use 'none', 'gaussian', 'mask' or 'salt_pepper'")
