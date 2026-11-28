"""apply_test_corruption: the four unseen corruptions of the robustness test, on uint8 images."""

# =============================================================================
# SECTION 1: Imports
# What: math and torchvision's functional image transforms.
# Why:  blur, contrast, JPEG and resizing are standard operations; using the
#       library's versions keeps them correct and comparable with other work.
# =============================================================================
import math

import torchvision.transforms.v2.functional as TF


# =============================================================================
# SECTION 2: One family at one severity
# What: takes uint8 images [N, 3, H, W] on the CPU and returns uint8 images of
#       the same shape:
#       "gaussian_blur"  severity = sigma in pixels; kernel size 2*ceil(3*sigma)+1
#       "contrast"       severity = contrast factor (1 = unchanged, 0 = flat grey)
#       "jpeg"           severity = JPEG quality (lower = stronger)
#       "pixelate"       severity = side length the image is shrunk to (antialiased
#                        bilinear), then enlarged back with nearest neighbour
#       Any other family raises ValueError.
# Why:  the robustness test (plan section 4.9) asks whether the representation
#       copes with damage it was never trained on. None of these four is a
#       training corruption of any model. All four are deterministic, so every
#       encoder sees exactly the same corrupted images and no seed is needed.
# =============================================================================
def apply_test_corruption(images_uint8, family, severity):
    if family == "gaussian_blur":
        kernel_size = 2 * math.ceil(3 * severity) + 1
        return TF.gaussian_blur(images_uint8, kernel_size=[kernel_size, kernel_size], sigma=[severity, severity])
    if family == "contrast":
        return TF.adjust_contrast(images_uint8, severity)
    if family == "jpeg":
        return TF.jpeg(images_uint8, int(severity))
    if family == "pixelate":
        side = images_uint8.shape[-1]
        small = TF.resize(images_uint8, [int(severity), int(severity)], interpolation=TF.InterpolationMode.BILINEAR, antialias=True)
        return TF.resize(small, [side, side], interpolation=TF.InterpolationMode.NEAREST)
    raise ValueError(f"unknown test corruption family {family!r}")
