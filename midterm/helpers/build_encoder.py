"""build_encoder: the course's small convolutional encoder, adapted to 3x64x64 images."""

# =============================================================================
# SECTION 1: Imports
# What: torch's neural-network module.
# Why:  the encoder is a plain nn.Sequential, as in the course.
# =============================================================================
from torch import nn


# =============================================================================
# SECTION 2: The encoder
# What: two stride-2 convolutions (64 -> 32 -> 16 pixels) with ReLU, then a
#       linear layer that compresses 64*16*16 numbers into h.
# Why:  this is the encoder of the course's SimCLR class (lec4/model.py
#       lines 394 to 401), which the assignment fixes as the backbone. Only the
#       input is adapted: 3 colour channels instead of 1, and 64x64 pixels, so
#       the linear layer reads 64*16*16 instead of 64*7*7 numbers. Building it
#       in one place means every model uses exactly the same layers, so an
#       encoder file saved by one model loads into any other.
# =============================================================================
def build_encoder(latent_dim: int) -> nn.Sequential:
    return nn.Sequential(
        nn.Conv2d(3, 32, kernel_size=3, stride=2, padding=1),  # [B, 3, 64, 64] -> [B, 32, 32, 32]
        nn.ReLU(),  # [B, 32, 32, 32] -> [B, 32, 32, 32]
        nn.Conv2d(32, 64, kernel_size=3, stride=2, padding=1),  # [B, 32, 32, 32] -> [B, 64, 16, 16]
        nn.ReLU(),  # [B, 64, 16, 16] -> [B, 64, 16, 16]
        nn.Flatten(),  # [B, 64, 16, 16] -> [B, 16384]
        nn.Linear(64 * 16 * 16, latent_dim),  # [B, 16384] -> [B, latent_dim]: this output is h
    )
