"""build_encoder: the encoder of a run - the course's small encoder (v1), its batch-norm twin, or a ResNet-18."""

# =============================================================================
# SECTION 1: Imports
# What: torch's neural-network module and torchvision's model zoo.
# Why:  the small encoders are plain nn.Sequential stacks, as in the course;
#       the ResNet-18 is torchvision's own network, built without weights
#       (weights=None downloads nothing).
# =============================================================================
import torchvision
from torch import nn


# =============================================================================
# SECTION 2: The encoder of the given name
# What: "small": the first version's encoder, unchanged layer for layer: two
#       stride-2 convolutions (64 -> 32 -> 16 pixels) with ReLU, then a linear
#       layer that compresses 64*16*16 numbers into h.
#       "small_bn": the same with BatchNorm2d after each convolution.
#       "resnet18_a": torchvision's ResNet-18 with its classifier replaced by
#       nn.Identity, so the output is the 512 numbers after global average
#       pooling (feature maps of 16, 8, 4 and 2 pixels at 64x64 input).
#       "resnet18_b": the same with the first 7x7 stride-2 convolution
#       replaced by a 3x3 stride-1 one (maps of 32, 16, 8 and 4 pixels),
#       initialised as torchvision initialises its own convolutions.
#       Every encoder gets two plain attributes: feature_dim (the width of h)
#       and encoder_name.
# Why:  "small" is the encoder of the course's SimCLR class (lec4/model.py
#       lines 394 to 401), adapted to 3 colour channels and 64x64 pixels; kept
#       exactly, so every first-version weight file still loads. In
#       "small_bn", batch-norm layers draw no random numbers, so under one
#       seed both small encoders start from identical convolution and linear
#       weights (check V1.3), and the batch-norm experiment compares the
#       same network with and without batch-norm. The ResNet-18 is the second
#       version's backbone (plan section 5.2); its h is its own output, so a
#       ResNet name with a latent_dim other than 512 is an error. The two
#       attributes tell the decoder, the classifier head and the evaluations
#       what they are working with, without changing any saved weight file.
# =============================================================================
def build_encoder(latent_dim: int, name: str = "small") -> nn.Module:
    # --- The two small encoders -----------------------------------------------------
    if name == "small":
        encoder = nn.Sequential(
            nn.Conv2d(3, 32, kernel_size=3, stride=2, padding=1),  # [B, 3, 64, 64] -> [B, 32, 32, 32]
            nn.ReLU(),  # [B, 32, 32, 32] -> [B, 32, 32, 32]
            nn.Conv2d(32, 64, kernel_size=3, stride=2, padding=1),  # [B, 32, 32, 32] -> [B, 64, 16, 16]
            nn.ReLU(),  # [B, 64, 16, 16] -> [B, 64, 16, 16]
            nn.Flatten(),  # [B, 64, 16, 16] -> [B, 16384]
            nn.Linear(64 * 16 * 16, latent_dim),  # [B, 16384] -> [B, latent_dim]: this output is h
        )
    elif name == "small_bn":
        encoder = nn.Sequential(
            nn.Conv2d(3, 32, kernel_size=3, stride=2, padding=1),  # [B, 3, 64, 64] -> [B, 32, 32, 32]
            nn.BatchNorm2d(32),
            nn.ReLU(),
            nn.Conv2d(32, 64, kernel_size=3, stride=2, padding=1),  # [B, 32, 32, 32] -> [B, 64, 16, 16]
            nn.BatchNorm2d(64),
            nn.ReLU(),
            nn.Flatten(),  # [B, 64, 16, 16] -> [B, 16384]
            nn.Linear(64 * 16 * 16, latent_dim),  # [B, 16384] -> [B, latent_dim]: this output is h
        )

    # --- The two ResNet-18 variants ------------------------------------------------------
    elif name in ("resnet18_a", "resnet18_b"):
        if latent_dim != 512:
            raise ValueError(f"{name} gives h of 512 numbers; LATENT_DIM must be 512, got {latent_dim}")
        encoder = torchvision.models.resnet18(weights=None)
        encoder.fc = nn.Identity()  # [B, 3, 64, 64] -> [B, 512]: this output is h
        if name == "resnet18_b":
            encoder.conv1 = nn.Conv2d(3, 64, kernel_size=3, stride=1, padding=1, bias=False)
            nn.init.kaiming_normal_(encoder.conv1.weight, mode="fan_out", nonlinearity="relu")
    else:
        raise ValueError(f"unknown encoder {name!r}: use 'small', 'small_bn', 'resnet18_a' or 'resnet18_b'")

    encoder.feature_dim = latent_dim
    encoder.encoder_name = name
    return encoder
