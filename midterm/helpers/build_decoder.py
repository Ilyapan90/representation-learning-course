"""build_decoder: the decoder of an autoencoder, chosen to match its encoder."""

# =============================================================================
# SECTION 1: Imports
# What: torch's neural-network module.
# Why:  both decoders are plain nn.Sequential stacks, as in the course.
# =============================================================================
from torch import nn


# =============================================================================
# SECTION 2: The decoder for each encoder
# What: for "small" and "small_bn", the first version's mirror decoder: a
#       linear layer back to 64x16x16 and two transposed convolutions
#       (16 -> 32 -> 64 pixels). For "resnet18_a" and "resnet18_b", a light
#       decoder that reads the 512 numbers of h: a linear layer to 256x4x4,
#       then four blocks of [nearest-neighbour upsampling x2, 3x3 convolution
#       without bias, batch-norm, ReLU] with 128, 64, 32 and 32 channels
#       (4 -> 8 -> 16 -> 32 -> 64 pixels), then a 3x3 convolution to the
#       3 colour channels.
# Why:  the small decoder is created with exactly the first version's layers
#       in the first version's order, so under the same seed its random
#       starting weights are unchanged and a first-version run trains as
#       before. The ResNet decoder reads h itself, so the loss trains the very
#       vector every evaluation measures (plan section 5.3); it is the decoder
#       whose speed was measured on this Mac. The last layer has no
#       activation, because the target is the normalised image, whose values
#       are not limited to (0, 1).
# =============================================================================
def build_decoder(encoder_name: str, feature_dim: int) -> nn.Sequential:
    if encoder_name in ("small", "small_bn"):
        return nn.Sequential(
            nn.Linear(feature_dim, 64 * 16 * 16),  # [B, feature_dim] -> [B, 16384]
            nn.ReLU(),
            nn.Unflatten(1, (64, 16, 16)),  # [B, 16384] -> [B, 64, 16, 16]
            nn.ConvTranspose2d(64, 32, kernel_size=3, stride=2, padding=1, output_padding=1),  # -> [B, 32, 32, 32]
            nn.ReLU(),
            nn.ConvTranspose2d(32, 3, kernel_size=3, stride=2, padding=1, output_padding=1),  # -> [B, 3, 64, 64]
        )

    if encoder_name in ("resnet18_a", "resnet18_b"):
        layers = [
            nn.Linear(feature_dim, 256 * 4 * 4),  # [B, 512] -> [B, 4096]
            nn.ReLU(),
            nn.Unflatten(1, (256, 4, 4)),  # [B, 4096] -> [B, 256, 4, 4]
        ]
        channels_in = 256
        for channels_out in (128, 64, 32, 32):  # 4 -> 8 -> 16 -> 32 -> 64 pixels
            layers += [
                nn.Upsample(scale_factor=2, mode="nearest"),
                nn.Conv2d(channels_in, channels_out, kernel_size=3, padding=1, bias=False),
                nn.BatchNorm2d(channels_out),
                nn.ReLU(),
            ]
            channels_in = channels_out
        layers.append(nn.Conv2d(32, 3, kernel_size=3, padding=1))  # [B, 32, 64, 64] -> [B, 3, 64, 64]
        return nn.Sequential(*layers)

    raise ValueError(f"build_decoder has no decoder for encoder {encoder_name!r}")
