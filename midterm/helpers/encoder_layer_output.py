"""encoder_layer_output: the flattened output of one named layer of an encoder, for a batch of prepared images."""

# =============================================================================
# SECTION 1: Imports
# What: torch's functional module, for the average pooling.
# Why:  the earlier layers are pooled to a fixed small size, so their
#       features stay small enough for a k-NN bank of 90,000 images.
# =============================================================================
import torch
import torch.nn.functional as F
from torch import nn


# =============================================================================
# SECTION 2: The layers of the two small encoders
# What: the four names of the first version, for "small" and "small_bn":
#       "conv1_pool4"  first conv block, average-pooled to 4x4   (512 numbers)
#       "conv2_pool4"  second conv block, average-pooled to 4x4  (1,024 numbers)
#       "conv2_gap"    second conv block, global average pool    (64 numbers)
#       "latent"       the encoder's output h                    (64 numbers)
#       A block ends after its ReLU: in "small" the first block is
#       encoder[:2] and the second encoder[:4]; in "small_bn" each block has
#       a batch-norm layer as well, so they are encoder[:3] and encoder[:6].
# Why:  the small encoders are nn.Sequential stacks, so a slice of the stack
#       is exactly the network up to that layer. For "small" these are the
#       first version's slices, so its layer check gives the same numbers.
# =============================================================================
SMALL_BLOCK_ENDS = {"small": (2, 4), "small_bn": (3, 6)}


# =============================================================================
# SECTION 3: The layers of ResNet-18
# What: the network is run stage by stage (stem, layer1 to layer4) and
#       stops at the stage the name asks for:
#       "stage1_gap", "stage2_gap", "stage3_gap"  global average of layer1,
#                                                  layer2, layer3 (64, 128, 256)
#       "stage4_pool2"  layer4 average-pooled to 2x2 (2,048 numbers)
#       "latent"        the encoder's output h (512 numbers)
# Why:  these are the candidates of the layer check (plan section 5.2).
#       stage4_pool2 keeps the position information that global pooling
#       throws away, so the check also shows what h loses by pooling.
# =============================================================================
RESNET_STAGES = {"stage1_gap": 1, "stage2_gap": 2, "stage3_gap": 3, "stage4_pool2": 4}


# =============================================================================
# SECTION 4: One layer's output, flattened to [B, D]
# What: reads encoder.encoder_name and returns the requested layer's output
#       for the batch x (already preprocessed). An unknown layer name for
#       that encoder raises a ValueError.
# Why:  extract_features, and through it the layer check, the k-NN runs and
#       the probe cache, all choose layers by name; keeping the choice in one
#       place means every caller gets the same layer for the same name.
# =============================================================================
def encoder_layer_output(encoder: nn.Module, x: torch.Tensor, layer: str) -> torch.Tensor:
    if layer == "latent":
        return encoder(x).flatten(1)
    name = encoder.encoder_name

    # --- The small encoders: slices of the stack ----------------------------------
    if name in SMALL_BLOCK_ENDS:
        first_end, second_end = SMALL_BLOCK_ENDS[name]
        if layer == "conv1_pool4":
            return F.adaptive_avg_pool2d(encoder[:first_end](x), 4).flatten(1)
        if layer == "conv2_pool4":
            return F.adaptive_avg_pool2d(encoder[:second_end](x), 4).flatten(1)
        if layer == "conv2_gap":
            return F.adaptive_avg_pool2d(encoder[:second_end](x), 1).flatten(1)
        raise ValueError(f"unknown layer {layer!r} for encoder {name!r}")

    # --- ResNet-18: run the stages up to the one asked for ---------------------------
    if name in ("resnet18_a", "resnet18_b") and layer in RESNET_STAGES:
        out = encoder.maxpool(encoder.relu(encoder.bn1(encoder.conv1(x))))
        stages = (encoder.layer1, encoder.layer2, encoder.layer3, encoder.layer4)
        for stage in stages[: RESNET_STAGES[layer]]:
            out = stage(out)
        size = 2 if layer == "stage4_pool2" else 1
        return F.adaptive_avg_pool2d(out, size).flatten(1)
    raise ValueError(f"unknown layer {layer!r} for encoder {name!r}")
