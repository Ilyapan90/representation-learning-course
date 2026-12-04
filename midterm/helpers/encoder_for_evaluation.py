"""encoder_for_evaluation: the encoder that an evaluation should measure, without touching the one being trained."""

# =============================================================================
# SECTION 1: Imports
# What: the standard deep copy, torch's neural-network module, and the
#       re-estimation helper.
# Why:  the copy gets its own statistics; the original keeps its own.
# =============================================================================
import copy

import torch
from torch import nn

from helpers.recalibrate_batchnorm import recalibrate_batchnorm


# =============================================================================
# SECTION 2: The encoder itself, or a re-estimated copy
# What: with recalibrate False it returns the encoder passed in. With True it
#       returns a deep copy whose batch-norm statistics were re-estimated on
#       recal_images_uint8; the encoder passed in is not changed in any way.
# Why:  the k-NN monitor of pretraining measures the encoder in the middle of
#       training. Re-estimating the statistics of the encoder being trained
#       would change the model and therefore the rest of the training. A copy
#       keeps training exactly as it would be without the measurement. With
#       recalibrate False (an encoder without batch-norm re-estimation)
#       nothing is copied, so nothing changes.
# =============================================================================
def encoder_for_evaluation(encoder: nn.Module, recal_images_uint8: torch.Tensor, mean, std, device: str,
                           recalibrate: bool) -> nn.Module:
    if not recalibrate:
        return encoder
    evaluated = copy.deepcopy(encoder)
    recalibrate_batchnorm(evaluated, recal_images_uint8, mean, std, device)
    return evaluated
