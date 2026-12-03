"""evenly_spaced_subset: positions of an evenly spaced sample, chosen without labels or random numbers."""

# =============================================================================
# SECTION 1: Imports
# What: torch.
# Why:  the positions index uint8 image tensors directly.
# =============================================================================
import torch


# =============================================================================
# SECTION 2: Every (count / total)-th position
# What: of count items in stored order, the positions floor(i * count / total)
#       for i = 0 to total - 1; all positions 0 to count - 1 when count is
#       not larger than total.
# Why:  the re-estimation subset and the clean training subset (plan
#       section 5.1) must be fixed, repeatable and free of labels: the
#       re-estimated statistics end up inside the autoencoders' encoder
#       files, and pretraining may not use labels. The pools are
#       class-balanced, so an evenly spaced sample is close to balanced
#       without a label being read. No random number is drawn, so calling it
#       never changes any random stream of a run.
# =============================================================================
def evenly_spaced_subset(count: int, total: int) -> torch.Tensor:
    if count > total:
        return (torch.arange(total) * count) // total
    return torch.arange(count)
