"""build_optimizer: the optimiser of a run and, when asked for, its warm-up and cosine schedule."""

# =============================================================================
# SECTION 1: Imports
# What: math (for the cosine) and torch's optimisers and schedulers.
# Why:  the schedule is a LambdaLR: a plain factor per optimisation step that
#       multiplies the learning rate.
# =============================================================================
import math

from torch import optim


# =============================================================================
# SECTION 2: Optimiser and schedule
# What: "adam" gives optim.Adam, "sgd" gives optim.SGD with momentum; both
#       with the run's weight decay on every parameter passed in. With a
#       constant schedule and no warm-up the optimiser is returned alone, as
#       in the first version. Otherwise it returns the dictionary Lightning
#       expects, {"optimizer", "lr_scheduler": {"scheduler", "interval":
#       "step"}}, with this factor for optimisation step s (counted from 0):
#       (s + 1) / warmup_steps during the warm-up; afterwards 1 for
#       "constant" and 0.5 * (1 + cos(pi * progress)) for "cosine", where
#       progress runs from 0 to 1 over the steps after the warm-up.
# Why:  returning the bare optimiser for the first version's settings keeps
#       a first-version run exactly as it was (no scheduler is attached at
#       all). The schedule is stepped every optimisation step, so the warm-up
#       and the decay are smooth even in short runs. Cosine decay ends near
#       zero, which the second version's training standard relies on.
# =============================================================================
def build_optimizer(parameters, optimizer: str, learning_rate: float, weight_decay: float, momentum: float,
                    schedule: str, warmup_fraction: float, total_steps: int):
    # --- Step 1: the optimiser ----------------------------------------------------
    if optimizer == "adam":
        opt = optim.Adam(parameters, lr=learning_rate, weight_decay=weight_decay)
    elif optimizer == "sgd":
        opt = optim.SGD(parameters, lr=learning_rate, momentum=momentum, weight_decay=weight_decay)
    else:
        raise ValueError(f"unknown optimizer {optimizer!r}: use 'adam' or 'sgd'")
    if schedule not in ("constant", "cosine"):
        raise ValueError(f"unknown schedule {schedule!r}: use 'constant' or 'cosine'")
    if schedule == "constant" and warmup_fraction == 0:
        return opt

    # --- Step 2: the factor of each optimisation step ---------------------------------
    warmup_steps = round(warmup_fraction * total_steps)
    decay_steps = max(1, total_steps - warmup_steps)

    def factor(step):
        if step < warmup_steps:
            return (step + 1) / warmup_steps
        if schedule == "constant":
            return 1.0
        return 0.5 * (1 + math.cos(math.pi * (step - warmup_steps) / decay_steps))

    scheduler = optim.lr_scheduler.LambdaLR(opt, factor)
    return {"optimizer": opt, "lr_scheduler": {"scheduler": scheduler, "interval": "step"}}
