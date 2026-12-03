"""steady_epoch_seconds: the time of a steady epoch, read from a run's history."""

# =============================================================================
# SECTION 1: Imports
# What: statistics, for median.
# Why:  the median ignores a single slow epoch in the middle of a run.
# =============================================================================
import statistics


# =============================================================================
# SECTION 2: The median epoch time without the first and the last epoch
# What: keeps the history rows that have "epoch_seconds" (only the rows of
#       learning_rate when one is given). With three or more such rows it
#       returns the median of them without the first and the last row; with
#       one or two the median of all; with none, None.
# Why:  amendment 11 of the plan: the first epoch carries start-up work and
#       the last one the final evaluation, so a short timing run overstates
#       the price of an epoch. The budget prices a pretraining epoch at the
#       steady epochs of a long run instead.
# =============================================================================
def steady_epoch_seconds(history: list, learning_rate: float = None) -> float:
    seconds = [row["epoch_seconds"] for row in history
               if row.get("epoch_seconds") is not None
               and (learning_rate is None or row.get("learning_rate") == learning_rate)]
    if not seconds:
        return None
    if len(seconds) >= 3:
        seconds = seconds[1:-1]
    return statistics.median(seconds)
