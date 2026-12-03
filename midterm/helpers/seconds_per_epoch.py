"""seconds_per_epoch: the measured time of one epoch, from a run's history."""


# =============================================================================
# SECTION 1: Time between the first and the last history row
# What: keeps the rows of the given learning rate (all rows when it is None)
#       and returns (elapsed_seconds of the last row minus that of the first)
#       divided by (last epoch minus first epoch). With a single row it
#       returns that row's elapsed_seconds divided by its epoch.
# Why:  each row is written at the end of a validated epoch, so the
#       difference between two rows is the time of the epochs between them,
#       with their validation, the clean training pass and the k-NN monitor
#       included, but without the start-up of the first epoch (data on the
#       device, first compilation of the kernels). This is the epoch time
#       that the variant pilot and the budget use (plan sections 5.2 and 3.6).
# =============================================================================
def seconds_per_epoch(history: list, learning_rate: float = None) -> float:
    rows = [row for row in history if learning_rate is None or row.get("learning_rate") == learning_rate]
    first, last = rows[0], rows[-1]
    if last["epoch"] == first["epoch"]:
        return last["elapsed_seconds"] / last["epoch"]
    return (last["elapsed_seconds"] - first["elapsed_seconds"]) / (last["epoch"] - first["epoch"])
