"""late_rise: check T2 of the training standard - how much a run still rose near its end."""

# =============================================================================
# SECTION 1: Imports
# What: math, for ceil.
# Why:  the start of the run's end is rounded up to a whole epoch.
# =============================================================================
import math


# =============================================================================
# SECTION 2: The metric at the last epoch minus the metric near the end
# What: keeps the rows of the given learning rate (all rows when it is None)
#       that have a value for the metric; E is the epoch of the last of them.
#       e0 is the latest of those epochs at or before E - ceil(window x E).
#       Returns the metric at E minus the metric at e0, or None when no row
#       is that early (a run too short for the window).
# Why:  check T2 of the training standard ("flat end") asks whether the
#       last tenth of a run under warm-up and cosine decay still added more than
#       STANDARD_FLAT_MAX_RISE. Only validated epochs have a value, so e0 is
#       the latest validated epoch that is far enough back; a 1% cell that is
#       validated every 10 epochs is judged on its own validation points.
# =============================================================================
def late_rise(history: list, metric: str, window: float = 0.10, learning_rate: float = None) -> float:
    rows = [row for row in history
            if row.get(metric) is not None and (learning_rate is None or row.get("learning_rate") == learning_rate)]
    if not rows:
        return None
    last = rows[-1]
    cutoff = last["epoch"] - math.ceil(window * last["epoch"])
    earlier = [row for row in rows if row["epoch"] <= cutoff]
    if not earlier:
        return None
    return last[metric] - earlier[-1][metric]
