"""best_history_row: the history row with the highest value of one metric."""


# =============================================================================
# SECTION 1: Filter by learning rate, then take the highest value
# What: keeps the rows of the given learning rate (all rows when it is None),
#       drops rows that have no value for the metric, and returns the row with
#       the highest value; ties go to the earliest epoch. None when no row has
#       a value.
# Why:  the reported epoch of a run is its best hold-out epoch, and the
#       values that go with it (for example the clean-training top-1 at that
#       epoch) are read from the same row. A results file of a classifier run
#       holds the rows of every learning rate it tried, each with its
#       "learning_rate", so the filter picks one rate's rows.
# =============================================================================
def best_history_row(history: list, metric: str, learning_rate: float = None) -> dict:
    rows = [row for row in history
            if row.get(metric) is not None and (learning_rate is None or row.get("learning_rate") == learning_rate)]
    if not rows:
        return None
    return sorted(rows, key=lambda row: (-row[metric], row["epoch"]))[0]
