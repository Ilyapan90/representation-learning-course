"""next_learning_rate: the next learning rate to try when the best one lies at an edge of the grid."""


# =============================================================================
# SECTION 1: Extend the grid by one step at the edge where the best rate is
# What: the grid's ratio is the second smallest original rate divided by the
#       smallest. The best tried rate has the highest value (None counts as
#       worse than any value; ties go to the smaller rate). If it is the
#       largest rate tried and fewer than max_extensions rates above the
#       original grid have been tried, the answer is that rate times the
#       ratio; if it is the smallest rate tried and fewer than max_extensions
#       rates below the grid have been tried, it is that rate divided by the
#       ratio. Otherwise, and for a grid of one rate, the answer is None.
#       Rates are rounded to 6 significant digits.
# Why:  check T1 of the training standard (plan section 5.4) asks that the
#       chosen learning rate lie strictly inside the rates tried. When the
#       best is at an edge, a better rate may lie beyond it, so the run adds
#       the next rate in the grid's own ratio, at most max_extensions times per
#       side, so the cost stays bounded. A run that diverged (value None) can
#       never be the best. Rounding keeps the rates readable in file names
#       (lr_0.8 instead of lr_0.8000000000000002).
# =============================================================================
def next_learning_rate(original_rates: list, tried_rates: list, tried_values: list, max_extensions: int):
    # --- Step 1: a grid of one rate has no ratio ------------------------------------
    grid = sorted(original_rates)
    if len(grid) < 2:
        return None
    ratio = grid[1] / grid[0]

    # --- Step 2: the best rate tried ---------------------------------------------------
    scored = [(rate, value) for rate, value in zip(tried_rates, tried_values) if value is not None]
    if not scored:
        return None
    best_rate = sorted(scored, key=lambda pair: (-pair[1], pair[0]))[0][0]

    # --- Step 3: extend at the edge, if the limit allows it ---------------------------
    above = sum(rate > grid[-1] for rate in tried_rates)
    below = sum(rate < grid[0] for rate in tried_rates)
    if best_rate == max(tried_rates) and above < max_extensions:
        return float(f"{best_rate * ratio:.6g}")
    if best_rate == min(tried_rates) and below < max_extensions:
        return float(f"{best_rate / ratio:.6g}")
    return None
