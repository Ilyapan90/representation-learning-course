"""scale_epochs: the epoch counts of an encoder whose epoch takes 1 / ratio times as long."""


# =============================================================================
# SECTION 1: Scale [tune, half, full, validate every] by the ratio
# What: with ratio 1.0, returns the entry unchanged. Otherwise, with Python's
#       round:
#         every = max(1, round(every_A x ratio))
#         half  = max(every, round(half_A x ratio / every) x every)
#         full  = 2 x half
#         tune  = half where the entry tunes at half length (tune_A equals
#                 half_A), otherwise max(2, round(tune_A x ratio))
# Why:  at equal wall-clock time a slower encoder (variant B) gets fewer
#       epochs; the ratio is A's measured seconds per epoch divided by B's
#       (plan section 6.2, "where epoch counts come from"). The half run is a
#       whole number of validation intervals, so its last epoch is validated;
#       the full run stays twice the half run, as check T3 needs; a model that
#       tunes at half length keeps doing so; a proxy run keeps at least two
#       epochs. Every stage and the budget call this one rule.
# =============================================================================
def scale_epochs(entry: list, ratio: float) -> list:
    if ratio == 1.0:
        return list(entry)
    tune_a, half_a, full_a, every_a = entry
    every = max(1, round(every_a * ratio))
    half = max(every, round(half_a * ratio / every) * every)
    tune = half if tune_a == half_a else max(2, round(tune_a * ratio))
    return [tune, half, 2 * half, every]
