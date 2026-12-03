"""doubles_within_ceiling: which doubled runs fit under the hours the user approved for X1."""


# =============================================================================
# SECTION 1: Walk the names in order with a running total
# What: starts the total at `spent` (the hours of doubles already listed by
#       earlier decisions of the set). For each name in the given order: if
#       the total plus its hours is at most `ceiling`, the name is kept and
#       its hours are added; otherwise it is skipped and the next name is
#       tried. With ceiling None every name is returned.
# Why:  which models fail check T3 is known only after they have run, so the
#       user approves X1 as a number of hours (plan section 8.3). The caller
#       passes the names in the order of their claim on those hours (the
#       pretraining runs first, then the 100%, 10% and 1% cells); a model
#       that does not fit is skipped so that a cheaper one behind it can
#       still be doubled.
# =============================================================================
def doubles_within_ceiling(names: list, hours: list, spent: float, ceiling: float = None) -> list:
    if ceiling is None:
        return list(names)
    kept, total = [], spent
    for name, name_hours in zip(names, hours):
        if total + name_hours <= ceiling:
            kept.append(name)
            total += name_hours
    return kept
