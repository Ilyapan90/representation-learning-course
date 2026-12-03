"""select_alternative: choose one setting among a base and its alternatives, by one of two fixed rules."""

# =============================================================================
# SECTION 1: A tolerance for comparing decimals
# What: a tiny number allowed in the comparisons with the margin.
# Why:  30.1 + 0.3 and 30.4 differ in the last binary digit, so without it a
#       value exactly at the margin could count as just below it. It is far
#       below any digit that is reported.
# =============================================================================
TOLERANCE = 1e-9


# =============================================================================
# SECTION 2: The two rules
# What: returns "base" or the name of one alternative.
#       Without gaps (the autoencoders; the pilot decision "bn"): the
#       alternative with the highest value wins if that value is at least
#       base_value + margin; otherwise "base". A None value never wins; ties
#       between alternatives go to the first name. (When the base itself has
#       no value, any alternative with a value wins.)
#       With gaps (cells, probes, light against strong augmentation): a
#       setting is usable when it has a value and a gap. The candidates are
#       the usable settings, the base among them, whose value is at most
#       margin below the highest usable value. The candidate with the
#       smallest gap is returned; equal gaps go to "base", then to the first
#       name; "base" when no setting is usable.
# Why:  plan section 5.5. The first rule keeps the base unless an
#       alternative is clearly better: it is used where the choice is not one
#       of regularisation. The second rule treats values within the margin as
#       a tie and then prefers the setting that over-fits less (the smaller
#       gap between clean-training and hold-out value), because the user asked
#       that the models do not over-fit. A run without a value, or one that
#       diverged, is passed in as None and can never be chosen.
# =============================================================================
def select_alternative(base_value: float, alternatives: dict, margin: float, base_gap: float = None,
                       gaps: dict = None) -> str:
    # --- Rule 1: without gaps, the base is kept unless beaten by the margin ----------
    if gaps is None:
        best_name, best_value = None, None
        for name, value in alternatives.items():
            if value is not None and (best_value is None or value > best_value):
                best_name, best_value = name, value
        if best_name is None:
            return "base"
        if base_value is None or best_value >= base_value + margin - TOLERANCE:
            return best_name
        return "base"

    # --- Rule 2: with gaps, a tie on value goes to the smaller gap ---------------------
    usable = {}
    if base_value is not None and base_gap is not None:
        usable["base"] = (base_value, base_gap)
    for name, value in alternatives.items():
        if value is not None and gaps.get(name) is not None:
            usable[name] = (value, gaps[name])
    if not usable:
        return "base"
    top = max(value for value, gap in usable.values())
    candidates = [name for name, (value, gap) in usable.items() if value >= top - margin - TOLERANCE]
    smallest_gap = min(usable[name][1] for name in candidates)
    tied = [name for name in candidates if usable[name][1] == smallest_gap]
    return "base" if "base" in tied else tied[0]
