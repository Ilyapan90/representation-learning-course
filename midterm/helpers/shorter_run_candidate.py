"""shorter_run_candidate: does the rule for a shorter run ask for a rerun of a model's half-length run."""


# =============================================================================
# SECTION 1: The half-length run that the rule for a shorter run asks to be run again
# What: t3_entry is a model's stored entry of its "_t3" decision (it holds
#       applied, half_run, half_value and full_value). Returns the name of
#       the half-length run when that run was higher than the full run by at
#       least margin (half_value >= full_value + margin, with the tolerance
#       1e-9 of select_alternative); None when the model was doubled, when T3
#       was not applied to it, when a value is missing, or when the
#       half-length run is not higher by the margin.
# Why:  the rule for a shorter run: a model that was not doubled is
#       compared with its half-length run. That run was a tuning run and kept
#       no weights, so when it is higher it is trained once more, with its
#       weights kept, and the rerun's own value decides. A doubled model is
#       compared with its full run instead and needs no rerun. Stage
#       ft_short, the decisions ft_models and probe_models, and the budget all
#       call this one function with the same stored entry, so they can never
#       disagree on which reruns exist.
# =============================================================================
def shorter_run_candidate(t3_entry: dict, doubled: bool, margin: float):
    if doubled or not t3_entry.get("applied"):
        return None
    half_value, full_value = t3_entry.get("half_value"), t3_entry.get("full_value")
    if half_value is None or full_value is None:
        return None
    if half_value < full_value + margin - 1e-9:
        return None
    return t3_entry["half_run"]
