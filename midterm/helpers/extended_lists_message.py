"""extended_lists_message: the stop message for a value of V2_SECOND_SEED, V2_HALF_LENGTH_LR,
V2_PRETRAIN_SECOND_DOUBLE or V2_EVIDENCE that is not built."""

# =============================================================================
# SECTION 1: The allowed values and the message
# What: compares the four settings of the recipe with the values whose code
#       exists: V2_SECOND_SEED [] or ["ae_dae"] (X4a), V2_HALF_LENGTH_LR [] or
#       ["sup"] (X5a), V2_PRETRAIN_SECOND_DOUBLE [] or ["dae"] (the DAE's
#       second doubling, amendment 18), V2_EVIDENCE [] or ["sup_strong"] (the
#       evidence runs, amendment 19). Returns None when all four are
#       allowed, otherwise the
#       message for the first one that is not, in the form
#       "Stopped: <name> is <value>; allowed values are <list>. Nothing was written."
# Why:  only the parts the user chose at Gate B were built (X4a and X5a);
#       X4b and X5b have no code. A script that would act on another value
#       stops before it writes anything, instead of silently doing nothing
#       for the part that is not built. The second doubling was approved for
#       the DAE alone, so ["ae"], ["dae", "ae"] and the string "dae" (in
#       which "ae" in ... would be true) stop too. The evidence runs exist for
#       "sup_strong" alone. One function holds the allowed values,
#       so make_configs_v2.py, decide_v2.py, run_chain.py and
#       make_tables_v2.py all refuse the same values with the same words.
# =============================================================================
ALLOWED_VALUES = {
    "V2_SECOND_SEED": [[], ["ae_dae"]],
    "V2_HALF_LENGTH_LR": [[], ["sup"]],
    "V2_PRETRAIN_SECOND_DOUBLE": [[], ["dae"]],
    "V2_EVIDENCE": [[], ["sup_strong"]],
}


def extended_lists_message(recipe: dict):
    for name, allowed in ALLOWED_VALUES.items():
        if recipe[name] not in allowed:
            return f"Stopped: {name} is {recipe[name]!r}; allowed values are {allowed}. Nothing was written."
    return None
