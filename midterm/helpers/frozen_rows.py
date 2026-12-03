"""frozen_rows: the rows of the frozen evaluations, with the untrained encoder's as-trained statistics as a row of its own."""


# =============================================================================
# SECTION 1: Insert "random_raw" right after "random" when batch-norm is re-estimated
# What: returns a new list. When recalibrate is true and "random" is among
#       the rows, "random_raw" follows it directly; otherwise the list comes
#       back as an unchanged copy. The list passed in is never modified.
# Why:  amendment 9 of the plan: in a set whose encoders re-estimate their
#       batch-norm statistics on clean images, the untrained encoder is also
#       measured with its default statistics (the file
#       encoders/S_random_init_rawbn.pt), as a row of its own in every frozen
#       evaluation. One helper keeps the probe, k-NN, layer, test and budget
#       loops on the same list.
# =============================================================================
def frozen_rows(rows: list, recalibrate: bool) -> list:
    result = []
    for row in rows:
        result.append(row)
        if recalibrate and row == "random":
            result.append("random_raw")
    return result
