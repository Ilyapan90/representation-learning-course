"""bootstrap_difference: paired bootstrap of the difference in accuracy between two models on the same test images."""

# =============================================================================
# SECTION 1: Imports
# What: numpy.
# Why:  resampling 10,000 booleans 2,000 times is a few lines of numpy.
# =============================================================================
import numpy as np


# =============================================================================
# SECTION 2: Difference and 95% interval
# What: correct_a and correct_b say, for each test image, whether model A and
#       model B classified it correctly (same images, same order). Returns
#       (difference, lower, upper) in percentage points: the observed
#       accuracy of A minus that of B, and the 2.5th and 97.5th percentiles of
#       the difference over num_resamples resamples of the test images
#       (drawn with replacement, the same draw for both models).
# Why:  "paired" means both models are scored on each resampled set, so the
#       interval reflects only how much the difference depends on which test
#       images happened to be drawn. It does not measure seed-to-seed noise.
#       One resample at a time keeps memory small.
# =============================================================================
def bootstrap_difference(correct_a, correct_b, num_resamples=2000, seed=0) -> tuple:
    # --- Step 1: per-image difference ------------------------------------------
    # What: +1 where only A is right, -1 where only B is right, 0 otherwise.
    per_image = np.asarray(correct_a, dtype=np.float64) - np.asarray(correct_b, dtype=np.float64)
    count = len(per_image)
    difference = 100.0 * per_image.mean()

    # --- Step 2: resample the images ---------------------------------------------
    rng = np.random.default_rng(seed)
    resampled = np.empty(num_resamples)
    for i in range(num_resamples):
        resampled[i] = 100.0 * per_image[rng.integers(0, count, size=count)].mean()
    lower, upper = np.percentile(resampled, [2.5, 97.5])
    return float(difference), float(lower), float(upper)
