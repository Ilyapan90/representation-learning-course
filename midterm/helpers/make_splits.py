"""make_splits: the hold-out and the nested, class-balanced label subsets of a training set."""

# =============================================================================
# SECTION 1: Imports
# What: numpy, for the seeded random generator and the index arrays.
# Why:  numpy's generator is separate from torch's, so making the splits
#       never changes the random numbers a training run draws later.
# =============================================================================
import numpy as np


# =============================================================================
# SECTION 2: Split each class into hold-out, pool and label subsets
# What: for each class, shuffles its image indices with a fixed seed; the
#       first holdout_per_class are the hold-out, the rest is the pool, and
#       the first 5 and 45 of the pool are the 1% and 10% subsets.
# Why:  splitting per class makes every part class-balanced. Taking the
#       subsets from the front of the same shuffled pool makes them nested
#       (1% inside 10% inside 100%), and the fixed seed makes them identical
#       for every model and every run.
# =============================================================================
def make_splits(labels, holdout_per_class: int, labeled_per_class: dict, seed: int) -> dict:
    # --- Step 1: one seeded generator for all classes -----------------------
    # What: the generator, and empty lists for the four parts.
    # Why:  the classes are visited in order 0, 1, 2, ..., so the same seed
    #       always gives the same permutation of each class.
    labels = np.asarray(labels)
    rng = np.random.default_rng(seed)
    parts = {"train_idx": [], "val_idx": [], "labeled_1_idx": [], "labeled_10_idx": []}

    # --- Step 2: split every class ------------------------------------------
    # What: permute the class's indices, then cut the permutation.
    # Why:  the pool must be exactly the 100% subset; a different size means
    #       the dataset is not the one the settings describe, so it stops here.
    for class_id in np.unique(labels):
        shuffled = rng.permutation(np.flatnonzero(labels == class_id))
        holdout = shuffled[:holdout_per_class]
        pool = shuffled[holdout_per_class:]
        if len(pool) != labeled_per_class[100]:
            raise ValueError(
                f"class {class_id}: the pool has {len(pool)} images, "
                f"but the 100% subset expects {labeled_per_class[100]}"
            )
        parts["val_idx"].append(holdout)
        parts["train_idx"].append(pool)
        parts["labeled_1_idx"].append(pool[: labeled_per_class[1]])
        parts["labeled_10_idx"].append(pool[: labeled_per_class[10]])

    # --- Step 3: one sorted array per part ------------------------------------
    # What: joins the classes and sorts each part.
    # Why:  sorted indices read the memory-mapped image cache front to back,
    #       and int32 keeps the split file small.
    return {name: np.sort(np.concatenate(chunks)).astype(np.int32) for name, chunks in parts.items()}
