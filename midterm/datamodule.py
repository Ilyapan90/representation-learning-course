"""ImageDataModule: the one LightningDataModule for both datasets and every mode.

It builds the image caches, the split files and the channel statistics when
they are missing, holds the images in memory as uint8 tensors, serves them in
batches, and converts each batch to normalised floats on the device. The test
split stays locked unless the run's config sets USE_TEST_SPLIT. The second
version adds the validation batch size EVAL_BATCH_SIZE, the strong
augmentation (AUGMENT_KIND), the re-estimation subset of the pool
(recal_images), the clean training pass (a second validation loader) and
the feature cache of a linear probe (use_feature_cache).
"""

# =============================================================================
# SECTION 1: Imports
# What: the standard library, numpy, torch, Lightning and six helpers.
# Why:  the helpers hold the steps that other files reuse (building a cache,
#       the split rule, the evenly spaced subsets, the preprocessing and the
#       two augmentations); this file only puts them together.
# =============================================================================
import hashlib
import json
import os

import numpy as np
import pytorch_lightning as pl
import torch
from torch.utils.data import DataLoader, TensorDataset

from helpers.evenly_spaced_subset import evenly_spaced_subset
from helpers.make_splits import make_splits
from helpers.prepare_dataset import prepare_dataset
from helpers.preprocess_images import preprocess_images
from helpers.random_crop_flip import random_crop_flip
from helpers.random_resized_crop_flip import random_resized_crop_flip

# Which split-file entry a classifier run trains on, by LABEL_FRACTION.
SUBSET_BY_FRACTION = {1: "labeled_1_idx", 10: "labeled_10_idx", 100: "train_idx"}


class ImageDataModule(pl.LightningDataModule):
    """Tiny-ImageNet or CIFAR-100 at 64x64, for pretraining ("pretrain") or classification ("classify")."""

    # =========================================================================
    # SECTION 2: Store the settings
    # What: keeps the run's settings, the task, the batch size and whether to
    #       augment.
    # Why:  task "pretrain" yields images only, so the training step of an
    #       autoencoder cannot read a label; task "classify" yields
    #       (images, labels). Nothing is loaded yet: Lightning calls
    #       prepare_data and setup for that.
    # =========================================================================
    def __init__(self, cfg: dict, task: str, batch_size: int, augment: bool = False):
        super().__init__()
        if task not in ("pretrain", "classify"):
            raise ValueError(f"task must be 'pretrain' or 'classify', got {task!r}")
        self.cfg = cfg
        self.task = task
        self.batch_size = batch_size
        self.augment = augment
        self.is_set_up = False
        self.feature_cache = None  # set by use_feature_cache (linear probe with CACHE_FEATURES)

    # =========================================================================
    # SECTION 3: Build whatever is missing on disk
    # What: the image caches, the split files and channel_stats.json. A file
    #       that exists is never rewritten.
    # Why:  every run calls this, so a fresh copy of the repository prepares
    #       its own data on the first run. The channel statistics always come
    #       from the whole Tiny-ImageNet pool, even in a CIFAR-100 or a toy
    #       run, so the Tiny-ImageNet cache and split are always prepared too.
    # =========================================================================
    def prepare_data(self):
        cfg = self.cfg

        # --- Step 1: caches and split files ---------------------------------
        # What: for Tiny-ImageNet and, if different, the run's dataset: build
        #       the cache, then the split file from the training labels.
        # Why:  the split file stores the seed and the SHA-256 of the labels it
        #       was made from, so it can be traced to its source. It is written
        #       under a temporary name and renamed, so it is never half-written.
        names = ["tiny_imagenet"] if cfg["DATASET"] == "tiny_imagenet" else ["tiny_imagenet", cfg["DATASET"]]
        os.makedirs(cfg["SPLITS_DIR"], exist_ok=True)
        for name in names:
            revision = cfg["TINY_IMAGENET_REVISION"] if name == "tiny_imagenet" else None
            prepare_dataset(name, cfg["DATA_DIR"], cfg["IMAGE_SIZE"], revision)
            split_path = os.path.join(cfg["SPLITS_DIR"], f"{name}.npz")
            if os.path.exists(split_path):
                continue
            labels = np.load(os.path.join(cfg["DATA_DIR"], name, "train_labels.npy"))
            splits = make_splits(labels, cfg["HOLDOUT_PER_CLASS"], cfg["LABELED_PER_CLASS"], cfg["SPLIT_SEED"])
            with open(split_path + ".tmp", "wb") as f:
                np.savez(
                    f,
                    **splits,
                    seed=np.int64(cfg["SPLIT_SEED"]),
                    labels_sha256=np.array(hashlib.sha256(labels.tobytes()).hexdigest()),
                )
            os.replace(split_path + ".tmp", split_path)
            print(f"Wrote {split_path}")

        # --- Step 2: channel statistics of the Tiny-ImageNet pool ------------
        # What: the mean and standard deviation of each colour channel over
        #       the 90,000 pool images, in [0, 1] units.
        # Why:  one set of statistics for every model and both datasets, so a
        #       frozen encoder sees inputs scaled the way it was trained. The
        #       hold-out and test images are left out. The sums run in float64
        #       over chunks of 2,000 images to keep memory small.
        stats_path = os.path.join(cfg["SPLITS_DIR"], "channel_stats.json")
        if not os.path.exists(stats_path):
            images = np.load(os.path.join(cfg["DATA_DIR"], "tiny_imagenet", "train_images.npy"), mmap_mode="r")
            pool = np.load(os.path.join(cfg["SPLITS_DIR"], "tiny_imagenet.npz"))["train_idx"]
            total = np.zeros(3)
            total_squares = np.zeros(3)
            for start in range(0, len(pool), 2000):
                chunk = images[pool[start : start + 2000]].astype(np.float64) / 255.0
                total += chunk.sum(axis=(0, 1, 2))
                total_squares += (chunk**2).sum(axis=(0, 1, 2))
            count = len(pool) * images.shape[1] * images.shape[2]
            mean = total / count
            std = np.sqrt(total_squares / count - mean**2)
            with open(stats_path + ".tmp", "w") as f:
                json.dump({"mean": mean.tolist(), "std": std.tolist()}, f, indent=1)
            os.replace(stats_path + ".tmp", stats_path)
            print(f"Wrote {stats_path}")

    # =========================================================================
    # SECTION 4: Load the images of this run into memory
    # What: reads the cache, the split file and the statistics, keeps only the
    #       first CLASS_LIMIT classes if set, and builds uint8 tensors
    #       [N, 3, 64, 64] with int64 labels for each part.
    # Why:  the arrays stay in RAM, so no worker process has to copy them. The
    #       k-NN bank is always the whole pool; when the training part is also
    #       the pool, both names point to the same tensor instead of a second
    #       1.1 GB copy. It uses no random numbers, so a run seeded just before
    #       it builds exactly the same encoder as random_init.
    # =========================================================================
    def setup(self, stage=None):
        if self.is_set_up:
            return
        cfg = self.cfg
        data_dir = os.path.join(cfg["DATA_DIR"], cfg["DATASET"])

        # --- Step 1: which indices belong to which part -----------------------
        # What: bank and validation come from the split file; the training
        #       part is the pool for pretraining, otherwise the label subset of
        #       LABEL_FRACTION.
        # Why:  CLASS_LIMIT = N keeps the images whose label is below N, in their
        #       stored order, which makes the toy problem of the smoke path.
        images = np.load(os.path.join(data_dir, "train_images.npy"), mmap_mode="r")
        labels = np.load(os.path.join(data_dir, "train_labels.npy"))
        splits = np.load(os.path.join(cfg["SPLITS_DIR"], f"{cfg['DATASET']}.npz"))
        train_key = "train_idx" if self.task == "pretrain" else SUBSET_BY_FRACTION[cfg["LABEL_FRACTION"]]
        part_index = {"bank": splits["train_idx"], "val": splits["val_idx"], "train": splits[train_key]}
        if cfg["CLASS_LIMIT"] is not None:
            part_index = {part: idx[labels[idx] < cfg["CLASS_LIMIT"]] for part, idx in part_index.items()}

        # --- Step 2: uint8 tensors in channel-first order ----------------------
        # What: copies each part's images out of the memory-mapped cache and
        #       reorders [N, 64, 64, 3] to [N, 3, 64, 64].
        # Why:  PyTorch layers expect the channel first. The training part
        #       reuses the bank's tensor when both are the pool.
        parts = {}
        for part, idx in part_index.items():
            if part == "train" and train_key == "train_idx":
                parts["train"] = parts["bank"]
                continue
            part_images = torch.from_numpy(np.ascontiguousarray(images[idx].transpose(0, 3, 1, 2)))
            parts[part] = (part_images, torch.from_numpy(labels[idx].astype(np.int64)))
        self.train_images, self.train_labels = parts["train"]
        self.bank_images, self.bank_labels = parts["bank"]
        self.val_images, self.val_labels = parts["val"]

        # --- Step 3: the test split, only when it is unlocked ------------------
        # What: loads the official test images only if USE_TEST_SPLIT is true.
        # Why:  test numbers are for final results only; tuning runs never
        #       even hold the test images in memory.
        self.test_images, self.test_labels = None, None
        if cfg["USE_TEST_SPLIT"]:
            test_images = np.load(os.path.join(data_dir, "test_images.npy"))
            test_labels = np.load(os.path.join(data_dir, "test_labels.npy"))
            if cfg["CLASS_LIMIT"] is not None:
                keep = test_labels < cfg["CLASS_LIMIT"]
                test_images, test_labels = test_images[keep], test_labels[keep]
            self.test_images = torch.from_numpy(np.ascontiguousarray(test_images.transpose(0, 3, 1, 2)))
            self.test_labels = torch.from_numpy(test_labels.astype(np.int64))

        # --- Step 4: statistics and class names ---------------------------------
        # What: the channel mean and std as float32 tensors of length 3, the
        #       number of classes and their names.
        # Why:  the statistics are needed on every batch; the class count sizes
        #       the classifier head and the k-NN vote.
        with open(os.path.join(cfg["SPLITS_DIR"], "channel_stats.json")) as f:
            stats = json.load(f)
        self.mean = torch.tensor(stats["mean"], dtype=torch.float32)
        self.std = torch.tensor(stats["std"], dtype=torch.float32)
        with open(os.path.join(data_dir, "class_names.json")) as f:
            all_names = json.load(f)
        self.num_classes = cfg["CLASS_LIMIT"] if cfg["CLASS_LIMIT"] is not None else len(all_names)
        self.class_names = all_names[: self.num_classes]

        # --- Step 5: the two fixed subsets of the second version ---------------------
        # What: recal_images, every (pool / BN_RECAL_IMAGES)-th image of the
        #       pool, when BN_RECALIBRATE is on (otherwise None); and, when
        #       TRAIN_EVAL_IMAGES is above 0, the clean training subset: the
        #       training part's images (and labels) at the positions
        #       evenly_spaced_subset(len(train_images), TRAIN_EVAL_IMAGES), all
        #       of them when there are fewer.
        # Why:  both are chosen by position alone, with no label read and no
        #       random number drawn (plan section 5.1), so a run seeded before
        #       setup still builds exactly the same encoder. They are made only
        #       when used, so a first-version run holds nothing extra in memory.
        self.recal_images = None
        if cfg["BN_RECALIBRATE"]:
            self.recal_images = self.bank_images[evenly_spaced_subset(len(self.bank_images), cfg["BN_RECAL_IMAGES"])]
        self.train_eval_images, self.train_eval_labels = None, None
        if cfg["TRAIN_EVAL_IMAGES"] > 0:
            positions = evenly_spaced_subset(len(self.train_images), cfg["TRAIN_EVAL_IMAGES"])
            self.train_eval_images = self.train_images[positions]
            self.train_eval_labels = self.train_labels[positions]
        self.is_set_up = True

    # =========================================================================
    # SECTION 5: Serve cached features instead of images (linear probe)
    # What: keeps the cache of cache_probe_features and replaces the
    #       training and hold-out images by their cached features [N, D] (the
    #       labels stay as they are); the clean training subset becomes the
    #       cached features at the same positions,
    #       evenly_spaced_subset(len(train), TRAIN_EVAL_IMAGES). Called by
    #       train.py right after setup. The pool used as the k-NN bank and the
    #       test split are not changed.
    # Why:  a probe's frozen encoder gives the same h for an image in every
    #       epoch, so the loaders can serve h directly; the classifier skips
    #       its encoder for a 2-D input. The positions are those of setup, so
    #       the clean training pass covers the same images with and without
    #       the cache. The feature tensors have as many rows as the images had,
    #       so the shuffled training order is the same as without the cache.
    # =========================================================================
    def use_feature_cache(self, cache: dict):
        self.feature_cache = cache
        self.train_images = cache["train"]
        self.val_images = cache["val"]
        if self.train_eval_images is not None:
            positions = evenly_spaced_subset(len(cache["train"]), self.cfg["TRAIN_EVAL_IMAGES"])
            self.train_eval_images = cache["train"][positions]

    # =========================================================================
    # SECTION 6: Data loaders
    # What: batches of the training, validation and test parts. Pretraining
    #       batches are bare image tensors; classification batches are
    #       (images, labels). Training is shuffled; validation and test are not.
    #       Validation and test use EVAL_BATCH_SIZE when it is set. With the
    #       clean training pass on, val_dataloader returns a list: the
    #       hold-out loader, then a loader over the clean training subset,
    #       created with a random generator of its own seeded with SEED.
    #       Without it, it returns the hold-out loader alone, as in the first
    #       version.
    # Why:  a bare image tensor means no label can reach an autoencoder's
    #       training step. The test loader refuses to run while the test split
    #       is locked, so no run can read test data by mistake. Each time a
    #       DataLoader is iterated it draws one number, from its own generator
    #       when it has one and otherwise from the global stream that also
    #       sets the order of the training batches; the extra loader's own
    #       generator keeps that stream, and so the training, exactly as it is
    #       without the pass (plan section 7.3).
    # =========================================================================
    def _dataset(self, images, labels):
        return images if self.task == "pretrain" else TensorDataset(images, labels)

    def train_dataloader(self):
        dataset = self._dataset(self.train_images, self.train_labels)
        return DataLoader(dataset, batch_size=self.batch_size, shuffle=True, num_workers=self.cfg["NUM_WORKERS"])

    def _eval_batch_size(self):
        return self.batch_size if self.cfg["EVAL_BATCH_SIZE"] is None else self.cfg["EVAL_BATCH_SIZE"]

    def val_dataloader(self):
        dataset = self._dataset(self.val_images, self.val_labels)
        holdout = DataLoader(dataset, batch_size=self._eval_batch_size(), shuffle=False,
                             num_workers=self.cfg["NUM_WORKERS"])
        if self.train_eval_images is None:
            return holdout
        clean_training = DataLoader(self._dataset(self.train_eval_images, self.train_eval_labels),
                                    batch_size=self._eval_batch_size(), shuffle=False,
                                    num_workers=self.cfg["NUM_WORKERS"],
                                    generator=torch.Generator().manual_seed(self.cfg["SEED"]))
        return [holdout, clean_training]

    def test_dataloader(self):
        if not self.cfg["USE_TEST_SPLIT"]:
            raise RuntimeError("the test split is locked: USE_TEST_SPLIT is false")
        dataset = self._dataset(self.test_images, self.test_labels)
        return DataLoader(dataset, batch_size=self._eval_batch_size(), shuffle=False,
                          num_workers=self.cfg["NUM_WORKERS"])

    # =========================================================================
    # SECTION 7: Preprocess each batch on the device
    # What: after Lightning has moved a batch to the device, converts the
    #       uint8 images to normalised floats and, when augmenting during
    #       training, applies the augmentation of AUGMENT_KIND: the random crop
    #       and flip ("crop_flip", the first version's) or the random resized
    #       crop and flip ("rrc_flip"). A 2-D batch holds cached features
    #       (use_feature_cache) and is passed through untouched.
    # Why:  the conversion is cheap on the GPU and keeps the data in memory as
    #       bytes. Augmentation is applied only while the trainer is training,
    #       never in validation or test; with no trainer attached (direct calls
    #       in checks) there is no augmentation. Cached features are already
    #       h; a linear probe has no augmentation.
    # =========================================================================
    def on_after_batch_transfer(self, batch, dataloader_idx):
        if self.task == "pretrain":
            images, labels = batch, None
        else:
            images, labels = batch
        if images.dim() == 2:
            return batch
        x = preprocess_images(images, self.mean, self.std)
        if self.augment and self.trainer is not None and self.trainer.training:
            if self.cfg["AUGMENT_KIND"] == "crop_flip":
                x = random_crop_flip(x, self.cfg["AUGMENT_PADDING"])
            elif self.cfg["AUGMENT_KIND"] == "rrc_flip":
                x = random_resized_crop_flip(x, self.cfg["RRC_SCALE_MIN"], self.cfg["RRC_SCALE_MAX"])
            else:
                raise ValueError(f"unknown AUGMENT_KIND {self.cfg['AUGMENT_KIND']!r}: use 'crop_flip' or 'rrc_flip'")
        return x if labels is None else (x, labels)
