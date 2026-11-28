"""prepare_dataset: build the uint8 image cache of Tiny-ImageNet or CIFAR-100 once."""

# =============================================================================
# SECTION 1: Imports and file names
# What: the standard library, numpy and torch, and the five file names of a
#       cache. The datasets and torchvision packages are imported inside the
#       branch that needs them.
# Why:  importing those packages is slow, and most runs find the cache ready
#       and never need them.
# =============================================================================
import json
import os

import numpy as np
import torch
import torch.nn.functional as F

CACHE_FILES = ("train_images.npy", "train_labels.npy", "test_images.npy", "test_labels.npy", "class_names.json")


# =============================================================================
# SECTION 2: Build the cache if a file of it is missing
# What: decodes every image of the dataset once and stores the training and
#       test images as uint8 arrays [N, 64, 64, 3], the labels as int64
#       arrays, and the class names as a JSON list, in data_dir/<name>/.
# Why:  decoding takes several seconds and about 80 runs need the same
#       arrays; reading a cache is almost instant. Each file is written under
#       a temporary name and then renamed, so an interrupted preparation never
#       leaves a half-written file, and an existing file is never rewritten.
# =============================================================================
def prepare_dataset(dataset_name, data_dir, image_size=64, revision=None) -> None:
    # --- Step 1: is the cache already complete? ------------------------------
    # What: returns at once when all five files exist.
    # Why:  this is the common case: every run calls this function.
    out_dir = os.path.join(data_dir, dataset_name)
    missing = [name for name in CACHE_FILES if not os.path.exists(os.path.join(out_dir, name))]
    if not missing:
        return
    os.makedirs(out_dir, exist_ok=True)
    print(f"Preparing the {dataset_name} cache in {out_dir} (missing: {', '.join(missing)})")

    # --- Step 2: Tiny-ImageNet from Hugging Face -----------------------------
    # What: loads the pinned revision of zh-plus/tiny-imagenet; "train" is the
    #       training set and "valid" the test set. Every image goes through
    #       convert("RGB").
    # Why:  1,821 training and 168 validation images are grayscale; RGB
    #       conversion copies the one channel three times, so every image has
    #       the same shape. The class names are the dataset's WordNet ids.
    if dataset_name == "tiny_imagenet":
        from datasets import load_dataset

        ds = load_dataset("zh-plus/tiny-imagenet", revision=revision)
        products = {}
        for hf_split, our_split in (("train", "train"), ("valid", "test")):
            rows = ds[hf_split]
            images = np.empty((len(rows), image_size, image_size, 3), dtype=np.uint8)
            for i, row in enumerate(rows):
                images[i] = np.asarray(row["image"].convert("RGB"))
            products[f"{our_split}_images.npy"] = images
            products[f"{our_split}_labels.npy"] = np.asarray(rows["label"], dtype=np.int64)
        products["class_names.json"] = ds["train"].features["label"].names

    # --- Step 3: CIFAR-100 from torchvision, resized to 64x64 ----------------
    # What: downloads CIFAR-100 into data_dir on first use (torchvision checks
    #       the archive's MD5), then resizes the 32x32 images to image_size
    #       with bilinear interpolation, rounds and clips to 0..255.
    # Why:  the encoder is built for 64x64 inputs, so the transfer dataset is
    #       resized once here instead of in every batch. The resize runs in
    #       chunks of 5,000 images to keep the float copy small.
    elif dataset_name == "cifar100":
        from torchvision.datasets import CIFAR100

        products = {}
        for train, our_split in ((True, "train"), (False, "test")):
            source = CIFAR100(root=data_dir, train=train, download=True)
            small = torch.from_numpy(source.data).permute(0, 3, 1, 2)  # [N, 3, 32, 32] uint8
            images = np.empty((len(small), image_size, image_size, 3), dtype=np.uint8)
            for start in range(0, len(small), 5000):
                chunk = small[start : start + 5000].float()
                big = F.interpolate(chunk, size=image_size, mode="bilinear", align_corners=False)
                big = big.round().clamp(0, 255).to(torch.uint8)
                images[start : start + 5000] = big.permute(0, 2, 3, 1).numpy()
            products[f"{our_split}_images.npy"] = images
            products[f"{our_split}_labels.npy"] = np.asarray(source.targets, dtype=np.int64)
        products["class_names.json"] = list(source.classes)

    else:
        raise ValueError(f"unknown dataset {dataset_name!r}: use 'tiny_imagenet' or 'cifar100'")

    # --- Step 4: write the missing files, each under a temporary name first ---
    # What: saves each missing file as <name>.tmp, then renames it.
    # Why:  a rename is atomic, so a file either exists complete or not at all.
    #       Files that already exist are left as they are.
    for name in missing:
        final_path = os.path.join(out_dir, name)
        temporary_path = final_path + ".tmp"
        with open(temporary_path, "wb" if name.endswith(".npy") else "w") as f:
            if name.endswith(".npy"):
                np.save(f, products[name])
            else:
                json.dump(products[name], f, indent=1)
        os.replace(temporary_path, final_path)
    print(f"Prepared {dataset_name}: {len(products['train_labels.npy'])} training and "
          f"{len(products['test_labels.npy'])} test images, {len(products['class_names.json'])} classes")
