"""run_robustness: mode "robustness" - accuracy of one saved linear probe on clean and corrupted images."""

# =============================================================================
# SECTION 1: Imports
# What: os, torch, the datamodule, the classifier class and three helpers.
# Why:  the probe is evaluated exactly as it was trained: same preprocessing,
#       same classifier, only the images change.
# =============================================================================
import os

import torch

from datamodule import ImageDataModule
from helpers.apply_corruption import apply_corruption
from helpers.apply_test_corruption import apply_test_corruption
from helpers.preprocess_images import preprocess_images
from model import EncoderClassifier


# =============================================================================
# SECTION 2: Clean accuracy, then every condition
# What: loads the linear-probe classifier saved at CLASSIFIER_PATH (relative
#       to OUTPUT_ROOT); takes the test images when USE_TEST_SPLIT is true and
#       the hold-out otherwise; measures top-1 and top-5 on the clean images
#       and under 15 conditions (plan section 4.9):
#       "seen":   the final DAE's own training corruption (SEEN_CORRUPTION,
#                 SEEN_PATCH_SIZE) at SEEN_STRENGTH times each of
#                 SEEN_STRENGTH_FACTORS (capped at 0.95 for mask and
#                 salt-and-pepper), applied in normalised space with a CPU
#                 generator seeded with ROBUSTNESS_SEED at the start of the
#                 condition;
#       "unseen": the four families of ROBUSTNESS_SEVERITIES, three severities
#                 each, applied to the uint8 images.
#       Returns clean_top1, clean_top5, conditions (family, kind, severity,
#       top1, top5, relative_top1 = top1 / clean top1), and the mean relative
#       top-1 over the unseen and over the seen conditions.
# Why:  the bonus asks whether denoising pretraining makes the representation
#       robust in general or only to its own noise. The probe was fitted once
#       on clean images; nothing is retrained, so only the representation's
#       reaction to the damage is measured. The same batch size and the same
#       seed for every encoder give every encoder identical corrupted images.
# =============================================================================
def run_robustness(cfg, device) -> dict:
    # --- Step 1: data and the saved classifier --------------------------------
    # What: the classification datamodule (test split only if unlocked); the
    #       classifier of the run's ENCODER built without loading an encoder
    #       file, then its whole saved state (encoder, head, feature scaling)
    #       loaded strictly.
    # Why:  the images are still classified in batches of BATCH_SIZE, as in
    #       the first version: the seen corruption draws its random numbers
    #       batch by batch, so another batch size could change the corrupted
    #       images of a first-version run. The second version's robustness
    #       configs set BATCH_SIZE to the set's FEATURE_BATCH_SIZE instead.
    if cfg["SEEN_CORRUPTION"] is None or cfg["SEEN_STRENGTH"] is None:
        raise ValueError("robustness needs SEEN_CORRUPTION and SEEN_STRENGTH (written by make_configs.py bonus "
                         "or by make_configs_v2.py stages frozen, severity_pilot and test)")
    dm = ImageDataModule(cfg, task="classify", batch_size=cfg["BATCH_SIZE"])
    dm.prepare_data()
    dm.setup("fit")
    images, labels = (dm.test_images, dm.test_labels) if cfg["USE_TEST_SPLIT"] else (dm.val_images, dm.val_labels)
    model = EncoderClassifier(learning_rate=0.0, num_classes=dm.num_classes, latent_dim=cfg["LATENT_DIM"],
                              encoder_path=None, freeze_encoder=True, encoder_name=cfg["ENCODER"])
    classifier_path = os.path.normpath(os.path.join(cfg["OUTPUT_ROOT"], cfg["CLASSIFIER_PATH"]))
    model.load_state_dict(torch.load(classifier_path, map_location="cpu", weights_only=True), strict=True)
    model.eval()
    model.to(device)

    # --- Step 2: the list of conditions ---------------------------------------------
    # What: (kind, family, severity) for clean, the three seen and the twelve
    #       unseen conditions, in that order.
    conditions = [("clean", "clean", None)]
    for factor in cfg["SEEN_STRENGTH_FACTORS"]:
        strength = cfg["SEEN_STRENGTH"] * factor
        if cfg["SEEN_CORRUPTION"] in ("mask", "salt_pepper"):
            strength = min(strength, 0.95)
        conditions.append(("seen", cfg["SEEN_CORRUPTION"], round(strength, 4)))
    for family, severities in cfg["ROBUSTNESS_SEVERITIES"].items():
        for severity in severities:
            conditions.append(("unseen", family, severity))

    # --- Step 3: evaluate every condition, batch by batch -----------------------------
    # What: corrupt (if needed), preprocess, classify, count the images whose
    #       true class is first (top-1) or among the five best (top-5).
    # Why:  batches keep memory small; the generator is reseeded per condition,
    #       so each condition's corrupted images do not depend on the others.
    results = []
    num_top = min(5, dm.num_classes)
    with torch.no_grad():
        for kind, family, severity in conditions:
            generator = torch.Generator().manual_seed(cfg["ROBUSTNESS_SEED"])
            correct_top1, correct_top5 = 0, 0
            for start in range(0, len(images), cfg["BATCH_SIZE"]):
                batch = images[start : start + cfg["BATCH_SIZE"]]
                batch_labels = labels[start : start + cfg["BATCH_SIZE"]]
                if kind == "unseen":
                    batch = apply_test_corruption(batch, family, severity)
                x = preprocess_images(batch.to(device), dm.mean, dm.std)
                if kind == "seen":
                    x = apply_corruption(x, family, severity, cfg["SEEN_PATCH_SIZE"], dm.mean, dm.std, generator=generator)
                predictions = model(x).topk(num_top, dim=1).indices.cpu()
                correct_top1 += int((predictions[:, 0] == batch_labels).sum())
                correct_top5 += int((predictions == batch_labels[:, None]).any(dim=1).sum())
            results.append({"family": family, "kind": kind, "severity": severity,
                            "top1": 100.0 * correct_top1 / len(images), "top5": 100.0 * correct_top5 / len(images)})

    # --- Step 4: relative accuracy and the two means ---------------------------------
    clean = results[0]
    for result in results[1:]:
        result["relative_top1"] = result["top1"] / clean["top1"] if clean["top1"] > 0 else None
    seen = [r["relative_top1"] for r in results[1:] if r["kind"] == "seen" and r["relative_top1"] is not None]
    unseen = [r["relative_top1"] for r in results[1:] if r["kind"] == "unseen" and r["relative_top1"] is not None]
    return {
        "clean_top1": clean["top1"],
        "clean_top5": clean["top5"],
        "conditions": results[1:],
        "mean_relative_top1_unseen": sum(unseen) / len(unseen) if unseen else None,
        "mean_relative_top1_seen": sum(seen) / len(seen) if seen else None,
    }
