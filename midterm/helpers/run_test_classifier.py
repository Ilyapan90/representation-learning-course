"""run_test_classifier: mode "test_classifier" - the single test read of one saved classifier."""

# =============================================================================
# SECTION 1: Imports
# What: os, numpy, torch, the datamodule, the classifier class and the
#       preprocessing helper.
# Why:  the saved classifier is evaluated exactly as it was validated: the
#       same preprocessing and the same class, only on other images.
# =============================================================================
import os

import numpy as np
import torch

from datamodule import ImageDataModule
from helpers.preprocess_images import preprocess_images
from model import EncoderClassifier


# =============================================================================
# SECTION 2: Hold-out and test accuracy of a saved classifier
# What: loads the dataset (USE_TEST_SPLIT must be set), builds an
#       EncoderClassifier of ENCODER without loading an encoder file, loads
#       the whole saved state at CLASSIFIER_PATH (relative to OUTPUT_ROOT)
#       strictly, puts it in evaluation mode, and measures top-1 and top-5
#       on the hold-out and on the test split, in batches of
#       FEATURE_BATCH_SIZE. Saves the five best classes of every test image,
#       in the test split's order, as
#       <OUTPUT_ROOT>/results/<GROUP>/<RUN_NAME>_test_top5.npy (as the first
#       version's train.py does). Returns val_top1, val_top5, test_top1,
#       test_top5 (in percent), classifier_path and test_predictions_path.
# Why:  in the second version no training run reads the test split (plan
#       section 5.10): the cells and probes end on the hold-out, and their
#       test numbers come from this separate run after the freeze. The
#       hold-out is measured again beside the test split, so the results file
#       shows that the loaded classifier is the one that was validated.
#       Fine-tuned classifiers keep their own batch-norm statistics (5.7).
# =============================================================================
def run_test_classifier(cfg: dict, device: str) -> dict:
    # --- Step 1: data and the saved classifier ----------------------------------
    dm = ImageDataModule(cfg, task="classify", batch_size=cfg["BATCH_SIZE"])
    dm.prepare_data()
    dm.setup("fit")
    if dm.test_images is None:
        raise ValueError("test_classifier needs USE_TEST_SPLIT: true")
    model = EncoderClassifier(learning_rate=0.0, num_classes=dm.num_classes, latent_dim=cfg["LATENT_DIM"],
                              encoder_path=None, encoder_name=cfg["ENCODER"])
    classifier_path = os.path.normpath(os.path.join(cfg["OUTPUT_ROOT"], cfg["CLASSIFIER_PATH"]))
    model.load_state_dict(torch.load(classifier_path, map_location="cpu", weights_only=True), strict=True)
    model.eval()
    model.to(device)

    # --- Step 2: top-1 and top-5 on the hold-out and on the test split ------------
    # What: per split, batch by batch: preprocess, classify, keep the five
    #       best classes, count hits.
    summary = {}
    test_top5 = None
    num_top = min(5, dm.num_classes)
    with torch.no_grad():
        for split, images, labels in (("val", dm.val_images, dm.val_labels), ("test", dm.test_images, dm.test_labels)):
            batches = []
            for start in range(0, len(images), cfg["FEATURE_BATCH_SIZE"]):
                x = preprocess_images(images[start : start + cfg["FEATURE_BATCH_SIZE"]].to(device), dm.mean, dm.std)
                batches.append(model(x).topk(num_top, dim=1).indices.cpu())
            predictions = torch.cat(batches)
            summary[f"{split}_top1"] = 100.0 * float((predictions[:, 0] == labels).float().mean())
            summary[f"{split}_top5"] = 100.0 * float((predictions == labels[:, None]).any(dim=1).float().mean())
            if split == "test":
                test_top5 = predictions

    # --- Step 3: the test predictions, for the bootstrap and the per-class table ---
    test_predictions_path = os.path.normpath(os.path.join(
        cfg["OUTPUT_ROOT"], "results", cfg["GROUP"], f"{cfg['RUN_NAME']}_test_top5.npy"))
    os.makedirs(os.path.dirname(test_predictions_path), exist_ok=True)
    np.save(test_predictions_path, test_top5.numpy())
    summary["classifier_path"] = classifier_path
    summary["test_predictions_path"] = test_predictions_path
    return summary
