"""Lightning callbacks: progress messages, per-epoch metrics, and the k-NN monitor.

MyPrintingCallback is the course's (lec6/callbacks.py), unchanged.
EpochMetricsCallback extends the course's idea: one point per epoch with the
epoch on the x-axis, plus a history kept for the results file and one
progress line per epoch. KNNValidationCallback computes the selection metric
of the search, validation k-NN accuracy, after every validation.
EarlyStopping is re-exported from Lightning, as in the course.
"""

# =============================================================================
# SECTION 1: Imports
# What: time, os and torch; Lightning's Callback and EarlyStopping; two helpers.
# Why:  the k-NN monitor reuses the same feature extraction and k-NN code as
#       the final evaluation, so the tuning metric and the reported metric are
#       computed in one way.
# =============================================================================
import os
import time

import torch
from pytorch_lightning.callbacks import Callback, EarlyStopping  # noqa: F401  (EarlyStopping is re-exported)

from helpers.extract_features import extract_features
from helpers.knn_evaluate import knn_evaluate

# Metrics copied into "epoch/<name>" and the history, when the run logged them.
EPOCH_METRICS = (
    "train_loss", "train_top1",
    "val_loss", "val_clean_mse", "val_top1", "val_top5",
    "val_knn_top1", "val_knn_top5",
    "val_knn_top1_cosine", "val_knn_top1_exp", "val_knn_top5_cosine", "val_knn_top5_exp",
)
# Metrics shown on the one-line progress message.
PRINTED_METRICS = ("train_loss", "val_loss", "val_clean_mse", "val_knn_top1", "train_top1", "val_top1", "val_top5")


# =============================================================================
# SECTION 2: MyPrintingCallback (the course's)
# What: prints a line when training starts and when it ends.
# Why:  kept from the course so the run logs read the same way.
# =============================================================================
class MyPrintingCallback(Callback):
    def __init__(self):
        super().__init__()

    def on_train_start(self, trainer, pl_module):
        print("Starting to train!")

    def on_train_end(self, trainer, pl_module):
        print("Training is done.")


# =============================================================================
# SECTION 3: EpochMetricsCallback
# What: at the end of every epoch in which validation ran, logs each metric as
#       "epoch/<name>" with the epoch as the x-axis, adds a row to
#       self.history (with epoch_seconds and elapsed_seconds), and prints one
#       line, for example
#       [tune_r0_gaussian] epoch 3/10 | train_loss 0.4120 | val_loss 0.3981 | ... | 00:01:12
# Why:  Lightning calls on_train_epoch_end after that epoch's validation, so the
#       training and validation values of the epoch are both available. The
#       history goes into the results file; the line is what "tail" shows of a
#       running queue. A metric logged with on_epoch is found under
#       "<name>_epoch" when it was also logged per step, as in the course.
# =============================================================================
class EpochMetricsCallback(Callback):
    def __init__(self, run_name, total_epochs):
        super().__init__()
        self.run_name = run_name
        self.total_epochs = total_epochs
        self.history = []
        self.last_validated_epoch = None

    def on_train_start(self, trainer, pl_module):
        self.train_started = time.time()

    def on_train_epoch_start(self, trainer, pl_module):
        self.epoch_started = time.time()

    def on_validation_epoch_end(self, trainer, pl_module):
        # Remember which epoch was validated; the sanity check does not count.
        if not trainer.sanity_checking:
            self.last_validated_epoch = trainer.current_epoch

    def on_train_epoch_end(self, trainer, pl_module):
        if self.last_validated_epoch != trainer.current_epoch:
            return
        # --- Step 1: collect this epoch's values -------------------------------
        row = {"epoch": trainer.current_epoch + 1}
        for name in EPOCH_METRICS:
            value = trainer.callback_metrics.get(f"{name}_epoch", trainer.callback_metrics.get(name))
            if value is not None:
                row[name] = float(value)
        now = time.time()
        row["epoch_seconds"] = now - self.epoch_started
        row["elapsed_seconds"] = now - self.train_started
        self.history.append(row)

        # --- Step 2: TensorBoard, with the epoch on the x-axis (as in the course) --
        if trainer.logger is not None:
            scalars = {f"epoch/{name}": row[name] for name in EPOCH_METRICS if name in row}
            trainer.logger.log_metrics(scalars, step=trainer.current_epoch)

        # --- Step 3: one progress line -----------------------------------------
        parts = [f"[{self.run_name}] epoch {row['epoch']}/{self.total_epochs}"]
        for name in PRINTED_METRICS:
            if name in row:
                digits = 4 if "loss" in name or "mse" in name else 2
                parts.append(f"{name} {row[name]:.{digits}f}")
        elapsed = int(row["elapsed_seconds"])
        parts.append(f"{elapsed // 3600:02d}:{elapsed % 3600 // 60:02d}:{elapsed % 60:02d}")
        print(" | ".join(parts), flush=True)


# =============================================================================
# SECTION 4: KNNValidationCallback
# What: after every validation (every every_n_epochs epochs), extracts h for
#       the whole pool (the bank) and the hold-out (the queries), runs k-NN
#       with both votes, and logs val_knn_top1 and val_knn_top5 (the headline
#       vote) plus the four per-vote values. If encoder_path is set, it saves
#       the encoder whenever the headline top-1 improves.
# Why:  the assignment selects hyperparameters by validation k-NN accuracy,
#       not by reconstruction error. The labels are read only here, never by
#       the training step. Saving at the best epoch keeps the encoder that the
#       selection rule of the final runs points to (ties: the earliest epoch).
# =============================================================================
class KNNValidationCallback(Callback):
    def __init__(self, every_n_epochs, k, temperature, headline, chunk_size, encoder_path=None):
        super().__init__()
        self.every_n_epochs = every_n_epochs
        self.k = k
        self.temperature = temperature
        self.headline = headline
        self.chunk_size = chunk_size
        self.encoder_path = encoder_path
        self.best_value = None
        self.best_epoch = None

    def on_validation_epoch_end(self, trainer, pl_module):
        epoch_number = trainer.current_epoch + 1
        if trainer.sanity_checking or epoch_number % self.every_n_epochs != 0:
            return
        # --- Step 1: features and k-NN on the model's device ----------------------
        dm = trainer.datamodule
        device = pl_module.device
        bank = extract_features(pl_module.encoder, dm.bank_images, dm.mean, dm.std, device)
        queries = extract_features(pl_module.encoder, dm.val_images, dm.mean, dm.std, device)
        result = knn_evaluate(bank, dm.bank_labels, queries, dm.val_labels, dm.num_classes,
                              k=self.k, temperature=self.temperature, device=device, chunk_size=self.chunk_size)

        # --- Step 2: log the headline and both votes --------------------------------
        pl_module.log("val_knn_top1", result[f"{self.headline}_top1"])
        pl_module.log("val_knn_top5", result[f"{self.headline}_top5"])
        for vote in ("cosine", "exp"):
            pl_module.log(f"val_knn_top1_{vote}", result[f"{vote}_top1"])
            pl_module.log(f"val_knn_top5_{vote}", result[f"{vote}_top5"])

        # --- Step 3: remember (and save) the best epoch so far -------------------
        value = result[f"{self.headline}_top1"]
        if self.best_value is None or value > self.best_value:
            self.best_value, self.best_epoch = value, epoch_number
            if self.encoder_path is not None:
                os.makedirs(os.path.dirname(self.encoder_path), exist_ok=True)
                state = {name: tensor.detach().cpu() for name, tensor in pl_module.encoder.state_dict().items()}
                torch.save(state, self.encoder_path)
