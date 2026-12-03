"""Lightning callbacks: progress messages, per-epoch metrics, and the k-NN monitor.

MyPrintingCallback is the course's (lec6/callbacks.py), unchanged.
EpochMetricsCallback extends the course's idea: one point per epoch with the
epoch on the x-axis, plus a history kept for the results file and one
progress line per epoch. KNNValidationCallback computes the selection metric
of the search, validation k-NN accuracy, after every validation; in the
second version it can measure a copy of the encoder with re-estimated
batch-norm statistics. Both keep their state in a resume checkpoint, so an
interrupted run continues with its history and its best epoch.
InterruptCallback ends a toy run once, on purpose, to test the resume path.
EarlyStopping is re-exported from Lightning, as in the course.
"""

# =============================================================================
# SECTION 1: Imports and the metric names
# What: math, time, os and torch; Lightning's Callback and EarlyStopping;
#       three helpers; the metrics that go into the history.
# Why:  the k-NN monitor reuses the same feature extraction and k-NN code as
#       the final evaluation, so the tuning metric and the reported metric are
#       computed in one way. The second version adds the clean training
#       pass's three numbers, the k-NN of the encoder as trained, and the
#       learning rate. A history row holds only the metrics a run logged, so
#       a run without the new features gets no new metric column.
# =============================================================================
import math
import os
import time

import torch
from pytorch_lightning.callbacks import Callback, EarlyStopping  # noqa: F401  (EarlyStopping is re-exported)

from helpers.encoder_for_evaluation import encoder_for_evaluation
from helpers.extract_features import extract_features
from helpers.knn_evaluate import knn_evaluate

# Metrics copied into "epoch/<name>" and the history, when the run logged them.
EPOCH_METRICS = (
    "train_loss", "train_top1",
    "val_loss", "val_clean_mse", "val_top1", "val_top5",
    "val_knn_top1", "val_knn_top5",
    "val_knn_top1_cosine", "val_knn_top1_exp", "val_knn_top5_cosine", "val_knn_top5_exp",
    "train_eval_top1", "train_eval_loss", "train_eval_clean_mse", "val_knn_top1_rawbn", "lr",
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
# What: at the end of every epoch: stops the run when the epoch's training
#       loss is not a finite number. At the end of every epoch in which
#       validation ran, it also logs each metric as "epoch/<name>" with the
#       epoch as the x-axis, adds a row to self.history (with the learning
#       rate "lr" of the optimiser at that moment, epoch_seconds and
#       elapsed_seconds), and prints one line, for example
#       [tune_r0_gaussian] epoch 3/10 | train_loss 0.4120 | val_loss 0.3981 | ... | 00:01:12
# Why:  Lightning calls on_train_epoch_end after that epoch's validation, so the
#       training and validation values of the epoch are both available. The
#       history goes into the results file; the line is what "tail" shows of a
#       running queue. A metric logged with on_epoch is found under
#       "<name>_epoch" when it was also logged per step, as in the course.
#       A run whose loss has become infinite or not-a-number has diverged;
#       training on would only waste time, and the classifier modes mark such
#       a learning rate as diverged. The learning rate is recorded because the
#       second version's schedules change it during the run.
#       With a resume checkpoint (RESUME), state_dict and load_state_dict
#       carry the history, the elapsed seconds so far and the divergence flag
#       across an interruption: the resumed run goes on counting
#       elapsed_seconds from where the first process stopped, it never adds
#       a row for an epoch the history already has, and resumed_from_epoch
#       is the last epoch of the restored history (None when not resumed).
# =============================================================================
class EpochMetricsCallback(Callback):
    def __init__(self, run_name, total_epochs):
        super().__init__()
        self.run_name = run_name
        self.total_epochs = total_epochs
        self.history = []
        self.last_validated_epoch = None
        self.diverged = False  # set when an epoch's training loss is not a finite number
        self.elapsed_before = 0.0  # seconds of training done by an earlier process (resume)
        self.resumed_from_epoch = None  # last epoch of the restored history (resume)

    def state_dict(self):
        return {"history": self.history, "diverged": self.diverged,
                "elapsed_seconds": self.elapsed_before + time.time() - self.train_started}

    def load_state_dict(self, state_dict):
        self.history = list(state_dict["history"])
        self.diverged = state_dict["diverged"]
        self.elapsed_before = state_dict["elapsed_seconds"]
        self.resumed_from_epoch = self.history[-1]["epoch"] if self.history else 0

    def on_train_start(self, trainer, pl_module):
        self.train_started = time.time()

    def on_train_epoch_start(self, trainer, pl_module):
        self.epoch_started = time.time()

    def on_validation_epoch_end(self, trainer, pl_module):
        # Remember which epoch was validated; the sanity check does not count.
        if not trainer.sanity_checking:
            self.last_validated_epoch = trainer.current_epoch

    def on_train_epoch_end(self, trainer, pl_module):
        # --- Step 0: stop a diverged run ------------------------------------------
        train_loss = trainer.callback_metrics.get("train_loss_epoch")
        if train_loss is not None and not math.isfinite(float(train_loss)):
            trainer.should_stop = True
            self.diverged = True
        if self.last_validated_epoch != trainer.current_epoch:
            return
        if self.history and self.history[-1]["epoch"] >= trainer.current_epoch + 1:
            return  # a resumed run never records an epoch twice
        # --- Step 1: collect this epoch's values -------------------------------
        row = {"epoch": trainer.current_epoch + 1}
        for name in EPOCH_METRICS:
            value = trainer.callback_metrics.get(f"{name}_epoch", trainer.callback_metrics.get(name))
            if value is not None:
                row[name] = float(value)
        row["lr"] = trainer.optimizers[0].param_groups[0]["lr"]
        now = time.time()
        row["epoch_seconds"] = now - self.epoch_started
        row["elapsed_seconds"] = self.elapsed_before + now - self.train_started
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
#       vote) plus the four per-vote values. With recalibrate, the encoder it
#       measures is a copy with batch-norm statistics re-estimated on the
#       re-estimation subset (encoder_for_evaluation); at the last epoch it
#       then also measures the encoder as trained and logs that headline
#       top-1 as val_knn_top1_rawbn. If encoder_path is set, it saves the
#       measured encoder whenever the headline top-1 improves and, with
#       recalibrate, the encoder as trained beside it as <name>_rawbn.pt.
# Why:  the assignment selects hyperparameters by validation k-NN accuracy,
#       not by reconstruction error. The labels are read only here, never by
#       the training step. Saving at the best epoch keeps the encoder that the
#       selection rule of the final runs points to (ties: the earliest epoch).
#       Every frozen encoder is evaluated with statistics of clean images
#       (plan section 5.7); the copy leaves the model being trained untouched,
#       and the as-trained number shows what the re-estimation changes.
#       Without recalibrate the encoder itself is measured, as in the first
#       version. state_dict and load_state_dict carry the best value and its
#       epoch in a resume checkpoint, so a resumed run saves its encoder only
#       when it beats the best epoch of the interrupted process too.
# =============================================================================
class KNNValidationCallback(Callback):
    def __init__(self, every_n_epochs, k, temperature, headline, chunk_size, encoder_path=None,
                 recalibrate=False, feature_batch_size=1024):
        super().__init__()
        self.every_n_epochs = every_n_epochs
        self.k = k
        self.temperature = temperature
        self.headline = headline
        self.chunk_size = chunk_size
        self.encoder_path = encoder_path
        self.recalibrate = recalibrate
        self.feature_batch_size = feature_batch_size
        self.best_value = None
        self.best_epoch = None

    def state_dict(self):
        return {"best_value": self.best_value, "best_epoch": self.best_epoch}

    def load_state_dict(self, state_dict):
        self.best_value = state_dict["best_value"]
        self.best_epoch = state_dict["best_epoch"]

    def on_validation_epoch_end(self, trainer, pl_module):
        epoch_number = trainer.current_epoch + 1
        if trainer.sanity_checking or epoch_number % self.every_n_epochs != 0:
            return
        # --- Step 1: features and k-NN on the model's device ----------------------
        dm = trainer.datamodule
        device = pl_module.device
        encoder = encoder_for_evaluation(pl_module.encoder, dm.recal_images, dm.mean, dm.std, device, self.recalibrate)
        knn_settings = {"k": self.k, "temperature": self.temperature, "device": device, "chunk_size": self.chunk_size}
        bank = extract_features(encoder, dm.bank_images, dm.mean, dm.std, device, batch_size=self.feature_batch_size)
        queries = extract_features(encoder, dm.val_images, dm.mean, dm.std, device, batch_size=self.feature_batch_size)
        result = knn_evaluate(bank, dm.bank_labels, queries, dm.val_labels, dm.num_classes, **knn_settings)

        # --- Step 2: log the headline and both votes --------------------------------
        pl_module.log("val_knn_top1", result[f"{self.headline}_top1"])
        pl_module.log("val_knn_top5", result[f"{self.headline}_top5"])
        for vote in ("cosine", "exp"):
            pl_module.log(f"val_knn_top1_{vote}", result[f"{vote}_top1"])
            pl_module.log(f"val_knn_top5_{vote}", result[f"{vote}_top5"])

        # --- Step 3: the encoder as trained, at the last epoch ----------------------
        # What: with recalibrate, the same k-NN on the encoder being trained.
        if self.recalibrate and epoch_number == trainer.max_epochs:
            raw_bank = extract_features(pl_module.encoder, dm.bank_images, dm.mean, dm.std, device,
                                        batch_size=self.feature_batch_size)
            raw_queries = extract_features(pl_module.encoder, dm.val_images, dm.mean, dm.std, device,
                                           batch_size=self.feature_batch_size)
            raw = knn_evaluate(raw_bank, dm.bank_labels, raw_queries, dm.val_labels, dm.num_classes, **knn_settings)
            pl_module.log("val_knn_top1_rawbn", raw[f"{self.headline}_top1"])

        # --- Step 4: remember (and save) the best epoch so far -------------------
        value = result[f"{self.headline}_top1"]
        if self.best_value is None or value > self.best_value:
            self.best_value, self.best_epoch = value, epoch_number
            if self.encoder_path is not None:
                os.makedirs(os.path.dirname(self.encoder_path), exist_ok=True)
                state = {name: tensor.detach().cpu() for name, tensor in encoder.state_dict().items()}
                torch.save(state, self.encoder_path)
                if self.recalibrate:
                    raw_state = {name: tensor.detach().cpu() for name, tensor in pl_module.encoder.state_dict().items()}
                    torch.save(raw_state, self.encoder_path[: -len(".pt")] + "_rawbn.pt")


# =============================================================================
# SECTION 5: InterruptCallback (testing only)
# What: at the start of epoch after_epoch + 1 of a run that was not resumed,
#       prints one line, flushes the output and ends the process at once
#       with exit code 75. A resumed run (resumed=True) is never stopped.
# Why:  the toy run r18_dae_full uses it (INTERRUPT_AFTER_EPOCH, set only by
#       the smoke stages) to prove that an interrupted run continues from its
#       resume checkpoint (plan section 9.3, check V3.3). At that moment the
#       checkpoint of epoch after_epoch is already written. os._exit skips
#       every clean-up, as a killed process would; 75 is an exit code that no
#       other part of the code uses.
# =============================================================================
class InterruptCallback(Callback):
    def __init__(self, after_epoch, resumed=False):
        super().__init__()
        self.after_epoch = after_epoch
        self.resumed = resumed

    def on_train_epoch_start(self, trainer, pl_module):
        if trainer.current_epoch == self.after_epoch and not self.resumed:
            print(f"INTERRUPT after epoch {self.after_epoch} (testing the resume path); exit code 75", flush=True)
            os._exit(75)
