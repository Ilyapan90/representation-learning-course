"""The only launcher of Part A: python train.py --config configs/<group>/<run>.yaml

Modelled on the course's lec6/train.py. One call runs one config file, which
names the run, its group and its mode, and writes one results file:
<OUTPUT_ROOT>/results/<GROUP>/<RUN_NAME>.json. Its last line says where.
The second version's settings (the encoder, the optimiser and schedule,
batch-norm re-estimation, the clean training pass, KEEP_WEIGHTS,
LR_AUTO_EXTEND, several learning rates in pretraining, cached probe
features, resume, the freeze lock and the test mode test_classifier) all
default to the first version's behaviour.
"""

# =============================================================================
# SECTION 1: Imports and global settings
# What: the standard library, torch, Lightning, and the project's own modules
#       (among them the second version's next_learning_rate,
#       recalibrate_batchnorm, cache_probe_features, encoder_for_evaluation
#       and InterruptCallback).
# Why:  the course sets the float32 matrix-multiplication precision once at
#       the top, "to make lightning happy"; that line is kept. Helpers of later
#       stages (k-NN, layer check, retrieval, robustness, the test read) are
#       imported inside their branch below, so a missing later file cannot
#       break pretraining.
# =============================================================================
import argparse
import json
import math
import os
import tempfile
import time

import numpy as np
import pytorch_lightning as pl
import torch
from pytorch_lightning.callbacks import ModelCheckpoint
from pytorch_lightning.loggers import TensorBoardLogger

from callbacks import EarlyStopping, EpochMetricsCallback, InterruptCallback, KNNValidationCallback, MyPrintingCallback
from datamodule import ImageDataModule
from helpers.build_encoder import build_encoder
from helpers.build_model import build_model
from helpers.cache_probe_features import cache_probe_features
from helpers.encoder_for_evaluation import encoder_for_evaluation
from helpers.load_config import load_config
from helpers.next_learning_rate import next_learning_rate
from helpers.recalibrate_batchnorm import recalibrate_batchnorm
from helpers.save_results import save_results

torch.set_float32_matmul_precision("medium")  # to make lightning happy (the course's line)


# =============================================================================
# SECTION 2: run - one training run with one learning rate
# What: seeds, makes the logger, the datamodule, the model, the callbacks and
#       the Trainer, in the course's order, trains, and returns what happened:
#       {"learning_rate", "history", "best_value", "best_epoch", "epochs_run",
#        "best_weights_path", "tb_log_dir", "seconds", "diverged",
#        "train_eval_images", "resumed_from_epoch"}. checkpoint_root, when
#       given, replaces the folder checkpoints/<RUN_NAME>/ of the best
#       checkpoints (a temporary folder when KEEP_WEIGHTS is false).
#       feature_cache, when given, switches the datamodule to cached probe
#       features right after setup. With RESUME it adds the resume checkpoint
#       of plan section 9.3 and continues from it when one is there.
# Why:  pretraining calls it once per learning rate (once in the first
#       version); the classifier modes call it once per learning rate, each
#       starting from the same seed. Nothing draws from torch's random
#       generator between the seed and the encoder's construction, so a
#       pretraining run starts from exactly the encoder that random_init
#       saves. Two deliberate differences from the course's train.py:
#       pretraining has no early stopping, so every trial trains equally
#       long; and pretraining has no test stage, because the test split is
#       for final numbers only.
# =============================================================================
def run(cfg: dict, learning_rate: float, checkpoint_root: str = None, feature_cache: dict = None) -> dict:
    # --- Step 1: seed, logger, data, model (this order matters) ---------------
    # What: the seed first; then TensorBoard; then the datamodule is prepared
    #       and set up, so its channel statistics exist before the model is
    #       built. A pretraining run with several learning rates logs each rate
    #       under <RUN_NAME>/lr_<v>, as the classifier modes do.
    # Why:  same seed -> same starting weights and data order for every run.
    pl.seed_everything(cfg["SEED"])
    is_pretrain = cfg["MODE"] == "pretrain"
    several_pretrain_rates = is_pretrain and (len(cfg["LEARNING_RATES"]) > 1 or cfg["LR_AUTO_EXTEND"])
    one_version = is_pretrain and not several_pretrain_rates
    version = cfg["RUN_NAME"] if one_version else f"{cfg['RUN_NAME']}/lr_{learning_rate:g}"
    logger = TensorBoardLogger(os.path.join(cfg["OUTPUT_ROOT"], "tb_logs"), name=cfg["GROUP"],
                               version=version, default_hp_metric=False)
    dm = ImageDataModule(cfg, task="pretrain" if is_pretrain else "classify",
                         batch_size=cfg["BATCH_SIZE"], augment=cfg["AUGMENT"])
    dm.prepare_data()
    dm.setup("fit")
    if feature_cache is not None:
        dm.use_feature_cache(feature_cache)
    model = build_model(cfg, learning_rate, dm)
    # The resolved settings as a text entry, so the log folder explains itself.
    # (Four leading spaces make TensorBoard show it as fixed-width text.)
    config_text = json.dumps(cfg, indent=1, default=str)
    logger.experiment.add_text("config", "\n".join("    " + line for line in config_text.splitlines()))

    # --- Step 2: callbacks -------------------------------------------------------
    # What: pretraining gets the k-NN monitor (which also saves the best encoder
    #       when SAVE_ENCODER is set, and with BN_RECALIBRATE measures and saves
    #       a re-estimated copy); classifiers get a checkpoint of the best
    #       hold-out top-1 and, unless EARLY_STOPPING_PATIENCE is None, early
    #       stopping on it.
    # Why:  pretraining is judged by validation k-NN, classifiers by hold-out
    #       accuracy. enable_version_counter=False makes a restarted run replace
    #       its own checkpoint instead of adding best-v1. Under a cosine
    #       schedule a run cut short never reaches its low learning rates, so
    #       the second version keeps the best epoch of a complete schedule
    #       instead of stopping early.
    epoch_metrics = EpochMetricsCallback(cfg["RUN_NAME"], cfg["NUM_EPOCHS"])
    if is_pretrain:
        encoder_path = None
        if cfg["SAVE_ENCODER"]:
            encoder_path = os.path.normpath(os.path.join(cfg["OUTPUT_ROOT"], "encoders", f"{cfg['RUN_NAME']}.pt"))
        knn_monitor = KNNValidationCallback(cfg["KNN_EVERY_N_EPOCHS"], cfg["KNN_K"], cfg["KNN_TEMPERATURE"],
                                            cfg["KNN_HEADLINE_WEIGHTING"], cfg["KNN_CHUNK_SIZE"], encoder_path,
                                            recalibrate=cfg["BN_RECALIBRATE"],
                                            feature_batch_size=cfg["FEATURE_BATCH_SIZE"])
        callbacks = [MyPrintingCallback(), knn_monitor, epoch_metrics]
    else:
        if checkpoint_root is None:
            checkpoint_root = os.path.join(cfg["OUTPUT_ROOT"], "checkpoints", cfg["RUN_NAME"])
        checkpoint = ModelCheckpoint(
            monitor="val_top1", mode="max", save_top_k=1, save_weights_only=True,
            dirpath=os.path.join(checkpoint_root, f"lr_{learning_rate:g}"),
            filename="best", enable_version_counter=False,
        )
        callbacks = [MyPrintingCallback(), checkpoint]
        if cfg["EARLY_STOPPING_PATIENCE"] is not None:
            callbacks.append(EarlyStopping(monitor="val_top1", mode="max", patience=cfg["EARLY_STOPPING_PATIENCE"]))
        callbacks.append(epoch_metrics)

    # --- Step 3: resume (RESUME) and the test interruption (INTERRUPT_AFTER_EPOCH) ---
    # What: the resume folder is <OUTPUT_ROOT>/checkpoints/<RUN_NAME>/resume/.
    #       If it holds resume.ckpt, the run's settings (all but
    #       INTERRUPT_AFTER_EPOCH, after a trip through JSON) must equal
    #       settings.json there: then training continues from the file;
    #       otherwise the run stops with an error naming both files and
    #       changes nothing. Without resume.ckpt, settings.json is written and
    #       training starts at epoch 1. Either way a second ModelCheckpoint
    #       rewrites resume.ckpt at the end of every epoch (model, optimiser,
    #       schedule position, and the state of the history and k-NN
    #       callbacks). INTERRUPT_AFTER_EPOCH adds InterruptCallback, which
    #       ends a run that was not resumed after that epoch, with exit code 75.
    # Why:  a long run that is interrupted loses at most one epoch (plan
    #       section 9.3), and a resume file can never be continued under other
    #       settings. The interruption is the toy test of exactly this path.
    resume_path = None
    if cfg["RESUME"]:
        resume_folder = os.path.join(cfg["OUTPUT_ROOT"], "checkpoints", cfg["RUN_NAME"], "resume")
        settings_path = os.path.join(resume_folder, "settings.json")
        settings = json.loads(json.dumps({name: value for name, value in cfg.items() if name != "INTERRUPT_AFTER_EPOCH"},
                                         default=str))
        if os.path.exists(os.path.join(resume_folder, "resume.ckpt")):
            with open(settings_path) as f:
                if json.load(f) != settings:
                    raise ValueError(f"the settings of this run differ from {settings_path}, so "
                                     f"{os.path.join(resume_folder, 'resume.ckpt')} is not continued; nothing was changed")
            resume_path = os.path.join(resume_folder, "resume.ckpt")
            print(f"Resuming from {resume_path}", flush=True)
        else:
            os.makedirs(resume_folder, exist_ok=True)
            with open(settings_path + ".tmp", "w") as f:
                json.dump(settings, f, indent=1)
            os.replace(settings_path + ".tmp", settings_path)
        callbacks.append(ModelCheckpoint(
            monitor=None, save_top_k=1, every_n_epochs=1, save_on_train_epoch_end=True, save_weights_only=False,
            dirpath=resume_folder, filename="resume", enable_version_counter=False,
        ))
    if cfg["INTERRUPT_AFTER_EPOCH"] is not None:
        callbacks.append(InterruptCallback(cfg["INTERRUPT_AFTER_EPOCH"], resumed=resume_path is not None))

    # --- Step 4: the Trainer, and training ------------------------------------------
    # What: the course's Trainer settings from the config; no progress bar
    #       (logs are read with tail); no sanity validation (it would add a
    #       k-NN pass that counts for nothing). Checkpointing is on for the
    #       classifiers, and for pretraining only with RESUME.
    trainer = pl.Trainer(
        logger=logger,
        accelerator=cfg["ACCELERATOR"],
        devices=cfg["DEVICES"],
        precision=cfg["PRECISION"],
        max_epochs=cfg["NUM_EPOCHS"],
        check_val_every_n_epoch=cfg["VAL_EVERY_N_EPOCHS"],
        log_every_n_steps=cfg["LOG_EVERY_N_STEPS"],
        num_sanity_val_steps=0,
        enable_progress_bar=False,
        enable_checkpointing=(not is_pretrain) or cfg["RESUME"],
        callbacks=callbacks,
    )
    started = time.time()
    if resume_path is None:
        trainer.fit(model, datamodule=dm)
    else:
        trainer.fit(model, datamodule=dm, ckpt_path=resume_path, weights_only=False)
    seconds = time.time() - started

    # --- Step 5: what happened ------------------------------------------------------
    # What: the history, the best validation value with its epoch, and
    #       whether the run diverged (a loss that is not a finite number).
    if is_pretrain:
        best_value, best_epoch, best_weights_path = knn_monitor.best_value, knn_monitor.best_epoch, encoder_path
    elif checkpoint.best_model_score is None:
        # A run that diverged before its first validation has no best epoch.
        best_value, best_epoch, best_weights_path = None, None, None
    else:
        # The checkpoint keeps the first epoch with the highest hold-out top-1
        # (it saves only on a strict improvement); the same row of the history
        # gives its epoch number.
        best_value = float(checkpoint.best_model_score)
        best_row = epoch_metrics.history[0]
        for row in epoch_metrics.history:
            if row["val_top1"] > best_row["val_top1"]:
                best_row = row
        best_epoch = best_row["epoch"]
        best_weights_path = os.path.normpath(checkpoint.best_model_path)
    diverged = epoch_metrics.diverged or any(
        not math.isfinite(value) for row in epoch_metrics.history for name, value in row.items() if "loss" in name)
    return {
        "learning_rate": learning_rate,
        "history": epoch_metrics.history,
        "best_value": best_value,
        "best_epoch": best_epoch,
        "epochs_run": trainer.current_epoch,
        "best_weights_path": best_weights_path,
        "tb_log_dir": os.path.normpath(logger.log_dir),
        "seconds": seconds,
        "diverged": diverged,
        "train_eval_images": 0 if dm.train_eval_images is None else len(dm.train_eval_images),
        "resumed_from_epoch": epoch_metrics.resumed_from_epoch,
    }


# =============================================================================
# SECTION 3: Read the config file, and the two locks
# What: parses --config and loads the settings. If REQUIRE_FREEZE_FILE is set
#       and that file (relative to midterm/) does not exist, the run stops
#       here with a message that names it, before any data is loaded and
#       before anything is written. Then EVAL_DEVICE is resolved once
#       ("auto" means cuda if present, else mps, else cpu), and a training
#       run with RESUME is refused unless it has exactly one learning rate,
#       LR_AUTO_EXTEND off and, for a classifier, KEEP_WEIGHTS on.
# Why:  every test config carries the freeze file's path, so no test run can
#       start before every choice is frozen (plan section 5.10). The resolved
#       device is stored in the settings, so the results file records the
#       device the run really used. A resume file belongs to one run of one
#       learning rate whose weights are kept (plan section 7.3).
# =============================================================================
if __name__ == "__main__":
    started_at = time.time()
    parser = argparse.ArgumentParser(description="Run one Part A experiment from its config file.")
    parser.add_argument("--config", required=True, help="path of the run's YAML file, e.g. configs/dev/dev_pretrain.yaml")
    args = parser.parse_args()
    cfg = load_config(args.config)
    if cfg["REQUIRE_FREEZE_FILE"] is not None and not os.path.exists(cfg["REQUIRE_FREEZE_FILE"]):
        raise SystemExit(f"Stopped: this run needs the freeze file {cfg['REQUIRE_FREEZE_FILE']}, which does not exist. "
                         "Nothing was run.")
    if cfg["EVAL_DEVICE"] == "auto":
        if torch.cuda.is_available():
            cfg["EVAL_DEVICE"] = "cuda"
        elif torch.backends.mps.is_available():
            cfg["EVAL_DEVICE"] = "mps"
        else:
            cfg["EVAL_DEVICE"] = "cpu"
    mode = cfg["MODE"]
    history, tb_log_dir = [], None
    if cfg["RESUME"] and mode in ("pretrain", "linear_probe", "finetune"):
        if (len(cfg["LEARNING_RATES"]) != 1 or cfg["LR_AUTO_EXTEND"]
                or (mode != "pretrain" and not cfg["KEEP_WEIGHTS"])):
            raise ValueError("RESUME needs exactly one learning rate, LR_AUTO_EXTEND off and, for a classifier, "
                             f"KEEP_WEIGHTS on; got {cfg['LEARNING_RATES']}, {cfg['LR_AUTO_EXTEND']}, {cfg['KEEP_WEIGHTS']}")

    # =========================================================================
    # SECTION 4: Pretraining
    # What: one run per learning rate. With one rate (and no LR_AUTO_EXTEND)
    #       this is the first version's single run. With several, or with
    #       LR_AUTO_EXTEND, the rates are trained one after the other from the
    #       same seed (SAVE_ENCODER and RESUME must be off, and
    #       KNN_EVERY_N_EPOCHS must divide NUM_EPOCHS), more rates are added
    #       by next_learning_rate while the best is at an edge, and the rate
    #       with the highest best-epoch val_knn_top1 (the best validation k-NN
    #       over its epochs) is selected (ties: the smaller rate; a rate that
    #       diverged cannot be selected). The summary
    #       holds the selected run's values of the final epoch and of the best
    #       validation-k-NN epoch, the clean training pass's numbers at both,
    #       and, with BN_RECALIBRATE, the k-NN of the encoder as trained and
    #       the path of its file. With several rates it adds per_learning_rate
    #       (per rate the final epoch's val_knn_top1, val_loss, val_clean_mse,
    #       val_knn_top1_rawbn and train_eval_clean_mse, and the best epoch's
    #       best_val_knn_top1, best_epoch, best_val_clean_mse and
    #       best_train_eval_clean_mse), selected_learning_rate,
    #       tried_learning_rates and lr_interior, and the history rows carry
    #       learning_rate. With RESUME it records resumed_from_epoch.
    # Why:  tuning runs measure k-NN every epoch and are compared at their
    #       best epoch, as final runs keep their best epoch (amendment 12);
    #       the final epoch's values are recorded as well. The
    #       bracket of the second version needs a learning-rate grid in
    #       pretraining (check T1 of the standard); its runs keep no encoder,
    #       so nothing has to be chosen between saved files.
    # =========================================================================
    if mode == "pretrain":
        rates = cfg["LEARNING_RATES"]
        several = len(rates) > 1 or cfg["LR_AUTO_EXTEND"]
        if several and (cfg["SAVE_ENCODER"] or cfg["RESUME"]):
            raise ValueError("pretrain with several learning rates needs SAVE_ENCODER and RESUME off")
        if several and cfg["NUM_EPOCHS"] % cfg["KNN_EVERY_N_EPOCHS"] != 0:
            raise ValueError(f"KNN_EVERY_N_EPOCHS ({cfg['KNN_EVERY_N_EPOCHS']}) must divide NUM_EPOCHS "
                             f"({cfg['NUM_EPOCHS']}), so the last epoch has a k-NN value")

        # --- Step 1: the runs, and the extension at an edge -------------------------
        # What: the best validation k-NN of each rate over its epochs (None
        #       when it diverged) is what the grid extension and the selection
        #       read (amendment 12: tuning runs measure k-NN every epoch and
        #       are compared at their best epoch).
        outcomes = [run(cfg, rate) for rate in rates]
        best_values = [None if o["diverged"] else o["best_value"] for o in outcomes]
        while cfg["LR_AUTO_EXTEND"]:
            rate = next_learning_rate(rates, [o["learning_rate"] for o in outcomes], best_values,
                                      cfg["LR_MAX_EXTENSIONS"])
            if rate is None:
                break
            outcomes.append(run(cfg, rate))
            last_outcome = outcomes[-1]
            best_values.append(None if last_outcome["diverged"] else last_outcome["best_value"])

        # --- Step 2: the selected rate ----------------------------------------------
        outcome = outcomes[0]
        if several:
            best_index = None
            for index, value in enumerate(best_values):
                if value is None:
                    continue
                if (best_index is None or value > best_values[best_index]
                        or (value == best_values[best_index]
                            and outcomes[index]["learning_rate"] < outcomes[best_index]["learning_rate"])):
                    best_index = index
            if best_index is None:
                raise ValueError(f"every learning rate diverged: {[o['learning_rate'] for o in outcomes]}")
            outcome = outcomes[best_index]
            history = [{"learning_rate": o["learning_rate"], **row} for o in outcomes for row in o["history"]]
            tb_log_dir = os.path.dirname(outcome["tb_log_dir"])
        else:
            history, tb_log_dir = outcome["history"], outcome["tb_log_dir"]

        # --- Step 3: the summary of the selected run (the first version's fields) ----
        rows = outcome["history"]
        last = rows[-1]
        best_row = next((row for row in rows if row["epoch"] == outcome["best_epoch"]), {})
        summary = {"final_epoch": last["epoch"]}
        for name in ("train_loss", "val_loss", "val_clean_mse", "val_knn_top1", "val_knn_top5",
                     "val_knn_top1_cosine", "val_knn_top1_exp", "val_knn_top5_cosine", "val_knn_top5_exp"):
            summary[name] = last.get(name)
        summary["best_epoch"] = outcome["best_epoch"]
        summary["best_val_knn_top1"] = outcome["best_value"]
        summary["best_val_loss"] = best_row.get("val_loss")
        summary["best_val_clean_mse"] = best_row.get("val_clean_mse")
        summary["encoder_path"] = outcome["best_weights_path"]
        # A resumed run trained only the epochs after resumed_from_epoch in this process.
        epochs_timed = outcome["epochs_run"] - (outcome["resumed_from_epoch"] or 0)
        summary["seconds_per_epoch"] = outcome["seconds"] / epochs_timed if epochs_timed > 0 else None
        # The clean training pass (None and 0 when it is off).
        summary["train_eval_images"] = outcome["train_eval_images"]
        summary["train_eval_loss"] = last.get("train_eval_loss")
        summary["train_eval_clean_mse"] = last.get("train_eval_clean_mse")
        summary["best_train_eval_loss"] = best_row.get("train_eval_loss")
        summary["best_train_eval_clean_mse"] = best_row.get("train_eval_clean_mse")
        if cfg["BN_RECALIBRATE"]:
            summary["val_knn_top1_rawbn"] = last.get("val_knn_top1_rawbn")
            encoder_path = outcome["best_weights_path"]
            summary["encoder_rawbn_path"] = None if encoder_path is None else encoder_path[: -len(".pt")] + "_rawbn.pt"

        # --- Step 4: the second version's fields ---------------------------------------
        if several:
            tried_rates = [o["learning_rate"] for o in outcomes]
            # Per rate: the final epoch's values, then the best epoch's (the
            # clean errors of the best epoch come from its history row).
            summary["per_learning_rate"] = []
            for o, value in zip(outcomes, best_values):
                final_row = o["history"][-1] if o["history"] else {}
                o_best_row = next((row for row in o["history"] if row["epoch"] == o["best_epoch"]), {})
                summary["per_learning_rate"].append({
                    "learning_rate": o["learning_rate"],
                    "val_knn_top1": None if o["diverged"] else final_row.get("val_knn_top1"),
                    "val_loss": final_row.get("val_loss"),
                    "val_clean_mse": final_row.get("val_clean_mse"),
                    "val_knn_top1_rawbn": final_row.get("val_knn_top1_rawbn"),
                    "train_eval_clean_mse": final_row.get("train_eval_clean_mse"),
                    "best_val_knn_top1": value,
                    "best_epoch": o["best_epoch"],
                    "best_val_clean_mse": o_best_row.get("val_clean_mse"),
                    "best_train_eval_clean_mse": o_best_row.get("train_eval_clean_mse"),
                    "epochs_run": o["epochs_run"], "seconds": o["seconds"], "diverged": o["diverged"]})
            summary["selected_learning_rate"] = outcome["learning_rate"]
            summary["tried_learning_rates"] = tried_rates
            summary["lr_interior"] = min(tried_rates) < outcome["learning_rate"] < max(tried_rates)
        if cfg["RESUME"]:
            summary["resumed_from_epoch"] = outcome["resumed_from_epoch"]

    # =========================================================================
    # SECTION 5: Linear probe and fine-tuning
    # What: with CACHE_FEATURES (linear probe only), h of the training and
    #       hold-out images is computed once by cache_probe_features and
    #       serves every learning rate and the final validation. Then one run
    #       per learning rate and, with LR_AUTO_EXTEND, one more run per rate
    #       that next_learning_rate adds beyond an edge of the grid; keeps the
    #       rate with the best hold-out top-1 (tie: the smaller learning rate;
    #       a rate that diverged cannot be kept); loads its best weights;
    #       validates (the hold-out and, with the clean training pass, the
    #       clean training subset); tests once if the test split is unlocked;
    #       saves the classifier, the encoder alone if SAVE_ENCODER_AS is set
    #       (with BN_RECALIBRATE: statistics re-estimated on the re-estimation
    #       subset of the run's own dataset under that name, and the ones as
    #       trained in the _rawbn file beside it), and the top-5 test
    #       predictions. With KEEP_WEIGHTS false the best checkpoints live in a
    #       temporary folder that is removed at the end, and no classifier or
    #       encoder file is written. With RESUME the summary records
    #       resumed_from_epoch.
    # Why:  every choice (learning rate, epoch) is made on the hold-out before
    #       the test split is looked at, and the test split is evaluated once.
    #       A best rate at an edge of the grid may hide a better one beyond it
    #       (check T1 of the training standard). Tuning runs need no weights
    #       afterwards, and keeping them would fill the disk. A probe's frozen
    #       encoder gives the same h in every epoch, so computing it once
    #       changes nothing but the time. Every saved frozen encoder holds
    #       statistics of clean images (plan section 5.7); the classifier
    #       itself keeps its own statistics, as trained.
    # =========================================================================
    elif mode in ("linear_probe", "finetune"):
        # --- Step 1: the feature cache of a linear probe ------------------------------
        if cfg["CACHE_FEATURES"] and mode != "linear_probe":
            raise ValueError("CACHE_FEATURES is for the linear probe only")
        feature_cache = None
        if cfg["CACHE_FEATURES"]:
            cache_dm = ImageDataModule(cfg, task="classify", batch_size=cfg["BATCH_SIZE"], augment=cfg["AUGMENT"])
            cache_dm.prepare_data()
            cache_dm.setup("fit")
            feature_cache = cache_probe_features(cfg, cache_dm, cfg["EVAL_DEVICE"])
            del cache_dm

        # --- Step 2: one run per learning rate, and the extension at an edge ------------
        temporary_folder = None if cfg["KEEP_WEIGHTS"] else tempfile.TemporaryDirectory()
        checkpoint_root = None if temporary_folder is None else temporary_folder.name
        outcomes = [run(cfg, rate, checkpoint_root, feature_cache) for rate in cfg["LEARNING_RATES"]]
        while cfg["LR_AUTO_EXTEND"]:
            values = [None if o["diverged"] else o["best_value"] for o in outcomes]
            rate = next_learning_rate(cfg["LEARNING_RATES"], [o["learning_rate"] for o in outcomes], values,
                                      cfg["LR_MAX_EXTENSIONS"])
            if rate is None:
                break
            outcomes.append(run(cfg, rate, checkpoint_root, feature_cache))
        best = None
        for outcome in outcomes:
            if outcome["diverged"] or outcome["best_value"] is None:
                continue
            if (best is None or outcome["best_value"] > best["best_value"]
                    or (outcome["best_value"] == best["best_value"] and outcome["learning_rate"] < best["learning_rate"])):
                best = outcome
        if best is None:
            raise ValueError(f"every learning rate diverged: {[o['learning_rate'] for o in outcomes]}")
        for outcome in outcomes:
            for row in outcome["history"]:
                history.append({"learning_rate": outcome["learning_rate"], **row})
        tb_log_dir = os.path.dirname(best["tb_log_dir"])

        # --- Step 3: reload the chosen weights into a fresh model and evaluate them ------
        pl.seed_everything(cfg["SEED"])
        dm = ImageDataModule(cfg, task="classify", batch_size=cfg["BATCH_SIZE"], augment=cfg["AUGMENT"])
        dm.prepare_data()
        dm.setup("fit")
        if feature_cache is not None:
            dm.use_feature_cache(feature_cache)
        model = build_model(cfg, best["learning_rate"], dm)
        checkpoint_file = torch.load(best["best_weights_path"], map_location="cpu", weights_only=True)
        model.load_state_dict(checkpoint_file["state_dict"])
        evaluator = pl.Trainer(accelerator=cfg["ACCELERATOR"], devices=cfg["DEVICES"], precision=cfg["PRECISION"],
                               logger=False, enable_checkpointing=False, enable_progress_bar=False)
        # With the clean training pass there is one dictionary per loader; they are merged.
        val = {}
        for loader_values in evaluator.validate(model, datamodule=dm, verbose=False):
            val.update(loader_values)
        test, test_predictions_path = {}, None
        if cfg["USE_TEST_SPLIT"]:
            test = evaluator.test(model, datamodule=dm, verbose=False)[0]
            test_predictions_path = os.path.normpath(os.path.join(
                cfg["OUTPUT_ROOT"], "results", cfg["GROUP"], f"{cfg['RUN_NAME']}_test_top5.npy"))
            os.makedirs(os.path.dirname(test_predictions_path), exist_ok=True)
            np.save(test_predictions_path, model.test_top5.numpy())

        # --- Step 4: the weight files ----------------------------------------------------
        classifier_path, encoder_path, encoder_rawbn_path = None, None, None
        if cfg["KEEP_WEIGHTS"]:
            classifier_path = os.path.normpath(os.path.join(cfg["OUTPUT_ROOT"], "classifiers", f"{cfg['RUN_NAME']}.pt"))
            os.makedirs(os.path.dirname(classifier_path), exist_ok=True)
            torch.save(model.state_dict(), classifier_path)
        else:
            temporary_folder.cleanup()
        if cfg["KEEP_WEIGHTS"] and cfg["SAVE_ENCODER_AS"] is not None:
            encoder_path = os.path.normpath(os.path.join(cfg["OUTPUT_ROOT"], cfg["SAVE_ENCODER_AS"]))
            os.makedirs(os.path.dirname(encoder_path), exist_ok=True)
            trained_state = {name: t.detach().cpu() for name, t in model.encoder.state_dict().items()}
            if cfg["BN_RECALIBRATE"]:
                re_estimated = encoder_for_evaluation(model.encoder, dm.recal_images, dm.mean, dm.std,
                                                      cfg["EVAL_DEVICE"], True)
                encoder_rawbn_path = encoder_path[: -len(".pt")] + "_rawbn.pt"
                torch.save(trained_state, encoder_rawbn_path)
                torch.save({name: t.detach().cpu() for name, t in re_estimated.state_dict().items()}, encoder_path)
            else:
                torch.save(trained_state, encoder_path)

        # --- Step 5: the summary -----------------------------------------------------------
        tried_rates = [o["learning_rate"] for o in outcomes]
        summary = {
            "per_learning_rate": [
                {"learning_rate": o["learning_rate"], "best_val_top1": o["best_value"],
                 "best_val_top5": next((r.get("val_top5") for r in o["history"] if r["epoch"] == o["best_epoch"]), None),
                 "best_epoch": o["best_epoch"], "epochs_run": o["epochs_run"], "seconds": o["seconds"],
                 "diverged": o["diverged"],
                 "train_eval_top1": next((r.get("train_eval_top1") for r in o["history"] if r["epoch"] == o["best_epoch"]), None)}
                for o in outcomes
            ],
            "selected_learning_rate": best["learning_rate"],
            "val_top1": val["val_top1"],
            "val_top5": val["val_top5"],
            "test_top1": test.get("test_top1"),
            "test_top5": test.get("test_top5"),
            "num_train_images": len(dm.train_images),
            "classifier_path": classifier_path,
            "encoder_path": encoder_path,
            "test_predictions_path": test_predictions_path,
            "tried_learning_rates": tried_rates,
            "lr_interior": min(tried_rates) < best["learning_rate"] < max(tried_rates),
            "train_eval_images": best["train_eval_images"],
            "train_eval_top1": val.get("train_eval_top1"),
            "train_eval_loss": val.get("train_eval_loss"),
        }
        if cfg["SAVE_ENCODER_AS"] is not None and cfg["BN_RECALIBRATE"]:
            summary["encoder_rawbn_path"] = encoder_rawbn_path
        if cfg["RESUME"]:
            summary["resumed_from_epoch"] = best["resumed_from_epoch"]

    # =========================================================================
    # SECTION 6: The random-init encoder
    # What: seeds and builds the encoder of ENCODER, and saves its untrained
    #       weights as <OUTPUT_ROOT>/<SAVE_ENCODER_AS> when that is set,
    #       otherwise as <OUTPUT_ROOT>/encoders/random_init.pt. With
    #       BN_RECALIBRATE it also loads the dataset, keeps the statistics as
    #       built in <name>_rawbn.pt, and saves the encoder with statistics
    #       re-estimated on the re-estimation subset under the main name (an
    #       encoder without batch-norm gets one file only).
    # Why:  it is the frozen random-init baseline and the starting point of the
    #       supervised from-scratch runs. Under the same seed it equals the
    #       encoder every pretraining run starts from. An untrained encoder
    #       has no collected statistics (mean 0, variance 1), so the second
    #       version evaluates it with re-estimated ones and keeps both files,
    #       for side-effect check 2 of plan section 5.7.
    # =========================================================================
    elif mode == "random_init":
        pl.seed_everything(cfg["SEED"])
        encoder = build_encoder(cfg["LATENT_DIM"], cfg["ENCODER"])
        relative_path = cfg["SAVE_ENCODER_AS"] or os.path.join("encoders", "random_init.pt")
        encoder_path = os.path.normpath(os.path.join(cfg["OUTPUT_ROOT"], relative_path))
        os.makedirs(os.path.dirname(encoder_path), exist_ok=True)
        rawbn_path = None
        if cfg["BN_RECALIBRATE"]:
            dm = ImageDataModule(cfg, task="pretrain", batch_size=cfg["BATCH_SIZE"])
            dm.prepare_data()
            dm.setup("fit")
            raw_state = {name: tensor.clone() for name, tensor in encoder.state_dict().items()}
            if recalibrate_batchnorm(encoder, dm.recal_images, dm.mean, dm.std, cfg["EVAL_DEVICE"]) > 0:
                rawbn_path = encoder_path[: -len(".pt")] + "_rawbn.pt"
                torch.save(raw_state, rawbn_path)
        torch.save(encoder.state_dict(), encoder_path)
        summary = {"encoder_path": encoder_path, "encoder_rawbn_path": rawbn_path}

    # =========================================================================
    # SECTION 7: Evaluation-only modes
    # What: k-NN, the layer check, retrieval, robustness and the test read of
    #       a saved classifier (test_classifier) each call the helper of the
    #       same name, which returns the summary.
    # Why:  they train nothing, so they need no Trainer; importing inside the
    #       branch keeps pretraining independent of these later files.
    # =========================================================================
    elif mode == "knn":
        from helpers.run_knn_evaluation import run_knn_evaluation
        summary = run_knn_evaluation(cfg, cfg["EVAL_DEVICE"])
    elif mode == "layer_check":
        from helpers.run_layer_check import run_layer_check
        summary = run_layer_check(cfg, cfg["EVAL_DEVICE"])
    elif mode == "retrieval":
        from helpers.run_retrieval import run_retrieval
        summary = run_retrieval(cfg, cfg["EVAL_DEVICE"])
    elif mode == "robustness":
        from helpers.run_robustness import run_robustness
        summary = run_robustness(cfg, cfg["EVAL_DEVICE"])
    elif mode == "test_classifier":
        from helpers.run_test_classifier import run_test_classifier
        summary = run_test_classifier(cfg, cfg["EVAL_DEVICE"])
    else:
        raise ValueError(f"unknown MODE {mode!r}")

    # =========================================================================
    # SECTION 8: Write the results file, then retire the resume file
    # What: adds the memory the GPU driver holds at the end of the run (in MiB;
    #       None off Apple's GPU), saves everything about the run and prints
    #       where it went. With RESUME, resume.ckpt is then renamed to
    #       resume_done.ckpt (os.replace).
    # Why:  the results file is the run's only lasting record; its existence
    #       tells the queue that the run is finished. The memory reading lets
    #       the pilots check that a batch size fits this machine (plan 9.7).
    #       The rename comes after the results file, so a finished run is never
    #       taken for an interrupted one, and a crash between the two steps
    #       still leaves a results file (the queue then skips the run).
    # =========================================================================
    summary["mps_driver_memory_mib"] = (torch.mps.driver_allocated_memory() / 2**20
                                        if torch.backends.mps.is_available() else None)
    path = save_results(cfg, summary, history, started_at, args.config, tb_log_dir)
    print(f"Results written to {path}")
    if cfg["RESUME"] and mode in ("pretrain", "linear_probe", "finetune"):
        resume_folder = os.path.join(cfg["OUTPUT_ROOT"], "checkpoints", cfg["RUN_NAME"], "resume")
        if os.path.exists(os.path.join(resume_folder, "resume.ckpt")):
            os.replace(os.path.join(resume_folder, "resume.ckpt"), os.path.join(resume_folder, "resume_done.ckpt"))
