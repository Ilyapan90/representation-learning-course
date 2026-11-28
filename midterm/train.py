"""The only launcher of Part A: python train.py --config configs/<group>/<run>.yaml

Modelled on the course's lec6/train.py. One call runs one config file, which
names the run, its group and its mode, and writes one results file:
<OUTPUT_ROOT>/results/<GROUP>/<RUN_NAME>.json. Its last line says where.
"""

# =============================================================================
# SECTION 1: Imports and global settings
# What: the standard library, torch, Lightning, and the project's own modules.
# Why:  the course sets the float32 matrix-multiplication precision once at
#       the top, "to make lightning happy"; that line is kept. Helpers of later
#       stages (k-NN, layer check, retrieval, robustness) are imported inside
#       their branch below, so a missing later file cannot break pretraining.
# =============================================================================
import argparse
import json
import os
import time

import numpy as np
import pytorch_lightning as pl
import torch
from pytorch_lightning.callbacks import ModelCheckpoint
from pytorch_lightning.loggers import TensorBoardLogger

from callbacks import EarlyStopping, EpochMetricsCallback, KNNValidationCallback, MyPrintingCallback
from datamodule import ImageDataModule
from helpers.build_encoder import build_encoder
from helpers.build_model import build_model
from helpers.load_config import load_config
from helpers.save_results import save_results

torch.set_float32_matmul_precision("medium")  # to make lightning happy (the course's line)


# =============================================================================
# SECTION 2: run - one training run with one learning rate
# What: seeds, makes the logger, the datamodule, the model, the callbacks and
#       the Trainer, in the course's order, trains, and returns what happened:
#       {"learning_rate", "history", "best_value", "best_epoch", "epochs_run",
#        "best_weights_path", "tb_log_dir", "seconds"}.
# Why:  pretraining calls it once; the classifier modes call it once per
#       learning rate, each starting from the same seed. Nothing draws from
#       torch's random generator between the seed and the encoder's
#       construction, so a pretraining run starts from exactly the encoder that
#       random_init saves. Two deliberate differences from the course's
#       train.py: pretraining has no early stopping, so every trial trains
#       equally long; and pretraining has no test stage, because the test split
#       is for final numbers only.
# =============================================================================
def run(cfg: dict, learning_rate: float) -> dict:
    # --- Step 1: seed, logger, data, model (this order matters) ---------------
    # What: the seed first; then TensorBoard; then the datamodule is prepared
    #       and set up, so its channel statistics exist before the model is built.
    # Why:  same seed -> same starting weights and data order for every run.
    pl.seed_everything(cfg["SEED"])
    is_pretrain = cfg["MODE"] == "pretrain"
    version = cfg["RUN_NAME"] if is_pretrain else f"{cfg['RUN_NAME']}/lr_{learning_rate:g}"
    logger = TensorBoardLogger(os.path.join(cfg["OUTPUT_ROOT"], "tb_logs"), name=cfg["GROUP"],
                               version=version, default_hp_metric=False)
    dm = ImageDataModule(cfg, task="pretrain" if is_pretrain else "classify",
                         batch_size=cfg["BATCH_SIZE"], augment=cfg["AUGMENT"])
    dm.prepare_data()
    dm.setup("fit")
    model = build_model(cfg, learning_rate, dm)
    # The resolved settings as a text entry, so the log folder explains itself.
    # (Four leading spaces make TensorBoard show it as fixed-width text.)
    config_text = json.dumps(cfg, indent=1, default=str)
    logger.experiment.add_text("config", "\n".join("    " + line for line in config_text.splitlines()))

    # --- Step 2: callbacks -------------------------------------------------------
    # What: pretraining gets the k-NN monitor (which also saves the best encoder
    #       when SAVE_ENCODER is set); classifiers get a checkpoint of the best
    #       hold-out top-1 and early stopping on it.
    # Why:  pretraining is judged by validation k-NN, classifiers by hold-out
    #       accuracy. enable_version_counter=False makes a restarted run replace
    #       its own checkpoint instead of adding best-v1.
    epoch_metrics = EpochMetricsCallback(cfg["RUN_NAME"], cfg["NUM_EPOCHS"])
    if is_pretrain:
        encoder_path = None
        if cfg["SAVE_ENCODER"]:
            encoder_path = os.path.normpath(os.path.join(cfg["OUTPUT_ROOT"], "encoders", f"{cfg['RUN_NAME']}.pt"))
        knn_monitor = KNNValidationCallback(cfg["KNN_EVERY_N_EPOCHS"], cfg["KNN_K"], cfg["KNN_TEMPERATURE"],
                                            cfg["KNN_HEADLINE_WEIGHTING"], cfg["KNN_CHUNK_SIZE"], encoder_path)
        callbacks = [MyPrintingCallback(), knn_monitor, epoch_metrics]
    else:
        checkpoint = ModelCheckpoint(
            monitor="val_top1", mode="max", save_top_k=1, save_weights_only=True,
            dirpath=os.path.join(cfg["OUTPUT_ROOT"], "checkpoints", cfg["RUN_NAME"], f"lr_{learning_rate:g}"),
            filename="best", enable_version_counter=False,
        )
        early_stopping = EarlyStopping(monitor="val_top1", mode="max", patience=cfg["EARLY_STOPPING_PATIENCE"])
        callbacks = [MyPrintingCallback(), checkpoint, early_stopping, epoch_metrics]

    # --- Step 3: the Trainer, and training ------------------------------------------
    # What: the course's Trainer settings from the config; no progress bar
    #       (logs are read with tail); no sanity validation (it would add a
    #       k-NN pass that counts for nothing).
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
        enable_checkpointing=not is_pretrain,
        callbacks=callbacks,
    )
    started = time.time()
    trainer.fit(model, datamodule=dm)
    seconds = time.time() - started

    # --- Step 4: what happened ------------------------------------------------------
    # What: the history and the best validation value with its epoch.
    if is_pretrain:
        best_value, best_epoch, best_weights_path = knn_monitor.best_value, knn_monitor.best_epoch, encoder_path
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
    return {
        "learning_rate": learning_rate,
        "history": epoch_metrics.history,
        "best_value": best_value,
        "best_epoch": best_epoch,
        "epochs_run": trainer.current_epoch,
        "best_weights_path": best_weights_path,
        "tb_log_dir": os.path.normpath(logger.log_dir),
        "seconds": seconds,
    }


# =============================================================================
# SECTION 3: Read the config file
# What: parses --config, loads the settings, and resolves EVAL_DEVICE once
#       ("auto" means cuda if present, else mps, else cpu).
# Why:  the resolved device is stored in the settings, so the results file
#       records the device the run really used.
# =============================================================================
if __name__ == "__main__":
    started_at = time.time()
    parser = argparse.ArgumentParser(description="Run one Part A experiment from its config file.")
    parser.add_argument("--config", required=True, help="path of the run's YAML file, e.g. configs/dev/dev_pretrain.yaml")
    args = parser.parse_args()
    cfg = load_config(args.config)
    if cfg["EVAL_DEVICE"] == "auto":
        if torch.cuda.is_available():
            cfg["EVAL_DEVICE"] = "cuda"
        elif torch.backends.mps.is_available():
            cfg["EVAL_DEVICE"] = "mps"
        else:
            cfg["EVAL_DEVICE"] = "cpu"
    mode = cfg["MODE"]
    history, tb_log_dir = [], None

    # =========================================================================
    # SECTION 4: Pretraining
    # What: one run with the one learning rate; the summary holds the values
    #       of the final epoch and of the best validation-k-NN epoch.
    # Why:  tuning trials are compared at their final epoch; final runs keep
    #       their best epoch (plan section 4.5). Both are recorded.
    # =========================================================================
    if mode == "pretrain":
        if len(cfg["LEARNING_RATES"]) != 1:
            raise ValueError(f"pretrain needs exactly one learning rate, got {cfg['LEARNING_RATES']}")
        outcome = run(cfg, cfg["LEARNING_RATES"][0])
        history, tb_log_dir = outcome["history"], outcome["tb_log_dir"]
        last = history[-1]
        best_row = next((row for row in history if row["epoch"] == outcome["best_epoch"]), {})
        summary = {"final_epoch": last["epoch"]}
        for name in ("train_loss", "val_loss", "val_clean_mse", "val_knn_top1", "val_knn_top5",
                     "val_knn_top1_cosine", "val_knn_top1_exp", "val_knn_top5_cosine", "val_knn_top5_exp"):
            summary[name] = last.get(name)
        summary["best_epoch"] = outcome["best_epoch"]
        summary["best_val_knn_top1"] = outcome["best_value"]
        summary["best_val_loss"] = best_row.get("val_loss")
        summary["best_val_clean_mse"] = best_row.get("val_clean_mse")
        summary["encoder_path"] = outcome["best_weights_path"]
        summary["seconds_per_epoch"] = outcome["seconds"] / outcome["epochs_run"]

    # =========================================================================
    # SECTION 5: Linear probe and fine-tuning
    # What: one run per learning rate; keeps the one with the best hold-out
    #       top-1 (tie: the smaller learning rate); loads its best weights;
    #       validates; tests once if the test split is unlocked; saves the
    #       classifier, the encoder alone if SAVE_ENCODER_AS is set, and the top-5
    #       test predictions.
    # Why:  every choice (learning rate, epoch) is made on the hold-out before
    #       the test split is looked at, and the test split is evaluated once.
    # =========================================================================
    elif mode in ("linear_probe", "finetune"):
        outcomes = [run(cfg, rate) for rate in cfg["LEARNING_RATES"]]
        best = None
        for outcome in outcomes:
            if (best is None or outcome["best_value"] > best["best_value"]
                    or (outcome["best_value"] == best["best_value"] and outcome["learning_rate"] < best["learning_rate"])):
                best = outcome
        for outcome in outcomes:
            for row in outcome["history"]:
                history.append({"learning_rate": outcome["learning_rate"], **row})
        tb_log_dir = os.path.dirname(best["tb_log_dir"])

        # Reload the chosen weights into a fresh model and evaluate them.
        pl.seed_everything(cfg["SEED"])
        dm = ImageDataModule(cfg, task="classify", batch_size=cfg["BATCH_SIZE"], augment=cfg["AUGMENT"])
        dm.prepare_data()
        dm.setup("fit")
        model = build_model(cfg, best["learning_rate"], dm)
        checkpoint_file = torch.load(best["best_weights_path"], map_location="cpu", weights_only=True)
        model.load_state_dict(checkpoint_file["state_dict"])
        evaluator = pl.Trainer(accelerator=cfg["ACCELERATOR"], devices=cfg["DEVICES"], precision=cfg["PRECISION"],
                               logger=False, enable_checkpointing=False, enable_progress_bar=False)
        val = evaluator.validate(model, datamodule=dm, verbose=False)[0]
        test, test_predictions_path = {}, None
        if cfg["USE_TEST_SPLIT"]:
            test = evaluator.test(model, datamodule=dm, verbose=False)[0]
            test_predictions_path = os.path.normpath(os.path.join(
                cfg["OUTPUT_ROOT"], "results", cfg["GROUP"], f"{cfg['RUN_NAME']}_test_top5.npy"))
            os.makedirs(os.path.dirname(test_predictions_path), exist_ok=True)
            np.save(test_predictions_path, model.test_top5.numpy())

        classifier_path = os.path.normpath(os.path.join(cfg["OUTPUT_ROOT"], "classifiers", f"{cfg['RUN_NAME']}.pt"))
        os.makedirs(os.path.dirname(classifier_path), exist_ok=True)
        torch.save(model.state_dict(), classifier_path)
        encoder_path = None
        if cfg["SAVE_ENCODER_AS"] is not None:
            encoder_path = os.path.normpath(os.path.join(cfg["OUTPUT_ROOT"], cfg["SAVE_ENCODER_AS"]))
            os.makedirs(os.path.dirname(encoder_path), exist_ok=True)
            torch.save({name: t.detach().cpu() for name, t in model.encoder.state_dict().items()}, encoder_path)

        summary = {
            "per_learning_rate": [
                {"learning_rate": o["learning_rate"], "best_val_top1": o["best_value"],
                 "best_val_top5": next((r.get("val_top5") for r in o["history"] if r["epoch"] == o["best_epoch"]), None),
                 "best_epoch": o["best_epoch"], "epochs_run": o["epochs_run"], "seconds": o["seconds"]}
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
        }

    # =========================================================================
    # SECTION 6: The random-init encoder
    # What: seeds and builds the encoder, and saves its untrained weights as
    #       <OUTPUT_ROOT>/encoders/random_init.pt.
    # Why:  it is the frozen random-init baseline and the starting point of the
    #       supervised from-scratch runs. Under the same seed it equals the
    #       encoder every pretraining run starts from.
    # =========================================================================
    elif mode == "random_init":
        pl.seed_everything(cfg["SEED"])
        encoder = build_encoder(cfg["LATENT_DIM"])
        encoder_path = os.path.normpath(os.path.join(cfg["OUTPUT_ROOT"], "encoders", "random_init.pt"))
        os.makedirs(os.path.dirname(encoder_path), exist_ok=True)
        torch.save(encoder.state_dict(), encoder_path)
        summary = {"encoder_path": encoder_path}

    # =========================================================================
    # SECTION 7: Evaluation-only modes
    # What: k-NN, the layer check, retrieval and robustness each call the
    #       helper of the same name, which returns the summary.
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
    else:
        raise ValueError(f"unknown MODE {mode!r}")

    # =========================================================================
    # SECTION 8: Write the results file
    # What: saves everything about the run and prints where it went.
    # Why:  the results file is the run's only lasting record; its existence
    #       tells the queue that the run is finished.
    # =========================================================================
    path = save_results(cfg, summary, history, started_at, args.config, tb_log_dir)
    print(f"Results written to {path}")
