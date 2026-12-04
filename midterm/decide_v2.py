"""Apply one decision rule: python decide_v2.py <decision> [--set S] [--dataset D] [--smoke]

Each decision reads results files, prints a table a person can read, and
stores its outcome with update_decisions under one key of a decision file in
<OUTPUT_ROOT>/v2_decisions/: pilots.json for the pilot decisions ("bn",
"variant", "variant_final"), <S>.json for the decisions of a set ("search",
"pretrain_lr", "pretrain_recipe", "pretrain_t3", "pretrain_models", "ft_lr",
"ft_recipe", "ft_aug", "ft_half_lr" (the learning-rate check at half length), "ft_t3", "ft_models" with --dataset, "probe_lr",
"probe_recipe", "probe_t3", "probe_models", "standard"). "freeze" writes
<S>_freeze.json and "budget" only prints. A key that already holds a
different value is never replaced (the script stops with exit code 1); with
--smoke the toy keys under smoke_outputs/ are replaced. It never starts a run
and never reads a test result ("freeze" only checks that none exists yet).
"""

# =============================================================================
# SECTION 1: Imports, arguments, the recipe, the results and the decisions
# What: reads the decision and its options; builds the recipe from config.py
#       (with SMOKE_OVERRIDES and SMOKE_OVERRIDES_V2 for --smoke); reads every
#       results group v2_* except the test groups (v2_test_*), keyed by run
#       name (no other results group is read);
#       reads the two decision files; and names the file the outcome goes to.
#       A decision that acts on V2_HALF_LENGTH_LR, V2_SECOND_SEED,
#       V2_PRETRAIN_SECOND_DOUBLE or V2_EVIDENCE first checks that the value
#       is one whose code exists (extended_lists_message: the learning-rate check at half length, the second seed,
#       the DAE's second doubling and the evidence runs only); half_lr_sup says whether V2_HALF_LENGTH_LR lists
#       "sup", second_double which models V2_PRETRAIN_SECOND_DOUBLE lists.
# Why:  the thresholds come from the recipe, so the toy run uses the toy
#       thresholds (which never stop the chain) and the real run the real
#       ones. Leaving the test groups unread keeps every decision on the
#       hold-out. The decision files sit beside results/, not inside it:
#       every folder under results/ holds run results, and a decision file
#       is not one.
# =============================================================================
import argparse
import glob
import hashlib
import json
import os
import statistics
import sys
import time
from operator import itemgetter

import config
from helpers.best_history_row import best_history_row
from helpers.doubles_within_ceiling import doubles_within_ceiling
from helpers.extended_lists_message import extended_lists_message
from helpers.frozen_rows import frozen_rows
from helpers.late_rise import late_rise
from helpers.load_results import load_results
from helpers.scale_epochs import scale_epochs
from helpers.seconds_per_epoch import seconds_per_epoch
from helpers.select_alternative import select_alternative
from helpers.shorter_run_candidate import shorter_run_candidate
from helpers.steady_epoch_seconds import steady_epoch_seconds
from helpers.update_decisions import update_decisions

PILOT_DECISIONS = ["bn", "variant", "variant_final"]
SET_DECISIONS = ["search", "pretrain_lr", "pretrain_recipe", "pretrain_t3", "pretrain_models", "ft_lr", "ft_recipe",
                 "ft_aug", "ft_half_lr", "ft_t3", "ft_models", "probe_lr", "probe_recipe", "probe_t3", "probe_models",
                 "standard", "freeze", "budget"]
DATASET_DECISIONS = ["ft_lr", "ft_recipe", "ft_aug", "ft_half_lr", "ft_t3", "ft_models"]
# The decisions that act on V2_HALF_LENGTH_LR, V2_SECOND_SEED, V2_PRETRAIN_SECOND_DOUBLE or V2_EVIDENCE (budget).
EXTENDED_DECISIONS = ["ft_half_lr", "ft_t3", "ft_models", "standard", "freeze", "budget", "pretrain_models"]
parser = argparse.ArgumentParser(description="Apply one decision rule.")
parser.add_argument("decision", choices=PILOT_DECISIONS + SET_DECISIONS, help="which decision to apply")
parser.add_argument("--set", dest="set_name", choices=["r18", "sm"], default=None, help="the set of a set decision")
parser.add_argument("--dataset", choices=["tiny", "cifar"], default=None, help="the dataset of a cell decision")
parser.add_argument("--smoke", action="store_true", help="the toy decision, under smoke_outputs/")
args = parser.parse_args()
S, D = args.set_name, args.dataset
if (args.decision in SET_DECISIONS or args.decision == "variant_final") and S is None:
    print(f"Stopped: the decision {args.decision} needs --set. Nothing was written.")
    sys.exit(1)
if args.decision in DATASET_DECISIONS and D is None:
    print(f"Stopped: the decision {args.decision} needs --dataset. Nothing was written.")
    sys.exit(1)

recipe = {name: getattr(config, name) for name in dir(config) if name.isupper()}
if args.smoke:
    recipe.update(config.SMOKE_OVERRIDES)
    recipe.update(config.SMOKE_OVERRIDES_V2)
if args.decision in EXTENDED_DECISIONS and extended_lists_message(recipe) is not None:
    print(extended_lists_message(recipe))
    sys.exit(1)
half_lr_sup = "sup" in recipe["V2_HALF_LENGTH_LR"]
second_double = recipe["V2_PRETRAIN_SECOND_DOUBLE"]  # the second doubling of the DAE: [] or ["dae"] once the guard has passed
output_root = recipe["OUTPUT_ROOT"]
results_dir = os.path.join(output_root, "results")
decisions_dir = os.path.join(output_root, "v2_decisions")
config_root = os.path.join("configs", "smoke", "v2") if args.smoke else os.path.join("configs", "v2")
headline_key = f"val_{recipe['KNN_HEADLINE_WEIGHTING']}_top1"  # the k-NN mode's headline field
records = {}
for group_folder in sorted(glob.glob(os.path.join(results_dir, "*"))):
    group = os.path.basename(group_folder)
    if os.path.isdir(group_folder) and group.startswith("v2_") and not group.startswith("v2_test_"):
        for record in load_results(results_dir, group):
            records[record["run_name"]] = record
pilots_path = os.path.join(decisions_dir, "pilots.json")
pilots, decisions = {}, {}
if os.path.exists(pilots_path):
    with open(pilots_path) as f:
        pilots = json.load(f)
set_path = os.path.join(decisions_dir, f"{S}.json") if S is not None else None
if set_path is not None and os.path.exists(set_path):
    with open(set_path) as f:
        decisions = json.load(f)
decisions_path = pilots_path if args.decision in PILOT_DECISIONS else set_path
outcome = {}  # key -> value, stored in Section 13

# =============================================================================
# SECTION 2: The measured numbers of every run, and the model lists of a set
# What: Step 1 reads, once, what the rules below need from each results
#       file: for a classifier run (finetune, linear_probe) at its selected
#       learning rate the best hold-out top-1 ("value"; None when that rate
#       diverged), the clean-training top-1 at the same epoch, their gap,
#       the best epoch, the rates tried and whether the selected one is
#       interior; for a pretraining run the final and the best hold-out k-NN
#       top-1 and the clean-input errors on the hold-out and on the clean
#       training subset (at the final and at the best k-NN epoch, with the
#       gap hold-out minus clean training of each), and "complete": false
#       for a single-rate run whose summary final_epoch is below its
#       NUM_EPOCHS or whose last history row has no train_loss (null: the
#       loss of the last epoch was not finite); such a run is called
#       incomplete. The test assumes pretraining validates after every epoch,
#       as V2_EPOCHS has it. A multi-rate run marks its diverged rates
#       itself. For both the price of a double (twice the
#       elapsed_seconds of the last history row, in hours: the history
#       carries the time across a resume) and the weight files. Step 2 lists
#       the models of a set: the two autoencoders, the cells of a dataset
#       (V2_CELLS, key <start>_<fraction>) and the probes (the rows of
#       frozen_rows: V2_ROWS plus random_raw in a set that re-estimates
#       batch-norm, key <dataset>_<row>), with the run names of their configs, and reads
#       V2_FT half_augmentations (the half runs of a 100% cell; only
#       ["light", "strong"] and ["light"] are allowed).
# Why:  every decision reads the same numbers the same way, so a value in
#       one key can be compared with the same value in another. Paths kept
#       for later configs are made relative to OUTPUT_ROOT (as ENCODER_PATH
#       and CLASSIFIER_PATH are read); the weight-file paths for the freeze
#       are kept as the results files hold them (relative to midterm/).
# =============================================================================
# --- Step 1: the numbers of every run ------------------------------------------------------
measured = {}
for run_name, record in records.items():
    summary, history = record.get("summary") or {}, record.get("history") or []
    if record.get("mode") in ("finetune", "linear_probe") and "per_learning_rate" in summary:
        rate = summary["selected_learning_rate"]
        entry = next((p for p in summary["per_learning_rate"] if p["learning_rate"] == rate), {"diverged": True})
        value = None if entry.get("diverged") else entry.get("best_val_top1")
        train = entry.get("train_eval_top1")
        rows = [row for row in history if row.get("learning_rate") == rate]
        measured[run_name] = {
            "kind": "classifier", "learning_rate": rate, "value": value, "train_eval_top1": train,
            "gap": None if value is None or train is None else train - value, "best_epoch": entry.get("best_epoch"),
            "tried": summary.get("tried_learning_rates"), "lr_interior": summary.get("lr_interior"),
            "per_rate": [{"learning_rate": p["learning_rate"], "value": None if p.get("diverged") else p["best_val_top1"]}
                         for p in summary["per_learning_rate"]],
            "rows": rows, "double_hours": 2 * rows[-1].get("elapsed_seconds", 0.0) / 3600 if rows else None,
            "weight_files": [path for path in (summary.get("classifier_path"), summary.get("encoder_path"),
                                               summary.get("encoder_rawbn_path")) if path is not None],
            "encoder_path": summary.get("encoder_path"),
        }
    elif record.get("mode") == "pretrain":
        val_mse, train_mse = summary.get("best_val_clean_mse"), summary.get("best_train_eval_clean_mse")
        final_val_mse, final_train_mse = summary.get("val_clean_mse"), summary.get("train_eval_clean_mse")
        final_epoch, num_epochs = summary.get("final_epoch"), record["config"]["NUM_EPOCHS"]
        last_loss_finite = bool(history) and history[-1].get("train_loss") is not None  # NaN is saved as null
        measured[run_name] = {
            "kind": "pretrain", "final_epoch": final_epoch, "num_epochs": num_epochs,
            "last_loss_finite": last_loss_finite,
            "complete": ("per_learning_rate" in summary
                         or (final_epoch is not None and final_epoch >= num_epochs and last_loss_finite)),
            "learning_rate": summary.get("selected_learning_rate", record["config"]["LEARNING_RATES"][0]),
            "final_value": summary.get("val_knn_top1"), "value": summary.get("best_val_knn_top1"),
            "best_epoch": summary.get("best_epoch"), "val_clean_mse": val_mse, "train_clean_mse": train_mse,
            "final_val_clean_mse": final_val_mse,
            "final_recon_gap": None if final_val_mse is None or final_train_mse is None else final_val_mse - final_train_mse,
            "best_recon_gap": None if val_mse is None or train_mse is None else val_mse - train_mse,
            "rows": history, "double_hours": 2 * history[-1].get("elapsed_seconds", 0.0) / 3600 if history else None,
            "weight_files": [path for path in (summary.get("encoder_path"), summary.get("encoder_rawbn_path"))
                             if path is not None],
            "encoder_path": summary.get("encoder_path"),
        }

# --- Step 2: the models of the set ---------------------------------------------------------------
cells = {}  # dataset -> list of (cell key, start, fraction)
for dataset in ("tiny", "cifar"):
    cells[dataset] = [(f"{start}_{fraction}", start, fraction)
                      for start, fractions in recipe["V2_CELLS"][dataset].items() for fraction in fractions]
recalibrate = S is not None and recipe["V2_SETS"][S]["BN_RECALIBRATE"]  # S is None for the pilot decisions
probe_models = [f"{dataset}_{row}" for dataset in ("tiny", "cifar")
                for row in frozen_rows(recipe["V2_ROWS"][dataset], recalibrate)]
reduced = recipe["V2_TRANSFER_PROCEDURE"] == "reduced"
# The half-length runs of a 100% cell (budget's cut 5): checked by ft_aug and budget before use.
half_augmentations = recipe["V2_FT"]["half_augmentations"]
allowed_half_augmentations = [["light", "strong"], ["light"]]
half_augmentations_ok = half_augmentations in allowed_half_augmentations
half_augmentations_message = (f"Stopped: V2_FT['half_augmentations'] is {half_augmentations!r}; allowed values are "
                              f"{allowed_half_augmentations}. Nothing was written.")
margin = recipe["ALTERNATIVE_MARGIN"]
threshold_abs, threshold_rel = recipe["STANDARD_DOUBLING_MAX_GAIN_ABS"], recipe["STANDARD_DOUBLING_MAX_GAIN_REL"]


# =============================================================================
# SECTION 3: Decision "bn" - the batch-norm experiment
# What: for each of the four supervised arms (small or small_bn, SGD or Adam),
#       at its selected learning rate: the best and the final hold-out top-1,
#       the clean-training top-1 at the best hold-out epoch, the first epoch
#       at which the hold-out top-1 reaches each of BN_TARGETS (None: not
#       reached), the median seconds per epoch over epochs 2 to the last, the
#       learning rates tried and whether the selected one is interior. Then
#       the two side-effect checks: the small batch-norm DAEs' hold-out k-NN
#       with re-estimated statistics and with the statistics as trained; the
#       untrained encoders' hold-out k-NN with re-estimated and with default
#       statistics. Last, the classifier optimiser of the set sm: Adam only
#       if Adam's best hold-out top-1 on "small" beats SGD's by at least
#       ALTERNATIVE_MARGIN (select_alternative without gaps).
# Why:  the experiment answers the question whether batch-norm speeds
#       up training, on a network where a run costs minutes; the targets and
#       the epoch times show it in epochs and in seconds. The Adam-or-SGD
#       choice is not one of regularisation, so it keeps the rule that
#       favours the base. The checks are reported whatever
#       they show.
# =============================================================================
if args.decision == "bn":
    arms = ["bn_sup_small_sgd", "bn_sup_small_adam", "bn_sup_small_bn_sgd", "bn_sup_small_bn_adam"]
    daes = ["bn_dae_small_bn_gaussian", "bn_dae_small_bn_mask8"]
    untrained = {"small_bn": "bn_knn_small_bn_random", "resnet18_a": "ab_a_knn_random", "resnet18_b": "ab_b_knn_random"}
    needed = arms + daes + list(untrained.values()) + [name + "_rawbn" for name in untrained.values()]
    missing = [name for name in needed if name not in records]
    if missing:
        print(f"Stopped: results missing for {', '.join(missing)}. Nothing was written.")
        sys.exit(1)

    # --- Step 1: the four arms -----------------------------------------------------------
    experiment = {}
    for name in arms:
        record = records[name]
        summary, history = record["summary"], record["history"]
        rate = summary["selected_learning_rate"]
        entry = next(p for p in summary["per_learning_rate"] if p["learning_rate"] == rate)
        rows = [row for row in history if row["learning_rate"] == rate]
        best_row = best_history_row(history, "val_top1", rate)
        first_epochs = {}
        for target in recipe["BN_TARGETS"]:
            first_epochs[f"{target:g}"] = next((row["epoch"] for row in rows if row["val_top1"] >= target), None)
        experiment[name] = {
            "encoder": record["config"]["ENCODER"],
            "optimizer": record["config"]["OPTIMIZER"],
            "selected_learning_rate": rate,
            "tried_learning_rates": summary["tried_learning_rates"],
            "lr_interior": summary["lr_interior"],
            "best_val_top1": entry["best_val_top1"],
            "best_epoch": entry["best_epoch"],
            "train_eval_top1": best_row.get("train_eval_top1"),
            "final_val_top1": rows[-1]["val_top1"],
            "first_epoch_reaching": first_epochs,
            "median_seconds_per_epoch": statistics.median(row["epoch_seconds"] for row in rows if row["epoch"] >= 2),
        }

    # --- Step 2: the side-effect checks -------------------------------------------------------
    checks = {"dae": {}, "untrained": {}}
    for name in daes:
        summary = records[name]["summary"]
        checks["dae"][name] = {"val_knn_top1": summary["val_knn_top1"], "val_knn_top1_rawbn": summary["val_knn_top1_rawbn"]}
    for encoder_name, name in untrained.items():
        checks["untrained"][encoder_name] = {"re_estimated": records[name]["summary"][headline_key],
                                             "default_statistics": records[name + "_rawbn"]["summary"][headline_key]}

    # --- Step 3: the classifier optimiser of the set sm --------------------------------------
    choice = select_alternative(experiment["bn_sup_small_sgd"]["best_val_top1"],
                                {"adam": experiment["bn_sup_small_adam"]["best_val_top1"]}, recipe["ALTERNATIVE_MARGIN"])
    optimizer = "adam" if choice == "adam" else "sgd"

    # --- Step 4: the table ----------------------------------------------------------------------
    targets = [f"{target:g}" for target in recipe["BN_TARGETS"]]
    print(f"{'arm':<22} {'rate':>8} {'best':>6} {'clean train':>11} {'final':>6} "
          + " ".join(f"{'ep>=' + t:>7}" for t in targets) + f" {'s/epoch':>8}  rates tried")
    for name, arm in experiment.items():
        reached = " ".join(f"{('-' if arm['first_epoch_reaching'][t] is None else arm['first_epoch_reaching'][t]):>7}"
                           for t in targets)
        clean = "-" if arm["train_eval_top1"] is None else f"{arm['train_eval_top1']:.2f}"
        print(f"{name:<22} {arm['selected_learning_rate']:>8g} {arm['best_val_top1']:>6.2f} {clean:>11} "
              f"{arm['final_val_top1']:>6.2f} {reached} {arm['median_seconds_per_epoch']:>8.2f}  {arm['tried_learning_rates']}")
    for name, check in checks["dae"].items():
        print(f"check 1 {name}: k-NN {check['val_knn_top1']} re-estimated, {check['val_knn_top1_rawbn']} as trained")
    for encoder_name, check in checks["untrained"].items():
        print(f"check 2 untrained {encoder_name}: k-NN {check['re_estimated']} re-estimated, "
              f"{check['default_statistics']} default statistics")
    print(f"sm_classifier_optimizer: {optimizer} (Adam needs {recipe['ALTERNATIVE_MARGIN']} points over SGD on 'small')")
    outcome = {"bn_experiment": experiment, "bn_checks": checks, "sm_classifier_optimizer": optimizer}

# =============================================================================
# SECTION 4: Decisions "variant" (A against B) and "variant_final"
# What: "variant": Step 1 measures every timing run: seconds per epoch (the
#       helper of the same name), epochs, and the driver memory. Step 2
#       gathers, per variant, S (the better of the two learning rates' best
#       hold-out top-1 of the supervised run), its learning rate and the
#       clean-training top-1 at the same rate and epoch, K (the DAE's best
#       hold-out k-NN with re-estimated statistics), the DAE's clean-input
#       error on the clean training subset and on the hold-out at that
#       epoch, the untrained encoder's hold-out k-NN, the epochs, the timed
#       seconds per epoch, the larger memory of the two runs, and sanity_ok:
#       S at least PILOT_MIN_SUPERVISED_TOP1, K at least PILOT_MIN_KNN_MARGIN
#       above the untrained k-NN, and no recorded loss null. Step 3 applies
#       the rule: B only if (S_B - S_A >= VARIANT_MIN_GAIN and K_B - K_A >=
#       -VARIANT_MAX_LOSS) or the same with S and K swapped; otherwise A.
#       Step 4 stops with exit code 1, writing nothing, when the rule's
#       outcome is not sane.
#       "variant_final" (the first step of the tuning chain): first it stops
#       with exit code 1, storing nothing, unless V2_ENCODER_CHOICE is "rule",
#       "resnet18_a" or "resnet18_b" and V2_EPOCH_SCALING is "equal_time" or
#       "equal_epochs" (for every set). Then, with --set sm
#       it writes nothing and ends with exit code 0 (that encoder is fixed by
#       the assignment). With --set r18 the encoder is V2_ENCODER_CHOICE when
#       that names an encoder (source "user"), otherwise the rule's outcome
#       (source "rule"): from this pilots.json, or with --smoke from the real
#       v2_decisions/pilots.json, and resnet18_a while that file does not
#       exist. The scaling is V2_EPOCH_SCALING; the two epoch
#       ratios are the measured ones of variant_rule for resnet18_b at
#       equal_time, otherwise 1.0 and 1.0. It also stores sanity_ok of that
#       encoder (from this file's variant_rule) and prints a warning when it
#       is false.
# Why:  B must win its place by measurement; A is the stock network and the
#       cheaper one. The stop rules catch a recipe that does not work at all
#       through the real code before hours are spent on it. The final choice
#       is a person's (V2_ENCODER_CHOICE); once stored, it cannot change, and every
#       later stage takes its encoder and epoch ratios from it. The toy run
#       uses the encoder the real chain will use, so the toy chain tests the
#       real network; the toy rule's own outcome rests on toy numbers.
# =============================================================================
elif args.decision == "variant":
    timing_names = ["tm_a_sup", "tm_b_sup", "tm_a_dae", "tm_b_dae", "tm_a_sup_strong", "tm_a_sup_b64_10", "tm_a_sup_b32_1"]
    needed = timing_names + ["ab_a_sup", "ab_b_sup", "ab_a_dae", "ab_b_dae", "ab_a_knn_random", "ab_b_knn_random"]
    missing = [name for name in needed if name not in records]
    if missing:
        print(f"Stopped: results missing for {', '.join(missing)}. Nothing was written.")
        sys.exit(1)

    # --- Step 1: the timing runs -----------------------------------------------------------
    timing = {}
    for name in timing_names:
        record = records[name]
        timing[name] = {"seconds_per_epoch": seconds_per_epoch(record["history"]),
                        "epochs": record["config"]["NUM_EPOCHS"],
                        "mps_driver_memory_mib": record["summary"].get("mps_driver_memory_mib")}

    # --- Step 2: the numbers of each variant ---------------------------------------------------
    per_variant = {}
    for variant, encoder_name in (("a", "resnet18_a"), ("b", "resnet18_b")):
        sup, dae = records[f"ab_{variant}_sup"], records[f"ab_{variant}_dae"]
        rate = sup["summary"]["selected_learning_rate"]
        entry = next(p for p in sup["summary"]["per_learning_rate"] if p["learning_rate"] == rate)
        checked_rows = [row for row in sup["history"] if row["learning_rate"] == rate] + dae["history"]
        loss_null = any(value is None for row in checked_rows for key, value in row.items() if "loss" in key or "mse" in key)
        S_value, K = entry["best_val_top1"], dae["summary"]["best_val_knn_top1"]
        untrained_knn = records[f"ab_{variant}_knn_random"]["summary"][headline_key]
        memories = [r["summary"].get("mps_driver_memory_mib") for r in (sup, dae)
                    if r["summary"].get("mps_driver_memory_mib") is not None]
        per_variant[encoder_name] = {
            "S": S_value,
            "S_learning_rate": rate,
            "S_train": entry.get("train_eval_top1"),
            "K": K,
            "dae_val_clean_mse": dae["summary"]["best_val_clean_mse"],
            "dae_train_clean_mse": dae["summary"]["best_train_eval_clean_mse"],
            "untrained_knn": untrained_knn,
            "epochs_sup": sup["config"]["NUM_EPOCHS"],
            "epochs_dae": dae["config"]["NUM_EPOCHS"],
            "seconds_per_epoch_sup": timing[f"tm_{variant}_sup"]["seconds_per_epoch"],
            "seconds_per_epoch_dae": timing[f"tm_{variant}_dae"]["seconds_per_epoch"],
            "memory_mib": max(memories) if memories else None,
            "sanity_ok": (S_value is not None and K is not None and untrained_knn is not None and not loss_null
                          and S_value >= recipe["PILOT_MIN_SUPERVISED_TOP1"]
                          and K - untrained_knn >= recipe["PILOT_MIN_KNN_MARGIN"]),
        }

    # --- Step 3: the rule ------------------------------------------------------------------------
    a, b = per_variant["resnet18_a"], per_variant["resnet18_b"]
    gain, loss = recipe["VARIANT_MIN_GAIN"], recipe["VARIANT_MAX_LOSS"]
    encoder = "resnet18_a"
    if None not in (a["S"], b["S"], a["K"], b["K"]):
        d_s, d_k = b["S"] - a["S"], b["K"] - a["K"]
        if (d_s >= gain and d_k >= -loss) or (d_k >= gain and d_s >= -loss):
            encoder = "resnet18_b"
    variant_rule = {
        "encoder": encoder,
        "epoch_ratio_sup": timing["tm_a_sup"]["seconds_per_epoch"] / timing["tm_b_sup"]["seconds_per_epoch"],
        "epoch_ratio_ae": timing["tm_a_dae"]["seconds_per_epoch"] / timing["tm_b_dae"]["seconds_per_epoch"],
        **per_variant,
    }

    # --- Step 4: the table, and the stop rule ----------------------------------------------------
    for name, row in timing.items():
        print(f"timing {name:<16} {row['seconds_per_epoch']:8.1f} s/epoch  {row['epochs']:>3} epochs  "
              f"memory {row['mps_driver_memory_mib']} MiB")
    for encoder_name, row in per_variant.items():
        print(f"{encoder_name}: S {row['S']} (rate {row['S_learning_rate']}, clean train {row['S_train']}) | K {row['K']} "
              f"(untrained {row['untrained_knn']}) | DAE clean error train {row['dae_train_clean_mse']} "
              f"hold-out {row['dae_val_clean_mse']} | epochs {row['epochs_sup']} / {row['epochs_dae']} | "
              f"memory {row['memory_mib']} MiB | sanity_ok {row['sanity_ok']}")
    print(f"variant rule: {encoder} | epoch ratios sup {variant_rule['epoch_ratio_sup']:.3f}, "
          f"ae {variant_rule['epoch_ratio_ae']:.3f}")
    if not per_variant[encoder]["sanity_ok"]:
        print(f"Stopped: the recipe pilot fails for {encoder} (S below {recipe['PILOT_MIN_SUPERVISED_TOP1']}, "
              f"K less than {recipe['PILOT_MIN_KNN_MARGIN']} above the untrained encoder, or a null loss). "
              "Nothing was written.")
        sys.exit(1)
    outcome = {"timing": timing, "variant_rule": variant_rule}

elif args.decision == "variant_final":
    choice, scaling = recipe["V2_ENCODER_CHOICE"], recipe["V2_EPOCH_SCALING"]
    for setting, value, allowed in (("V2_ENCODER_CHOICE", choice, ["rule", "resnet18_a", "resnet18_b"]),
                                    ("V2_EPOCH_SCALING", scaling, ["equal_time", "equal_epochs"])):
        if value not in allowed:
            print(f"Stopped: {setting} is {value!r}; allowed values are {allowed}. Nothing was written.")
            sys.exit(1)
    if S == "sm":
        print("variant_final --set sm: the small-encoder set has a fixed encoder; nothing is written")
        sys.exit(0)
    if choice in ("resnet18_a", "resnet18_b"):
        encoder, source = choice, "user"
    else:
        source = "rule"
        rule_file = os.path.join(config.OUTPUT_ROOT, "v2_decisions", "pilots.json") if args.smoke else pilots_path
        rule_pilots = {}
        if os.path.exists(rule_file):
            with open(rule_file) as f:
                rule_pilots = json.load(f)
        if "variant_rule" in rule_pilots:
            encoder = rule_pilots["variant_rule"]["encoder"]
        elif args.smoke:
            encoder = "resnet18_a"
            print(f"Notice: {rule_file} has no variant_rule yet; the toy run uses resnet18_a")
        else:
            print(f"Stopped: {rule_file} has no key 'variant_rule' (decide_v2.py variant). Nothing was written.")
            sys.exit(1)
    ratio_sup, ratio_ae = 1.0, 1.0
    if encoder == "resnet18_b" and scaling == "equal_time":
        if "variant_rule" not in pilots:
            print(f"Stopped: {pilots_path} has no key 'variant_rule', so the epoch ratios are unknown. Nothing was written.")
            sys.exit(1)
        ratio_sup, ratio_ae = pilots["variant_rule"]["epoch_ratio_sup"], pilots["variant_rule"]["epoch_ratio_ae"]
    sanity = pilots.get("variant_rule", {}).get(encoder, {}).get("sanity_ok")
    print(f"variant_final: {encoder} (source {source}), scaling {scaling}, epoch ratios sup {ratio_sup}, ae {ratio_ae}, "
          f"sanity_ok {sanity}")
    if sanity is False:
        print(f"WARNING: the recipe pilot's sanity thresholds are not met for {encoder}; "
              "the choice stays as set")
    outcome = {"variant": {"encoder": encoder, "source": source, "scaling": scaling,
                           "epoch_ratio_sup": ratio_sup, "epoch_ratio_ae": ratio_ae, "sanity_ok": sanity}}

# =============================================================================
# SECTION 5: Decision "search" - one trial for the DAE and one for the AE
# What: reads the trials S_search_r<round>_<family>. A trial that is
#       incomplete (Section 2) or whose numbers are missing (null) counts as
#       diverged: it is counted, printed as diverged and left out. The DAE
#       takes the corrupting trial with the highest best-epoch hold-out k-NN
#       top-1 (headline vote, re-estimated statistics); ties go
#       to the lower clean-input error at that epoch, then to the run name.
#       Each trial also keeps its final-epoch values. The AE takes the best
#       "none" trial by the same rule. It records whether that "none" trial
#       ties or beats the DAE's. A missing trial, no
#       corrupting trial or no "none" trial stops the decision.
# Why:  the rule is fixed before any trial ran, so the choice cannot follow
#       the results. Each autoencoder gets its own trial, so neither inherits
#       the other's learning rate.
# =============================================================================
elif args.decision == "search":
    families = sorted(recipe["V2_SEARCH_FAMILIES"])
    expected = [f"{S}_search_r{r}_{family}" for r in range(recipe["V2_SEARCH_ROUNDS"]) for family in families]
    missing = [name for name in expected if name not in records]
    if missing:
        print(f"Stopped: results missing for {', '.join(missing)}. Nothing was written.")
        sys.exit(1)
    trials = []
    for name in expected:
        settings, run = records[name]["config"], measured[name]
        trials.append({"run": name, "family": name.split("_search_r", 1)[1].split("_", 1)[1],
                       "corruption": settings["CORRUPTION"], "strength": settings["CORRUPTION_STRENGTH"],
                       "patch_size": settings["MASK_PATCH_SIZE"], "learning_rate": settings["LEARNING_RATES"][0],
                       "val_knn_top1": run["final_value"], "val_clean_mse": run["final_val_clean_mse"],
                       "best_val_knn_top1": run["value"], "best_epoch": run["best_epoch"],
                       "best_val_clean_mse": run["val_clean_mse"],
                       "diverged": (not run["complete"] or run["value"] is None or run["val_clean_mse"] is None)})
    ranked = sorted((-t["best_val_knn_top1"], t["best_val_clean_mse"], t["run"], index)
                    for index, t in enumerate(trials) if not t["diverged"])
    corrupting = [trials[item[3]] for item in ranked if trials[item[3]]["family"] != "none"]
    plain = [trials[item[3]] for item in ranked if trials[item[3]]["family"] == "none"]
    if not corrupting or not plain:
        print("Stopped: no finished corrupting trial or no finished 'none' trial. Nothing was written.")
        sys.exit(1)
    fields = ("run", "family", "corruption", "strength", "patch_size", "learning_rate", "val_knn_top1", "val_clean_mse",
              "best_val_knn_top1", "best_epoch", "best_val_clean_mse")
    chosen = {"dae": {name: corrupting[0][name] for name in fields}, "ae": {name: plain[0][name] for name in fields}}
    for t in trials:
        print(f"{t['run']:<28} {t['corruption']:<9} {t['strength']:>6} patch {t['patch_size']} rate {t['learning_rate']:<9g} "
              f"best k-NN {t['best_val_knn_top1']} (epoch {t['best_epoch']}, clean error {t['best_val_clean_mse']}) "
              f"final k-NN {t['val_knn_top1']}{' diverged' if t['diverged'] else ''}")
    print(f"search: DAE {chosen['dae']['run']}, AE {chosen['ae']['run']}")
    outcome = {"search": {**chosen, "trials": trials, "num_diverged": sum(t["diverged"] for t in trials),
                          "none_ties_or_beats_dae": plain[0]["best_val_knn_top1"] >= corrupting[0]["best_val_knn_top1"]}}

# =============================================================================
# SECTION 6: Decisions "pretrain_lr", "ft_lr", "probe_lr" - T1, the rate inside its grid
# What: per model, its tuning run (S_bracket_M, S_fttune_D_<cell>,
#       S_lptune_<model>) gives the selected learning rate, whether it is
#       interior, and every rate tried with its value (best-epoch hold-out
#       k-NN for the autoencoders; best hold-out top-1 for
#       cells and probes). For the autoencoders it also stores the centre's
#       difference from the search trial's best k-NN (the bracket's centre
#       repeats the trial exactly: the run-to-run difference on this
#       machine); for cells and probes the
#       value and the gap at the selected rate, which the recipe decisions
#       use as the base's.
# Why:  T1 of the standard. The run itself extended an edge of the
#       grid (LR_AUTO_EXTEND), so the decision only reads what happened.
# =============================================================================
elif args.decision in ("pretrain_lr", "ft_lr", "probe_lr"):
    if args.decision == "pretrain_lr":
        tuning_runs = {model: f"{S}_bracket_{model}" for model in ("dae", "ae")}
        key = "pretrain_lr"
    elif args.decision == "ft_lr":
        tuning_runs = {cell: f"{S}_fttune_{D}_{cell}" for cell, start, fraction in cells[D]}
        key = f"ft_lr_{D}"
    else:
        tuning_runs = {model: f"{S}_lptune_{model}" for model in probe_models}
        key = "probe_lr"
    missing = [name for name in tuning_runs.values() if name not in measured]
    if missing:
        print(f"Stopped: results missing for {', '.join(missing)}. Nothing was written.")
        sys.exit(1)
    result = {}
    for model, run_name in tuning_runs.items():
        summary = records[run_name]["summary"]
        if args.decision == "pretrain_lr":
            tried = [{"learning_rate": p["learning_rate"], "value": None if p["diverged"] else p["best_val_knn_top1"]}
                     for p in summary["per_learning_rate"]]
            trial = decisions["search"][model]
            centre = next(t["value"] for t in tried if t["learning_rate"] == trial["learning_rate"])
            entry = {"run": run_name, "learning_rate": summary["selected_learning_rate"],
                     "interior": summary["lr_interior"], "tried": tried,
                     "centre_difference": None if centre is None or trial["best_val_knn_top1"] is None
                     else centre - trial["best_val_knn_top1"]}
        else:
            run = measured[run_name]
            entry = {"run": run_name, "learning_rate": run["learning_rate"], "interior": run["lr_interior"],
                     "tried": run["per_rate"], "value": run["value"], "gap": run["gap"]}
        result[model] = entry
        print(f"{key} {model:<14} rate {entry['learning_rate']:<10g} interior {entry['interior']}  "
              + ", ".join(f"{t['learning_rate']:g}: {t['value']}" for t in entry["tried"]))
    outcome = {key: result}

# =============================================================================
# SECTION 7: Decisions "pretrain_recipe", "ft_recipe", "probe_recipe", "ft_aug" - one setting each
# What: per model, the base and its alternatives, one setting changed at a
#       time, each with its hold-out value and its gap:
#       pretrain_recipe: base = the bracket's selected rate (best-epoch
#         k-NN), alternatives S_alt_M_aug and S_alt_M_batch
#         (both always run; a missing result stops the
#         decision); the rule that favours the base (select_alternative
#         without gaps). The gap stored beside each value is the
#         reconstruction-error gap (hold-out minus clean training subset, at
#         the best k-NN epoch), which does not enter the rule. t4_done is
#         true when the batch alternative was measured;
#       ft_recipe, probe_recipe: base = the tuning run at its selected rate
#         ("value" and "gap" of the lr decision), alternatives
#         S_ftalt_D_<cell>_A or S_lpalt_<model>_A; a tie goes to the smaller
#         gap (select_alternative with gaps). The run of the chosen setting
#         is the half run of a 1% or 10% cell and of a probe. A
#         pretraining alternative that is incomplete (Section 2) has its
#         value taken as missing, so select_alternative never picks it, and
#         is printed as diverged;
#       ft_aug: the 100% cells' half runs listed in V2_FT half_augmentations,
#         light (the base) and strong; a tie goes to the smaller gap; the
#         chosen run is the half run; "not_run" names a half run the list
#         leaves out (with ["light"] the choice is light). No t4_done here.
#       Stored: the chosen setting's weight decay, batch size, learning rate
#       and augmentation (read from that run's own config), the choice, and
#       per setting its run, value, gap and whether it was a candidate (a
#       value within ALTERNATIVE_MARGIN of the best usable one).
# Why:  among settings that tie on the hold-out, the one
#       that over-fits less is used, except for the two autoencoders, whose
#       selection metric has no clean-training counterpart. Reading the
#       chosen values from the run's config means the next stage uses
#       exactly what was measured.
# =============================================================================
elif args.decision in ("pretrain_recipe", "ft_recipe", "probe_recipe", "ft_aug"):
    # --- Step 1: the base and the alternatives of every model ----------------------------------
    plans = {}  # model -> {"base": run, alternative name: run}
    if args.decision == "pretrain_recipe":
        key = "pretrain_recipe"
        for model in ("dae", "ae"):
            plans[model] = {"base": f"{S}_bracket_{model}", "aug": f"{S}_alt_{model}_aug",
                            "batch": f"{S}_alt_{model}_batch"}
    elif args.decision == "ft_recipe":
        key = f"ft_recipe_{D}"
        for cell, start, fraction in cells[D]:
            plans[cell] = {"base": f"{S}_fttune_{D}_{cell}",
                           **{name: f"{S}_ftalt_{D}_{cell}_{name}" for name in recipe["V2_FT"]["alternatives"][fraction]}}
    elif args.decision == "probe_recipe":
        key = "probe_recipe"
        for model in probe_models:
            plans[model] = {"base": f"{S}_lptune_{model}",
                            **{name: f"{S}_lpalt_{model}_{name}" for name in recipe["V2_PROBE"]["alternatives"]}}
    else:
        if not half_augmentations_ok:
            print(half_augmentations_message)
            sys.exit(1)
        key = f"ft_aug_{D}"
        for cell, start, fraction in cells[D]:
            if fraction == 100:
                plans[cell] = {"base": f"{S}_fthalf_{D}_{cell}_light"}
                if "strong" in half_augmentations:
                    plans[cell]["strong"] = f"{S}_fthalf_{D}_{cell}_strong"
    missing = [run_name for runs in plans.values() for run_name in runs.values() if run_name not in measured]
    if missing:
        print(f"Stopped: results missing for {', '.join(missing)}. Nothing was written.")
        sys.exit(1)

    # --- Step 2: the rule, per model ---------------------------------------------------------------
    result = {}
    for model, runs in plans.items():
        settings = {}
        for name, run_name in runs.items():
            run = measured[run_name]
            if args.decision == "pretrain_recipe" and name == "base":
                entry = next(p for p in records[run_name]["summary"]["per_learning_rate"]
                             if p["learning_rate"] == run["learning_rate"])
                value = None if entry["diverged"] else entry["best_val_knn_top1"]
                gap = (None if entry.get("best_val_clean_mse") is None or entry.get("best_train_eval_clean_mse") is None
                       else entry["best_val_clean_mse"] - entry["best_train_eval_clean_mse"])
                settings[name] = {"run": run_name, "value": value, "gap": gap, "diverged": bool(entry["diverged"])}
            elif args.decision == "pretrain_recipe":
                # An incomplete alternative is never chosen: its value counts as missing.
                value = run["value"] if run["complete"] else None
                settings[name] = {"run": run_name, "value": value, "gap": run["best_recon_gap"],
                                  "diverged": not run["complete"]}
            else:
                settings[name] = {"run": run_name, "value": run["value"], "gap": run["gap"]}
        alternatives = {name: entry["value"] for name, entry in settings.items() if name != "base"}
        if args.decision == "pretrain_recipe":
            choice = select_alternative(settings["base"]["value"], alternatives, margin)
            usable = []
        else:
            choice = select_alternative(settings["base"]["value"], alternatives, margin, settings["base"]["gap"],
                                        {name: entry["gap"] for name, entry in settings.items() if name != "base"})
            usable = [entry["value"] for entry in settings.values()
                      if entry["value"] is not None and entry["gap"] is not None]
        for entry in settings.values():
            entry["candidate"] = (bool(usable) and entry["value"] is not None and entry["gap"] is not None
                                  and entry["value"] >= max(usable) - margin - 1e-9)
        chosen_run = settings[choice]["run"]
        chosen_config = records[chosen_run]["config"]
        decided = {"choice": choice, "run": chosen_run, "settings": settings,
                   "learning_rate": measured[chosen_run]["learning_rate"],
                   "weight_decay": chosen_config["WEIGHT_DECAY"], "batch_size": chosen_config["BATCH_SIZE"]}
        if args.decision == "pretrain_recipe":
            trial = decisions["search"][model]
            decided.update({"augment": chosen_config["AUGMENT"], "corruption": trial["corruption"],
                            "strength": trial["strength"], "patch_size": trial["patch_size"],
                            "t4_done": "batch" in settings})
        elif args.decision == "ft_aug":
            decided["augment_kind"] = chosen_config["AUGMENT_KIND"]
            decided["half_run"] = chosen_run
            decided["not_run"] = [name for name in ("light", "strong") if name not in half_augmentations]
        else:
            decided["augment_kind"] = chosen_config["AUGMENT_KIND"]
            decided["t4_done"] = "batch" in settings
            fraction = int(model.rsplit("_", 1)[1]) if args.decision == "ft_recipe" else None
            decided["half_run"] = None if fraction == 100 else chosen_run
        result[model] = decided
        print(f"{key} {model:<14} choice {choice:<7} " + " | ".join(
            f"{name} {'diverged' if entry.get('diverged') else entry['value']} "
            f"(gap {entry['gap']}{', candidate' if entry['candidate'] else ''})"
            for name, entry in settings.items()))
    outcome = {key: result}

# =============================================================================
# SECTION 7b: Decision "ft_half_lr" - the rate of the scratch 100% cell at half length
# What: only with --dataset tiny, and only when V2_HALF_LENGTH_LR lists
#       "sup" (otherwise it prints that and stores nothing). For the scratch
#       100% Tiny-ImageNet cell: three half-length rates. The middle one is
#       the cell's half run of the decided augmentation ("half_run" of
#       "ft_aug_tiny", at the decided rate); the two others are the two
#       rates of the one run S_fthalflr_tiny_scratch_100 (a quarter and four
#       times the decided rate), read from its per-rate records and named
#       low and high by their order around the middle rate. It takes the
#       best hold-out top-1; a tie goes to the smaller rate, and a rate that
#       diverged is never chosen and is stored with value None (the rule a
#       grid of train.py uses). Stored under ft_half_lr_tiny, per cell: the
#       chosen rate, every rate with its run and value, the chosen run
#       ("half_run": the middle run when the middle rate wins, otherwise the
#       two-rate run), which serves as the cell's half run (T3 and the full
#       run read it), and "interior": true only when the middle rate won.
#       A missing result, three diverged rates, or a two-rate run whose
#       selected rate is not the chosen low or high rate (a guard; with the
#       same tie rule in train.py it cannot happen) stop the decision before
#       anything is stored.
# Why:  the learning-rate check at half length: for the long runs T1 rests on a rate chosen at proxy
#       length; this checks the supervised row's rate at half length. T1
#       of that cell is then read from here: "interior, at half length" or
#       "edge, at half length"; no further rate is added, so the price is
#       fixed.
# =============================================================================
elif args.decision == "ft_half_lr":
    if D != "tiny":
        print("Stopped: the decision ft_half_lr has a Tiny-ImageNet form only. Nothing was written.")
        sys.exit(1)
    key = f"ft_half_lr_{D}"
    result = {}
    if not half_lr_sup:
        print(f"{key}: V2_HALF_LENGTH_LR does not list 'sup'; nothing to decide")
    else:
        for needed in (f"ft_recipe_{D}", f"ft_aug_{D}"):
            if needed not in decisions:
                print(f"Stopped: the decision ft_half_lr needs {needed!r}, which is not stored. Nothing was written.")
                sys.exit(1)
        for cell in [cell for cell, start, fraction in cells[D] if cell == "scratch_100"]:
            middle_run, pair_run = decisions[f"ft_aug_{D}"][cell]["half_run"], f"{S}_fthalflr_{D}_{cell}"
            missing = [run_name for run_name in (middle_run, pair_run) if run_name not in measured]
            if missing:
                print(f"Stopped: results missing for {', '.join(missing)}. Nothing was written.")
                sys.exit(1)
            middle_rate = measured[middle_run]["learning_rate"]
            rates = [{"name": "mid", "run": middle_run, "learning_rate": middle_rate,
                      "value": measured[middle_run]["value"]}]
            for entry in measured[pair_run]["per_rate"]:  # a diverged rate has value None here
                name = "low" if entry["learning_rate"] < middle_rate else "high"
                rates.append({"name": name, "run": pair_run, "learning_rate": entry["learning_rate"],
                              "value": entry["value"]})
            rates.sort(key=itemgetter("learning_rate"))
            best = None
            for entry in rates:  # smallest rate first, so a tie stays with the smaller rate
                if entry["value"] is not None and (best is None or entry["value"] > best["value"]):
                    best = entry
            if best is None:
                print(f"Stopped: every half-length rate of {cell} diverged. Nothing was written.")
                sys.exit(1)
            if best["name"] != "mid" and measured[pair_run]["learning_rate"] != best["learning_rate"]:
                print(f"Stopped: {pair_run} selected the rate {measured[pair_run]['learning_rate']:g}, but the "
                      f"chosen rate is {best['learning_rate']:g}. Nothing was written.")
                sys.exit(1)
            result[cell] = {"learning_rate": best["learning_rate"], "choice": best["name"], "half_run": best["run"],
                            "interior": best["name"] == "mid", "rates": rates}
            print(f"{key} {cell:<14} choice {best['name']} rate {best['learning_rate']:g} "
                  f"({'interior' if best['name'] == 'mid' else 'edge'}, at half length)  "
                  + ", ".join(f"{entry['learning_rate']:g}: {entry['value']}" for entry in rates))
        outcome = {key: result}

# =============================================================================
# SECTION 8: Decisions "pretrain_t3", "ft_t3", "probe_t3" - T3, and which models are doubled
# What: per model, g = best hold-out value of the full run minus that of
#       the half run; T3 is met when g is below max(ABS, REL x the full
#       run's value) (STANDARD_DOUBLING_MAX_GAIN_ABS and _REL). The half run
#       of an autoencoder is S_M_half; of a 1% or 10% cell and of a probe
#       the run of the chosen setting ("half_run" of the recipe decision);
#       of a 100% cell the chosen half run of "ft_aug_D" (with ft_half_lr, for the
#       scratch 100% Tiny-ImageNet cell, the half run of "ft_half_lr_tiny";
#       a missing key then stops the decision). In the reduced
#       CIFAR-100 procedure the few-label cells take their tuning run at the
#       selected rate as half run, and T3 is not applied to the 100% cells.
#       The models that fail are listed under to_double only when the
#       matching V2_..._EXTRA_DOUBLINGS setting is at least 1 (in the
#       reduced CIFAR-100 procedure the setting is
#       V2_FT_TRANSFER_EXTRA_DOUBLINGS, the CIFAR-100 doubles: a failing few-label cell
#       is doubled once, under the same ceiling): every failing probe; failing
#       pretraining runs and cells in a fixed order (DAE then AE;
#       100%, 10%, 1% cells, within a fraction scratch, dae, ae) while they
#       fit under V2_X1_CEILING_HOURS (doubles_within_ceiling), a double
#       priced at twice its full run's training time; the hours already
#       spent are the x1_hours of the _t3 keys stored before it (chain order
#       pretrain_t3, ft_t3_tiny, ft_t3_cifar). One that does not fit goes to
#       left_out. x1_hours is the priced total of the listed pretraining and
#       cell doubles (probe doubles are outside the ceiling and are not counted).
#       pretrain_t3 stops (exit code 1, nothing stored) when its half or full
#       run is incomplete (Section 2), naming the run, its last epoch and its
#       NUM_EPOCHS; pretrain_models does the same for the half, full and
#       double runs it reads.
# Why:  T3 carries the weight of the standard; doubling is the remedy
#       paid for in hours, and its ceiling gives the two pretraining runs,
#       whose encoders every later model starts from, first claim. The author
#       added on 2 December one doubling of the CIFAR-100 few-label cells that
#       fail T3; the 100% cells there have no half-length run, so
#       T3 stays "not applied" for them.
# =============================================================================
elif args.decision in ("pretrain_t3", "ft_t3", "probe_t3"):
    # --- Step 1: the pairs ---------------------------------------------------------------------
    pairs = {}  # model -> (half run, full run) or None when T3 is not applied
    if args.decision == "pretrain_t3":
        key, extra, counted = "pretrain_t3", recipe["V2_PRETRAIN_EXTRA_DOUBLINGS"], True
        spent_keys = []
        for model in ("dae", "ae"):
            pairs[model] = (f"{S}_{model}_half", f"{S}_{model}_full")
    elif args.decision == "ft_t3":
        key, extra, counted = f"ft_t3_{D}", recipe["V2_FT_EXTRA_DOUBLINGS"], True
        spent_keys = ["pretrain_t3"] + (["ft_t3_tiny"] if D == "cifar" else [])
        if D == "cifar" and reduced:
            extra = recipe["V2_FT_TRANSFER_EXTRA_DOUBLINGS"]  # the CIFAR-100 doubles: 1 = one doubling of a failing few-label cell
        half_lr = {}  # the learning-rate check at half length: cell -> stored entry of ft_half_lr_tiny
        if D == "tiny" and half_lr_sup:
            if "ft_half_lr_tiny" not in decisions:
                print("Stopped: V2_HALF_LENGTH_LR lists 'sup', but 'ft_half_lr_tiny' is not stored. Nothing was written.")
                sys.exit(1)
            half_lr = decisions["ft_half_lr_tiny"]
        order = {"scratch": 0, "dae": 1, "ae": 2}
        ordered = sorted((-fraction, order[start], cell) for cell, start, fraction in cells[D])
        for minus_fraction, position, cell in ordered:
            if D == "cifar" and reduced:
                pairs[cell] = None if minus_fraction == -100 else (f"{S}_fttune_{D}_{cell}", f"{S}_ft_{D}_{cell}")
            elif cell in half_lr:
                pairs[cell] = (half_lr[cell]["half_run"], f"{S}_ft_{D}_{cell}")
            elif minus_fraction == -100:
                pairs[cell] = (decisions[f"ft_aug_{D}"][cell]["half_run"], f"{S}_ft_{D}_{cell}")
            else:
                pairs[cell] = (decisions[f"ft_recipe_{D}"][cell]["half_run"], f"{S}_ft_{D}_{cell}")
    else:
        key, extra, counted = "probe_t3", recipe["V2_PROBE_EXTRA_DOUBLINGS"], False
        spent_keys = []
        for model in probe_models:
            pairs[model] = (decisions["probe_recipe"][model]["half_run"], f"{S}_lp_{model}")
    missing = [name for pair in pairs.values() if pair is not None for name in pair if name not in measured]
    if missing:
        print(f"Stopped: results missing for {', '.join(missing)}. Nothing was written.")
        sys.exit(1)
    if args.decision == "pretrain_t3":
        incomplete = [f"{name} (last epoch {measured[name]['final_epoch']} of {measured[name]['num_epochs']}"
                      + ("" if measured[name]["last_loss_finite"] else "; the loss of the last epoch was not finite")
                      + ")"
                      for pair in pairs.values() for name in pair if not measured[name]["complete"]]
        if incomplete:
            print(f"Stopped: incomplete pretraining runs (the loss was not finite): {', '.join(incomplete)}. "
                  "Nothing was written.")
            sys.exit(1)

    # --- Step 2: g, the threshold and the doubles ------------------------------------------------
    models, failing, hours = {}, [], []
    for model, pair in pairs.items():
        if pair is None:
            models[model] = {"applied": False, "reason": "no half-length run (reduced CIFAR-100 procedure)"}
            continue
        half_value, full_value = measured[pair[0]]["value"], measured[pair[1]]["value"]
        g = None if half_value is None or full_value is None else full_value - half_value
        threshold = None if full_value is None else max(threshold_abs, threshold_rel * full_value)
        met = g is not None and g < threshold
        models[model] = {"applied": True, "half_run": pair[0], "full_run": pair[1], "half_value": half_value,
                         "full_value": full_value, "g": g, "threshold": threshold, "met": met,
                         "double_hours": measured[pair[1]]["double_hours"]}
        if not met:
            failing.append(model)
            hours.append(measured[pair[1]]["double_hours"] or 0.0)
    spent = sum(decisions.get(name, {}).get("x1_hours", 0.0) for name in spent_keys)
    to_double = []
    if extra >= 1:
        to_double = (doubles_within_ceiling(failing, hours, spent, recipe["V2_X1_CEILING_HOURS"]) if counted
                     else list(failing))
    left_out = [model for model in failing if extra >= 1 and model not in to_double]
    x1_hours = sum(h for model, h in zip(failing, hours) if model in to_double) if counted else 0.0
    for model, entry in models.items():
        if entry["applied"]:
            print(f"{key} {model:<14} half {entry['half_value']} full {entry['full_value']} g {entry['g']} "
                  f"threshold {entry['threshold']} met {entry['met']}")
        else:
            print(f"{key} {model:<14} not applied ({entry['reason']})")
    print(f"{key}: to_double {to_double}, left_out {left_out}, x1_hours {x1_hours:.2f} (spent before {spent:.2f})")
    outcome = {key: {"models": models, "to_double": to_double, "left_out": left_out, "x1_hours": x1_hours,
                     "spent_before": spent}}

# =============================================================================
# SECTION 9: Decisions "pretrain_models", "ft_models", "probe_models" - the reported models
# What: per model, the reported run is the longest run of its settings: the
#       double when the _t3 key listed it, otherwise the full run. Stored:
#       the reported run, its config file, its weight files (as the results
#       file names them, for the freeze), the file the next stages read
#       (encoder_file or classifier_file, relative to OUTPUT_ROOT), the
#       learning rate, the best epoch, the hold-out value and the
#       clean-training value at that epoch with their gap (for the
#       autoencoders the clean-input errors and their gap), and the checks:
#       T1 (interior, and the length it was established at: "proxy" for the
#       autoencoders and the 100% cells, "half" otherwise; with ft_half_lr the
#       scratch 100% Tiny-ImageNet cell takes "interior" from ft_half_lr_tiny
#       and the length "half"), T2 (late_rise
#       over the last STANDARD_FLAT_WINDOW of the reported run, met when
#       below STANDARD_FLAT_MAX_RISE), T3 on the last pair (full and double
#       when a double exists; "not applied" where the procedure says so; left_out
#       when the ceiling of the doubles left the model out) and T4 (done, or not
#       applied for the reduced CIFAR-100 cells). pretrain_models also
#       stores shorter_run and shorter_encoder_path: the shorter run of the
#       last pair and its encoder file (relative to OUTPUT_ROOT), with its
#       best k-NN value, for stage pretrain_gain. A run that is
#       not complete stops the decision with its name; when the loss of its
#       last epoch is missing or not finite the message says so. On a set
#       with BN_RECALIBRATE the probe rows come from frozen_rows, so
#       random_raw (the untrained encoder with its stored statistics) is a
#       reported probe model next to random.
#       The second doubling of the DAE: an autoencoder that V2_PRETRAIN_SECOND_DOUBLE lists
#       and "pretrain_t3": to_double lists is doubled twice. Its reported run
#       is S_M_double2 whatever its value; T3 is read on the pair
#       [S_M_double, S_M_double2] and carries "doubled_twice": true; the
#       entry also stores "doubled_twice" and "lengths" (half, full, double,
#       double2: run, epochs, best value, best epoch, final value, and g,
#       threshold and met against the run before); the shorter run is the
#       double. A missing or incomplete S_M_double2 or S_M_double stops the
#       decision with its name and nothing is stored. A last pair that
#       fails T3 prints "T3 not met: lower bound". Every other entry is
#       built in the usual way.
#       The rule for a shorter run, for ft_models and probe_models only
#       (pretrain_models is not touched). A doubled model is reported at its
#       full run when the full run is higher than the double by at least
#       SHORTER_RUN_MARGIN (always written A >= B + margin - 1e-9), else at
#       the double; its T3 is always read on [full run, double]. A model that
#       was not doubled and whose half-length run was higher than its full
#       run by the margin (shorter_run_candidate, on the stored _t3 entry)
#       needs the rerun <full run>_short: a missing result joins "results
#       missing for", a rerun at another learning rate than the full run's
#       stops the decision, and the rerun is reported when it is itself
#       higher than the full run by the margin, with T3 on [rerun, full
#       run]; otherwise the full run stays. A probe that asks for a rerun
#       stops the decision: no stage writes probe reruns. Such models get
#       the field "R3" after every other field (margin, the longest and the
#       shorter run with their epochs and values, the tuning run and its
#       value, rerun_failed, switched), and one printed line more. A run in
#       V2_FAILED_RUNS: a listed double leaves its cell at the full run with
#       the stored T3 of the _t3 key and "double_failed": true; a listed
#       rerun leaves the full run reported, with "R3" rerun_failed true; a
#       listed run that has a result stops the decision. An entry without
#       "R3" is stored with the usual fields only.
# Why:  "the reported model is always the longest run of its settings, at
#       its best hold-out epoch"; the standard table is built
#       from these keys. A stored key is never replaced in a real run, so
#       storing the 60-epoch DAE while the second doubling is listed would
#       fix the wrong encoder for every later stage: the decision stops
#       instead of falling back. The rule for a shorter run, added by the author on
#       2 December, is the one exception: a shorter run of the same settings that is
#       clearly higher on the hold-out is the better model, and only a run
#       whose weights were kept can be reported, hence the rerun; its own
#       value decides, so a tuning value that does not repeat changes
#       nothing. The outcome of a failed run is fixed in advance, so that
#       no code changes after the freeze.
# =============================================================================
elif args.decision in ("pretrain_models", "ft_models", "probe_models"):
    # --- Step 1: the runs of every model --------------------------------------------------------
    plans = {}  # model -> {"pair": (half, full), "doubled", "t3": stored _t3 entry, "t1": lr entry, ...}
    if args.decision == "pretrain_models":
        key, t3, lr, recipe_key = "pretrain_models", decisions["pretrain_t3"], decisions["pretrain_lr"], "pretrain_recipe"
        for model in ("dae", "ae"):
            plans[model] = {"full": f"{S}_{model}_full", "double": f"{S}_{model}_double", "length": "proxy",
                            "double2": f"{S}_{model}_double2"}
    elif args.decision == "ft_models":
        key, t3, lr = f"ft_models_{D}", decisions[f"ft_t3_{D}"], decisions[f"ft_lr_{D}"]
        recipe_key = None if D == "cifar" and reduced else f"ft_recipe_{D}"
        if D == "tiny" and half_lr_sup and "ft_half_lr_tiny" not in decisions:
            print("Stopped: V2_HALF_LENGTH_LR lists 'sup', but 'ft_half_lr_tiny' is not stored. Nothing was written.")
            sys.exit(1)
        for cell, start, fraction in cells[D]:
            plans[cell] = {"full": f"{S}_ft_{D}_{cell}", "double": f"{S}_ft_{D}_{cell}_double",
                           "length": "proxy" if fraction == 100 else "half", "fraction": fraction, "start": start}
    else:
        key, t3, lr, recipe_key = "probe_models", decisions["probe_t3"], decisions["probe_lr"], "probe_recipe"
        for model in probe_models:
            plans[model] = {"full": f"{S}_lp_{model}", "double": f"{S}_lp_{model}_double", "length": "half"}
    for model, plan in plans.items():
        plan["doubled"] = model in t3["to_double"]
        plan["doubled_twice"] = "double2" in plan and plan["doubled"] and model in second_double
        plan["reported"] = plan["double2"] if plan["doubled_twice"] else plan["double"] if plan["doubled"] else plan["full"]
    # For cells and probes (pretrain_models is not touched): a double listed in V2_FAILED_RUNS leaves its cell at
    # the full run; a model that was not doubled may ask the rule for a shorter run for a rerun of its half-length run.
    shorter_margin, failed_runs = recipe["SHORTER_RUN_MARGIN"], recipe["V2_FAILED_RUNS"]
    for model, plan in plans.items():
        plan.update({"double_failed": False, "rerun": None, "tuning_run": None, "rerun_failed": False})
        if args.decision == "pretrain_models":
            continue
        if plan["doubled"] and plan["double"] in failed_runs:
            plan["double_failed"], plan["reported"] = True, plan["full"]
        elif not plan["doubled"]:
            tuning_run = shorter_run_candidate(t3["models"][model], False, shorter_margin)
            if tuning_run is not None and args.decision == "probe_models":
                print(f"Stopped: the rule for a shorter run asks for a rerun of {tuning_run} for the probe {model}, and no "
                      "stage writes one. Nothing was written.")
                sys.exit(1)
            if tuning_run is not None:
                plan.update({"rerun": plan["full"] + "_short", "tuning_run": tuning_run,
                             "rerun_failed": plan["full"] + "_short" in failed_runs})
    listed = [name for plan in plans.values() for name, failed in ((plan["double"], plan["double_failed"]),
                                                                   (plan["rerun"], plan["rerun_failed"]))
              if failed and name in records]
    if listed:
        print(f"Stopped: {listed[0]} is listed in V2_FAILED_RUNS but has a result. Nothing was written.")
        sys.exit(1)
    missing = [plan["reported"] for plan in plans.values() if plan["reported"] not in measured]
    missing += [plan["full"] for plan in plans.values() if plan["doubled"] and plan["full"] not in measured]
    missing += [plan["double"] for plan in plans.values() if plan["doubled_twice"] and plan["double"] not in measured]
    missing += [plan["rerun"] for plan in plans.values()
                if plan["rerun"] is not None and not plan["rerun_failed"] and plan["rerun"] not in measured]
    if missing:
        print(f"Stopped: results missing for {', '.join(missing)}. Nothing was written.")
        sys.exit(1)
    # The rule for a shorter run: which run is reported.  "A is higher than B by the margin" is always A >= B + margin - 1e-9.
    higher = lambda a, b: a is not None and b is not None and a >= b + shorter_margin - 1e-9
    for model, plan in plans.items():
        plan["switched"] = False
        if args.decision == "pretrain_models":
            continue
        if plan["doubled"] and not plan["double_failed"]:
            plan["switched"] = higher(measured[plan["full"]]["value"], measured[plan["double"]]["value"])
            plan["reported"] = plan["full"] if plan["switched"] else plan["double"]
        elif plan["rerun"] is not None and not plan["rerun_failed"]:
            rerun_rate, cell_rate = measured[plan["rerun"]]["learning_rate"], measured[plan["full"]]["learning_rate"]
            if rerun_rate != cell_rate:
                print(f"Stopped: {plan['rerun']} ran at learning rate {rerun_rate}, but the cell uses {cell_rate}. "
                      "Nothing was written.")
                sys.exit(1)
            plan["switched"] = higher(measured[plan["rerun"]]["value"], measured[plan["full"]]["value"])
            plan["reported"] = plan["rerun"] if plan["switched"] else plan["full"]
    if args.decision == "pretrain_models":
        read = [name for model, plan in plans.items()
                for name in (f"{S}_{model}_half", plan["full"], plan["double"], plan["reported"])
                if name in measured and (name != plan["double"] or plan["doubled"])]
        incomplete = [f"{name} (last epoch {measured[name]['final_epoch']} of {measured[name]['num_epochs']}"
                      + ("" if measured[name]["last_loss_finite"] else "; the loss of the last epoch was not finite")
                      + ")"
                      for name in sorted(set(read)) if not measured[name]["complete"]]
        if incomplete:
            print(f"Stopped: incomplete pretraining runs (the loss was not finite): {', '.join(incomplete)}. "
                  "Nothing was written.")
            sys.exit(1)

    # --- Step 2: the stored entry of every model ------------------------------------------------
    result = {}
    for model, plan in plans.items():
        reported = measured[plan["reported"]]
        stored = t3["models"][model]
        if plan["doubled_twice"]:
            # The second doubling: the four lengths, each with T3's formula against the length before; T3 is the last row.
            lengths, previous = [], None
            for name in (f"{S}_{model}_half", plan["full"], plan["double"], plan["double2"]):
                run = measured[name]
                row = {"run": name, "epochs": run["num_epochs"], "value": run["value"], "best_epoch": run["best_epoch"],
                       "final_value": run["final_value"], "g": None, "threshold": None, "met": None}
                if previous is not None:
                    longer, shorter = run["value"], previous["value"]
                    row["g"] = None if longer is None or shorter is None else longer - shorter
                    row["threshold"] = None if longer is None else max(threshold_abs, threshold_rel * longer)
                    row["met"] = row["g"] is not None and row["g"] < row["threshold"]
                lengths.append(row)
                previous = run
            check_3 = {"applied": True, "pair": [plan["double"], plan["double2"]], "g": lengths[-1]["g"],
                       "threshold": lengths[-1]["threshold"], "met": lengths[-1]["met"], "left_out": False,
                       "doubled_twice": True}
        elif plan["double_failed"]:
            check_3 = {"applied": True, "pair": [stored["half_run"], stored["full_run"]], "g": stored["g"],
                       "threshold": stored["threshold"], "met": stored["met"], "left_out": False, "double_failed": True}
        elif plan["doubled"]:
            # T3 is read on [full run, double] with the double's value as the longer one, also when the rule for a
            # shorter run reports the full run (for pretrain_models the double is always the reported run: the same number).
            longer, shorter = measured[plan["double"]]["value"], measured[plan["full"]]["value"]
            g = None if longer is None or shorter is None else longer - shorter
            threshold = None if longer is None else max(threshold_abs, threshold_rel * longer)
            check_3 = {"applied": True, "pair": [plan["full"], plan["double"]], "g": g, "threshold": threshold,
                       "met": g is not None and g < threshold, "left_out": False}
        elif plan["switched"]:
            # The rule for a shorter run: a cell reported at its rerun; T3 on the two lengths, the full run the longer.
            longer, shorter = measured[plan["full"]]["value"], reported["value"]
            g = longer - shorter
            threshold = max(threshold_abs, threshold_rel * longer)
            check_3 = {"applied": True, "pair": [plan["rerun"], plan["full"]], "g": g, "threshold": threshold,
                       "met": g < threshold, "left_out": False}
        elif stored["applied"]:
            check_3 = {"applied": True, "pair": [stored["half_run"], stored["full_run"]], "g": stored["g"],
                       "threshold": stored["threshold"], "met": stored["met"], "left_out": model in t3["left_out"]}
        else:
            check_3 = {"applied": False, "reason": stored["reason"]}
        check_1 = {"interior": lr[model]["interior"], "length": plan["length"]}
        if args.decision == "ft_models" and D == "tiny" and half_lr_sup and model in decisions["ft_half_lr_tiny"]:
            check_1 = {"interior": decisions["ft_half_lr_tiny"][model]["interior"], "length": "half"}
        rise = late_rise(reported["rows"], "val_knn_top1" if args.decision == "pretrain_models" else "val_top1",
                         recipe["STANDARD_FLAT_WINDOW"],
                         None if args.decision == "pretrain_models" else reported["learning_rate"])
        if recipe_key is None:
            check_4 = {"applied": False, "reason": "batch size inherited (reduced CIFAR-100 procedure)"}
        else:
            check_4 = {"applied": True, "done": decisions[recipe_key][model]["t4_done"]}
        entry = {
            "run": plan["reported"], "doubled": plan["doubled"], "config_file": records[plan["reported"]]["config_file"],
            "weight_files": reported["weight_files"], "learning_rate": reported["learning_rate"],
            "best_epoch": reported["best_epoch"], "value": reported["value"],
            "T1": check_1,
            "T2": {"rise": rise, "met": rise is not None and rise < recipe["STANDARD_FLAT_MAX_RISE"]},
            "T3": check_3, "T4": check_4,
        }
        if args.decision == "pretrain_models":
            shorter_run = check_3["pair"][0]
            shorter_path = measured[shorter_run]["encoder_path"]
            entry.update({
                "encoder_file": (None if reported["encoder_path"] is None
                                 else os.path.relpath(reported["encoder_path"], output_root)),
                "val_clean_mse": reported["val_clean_mse"], "train_clean_mse": reported["train_clean_mse"],
                "recon_gap": (None if reported["val_clean_mse"] is None or reported["train_clean_mse"] is None
                              else reported["val_clean_mse"] - reported["train_clean_mse"]),
                "shorter_run": shorter_run,
                "shorter_encoder_path": None if shorter_path is None else os.path.relpath(shorter_path, output_root),
                "shorter_value": measured[shorter_run]["value"],
                "shorter_weight_files": measured[shorter_run]["weight_files"],
            })
            if plan["doubled_twice"]:
                entry.update({"doubled_twice": True, "lengths": lengths})
        else:
            entry.update({"classifier_file": f"classifiers/{plan['reported']}.pt",
                          "train_eval_top1": reported["train_eval_top1"], "gap": reported["gap"]})
            if args.decision == "ft_models":
                entry["label_fraction"] = plan["fraction"]
                if plan["start"] == "scratch" and plan["fraction"] == 100 and reported["encoder_path"] is not None:
                    entry["encoder_file"] = os.path.relpath(reported["encoder_path"], output_root)
            # The rule for a shorter run: the field "R3", only for a doubled model reported at its full run and for a
            # model that asked for a rerun; every other entry is stored with the usual fields only.
            if (plan["doubled"] and plan["switched"]) or plan["rerun"] is not None:
                longest = plan["double"] if plan["doubled"] else plan["full"]
                shorter = plan["full"] if plan["doubled"] else plan["rerun"]
                shorter_done = shorter in measured
                entry["R3"] = {
                    "margin": shorter_margin,
                    "longest_run": longest, "longest_epochs": records[longest]["config"]["NUM_EPOCHS"],
                    "longest_value": measured[longest]["value"],
                    "shorter_run": shorter,
                    "shorter_epochs": records[shorter]["config"]["NUM_EPOCHS"] if shorter_done else None,
                    "shorter_value": measured[shorter]["value"] if shorter_done else None,
                    "tuning_run": plan["tuning_run"],
                    "tuning_value": None if plan["tuning_run"] is None else stored["half_value"],
                    "rerun_failed": plan["rerun_failed"], "switched": plan["switched"],
                }
        result[model] = entry
        print(f"{key} {model:<14} {plan['reported']:<34} value {entry['value']} T1 {entry['T1']['interior']} "
              f"T2 {entry['T2']['met']} T3 {check_3.get('met', 'not applied')}")
        for row in entry.get("lengths", []):
            print(f"{key} {model:<14}   {row['run']:<22} {row['epochs']:>4} epochs  best {row['value']}  "
                  f"g {row['g']}  threshold {row['threshold']}")
        if check_3.get("doubled_twice") and not check_3["met"]:
            print(f"{key} {model}: T3 not met: lower bound (doubled twice; nothing is doubled again without the "
                  "user's word)")
        if "R3" in entry:
            r3 = entry["R3"]
            shown = lambda value: "-" if value is None else f"{value:.2f}"
            print(f"{key} {model}: R3 longest {r3['longest_run']} {shown(r3['longest_value'])} | shorter "
                  f"{r3['shorter_run']} {shown(r3['shorter_value'])} | tuning run {shown(r3['tuning_value'])} | "
                  + ("reported at the shorter run" if r3["switched"] else "the longest run stays"))
    outcome = {key: result}

# =============================================================================
# SECTION 10: Decision "standard" - the standard table, over-fitting, pretrain_gain, severities
# What: Step 1 builds the standard table from the _models keys: per
#       trained model its reported value, T1 to T4 and the verdict ("met"
#       when T1 and T2 hold, T3 holds or is not applied, and T4 was done or
#       is not applied; the row lists under "not_applied" each check that
#       left the verdict to the others, and a count line names the models
#       that meet the standard with such a check), and the over-fitting table (classifiers:
#       clean-training and hold-out top-1 and their gap; autoencoders: the
#       two clean-input errors). Step 2 records pretrain_gain: per
#       autoencoder row that V2_ROWS lists for a dataset, the reported
#       encoder's hold-out value, the shorter run's encoder's value and their
#       difference d for k-NN and the linear probe (k-NN on Tiny-ImageNet:
#       the two monitors' best values of pretrain_models; the probes: the
#       reported probe of probe_models against S_gain_lp_D_M; k-NN on
#       CIFAR-100: S_knn_cifar_M against S_gain_knn_cifar_M, headline vote);
#       a missing result stops the decision and names the run. Step 3 reads
#       the severity check from S_severity_pilot's own results file: the
#       severities it used and, per unseen family, pass when the relative
#       accuracy is below 0.9 at the strongest severity (the last listed)
#       and above 0.3 at the weakest (the first listed); the same for
#       S_severity_pilot_b when its result exists. The order written in
#       config.py is taken as the order of strength, weakest first; the
#       numbers may rise or fall, and the decision stops only when a family's
#       list does neither strictly throughout. A model doubled twice
#       (the second doubling of the DAE) keeps its stored T3, with "doubled_twice", in its row;
#       its printed line ends with " (T3 not met: lower bound)" when the last
#       pair fails. A model with the field "R3" (the rule for a shorter run) carries
#       it in its row, after not_applied; nothing else of the row changes.
# Why:  a person reads all of it before the freeze. pretrain_gain is
#       evidence only: no rule reads it. The severity criterion is fixed in
#       advance. Called again after a second severity pilot, the stored keys
#       come out the same and severity_pilot_b is added. The lower-bound
#       mark says that the reported DAE may still be held back by training
#       after its second doubling; the g of its last
#       pair is then a lower bound.
# =============================================================================
elif args.decision == "standard":
    needed_keys = ["pretrain_models", "ft_models_tiny", "ft_models_cifar", "probe_models"]
    missing = [name for name in needed_keys if name not in decisions]
    if missing:
        print(f"Stopped: the decisions {', '.join(missing)} are not stored. Nothing was written.")
        sys.exit(1)

    # --- Step 1: the table and over-fitting -------------------------------------------------------
    table, overfit = [], []
    sources = [("pretrain", "pretrain_models"), ("cell tiny", "ft_models_tiny"), ("cell cifar", "ft_models_cifar"),
               ("probe", "probe_models")]
    for kind, source in sources:
        for model, entry in decisions[source].items():
            check_3, check_4 = entry["T3"], entry["T4"]
            verdict = (entry["T1"]["interior"] and entry["T2"]["met"]
                       and (not check_3["applied"] or check_3["met"]) and (not check_4["applied"] or check_4["done"]))
            not_applied = []  # the checks that left the verdict to the others
            if not check_3["applied"]:
                not_applied.append("T3 not applied")
            if not check_4["applied"]:
                not_applied.append("T4 not applied")
            elif not check_4["done"]:
                not_applied.append("T4 not done")
            table.append({"kind": kind, "model": model, "run": entry["run"], "value": entry["value"],
                          "learning_rate": entry["learning_rate"], "T1": entry["T1"], "T2": entry["T2"],
                          "T3": check_3, "T4": check_4, "met": verdict, "not_applied": not_applied})
            if "R3" in entry:
                table[-1]["R3"] = entry["R3"]  # a model under the rule for a shorter run carries the field in its row
            if kind == "pretrain":
                overfit.append({"kind": kind, "model": model, "train_clean_mse": entry["train_clean_mse"],
                                "val_clean_mse": entry["val_clean_mse"], "gap": entry["recon_gap"]})
            else:
                overfit.append({"kind": kind, "model": model, "train_eval_top1": entry["train_eval_top1"],
                                "val_top1": entry["value"], "gap": entry["gap"]})
            print(f"standard {kind:<10} {model:<14} value {entry['value']} T1 {entry['T1']['interior']} "
                  f"({entry['T1']['length']}) T2 {entry['T2']['met']} T3 {check_3.get('met', 'not applied')} "
                  f"T4 {check_4.get('done', 'not applied')} -> {'met' if verdict else 'not met'}"
                  + (" (T3 not met: lower bound)" if check_3.get("doubled_twice") and not check_3["met"] else ""))

    # --- Step 2: what doubling the pretraining added ---------------------------------------------------
    gain, missing = {}, []
    for model in ("ae", "dae"):
        for dataset in ("tiny", "cifar"):
            if model not in recipe["V2_ROWS"][dataset]:
                continue
            pretrained = decisions["pretrain_models"][model]
            measures = {"linear_probe": (decisions["probe_models"][f"{dataset}_{model}"]["value"],
                                         f"{S}_gain_lp_{dataset}_{model}", "value")}
            if dataset == "tiny":
                measures["knn"] = (pretrained["value"], None, pretrained["shorter_value"])
            else:
                knn_run = f"{S}_knn_cifar_{model}"
                if knn_run not in records:
                    missing.append(knn_run)
                    continue
                measures["knn"] = (records[knn_run]["summary"][headline_key], f"{S}_gain_knn_cifar_{model}", "knn")
            for measure, (reported_value, gain_run, read) in measures.items():
                if gain_run is not None and gain_run not in records:
                    missing.append(gain_run)
                    continue
                if gain_run is None:
                    shorter_value = read
                elif read == "knn":
                    shorter_value = records[gain_run]["summary"][headline_key]
                else:
                    shorter_value = measured[gain_run]["value"]
                d = None if reported_value is None or shorter_value is None else reported_value - shorter_value
                gain.setdefault(model, {}).setdefault(dataset, {})[measure] = {
                    "reported": reported_value, "shorter": shorter_value, "d": d,
                    "shorter_run": pretrained["shorter_run"]}
                print(f"pretrain_gain {model} {dataset} {measure:<12} reported {reported_value} shorter {shorter_value} d {d}")
    if missing:
        print(f"Stopped: results missing for {', '.join(missing)}. Nothing was written.")
        sys.exit(1)

    # --- Step 3: the severity check ------------------------------------------------------------------
    severity_keys = {}
    for suffix in ("", "_b"):
        run_name = f"{S}_severity_pilot{suffix}"
        if run_name not in records:
            if suffix == "":
                print(f"Stopped: results missing for {run_name}. Nothing was written.")
                sys.exit(1)
            continue
        used = records[run_name]["config"]["ROBUSTNESS_SEVERITIES"]
        conditions = records[run_name]["summary"]["conditions"]
        # The order written in config.py is the order of strength, weakest first; the numbers of a family
        # may rise (gaussian_blur) or fall (contrast, jpeg, pixelate), but must do so strictly throughout.
        unordered = []
        for family, severities in used.items():
            neighbours = list(zip(severities, severities[1:]))
            rising = all(a < b for a, b in neighbours)
            falling = all(a > b for a, b in neighbours)
            if not (rising or falling):
                unordered.append(family)
        if unordered:
            print(f"Stopped: the severities of {', '.join(unordered)} in {run_name} neither rise nor fall "
                  "throughout, so their order of strength is unclear. Nothing was written.")
            sys.exit(1)
        families = {}
        for family, severities in used.items():
            relative = {c["severity"]: c["relative_top1"] for c in conditions
                        if c["kind"] == "unseen" and c["family"] == family}
            weakest, strongest = relative.get(severities[0]), relative.get(severities[-1])
            families[family] = {"weakest": weakest, "strongest": strongest,
                                "pass": weakest is not None and strongest is not None and strongest < 0.9 and weakest > 0.3}
            print(f"severity_pilot{suffix} {family:<14} weakest {weakest} strongest {strongest} "
                  f"pass {families[family]['pass']}")
        severity_keys[f"severity_pilot{suffix}"] = {"run": run_name, "severities": used, "families": families,
                                                    "all_pass": all(f["pass"] for f in families.values())}
    met_count = sum(row["met"] for row in table)
    leaning = [f"{row['kind']} {row['model']} ({', '.join(row['not_applied'])})" for row in table
               if row["met"] and row["not_applied"]]
    print(f"standard: {met_count} of {len(table)} models meet the standard")
    print(f"standard: {len(leaning)} of the {met_count} that meet it have a check not applied or not done"
          + (": " + "; ".join(leaning) if leaning else ""))
    outcome = {"standard": {"table": table, "overfit": overfit}, "pretrain_gain": gain, **severity_keys}

# =============================================================================
# SECTION 11: Decision "freeze" - the freeze file
# What: checks that every key the test stage and the report need is stored
#       (the set's tuning, recipe, _t3 and _models keys, standard,
#       pretrain_gain, severity_pilot, and ft_half_lr_tiny when it ran) and that every weight file they name
#       exists (the reported encoders and classifiers, the supervised
#       encoders, the shorter runs' encoders of pretrain_models, and the
#       set's untrained encoder), then writes <S>_freeze.json: the time,
#       the SHA-256 of the decision file, of config.py and of every weight
#       file. It also needs the result of every config in the set's folders
#       knn, layer_check and severity_pilot; a missing one is
#       named as "<run name> (result)". It refuses (exit code 1) when the freeze file exists or a test
#       result of the set exists; with --smoke it replaces the toy freeze
#       file and ignores toy test results left by an earlier quick check.
# Why:  after the freeze nothing that a test number depends on can change
#       unseen: make_tables_v2.py compares these sums and the start time of
#       every test run with this file.
# =============================================================================
elif args.decision == "freeze":
    freeze_path = os.path.join(decisions_dir, f"{S}_freeze.json")
    needed_keys = ["search", "pretrain_lr", "pretrain_recipe", "pretrain_t3", "pretrain_models", "probe_lr",
                   "probe_recipe", "probe_t3", "probe_models", "standard", "pretrain_gain", "severity_pilot"]
    for dataset in ("tiny", "cifar"):
        needed_keys += [f"ft_lr_{dataset}", f"ft_t3_{dataset}", f"ft_models_{dataset}"]
        if dataset == "tiny" or not reduced:
            needed_keys += [f"ft_recipe_{dataset}", f"ft_aug_{dataset}"]
    if half_lr_sup:
        needed_keys.append("ft_half_lr_tiny")
    missing = [name for name in needed_keys if name not in decisions]
    test_results = glob.glob(os.path.join(results_dir, "v2_test_*", f"{S}_*.json"))
    weight_files = []
    for name in ("pretrain_models", "ft_models_tiny", "ft_models_cifar", "probe_models"):
        for entry in decisions.get(name, {}).values():
            weight_files += entry["weight_files"] + entry.get("shorter_weight_files", [])
    if f"{S}_random_init" in records:
        summary = records[f"{S}_random_init"]["summary"]
        weight_files += [path for path in (summary["encoder_path"], summary.get("encoder_rawbn_path")) if path]
    else:
        missing.append(f"{S}_random_init (result)")
    # Every frozen evaluation written for the set must have its result.
    for folder in ("knn", "layer_check", "severity_pilot"):
        for config_file in sorted(glob.glob(os.path.join(config_root, S, folder, "*.yaml"))):
            run_name = os.path.splitext(os.path.basename(config_file))[0]
            if run_name not in records:
                missing.append(f"{run_name} (result)")
    weight_files = sorted(set(weight_files))
    missing += [path for path in weight_files if not os.path.exists(path)]
    if missing:
        print(f"Stopped: missing for the freeze: {', '.join(missing)}. Nothing was written.")
        sys.exit(1)
    if not args.smoke and os.path.exists(freeze_path):
        print(f"Stopped: {freeze_path} exists; a set is frozen once. Nothing was written.")
        sys.exit(1)
    if not args.smoke and test_results:
        print(f"Stopped: test results of {S} exist already ({len(test_results)} files). Nothing was written.")
        sys.exit(1)
    sums = {}
    for path in [set_path, "config.py"] + weight_files:
        digest = hashlib.sha256()
        with open(path, "rb") as f:
            block = f.read(1 << 20)
            while block:
                digest.update(block)
                block = f.read(1 << 20)
        sums[path] = digest.hexdigest()
    freeze = {"set": S, "frozen_at": time.strftime("%Y-%m-%d %H:%M:%S"), "decision_file": set_path,
              "decision_sha256": sums[set_path], "config_sha256": sums["config.py"],
              "weight_files": {path: sums[path] for path in weight_files}}
    os.makedirs(decisions_dir, exist_ok=True)
    with open(freeze_path + ".tmp", "w") as f:
        json.dump(freeze, f, indent=1)
    os.replace(freeze_path + ".tmp", freeze_path)
    print(f"Frozen {S} at {freeze['frozen_at']}: {len(weight_files)} weight files; written {freeze_path}")

# =============================================================================
# SECTION 12: Decision "budget" - the hours, projected from measured speeds
# What: prints a table and stores nothing. Step 1 takes the seconds per
#       epoch of the timing runs (pilots.json: timing). A kind of run that
#       was timed on A only (batch 64 at 10%, batch 32 at 1%, the strong
#       augmentation) is, for B, A's value times B's measured slowdown
#       (tm_b_sup / tm_a_sup). CIFAR-100 runs are scaled from the
#       Tiny-ImageNet run of the same fraction by the number of training
#       images. Before the key "variant" exists it projects three
#       options: A; B with epochs cut to A's wall-clock time (the measured
#       ratios); B at A's epoch counts. Afterwards only the final variant,
#       and the seconds per epoch of a kind come from the most recent
#       finished run of that kind in the set when one exists. Step 2 lists
#       every planned run with its minutes,
#       n_lr x epochs x seconds / 60 + 0.25 (epochs from V2_EPOCHS through
#       scale_epochs); probes, k-NN, layer, severity and test runs, which
#       train on cached features or not at all, take fixed minutes per kind
#       (the dictionary fixed, times B's slowdown on B). A 100% cell gets the
#       half runs listed in V2_FT half_augmentations (an unknown list stops budget
#       with exit code 1). Cut 4 is one sixth of the epochs of every half
#       run and of the full run of each 100% Tiny-ImageNet cell; cut 5 the
#       strong half runs of those cells (0 when "strong" is not listed).
#       Step 3 prints the totals, the
#       extended items and the cuts: before "variant" exists the pilots'
#       numbers per variant and the three projections; afterwards the hours
#       used since the start of the tuning chain (the set's finished runs),
#       the hours that remain, the extended items the settings switch on
#       (the doubles at their ceiling, or their worst case without one) and the cuts that
#       are still possible (cut 4 only while no Tiny-ImageNet half run and
#       no Tiny-ImageNet full cell run has a result). For "sm" it prints a
#       fixed estimate (about 7.1 h).
#       The seconds of a pretraining epoch are the steady epoch
#       (steady_epoch_seconds: the median without the first and the last
#       epoch) of ab_<variant>_dae before "variant" exists, or of the set's own pretraining
#       run afterwards; the pilots.json timing is printed next to it as "not
#       used", and is the fallback when that run has no result or no epoch
#       times. The frozen rows come from frozen_rows, so on a set with
#       BN_RECALIBRATE random_raw adds, on each dataset whose V2_ROWS lists
#       random, its probe runs (tune, alternatives, full), one k-NN
#       evaluation and its test runs, plus one Tiny-ImageNet layer check;
#       neither random row gets a _rawbn twin on Tiny-ImageNet.
#       Missing optional data gives a notice, never a non-zero exit code.
#       The second doubling of the DAE: the steady pretraining epoch also comes from the group
#       v2_pretrain_double2; each model that V2_PRETRAIN_SECOND_DOUBLE lists
#       adds S_M_double2 (4 x the full epochs) to the extended items until
#       its result exists, unless pretrain_t3 is stored without the model in
#       to_double; and each second seed is priced at the reported run's
#       length (4, 2 or 1 times the full epochs).
#       The probe runs and the evaluations are listed under
#       the names their records carry (S_lptune_M, S_lpalt_M_<alternative>,
#       S_lp_M; S_knn_D_<row>, its _rawbn twin, S_layers_<row>,
#       S_severity_pilot), so a finished one leaves "remaining"; the counts
#       and prices do not depend on the names, and the test runs keep their priced
#       names (no test result is among the records). Each rerun of the rule for a shorter run
#       (once ft_t3_<D> is stored: a cell not doubled that
#       shorter_run_candidate names, not in V2_FAILED_RUNS) is a final run
#       priced at the half-length run's duration_seconds divided by the
#       rates it tried. With "sup_strong" in V2_EVIDENCE the three evidence
#       runs are the part "evidence" (the 100% cell's full epochs, twice
#       that for the Tiny-ImageNet double, at the strong augmentation's
#       seconds), added to the extended items until their results exist.
#       The CIFAR-100 doubles get no line: the ceiling of the doubles is counted whole,
#       and V2_FT_TRANSFER_EXTRA_DOUBLINGS also switches it on.
# Why:  a person decides on hours that are projected from this machine's
#       measured speeds, and the hours the set has really used are compared
#       with them as it runs. The second doubling of the DAE is outside the
#       ceiling of the doubles, so it is priced on its own line and not at that ceiling; and a
#       second seed repeats the reported run, so it costs what that run
#       cost. A run whose result exists is counted once, in the hours used,
#       only when the budget lists it under its own name. The printed lines
#       keep a fixed form, so that they can be read by a script.
# =============================================================================
elif args.decision == "budget":
    if not half_augmentations_ok:
        print(half_augmentations_message)
        sys.exit(1)
    if S == "sm":
        print("BUDGET sm: no timing runs exist for the small-encoder set; the fixed estimate is about 7.1 h")
        sys.exit(0)
    if "timing" not in pilots or "variant_rule" not in pilots:
        print(f"BUDGET {S}: pilots.json has no timing or variant_rule yet; nothing to project")
        sys.exit(0)

    # --- Step 1: the options and the seconds per epoch -------------------------------------------------
    timing = {name: row["seconds_per_epoch"] for name, row in pilots["timing"].items()}
    rule = pilots["variant_rule"]
    final_form = "variant" in pilots
    if final_form:
        final = pilots["variant"]
        options = [(final["encoder"], final["encoder"], final["epoch_ratio_ae"], final["epoch_ratio_sup"])]
    else:
        options = [("A", "resnet18_a", 1.0, 1.0),
                   ("B equal_time", "resnet18_b", rule["epoch_ratio_ae"], rule["epoch_ratio_sup"]),
                   ("B equal_epochs", "resnet18_b", 1.0, 1.0)]
    classes = {"tiny": recipe["CLASS_LIMIT"] or 200, "cifar": recipe["CLASS_LIMIT"] or 100}
    set_runs = sorted((record["finished_at"], name) for name, record in records.items()
                      if name.startswith(f"{S}_") and record["group"].startswith("v2_"))
    own_seconds = {}  # kind -> seconds per epoch of the most recent finished run of that kind in the set
    own_pretrain_run = None  # the run the steady pretraining epoch of the final form comes from
    for finished_at, name in set_runs:
        record = records[name]
        settings = record["config"]
        rate = measured.get(name, {}).get("learning_rate")
        rows = [row for row in record.get("history") or [] if row.get("learning_rate", rate) == rate]
        if not rows or not final_form:
            continue
        if record["mode"] == "pretrain" and record["group"] in ("v2_pretrain", "v2_pretrain_double", "v2_pretrain_double2"):
            steady = steady_epoch_seconds(record["history"])
            if steady is not None:
                own_seconds["pretrain"], own_pretrain_run = steady, name
        elif record["mode"] == "finetune":
            dataset = "tiny" if settings["DATASET"] == "tiny_imagenet" else "cifar"
            own_seconds[f"{dataset}_{settings['LABEL_FRACTION']}_{settings['AUGMENT_KIND']}"] = seconds_per_epoch(rows)
    used_hours = sum(records[name]["duration_seconds"] for finished_at, name in set_runs) / 3600

    for label, encoder, ratio_ae, ratio_sup in options:
        variant = "a" if encoder == "resnet18_a" else "b"
        slowdown = timing["tm_b_sup"] / timing["tm_a_sup"] if variant == "b" else 1.0
        strong_factor = timing["tm_a_sup_strong"] / timing["tm_a_sup"]
        # A pretraining epoch is priced at a steady epoch: of the set's most recent final
        # pretraining run in the final form, otherwise of the variant pilot ab_<v>_dae; the timing run
        # of pilots.json only when neither gives one.
        prefix = "" if final_form else f"[{label}] "
        timed_dae = timing[f"tm_{variant}_dae"]
        if final_form and "pretrain" in own_seconds:
            source_run, steady = own_pretrain_run, own_seconds["pretrain"]
        else:
            source_run = f"ab_{variant}_dae"
            steady = steady_epoch_seconds(records[source_run]["history"]) if source_run in records else None
        if steady is not None:
            print(f"{prefix}pretraining epoch {encoder}: {steady:.1f} s ({source_run}, steady median) | "
                  f"pilots.json timing tm_{variant}_dae: {timed_dae:.1f} s (not used)")
        else:
            reason = "has no result" if source_run not in records else "has no epoch times"
            print(f"{prefix}pretraining epoch {encoder}: {timed_dae:.1f} s (pilots.json timing tm_{variant}_dae; "
                  f"no steady epoch: {source_run} {reason})")
        seconds = {"pretrain": timed_dae if steady is None else steady}
        for dataset in ("tiny", "cifar"):
            for fraction, timed in ((100, timing[f"tm_{variant}_sup"]), (10, timing["tm_a_sup_b64_10"] * slowdown),
                                    (1, timing["tm_a_sup_b32_1"] * slowdown)):
                images = classes[dataset] / classes["tiny"]
                for kind, factor in (("crop_flip", 1.0), ("rrc_flip", strong_factor)):
                    name = f"{dataset}_{fraction}_{kind}"
                    seconds[name] = own_seconds.get(name, timed * images * factor)
        fixed = {"probe": 1.5 * slowdown, "gain_probe": 1.6 * slowdown, "knn": 0.6 * slowdown,
                 "eval": 9 / 17 * slowdown, "test": 22 / 39 * slowdown}

        # --- Step 2: every planned run with its minutes ------------------------------------------------
        pre = scale_epochs(recipe["V2_EPOCHS"][S]["pretrain"], ratio_ae)
        runs = []  # (part, run name, minutes)
        families = sorted(recipe["V2_SEARCH_FAMILIES"])
        for r in range(recipe["V2_SEARCH_ROUNDS"]):
            for family in families:
                runs.append(("tuning", f"{S}_search_r{r}_{family}", pre[0] * seconds["pretrain"] / 60 + 0.25))
        for model in ("dae", "ae"):
            runs.append(("tuning", f"{S}_bracket_{model}", 3 * pre[0] * seconds["pretrain"] / 60 + 0.25))  # 3 rates
            for name in ("aug", "batch"):
                runs.append(("tuning", f"{S}_alt_{model}_{name}", pre[0] * seconds["pretrain"] / 60 + 0.25))
            for length, epochs in (("half", pre[1]), ("full", pre[2])):
                runs.append(("final", f"{S}_{model}_{length}", epochs * seconds["pretrain"] / 60 + 0.25))
            runs.append(("X1", f"{S}_{model}_double", 2 * pre[2] * seconds["pretrain"] / 60 + 0.25))
            runs.append(("X5b", f"{S}_halflr_{model}", 2 * (pre[1] * seconds["pretrain"] / 60 + 0.25)))
            # The second seed has the reported run's length (4, 2 or 1 times the full length),
            # and the second double is priced until its result exists (outside the ceiling of the doubles).
            to_double = decisions["pretrain_t3"]["to_double"] if "pretrain_t3" in decisions else None
            doubled_twice = model in second_double and (to_double is None or model in to_double)
            reported_factor = 4 if doubled_twice and to_double is not None else 2 if to_double and model in to_double else 1
            runs.append(("X4a", f"{S}_{model}_full_s43", reported_factor * pre[2] * seconds["pretrain"] / 60 + 0.25
                         + fixed["knn"] + 2 * fixed["probe"]))
            if doubled_twice:
                runs.append(("double2", f"{S}_{model}_double2", 4 * pre[2] * seconds["pretrain"] / 60 + 0.25))
            runs.append(("cut3", f"{S}_{model}_shorter",
                         (pre[1] + pre[2] - round(0.8 * pre[1]) - round(0.8 * pre[2])) * seconds["pretrain"] / 60))
        runs.append(("final", f"{S}_random_init", 0.5))
        for dataset in ("tiny", "cifar"):
            entries = recipe["V2_EPOCHS"][S]["ft" if dataset == "tiny" else "ft_transfer"]
            for cell, start, fraction in cells[dataset]:
                ep = scale_epochs(entries[fraction], ratio_sup)
                light, strong = seconds[f"{dataset}_{fraction}_crop_flip"], seconds[f"{dataset}_{fraction}_rrc_flip"]
                alternatives = recipe["V2_FT"]["alternatives"][fraction]
                middle = "final" if dataset == "tiny" else "X3"
                n_rates = len(recipe["V2_FT"]["learning_rates"])
                runs.append(("final", f"{S}_fttune_{dataset}_{cell}", n_rates * ep[0] * light / 60 + 0.25))
                for name in alternatives:
                    runs.append((middle, f"{S}_ftalt_{dataset}_{cell}_{name}",
                                 ep[0] * (strong if name == "aug" else light) / 60 + 0.25))
                    if dataset == "tiny" and name == "wdlow":
                        runs.append(("cut1", f"{S}_ftalt_{dataset}_{cell}_{name}", ep[0] * light / 60 + 0.25))
                if fraction == 100:
                    # The half runs listed in half_augmentations: light is crop_flip, strong is rrc_flip.
                    half_seconds = {"light": light, "strong": strong}
                    for name in half_augmentations:
                        runs.append((middle, f"{S}_fthalf_{dataset}_{cell}_{name}",
                                     ep[1] * half_seconds[name] / 60 + 0.25))
                    if dataset == "tiny":
                        if "strong" in half_augmentations:
                            runs.append(("cut5", f"{S}_fthalf_{dataset}_{cell}_strong", ep[1] * strong / 60 + 0.25))
                        # Cut 4: one sixth of the epochs of every half run of the cell and of its full run.
                        half_epoch_seconds = sum(ep[1] * half_seconds[name] for name in half_augmentations)
                        runs.append(("cut4", f"{S}_ft_{dataset}_{cell}_shorter",
                                     (half_epoch_seconds + ep[2] * light) / 6 / 60))
                runs.append(("final", f"{S}_ft_{dataset}_{cell}", ep[2] * light / 60 + 0.25))
                if dataset == "tiny":
                    runs.append(("X1", f"{S}_ft_{dataset}_{cell}_double", 2 * ep[2] * light / 60 + 0.25))
                if dataset == "tiny" and cell == "scratch_100":
                    runs.append(("X4b", f"{S}_ft_tiny_scratch_100_s43",
                                 ep[2] * light / 60 + 0.25 + fixed["knn"] + fixed["probe"]))
                    runs.append(("X5a", f"{S}_fthalflr_tiny_scratch_100", 2 * ep[1] * light / 60 + 0.25))
            # The reruns of the rule for a shorter run: once ft_t3_<D> is stored, each cell that is not doubled and whose
            # half-length run asks for a rerun (shorter_run_candidate), unless the rerun is in V2_FAILED_RUNS; priced
            # at one rate's share of the half-length run's measured time, with no allowance.
            t3_key = f"ft_t3_{dataset}"
            for cell, start, fraction in cells[dataset] if t3_key in decisions else []:
                rerun = f"{S}_ft_{dataset}_{cell}_short"
                if cell in decisions[t3_key]["to_double"] or rerun in recipe["V2_FAILED_RUNS"]:
                    continue
                half = shorter_run_candidate(decisions[t3_key]["models"][cell], False, recipe["SHORTER_RUN_MARGIN"])
                if half is None:
                    continue
                if half not in records:
                    print(f"notice: {rerun} is not priced: the result of {half} is missing")
                    continue
                tried = len(records[half]["summary"]["tried_learning_rates"])
                runs.append(("final", rerun, records[half]["duration_seconds"] / 60 / tried))
            # The evidence runs: from scratch with the strong augmentation, at the full length of the
            # 100% cell of the dataset (and on Tiny-ImageNet also at twice it).
            if "sup_strong" in recipe["V2_EVIDENCE"]:
                ep = scale_epochs(entries[100], ratio_sup)
                strong = seconds[f"{dataset}_100_rrc_flip"]
                runs.append(("evidence", f"{S}_evidence_{dataset}_sup_strong", ep[2] * strong / 60 + 0.25))
                if dataset == "tiny":
                    runs.append(("evidence", f"{S}_evidence_tiny_sup_strong_double", 2 * ep[2] * strong / 60 + 0.25))
        for dataset in ("tiny", "cifar"):
            for row in frozen_rows(recipe["V2_ROWS"][dataset], recalibrate):
                model = f"{dataset}_{row}"
                # The probe runs under the names their records carry: tuning run, alternatives, full run.
                runs.append(("final", f"{S}_lptune_{model}", fixed["probe"]))
                for name in recipe["V2_PROBE"]["alternatives"]:
                    runs.append(("final", f"{S}_lpalt_{model}_{name}", fixed["probe"]))
                runs.append(("final", f"{S}_lp_{model}", fixed["probe"]))
                if row in ("ae", "dae"):
                    runs.append(("final", f"{S}_gain_lp_{model}", fixed["gain_probe"]))
                    if dataset == "cifar":
                        runs.append(("final", f"{S}_gain_knn_cifar_{row}", fixed["knn"]))
                # k-NN, and on Tiny-ImageNet the _rawbn twin (not for the two untrained rows) and the layer check,
                # each under the name its record carries.
                runs.append(("final", f"{S}_knn_{dataset}_{row}", fixed["eval"]))
                if dataset == "tiny" and recalibrate and row not in ("random", "random_raw"):
                    runs.append(("final", f"{S}_knn_{dataset}_{row}_rawbn", fixed["eval"]))
                if dataset == "tiny":
                    runs.append(("final", f"{S}_layers_{row}", fixed["eval"]))
        runs.append(("final", f"{S}_severity_pilot", fixed["eval"]))
        tests = sum(len(cells[dataset]) + 2 * len(frozen_rows(recipe["V2_ROWS"][dataset], recalibrate))
                    for dataset in ("tiny", "cifar"))
        tests += 1 + len(frozen_rows(recipe["V2_ROWS"]["tiny"], recalibrate))
        runs += [("test", f"{S}_test_{index}", fixed["test"]) for index in range(tests)]

        # --- Step 3: the totals ---------------------------------------------------------------------------
        hours = {}
        for part, name, minutes in runs:
            if final_form and part in ("tuning", "final", "test", "double2", "evidence") and name in records:
                continue  # finished: counted in the hours used
            hours[part] = hours.get(part, 0.0) + minutes / 60
        x1_models = [(name, minutes / 60) for part, name, minutes in runs if part == "X1"]
        cut2 = len(families) * (pre[0] * seconds["pretrain"] / 60 + 0.25) / 60
        if not final_form:
            if label == "A":
                for encoder_name in ("resnet18_a", "resnet18_b"):
                    v = rule[encoder_name]
                    print(f"pilot {encoder_name}: s/epoch sup {v['seconds_per_epoch_sup']:.1f} dae "
                          f"{v['seconds_per_epoch_dae']:.1f} | S {v['S']} (clean train {v['S_train']}) | K {v['K']} | "
                          f"DAE clean error train {v['dae_train_clean_mse']} hold-out {v['dae_val_clean_mse']} | "
                          f"memory {v['memory_mib']} MiB | sanity_ok {v['sanity_ok']}")
                print("Only the variants A and B are projected")
            after_gate = hours.get("tuning", 0.0) + hours.get("final", 0.0) + hours.get("test", 0.0)
            print(f"[{label}] tuning chain {hours.get('tuning', 0.0):.1f} h | final queue {hours.get('final', 0.0):.1f} h"
                  f" | test {hours.get('test', 0.0):.1f} h | together {after_gate:.1f} h | with 15% {after_gate * 1.15:.1f} h")
            print(f"[{label}] doubles, worst case {hours.get('X1', 0.0):.1f} h (" + ", ".join(
                f"{name} {h:.2f}" for name, h in x1_models) + f") | set sm about 7.1 | full CIFAR-100 procedure "
                f"{hours.get('X3', 0.0):.1f} | second seed ae_dae {hours.get('X4a', 0.0):.1f} | second seed sup "
                f"{hours.get('X4b', 0.0):.1f} | half-length rates sup {hours.get('X5a', 0.0):.1f} | half-length rates ae_dae "
                f"{hours.get('X5b', 0.0):.1f}")
            print(f"[{label}] cuts (h): 1 {hours.get('cut1', 0.0):.2f} | 2 {cut2:.2f} | 3 {hours.get('cut3', 0.0):.2f} | "
                  f"4 {hours.get('cut4', 0.0):.2f} | 5 {hours.get('cut5', 0.0):.2f}")
        else:
            extended = 0.0
            if (recipe["V2_PRETRAIN_EXTRA_DOUBLINGS"] >= 1 or recipe["V2_FT_EXTRA_DOUBLINGS"] >= 1
                    or recipe["V2_FT_TRANSFER_EXTRA_DOUBLINGS"] >= 1):
                ceiling = recipe["V2_X1_CEILING_HOURS"]
                extended += hours.get("X1", 0.0) if ceiling is None else ceiling
            if not reduced:
                extended += hours.get("X3", 0.0)
            extended += hours.get("X4a", 0.0) if "ae_dae" in recipe["V2_SECOND_SEED"] else 0.0
            extended += hours.get("X4b", 0.0) if "sup" in recipe["V2_SECOND_SEED"] else 0.0
            extended += hours.get("X5a", 0.0) if "sup" in recipe["V2_HALF_LENGTH_LR"] else 0.0
            extended += hours.get("X5b", 0.0) if "ae_dae" in recipe["V2_HALF_LENGTH_LR"] else 0.0
            extended += hours.get("double2", 0.0)  # the second doubling of the DAE: outside the ceiling, until its result exists
            extended += hours.get("evidence", 0.0)  # the evidence runs, until their results exist
            remaining = hours.get("final", 0.0) + hours.get("test", 0.0) + extended
            started = {prefix: any(name.startswith(prefix) for name in records)
                       for prefix in (f"{S}_ftalt_tiny", f"{S}_dae_", f"{S}_ae_", f"{S}_fthalf_tiny", f"{S}_ft_tiny")}
            print(f"hours used since the start of the tuning chain: {used_hours:.1f}")
            print(f"hours remaining: final queue {hours.get('final', 0.0):.1f} | test {hours.get('test', 0.0):.1f} | "
                  f"extended items switched on {extended:.1f} | total {remaining:.1f} | with 15% {remaining * 1.15:.1f}")
            print("cuts still possible (h): "
                  + (f"1 {hours.get('cut1', 0.0):.2f} " if not started[f"{S}_ftalt_tiny"] else "")
                  + (f"3 {hours.get('cut3', 0.0):.2f} " if not (started[f"{S}_dae_"] or started[f"{S}_ae_"])
                     and "ae_dae" not in recipe["V2_HALF_LENGTH_LR"] else "")
                  + (f"4 {hours.get('cut4', 0.0):.2f} "
                     if not (started[f"{S}_fthalf_tiny"] or started[f"{S}_ft_tiny"]) else "")
                  + (f"5 {hours.get('cut5', 0.0):.2f}" if not started[f"{S}_fthalf_tiny"] else ""))
    if final_form:
        print(f"BUDGET {S}: final variant {pilots['variant']['encoder']}, {pilots['variant']['scaling']}")
    else:
        print(f"BUDGET {S}: 3 projections (A, B equal_time, B equal_epochs)")

# =============================================================================
# SECTION 13: Store the outcome
# What: stores each key of the outcome with update_decisions; with --smoke
#       an earlier toy value is replaced. A real key that already holds a
#       different value stops the script with exit code 1. update_decisions
#       creates the folder v2_decisions/ when it does not exist yet. "freeze"
#       and "budget" store nothing here.
# Why:  a stored decision is what later stages build on; changing it behind
#       their back would make their configs disagree with it. Storing the
#       same value again is accepted, so a chain that stopped can be started
#       again with the same command.
# =============================================================================
for key, value in outcome.items():
    try:
        update_decisions(decisions_path, key, value, replace=args.smoke)
    except ValueError as error:
        print(f"Stopped: {error}")
        sys.exit(1)
if outcome:
    print(f"Stored {', '.join(outcome)} in {decisions_path}")
