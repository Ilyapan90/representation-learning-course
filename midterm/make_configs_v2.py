"""Write the config files of one stage of the second version:
python make_configs_v2.py <stage> [--set S] [--dataset D] [--round n] [--variant v] [--smoke]

The second version (v2) re-runs Part A on a ResNet-18 encoder. This script
writes its config files and nothing else. Stages without a set: "regression"
(copies of first-version configs, so the first version's numbers can be
checked again after the code changes), "pilots" (the 23 pilot runs that need
nothing but the code), "variant" (the 4 runs of the variant pilot) and
"batch_check" (one memory measurement, with --variant a or b). Stages
of a set (--set r18 or sm), in the order of plan section 8.2: "search",
"bracket", "pretrain_alt", "pretrain", "pretrain_double", "pretrain_double2"
(amendment 18), "ft_tune", "ft_alt",
"ft_half", "ft_half_lr" (X5a, Tiny-ImageNet only), "ft_full", "ft_double"
"ft_short" (rule R3, amendment 19) (each with --dataset tiny or cifar),
"probe_tune", "probe_alt", "probe_full", "probe_double", "pretrain_gain",
"frozen", "severity_pilot", "second_seed" (X4a), "test" and "evidence"
(amendment 19). With --smoke the same run lists are
shrunk by SMOKE_OVERRIDES and SMOKE_OVERRIDES_V2 and written under
configs/smoke/v2/.
"""

# =============================================================================
# SECTION 1: Imports, arguments and the recipe
# What: reads the stage and its options, and builds the recipe: every
#       upper-case setting of config.py, with SMOKE_OVERRIDES and
#       SMOKE_OVERRIDES_V2 on top for --smoke. It also fixes where the files
#       go and the toy settings that go into every toy config.
# Why:  one recipe dictionary means the toy path uses exactly the same code as
#       the real stage, only with smaller numbers. The toy run settings send
#       every toy run to smoke_outputs/ with 10 classes; BN_RECAL_IMAGES 500
#       goes into every toy config, TRAIN_EVAL_IMAGES 500 only where the real
#       config switches the clean training pass on (plan section 7.4).
# =============================================================================
import argparse
import glob
import json
import math
import os

import numpy as np
import yaml

import config
from helpers.extended_lists_message import extended_lists_message
from helpers.frozen_rows import frozen_rows
from helpers.scale_epochs import scale_epochs
from helpers.seconds_per_epoch import seconds_per_epoch
from helpers.shorter_run_candidate import shorter_run_candidate
from helpers.write_config_files import write_config_files

SET_STAGES = ["search", "bracket", "pretrain_alt", "pretrain", "pretrain_double", "pretrain_double2", "ft_tune",
              "ft_alt", "ft_half", "ft_half_lr", "ft_full", "ft_double", "probe_tune", "probe_alt", "probe_full", "probe_double",
              "pretrain_gain", "frozen", "severity_pilot", "second_seed", "test", "ft_short", "evidence"]
CELL_STAGES = ["ft_tune", "ft_alt", "ft_half", "ft_half_lr", "ft_full", "ft_double"]
DATASET_STAGES = CELL_STAGES + ["ft_short"]  # the stages that need --dataset
# The stages that act on V2_HALF_LENGTH_LR, V2_SECOND_SEED, V2_PRETRAIN_SECOND_DOUBLE or V2_EVIDENCE
# (X5a, X4a, amendments 18 and 19).
EXTENDED_STAGES = ["ft_half_lr", "ft_full", "ft_double", "second_seed", "pretrain_double2", "evidence"]
parser = argparse.ArgumentParser(description="Write the config files of one stage of the second version.")
parser.add_argument("stage", choices=["regression", "pilots", "variant", "batch_check"] + SET_STAGES,
                    help="which stage's config files to write")
parser.add_argument("--variant", choices=["a", "b"], default=None, help="batch_check: the encoder variant to measure")
parser.add_argument("--set", dest="set_name", choices=["r18", "sm"], default=None, help="the set of a set stage")
parser.add_argument("--dataset", choices=["tiny", "cifar"], default=None, help="the dataset of a cell stage")
parser.add_argument("--round", type=int, choices=[0, 1, 2], default=None, help="regression: the round number")
parser.add_argument("--smoke", action="store_true", help="write the toy-sized copies under configs/smoke/v2/")
args = parser.parse_args()

recipe = {name: getattr(config, name) for name in dir(config) if name.isupper()}
if args.smoke:
    recipe.update(config.SMOKE_OVERRIDES)
    recipe.update(config.SMOKE_OVERRIDES_V2)
config_root = os.path.join("configs", "smoke", "v2") if args.smoke else os.path.join("configs", "v2")
SMOKE_RUN_SETTINGS = ("OUTPUT_ROOT", "CLASS_LIMIT", "IMAGE_LOG_EVERY_N_EPOCHS", "LOG_EVERY_N_STEPS")
toy_settings = {}
if args.smoke:
    toy_settings = {name: config.SMOKE_OVERRIDES[name] for name in SMOKE_RUN_SETTINGS}
    toy_settings["BN_RECAL_IMAGES"] = config.SMOKE_OVERRIDES_V2["BN_RECAL_IMAGES"]
# The clean training pass: 10,000 images in real runs (plan section 5.1), 500 on the toy problem.
clean_pass = {"TRAIN_EVAL_IMAGES": config.SMOKE_OVERRIDES_V2["TRAIN_EVAL_IMAGES"] if args.smoke else 10000}
# A grid that extends itself carries the toy limit of extensions on the toy problem (plan section 7.4).
toy_extensions = {"LR_MAX_EXTENSIONS": recipe["LR_MAX_EXTENSIONS"]} if args.smoke else {}
planned = []  # (path, settings) of every file this call should write

# =============================================================================
# SECTION 2: Settings shared by the pilot stages
# What: the A and B blocks (the "r18" set's block with resnet18_a or
#       resnet18_b), the classifier recipe of plan section 8.1, and the
#       settings of the four timing runs that the variant runs copy. Every
#       pilot file is named <config root>/pilot/<part>/<RUN_NAME>.yaml with
#       GROUP v2_pilot_<part>.
# Why:  the variant runs are "as" the timing runs with more epochs, so both
#       stages take the same settings from here, and the two can never
#       drift apart. The fixed values (the Gaussian strength 0.4 and rate
#       0.001 of the timing DAE, the rate 0.05 of the timing classifiers) are
#       the pilot's own settings of plan section 8.1; the rest comes from
#       config.py.
# =============================================================================
blocks = {
    "a": {**recipe["V2_SETS"]["r18"], "ENCODER": "resnet18_a"},
    "b": {**recipe["V2_SETS"]["r18"], "ENCODER": "resnet18_b"},
}
ft = recipe["V2_FT"]
classifier_recipe = {
    "OPTIMIZER": ft["OPTIMIZER"],
    "MOMENTUM": ft["MOMENTUM"],
    "LR_SCHEDULE": ft["LR_SCHEDULE"],
    "WARMUP_FRACTION": ft["WARMUP_FRACTION"],
    "AUGMENT": True,
    "EARLY_STOPPING_PATIENCE": None,
    "KEEP_WEIGHTS": False,
    "VAL_EVERY_N_EPOCHS": 1,
}
pretrain = recipe["V2_PRETRAIN"]
timing_settings = {}
for variant, block in blocks.items():
    timing_settings[f"tm_{variant}_sup"] = {
        "MODE": "finetune", **block, **classifier_recipe,
        "ENCODER_PATH": f"encoders/ab_{variant}_random_init.pt",
        "LABEL_FRACTION": 100,
        "BATCH_SIZE": ft["batch_sizes"][100][0],
        "WEIGHT_DECAY": ft["weight_decays"][100][0],
        "LEARNING_RATES": [0.05],
        "NUM_EPOCHS": 2,
        **clean_pass,
    }
    timing_settings[f"tm_{variant}_dae"] = {
        "MODE": "pretrain", **block,
        "CORRUPTION": "gaussian",
        "CORRUPTION_STRENGTH": 0.4,
        "OPTIMIZER": pretrain["OPTIMIZER"],
        "WEIGHT_DECAY": pretrain["WEIGHT_DECAY"],
        "LEARNING_RATES": [0.001],
        "LR_SCHEDULE": pretrain["LR_SCHEDULE"],
        "WARMUP_FRACTION": pretrain["WARMUP_FRACTION"],
        "BATCH_SIZE": pretrain["batch_sizes"]["r18"][0],
        "NUM_EPOCHS": 2,
        "KNN_EVERY_N_EPOCHS": 1,
        **clean_pass,
    }

# =============================================================================
# SECTION 3: What every stage of a set needs
# What: for a set stage: the set (--set is required), the dataset of a cell
#       stage (--dataset is required), the two decision files
#       (<OUTPUT_ROOT>/v2_decisions/pilots.json and <S>.json), the keys the
#       stage needs (a missing one stops the script with a message that names
#       it, before anything is written), the set's block (for "r18" with the
#       final encoder of pilots.json: variant), the two epoch ratios, the
#       epoch entries [tune, half, full, validate every] of V2_EPOCHS passed
#       through scale_epochs, the classifier recipe of the cells (for "sm"
#       with Adam's grid when the pilot decided on Adam), the folder of every
#       config (<config root>/<S>/<folder>/<RUN_NAME>.yaml with GROUP
#       v2_<folder>) and a short rounding rule for learning rates. A stage
#       that acts on V2_HALF_LENGTH_LR, V2_SECOND_SEED,
#       V2_PRETRAIN_SECOND_DOUBLE or V2_EVIDENCE first checks that the value
#       is one whose code exists (extended_lists_message: X5a, X4a, the DAE's
#       second doubling and the evidence runs only), and reads the switches: half_lr_sup ("sup" listed),
#       second_seed_ae_dae ("ae_dae" listed) and second_double (the models
#       V2_PRETRAIN_SECOND_DOUBLE lists).
# Why:  every config of a set carries the set's block, and every epoch count
#       comes from V2_EPOCHS as it stands now, scaled for the final encoder
#       (plan section 6.2: "one mechanism"). Probes keep a ratio of 1.0: they
#       train on cached features, so their time does not depend on the
#       encoder. Stopping on a missing key keeps a stage from writing configs
#       that rest on a decision not yet taken.
# =============================================================================
S, D = args.set_name, args.dataset
decisions, pilots = {}, {}
half_lr_sup = "sup" in recipe["V2_HALF_LENGTH_LR"]
second_seed_ae_dae = "ae_dae" in recipe["V2_SECOND_SEED"]
second_double = recipe["V2_PRETRAIN_SECOND_DOUBLE"]  # amendment 18: [] or ["dae"] once the guard has passed
if args.stage in EXTENDED_STAGES and extended_lists_message(recipe) is not None:
    raise SystemExit(extended_lists_message(recipe))
if args.stage in SET_STAGES:
    if S is None:
        raise SystemExit(f"Stopped: the stage {args.stage} needs --set. Nothing was written.")
    if args.stage in DATASET_STAGES and D is None:
        raise SystemExit(f"Stopped: the stage {args.stage} needs --dataset. Nothing was written.")
    if args.stage == "ft_half_lr" and D != "tiny":
        raise SystemExit("Stopped: the stage ft_half_lr has a Tiny-ImageNet form only (X5a). Nothing was written.")
    decisions_dir = os.path.join(recipe["OUTPUT_ROOT"], "v2_decisions")
    for path, target in ((os.path.join(decisions_dir, "pilots.json"), pilots),
                         (os.path.join(decisions_dir, f"{S}.json"), decisions)):
        if os.path.exists(path):
            with open(path) as f:
                target.update(json.load(f))

    # --- Step 1: the freeze lock of the test stage (plan section 5.10) -------------------------
    freeze_file = os.path.normpath(os.path.join(decisions_dir, f"{S}_freeze.json"))
    if args.stage == "test" and not os.path.exists(freeze_file):
        raise SystemExit(f"Stopped: the test configs need the freeze file {freeze_file}, which does not exist. "
                         "Nothing was written.")

    # --- Step 2: the keys this stage needs --------------------------------------------------
    reduced = recipe["V2_TRANSFER_PROCEDURE"] == "reduced"
    cell_needs = {
        "ft_tune": ["pretrain_models"] + (["ft_recipe_tiny", "ft_aug_tiny"] if D == "cifar" and reduced else []),
        "ft_alt": ["pretrain_models", f"ft_lr_{D}"],
        "ft_half": ["pretrain_models", f"ft_recipe_{D}"],
        "ft_half_lr": ["pretrain_models", f"ft_recipe_{D}", f"ft_aug_{D}"],
        "ft_full": ["pretrain_models"] + (["ft_lr_cifar", "ft_recipe_tiny", "ft_aug_tiny"] if D == "cifar" and reduced
                                          else [f"ft_recipe_{D}", f"ft_aug_{D}"]),
    }
    # X5a: the full run of the scratch 100% Tiny-ImageNet cell is written at the rate of ft_half_lr_tiny.
    if D == "tiny" and half_lr_sup:
        cell_needs["ft_full"] = cell_needs["ft_full"] + ["ft_half_lr_tiny"]
    cell_needs["ft_double"] = cell_needs["ft_full"] + [f"ft_t3_{D}"]
    cell_needs["ft_short"] = [f"ft_t3_{D}"]  # amendment 19: the reruns of rule R3 read the configs on disk
    models_keys = ["pretrain_models", "ft_models_tiny", "ft_models_cifar"]
    needs = {
        "search": [], "bracket": ["search"], "pretrain_alt": ["search", "pretrain_lr"],
        "pretrain": ["pretrain_recipe"], "pretrain_double": ["pretrain_recipe", "pretrain_t3"],
        "pretrain_double2": ["pretrain_recipe", "pretrain_t3"],
        **cell_needs,
        "probe_tune": models_keys, "probe_alt": models_keys + ["probe_lr"],
        "probe_full": models_keys + ["probe_recipe"], "probe_double": models_keys + ["probe_recipe", "probe_t3"],
        "pretrain_gain": ["pretrain_models", "probe_recipe", "probe_models"],
        "frozen": models_keys + ["probe_models", "pretrain_recipe"],
        "severity_pilot": ["probe_models", "pretrain_recipe"],
        "second_seed": ["pretrain_models", "probe_models"] if second_seed_ae_dae else [],
        "test": models_keys + ["probe_models", "pretrain_recipe", "standard", "severity_pilot"],
        "evidence": [],  # amendment 19: it copies the configs of the from-scratch 100% cells
    }
    for key in needs[args.stage]:
        if key not in decisions:
            raise SystemExit(f"Stopped: the stage {args.stage} needs the decision {key!r} in "
                             f"{os.path.join(decisions_dir, S + '.json')}, which is not there. Nothing was written.")

    # --- Step 3: the block, the epoch ratios and the epoch entries -----------------------------
    set_block = dict(recipe["V2_SETS"][S])
    ratio_ae, ratio_sup = 1.0, 1.0
    if S == "r18":
        if "variant" not in pilots:
            raise SystemExit(f"Stopped: the set r18 needs the decision 'variant' in "
                             f"{os.path.join(decisions_dir, 'pilots.json')} (decide_v2.py variant_final). "
                             "Nothing was written.")
        set_block["ENCODER"] = pilots["variant"]["encoder"]
        ratio_ae, ratio_sup = pilots["variant"]["epoch_ratio_ae"], pilots["variant"]["epoch_ratio_sup"]
    epochs_of_set = recipe["V2_EPOCHS"][S]
    pretrain_epochs = scale_epochs(epochs_of_set["pretrain"], ratio_ae)  # [tune, half, full, every]
    probe_epochs = scale_epochs(epochs_of_set["probe"], 1.0)

    # --- Step 4: the classifier recipe of the cells --------------------------------------------------
    cell_ft = dict(recipe["V2_FT"])
    if S == "sm" and args.stage in CELL_STAGES:
        if "sm_classifier_optimizer" not in pilots:
            raise SystemExit("Stopped: the set sm needs the decision 'sm_classifier_optimizer' in pilots.json "
                             "(decide_v2.py bn). Nothing was written.")
        if pilots["sm_classifier_optimizer"] == "adam":
            cell_ft.update({"OPTIMIZER": "adam", "learning_rates": list(recipe["V2_FT_ADAM"]["learning_rates"]),
                            "weight_decays": recipe["V2_FT_ADAM"]["weight_decays"]})
    probe = recipe["V2_PROBE"]
    datasets = {"tiny": "tiny_imagenet", "cifar": "cifar100"}

# =============================================================================
# SECTION 4: Stage "regression" - copies of first-version configs
# What: reads configs/tuning/tune_r0_gaussian.yaml,
#       configs/finetune/ft_tiny_dae_1.yaml and
#       configs/linear_probe/lp_tiny_dae.yaml as they are on disk, and plans
#       a copy of each as configs/v2/regression/regress<n>_<name>.yaml with
#       OUTPUT_ROOT "pilot_outputs", GROUP "v2_regression", the encoder path
#       prefixed with "../" and no USE_TEST_SPLIT. Round 1 adds a second copy
#       of the first two with TRAIN_EVAL_IMAGES 10000 and names ending in
#       "_cleanpass". Round 2 adds regress2_lp_tiny_dae_cached (the probe
#       with CACHE_FEATURES true) and regress2_bn_dae_small_bn_gaussian (a
#       copy of the pilot configs/v2/pilot/bn/bn_dae_small_bn_gaussian.yaml).
# Why:  the copies rerun one pretraining trial, one fine-tuning cell and one
#       probe of the first version. Comparing their histories with the first
#       version's results shows whether the new code still trains exactly as
#       before; the clean-pass copies show that the pass changes no training;
#       the cached copy shows that a probe on cached features trains like one
#       without them (check V3.5); the pilot copy shows that the code staged
#       after the pilots still repeats a pilot run. Their results go to
#       pilot_outputs/, so they can never be mistaken for reported results.
#       The "../" makes the encoder path, which is read relative to
#       OUTPUT_ROOT, point at the first version's encoders/ folder. No copy
#       reads the test split. There is no toy version.
# =============================================================================
if args.stage == "regression":
    if args.round is None or args.smoke:
        raise SystemExit("Stopped: the stage regression needs --round and has no --smoke version. Nothing was written.")
    sources = {
        "tune_r0_gaussian": os.path.join("configs", "tuning", "tune_r0_gaussian.yaml"),
        "ft_tiny_dae_1": os.path.join("configs", "finetune", "ft_tiny_dae_1.yaml"),
        "lp_tiny_dae": os.path.join("configs", "linear_probe", "lp_tiny_dae.yaml"),
    }
    for name, source_path in sources.items():
        with open(source_path) as f:
            settings = yaml.safe_load(f)
        settings["RUN_NAME"] = f"regress{args.round}_{name}"
        settings["GROUP"] = "v2_regression"
        settings["OUTPUT_ROOT"] = "pilot_outputs"
        settings.pop("USE_TEST_SPLIT", None)
        if "ENCODER_PATH" in settings:
            settings["ENCODER_PATH"] = "../" + settings["ENCODER_PATH"]
        planned.append((os.path.join("configs", "v2", "regression", f"{settings['RUN_NAME']}.yaml"), settings))
        if args.round == 1 and name in ("tune_r0_gaussian", "ft_tiny_dae_1"):
            copy_name = f"{settings['RUN_NAME']}_cleanpass"
            planned.append((os.path.join("configs", "v2", "regression", f"{copy_name}.yaml"),
                            {**settings, "RUN_NAME": copy_name, **clean_pass}))
        if args.round == 2 and name == "lp_tiny_dae":
            copy_name = f"{settings['RUN_NAME']}_cached"
            planned.append((os.path.join("configs", "v2", "regression", f"{copy_name}.yaml"),
                            {**settings, "RUN_NAME": copy_name, "CACHE_FEATURES": True}))
    if args.round == 2:
        with open(os.path.join("configs", "v2", "pilot", "bn", "bn_dae_small_bn_gaussian.yaml")) as f:
            settings = yaml.safe_load(f)
        settings.update({"RUN_NAME": "regress2_bn_dae_small_bn_gaussian", "GROUP": "v2_regression",
                         "OUTPUT_ROOT": "pilot_outputs"})
        planned.append((os.path.join("configs", "v2", "regression", "regress2_bn_dae_small_bn_gaussian.yaml"), settings))

# =============================================================================
# SECTION 5: Stage "pilots" - the 23 pilot runs that need only the code
# What: plans the configs of plan section 8.1 in four folders under
#       <config root>/pilot/:
#       init (4): the untrained encoders of A, B, small and small_bn, each
#         saved under encoders/<RUN_NAME>.pt (with BN_RECALIBRATE also the
#         _rawbn file);
#       untrained (6): hold-out k-NN of the untrained A, B and small_bn
#         encoders, with re-estimated statistics and with the default ones
#         (_rawbn);
#       timing (7): two-epoch runs of the supervised classifier and the DAE
#         on A and B, and three more for the budget (the strong
#         augmentation, batch 64 at 10% labels, batch 32 at 1% labels);
#       bn (6): the four arms of the batch-norm experiment (small or
#         small_bn, SGD or Adam, a learning-rate grid that extends itself at
#         an edge) and two small batch-norm DAEs that are the first
#         version's trial tune_r0_gaussian with batch-norm added (Gaussian,
#         and masking with 8-pixel patches).
#       The clean training pass is on in the seven timing runs and the four
#       supervised arms, and nowhere else.
# Why:  these runs decide the variant and the classifier optimiser of the
#       "sm" set, and measure what the budget needs, before the user gate.
#       The queue runs the folders in this order, so every encoder file
#       exists before a run reads it. No pilot reads the test split.
# =============================================================================
elif args.stage == "pilots":
    pilot_runs = []  # (part, run name, settings)

    # --- Step 1: init and untrained ----------------------------------------------------
    for variant, block in blocks.items():
        pilot_runs.append(("init", f"ab_{variant}_random_init", {
            "MODE": "random_init", **block, "SAVE_ENCODER_AS": f"encoders/ab_{variant}_random_init.pt"}))
    pilot_runs.append(("init", "bn_small_random_init", {
        "MODE": "random_init", "ENCODER": "small", "SAVE_ENCODER_AS": "encoders/bn_small_random_init.pt"}))
    small_bn_block = {"ENCODER": "small_bn", "BN_RECALIBRATE": True}
    pilot_runs.append(("init", "bn_small_bn_random_init", {
        "MODE": "random_init", **small_bn_block, "SAVE_ENCODER_AS": "encoders/bn_small_bn_random_init.pt"}))
    untrained = [("ab_a_knn_random", blocks["a"], "ab_a_random_init"),
                 ("ab_b_knn_random", blocks["b"], "ab_b_random_init"),
                 ("bn_knn_small_bn_random", small_bn_block, "bn_small_bn_random_init")]
    for run_name, block, encoder_file in untrained:
        pilot_runs.append(("untrained", run_name, {
            "MODE": "knn", **block, "ENCODER_PATH": f"encoders/{encoder_file}.pt"}))
        pilot_runs.append(("untrained", f"{run_name}_rawbn", {
            "MODE": "knn", **block, "ENCODER_PATH": f"encoders/{encoder_file}_rawbn.pt"}))

    # --- Step 2: timing ---------------------------------------------------------------------
    for run_name in ("tm_a_sup", "tm_b_sup", "tm_a_dae", "tm_b_dae"):
        pilot_runs.append(("timing", run_name, timing_settings[run_name]))
    pilot_runs.append(("timing", "tm_a_sup_strong", {**timing_settings["tm_a_sup"], "AUGMENT_KIND": "rrc_flip"}))
    pilot_runs.append(("timing", "tm_a_sup_b64_10", {
        **timing_settings["tm_a_sup"], "LABEL_FRACTION": 10, "BATCH_SIZE": 64, "WEIGHT_DECAY": 0.005,
        "NUM_EPOCHS": 6, "VAL_EVERY_N_EPOCHS": 3}))
    pilot_runs.append(("timing", "tm_a_sup_b32_1", {
        **timing_settings["tm_a_sup"], "LABEL_FRACTION": 1, "BATCH_SIZE": 32, "WEIGHT_DECAY": 0.005,
        "NUM_EPOCHS": 20, "VAL_EVERY_N_EPOCHS": 10}))

    # --- Step 3: the batch-norm experiment ------------------------------------------------------
    # What: four supervised arms; the toy grid may extend once per side
    #       (LR_MAX_EXTENSIONS of the toy recipe).
    experiment = recipe["V2_BN_EXPERIMENT"]
    for encoder_name in ("small", "small_bn"):
        for optimizer in ("sgd", "adam"):
            arm = {
                "MODE": "finetune", "ENCODER": encoder_name, **classifier_recipe, "OPTIMIZER": optimizer,
                "ENCODER_PATH": f"encoders/bn_{encoder_name}_random_init.pt",
                "LABEL_FRACTION": 100,
                "BATCH_SIZE": 128,
                "WEIGHT_DECAY": 0.0,
                "NUM_EPOCHS": experiment["epochs"],
                "LEARNING_RATES": list(experiment["learning_rates"][optimizer]),
                "LR_AUTO_EXTEND": True,
                **clean_pass,
            }
            if args.smoke:
                arm["LR_MAX_EXTENSIONS"] = recipe["LR_MAX_EXTENSIONS"]
            pilot_runs.append(("bn", f"bn_sup_{encoder_name}_{optimizer}", arm))
    with open(os.path.join("configs", "tuning", "tune_r0_gaussian.yaml")) as f:
        v1_trial = yaml.safe_load(f)
    trial = {name: v1_trial[name] for name in ("MODE", "BATCH_SIZE", "LEARNING_RATES", "CORRUPTION",
                                               "CORRUPTION_STRENGTH", "MASK_PATCH_SIZE")}
    trial["NUM_EPOCHS"] = recipe["PROXY_EPOCHS"]  # 10, the first version's proxy length; 2 on the toy problem
    pilot_runs.append(("bn", "bn_dae_small_bn_gaussian", {**trial, **small_bn_block}))
    pilot_runs.append(("bn", "bn_dae_small_bn_mask8", {
        **trial, **small_bn_block, "CORRUPTION": "mask", "CORRUPTION_STRENGTH": 0.5, "MASK_PATCH_SIZE": 8}))

    # --- Step 4: names, groups and toy settings ---------------------------------------------------
    for part, run_name, settings in pilot_runs:
        identity = {"RUN_NAME": run_name, "GROUP": f"v2_pilot_{part}"}
        planned.append((os.path.join(config_root, "pilot", part, f"{run_name}.yaml"),
                        {**identity, **settings, **toy_settings}))

# =============================================================================
# SECTION 6: Stage "variant" - the four runs of the variant pilot
# What: reads the results of the four timing runs tm_a_sup, tm_b_sup,
#       tm_a_dae and tm_b_dae (under the recipe's output root), measures each
#       one's seconds per epoch with seconds_per_epoch, and computes
#       epochs = max(2, floor(T x 60 / s)) with T the minutes of
#       V2_VARIANT_MINUTES (supervised or DAE). It plans ab_<a|b>_sup (as the
#       timing classifier, with the two learning rates of
#       V2_VARIANT_LEARNING_RATES) and ab_<a|b>_dae (as the timing DAE), each
#       with its computed epochs, in <config root>/pilot/variant/, and prints
#       the numbers it used.
# Why:  the variant pilot compares A and B at equal wall-clock time, not at
#       equal epochs (plan section 5.2): the faster network gets more epochs
#       in the same minutes. The timing runs go through the real code path
#       with the clean training pass on, so their epoch time is the time the
#       variant runs will really take. A missing timing result stops the
#       script before anything is written.
# =============================================================================
elif args.stage == "variant":
    results_dir = os.path.join(recipe["OUTPUT_ROOT"], "results", "v2_pilot_timing")
    for variant in blocks:
        for kind, minutes in (("sup", recipe["V2_VARIANT_MINUTES"]["sup"]), ("dae", recipe["V2_VARIANT_MINUTES"]["dae"])):
            timing_file = os.path.join(results_dir, f"tm_{variant}_{kind}.json")
            if not os.path.exists(timing_file):
                raise SystemExit(f"Stopped: the timing result {timing_file} is missing. Nothing was written.")
            with open(timing_file) as f:
                seconds = seconds_per_epoch(json.load(f)["history"])
            epochs = max(2, math.floor(minutes * 60 / seconds))
            print(f"tm_{variant}_{kind}: {seconds:.1f} s per epoch -> {epochs} epochs in {minutes} minutes")
            settings = {**timing_settings[f"tm_{variant}_{kind}"], "NUM_EPOCHS": epochs}
            if kind == "sup":
                settings["LEARNING_RATES"] = list(recipe["V2_VARIANT_LEARNING_RATES"])
            run_name = f"ab_{variant}_{kind}"
            planned.append((os.path.join(config_root, "pilot", "variant", f"{run_name}.yaml"),
                            {"RUN_NAME": run_name, "GROUP": "v2_pilot_variant", **settings, **toy_settings}))

# =============================================================================
# SECTION 6b: Stage "batch_check" - the memory measurement of the larger batch
# What: writes one file, configs/v2/pilot/batch/bc_<v>_dae_b<n>.yaml, with n
#       the alternative pretraining batch size of the "r18" set
#       (V2_PRETRAIN batch_sizes r18, the second value): the settings of the
#       timing run tm_<v>_dae with only RUN_NAME, GROUP (v2_pilot_batch),
#       BATCH_SIZE (n) and NUM_EPOCHS (3) changed. It needs --variant and has
#       no toy form; both stops come before anything is planned.
# Why:  amendment 10 of the plan: the batch alternative of pretraining is
#       always written; whether the larger batch fits in memory is measured
#       once, by this run, which the orchestrator starts alone on the GPU
#       (plan 9.7), instead of being inferred from the timing runs.
# =============================================================================
elif args.stage == "batch_check":
    if args.variant is None:
        raise SystemExit("Stopped: the stage batch_check needs --variant a or b. Nothing was written.")
    if args.smoke:
        raise SystemExit("Stopped: the stage batch_check has no toy form. Nothing was written.")
    batch = pretrain["batch_sizes"]["r18"][1]
    run_name = f"bc_{args.variant}_dae_b{batch}"
    planned.append((os.path.join(config_root, "pilot", "batch", f"{run_name}.yaml"), {
        "RUN_NAME": run_name, "GROUP": "v2_pilot_batch", **timing_settings[f"tm_{args.variant}_dae"],
        "BATCH_SIZE": batch, "NUM_EPOCHS": 3}))

# =============================================================================
# SECTION 7: Stage "search" - the 12 proxy trials of the autoencoders (stage 1)
# What: v1's seeded, stratified random search with the second version's
#       families and ranges: for each family (sorted by name) the
#       learning-rate range (log scale) and the strength range are each cut
#       into V2_SEARCH_ROUNDS strata; each round takes one stratum of each in
#       a random pairing and draws a uniform value inside it. Each trial is a
#       pretraining run at tuning length with batch-size base, the
#       pretraining recipe (Adam, cosine, warm-up), no augmentation, the
#       clean training pass, and k-NN after every epoch
#       (KNN_EVERY_N_EPOCHS 1). Names S_search_r<round>_<family>.
# Why:  the draw order is v1's [code make_configs.py, stage tuning], so the
#       files can be regenerated and checked exactly. The selection reads
#       each trial's best hold-out k-NN epoch (amendment 12), so k-NN is
#       measured after every epoch.
# =============================================================================
elif args.stage == "search":
    rng = np.random.default_rng(recipe["TUNING_SEED"])
    rounds = recipe["V2_SEARCH_ROUNDS"]
    lr_low, lr_high = recipe["V2_SEARCH_LR_RANGE"]
    for family in sorted(recipe["V2_SEARCH_FAMILIES"]):
        corruption, patch_size = recipe["V2_SEARCH_FAMILIES"][family]
        lr_strata = rng.permutation(rounds)
        strength_strata = rng.permutation(rounds)
        for r in range(rounds):
            u1, u2 = rng.random(), rng.random()
            log_lr = math.log10(lr_low) + (int(lr_strata[r]) + u1) / rounds * (math.log10(lr_high) - math.log10(lr_low))
            learning_rate = float(f"{10 ** log_lr:.4g}")
            if corruption == "none":
                strength = 0.0
            else:
                low, high = recipe["V2_SEARCH_STRENGTH_RANGES"][corruption]
                strength = round(float(low + (int(strength_strata[r]) + u2) / rounds * (high - low)), 3)
            run_name = f"{S}_search_r{r}_{family}"
            planned.append((os.path.join(config_root, S, "search", f"{run_name}.yaml"), {
                "RUN_NAME": run_name, "GROUP": "v2_search", "MODE": "pretrain", **set_block,
                "OPTIMIZER": pretrain["OPTIMIZER"], "WEIGHT_DECAY": pretrain["WEIGHT_DECAY"],
                "LR_SCHEDULE": pretrain["LR_SCHEDULE"], "WARMUP_FRACTION": pretrain["WARMUP_FRACTION"],
                "BATCH_SIZE": pretrain["batch_sizes"][S][0],
                "LEARNING_RATES": [learning_rate],
                "CORRUPTION": corruption, "CORRUPTION_STRENGTH": strength, "MASK_PATCH_SIZE": patch_size,
                "NUM_EPOCHS": pretrain_epochs[0], "VAL_EVERY_N_EPOCHS": pretrain_epochs[3],
                "KNN_EVERY_N_EPOCHS": 1,
                **clean_pass, **toy_settings,
            }))

# =============================================================================
# SECTION 8: Stages "bracket", "pretrain_alt", "pretrain", "pretrain_double" and "pretrain_double2"
# What: one block for the five pretraining stages after the search. Per
#       autoencoder M (dae, ae) it starts from M's trial in the decision
#       "search" (corruption, strength, patch size, learning rate) and the
#       pretraining recipe, then:
#       bracket (stage 2): S_bracket_M with the rates [r/3, r, 3r] (r
#         unrounded, the other two rounded to 4 significant digits, with the
#         ratio V2_PRETRAIN bracket_ratio) and LR_AUTO_EXTEND, tuning length,
#         k-NN after every epoch;
#       pretrain_alt (stage 3): at the rate of "pretrain_lr", S_alt_M_aug
#         (AUGMENT true: crop and flip) and S_alt_M_batch (the other batch
#         size, same rate: Adam), tuning length, k-NN after every epoch. Both
#         alternatives are always written (4 configs); whether the larger
#         batch fits in memory is measured beforehand by stage batch_check
#         (amendment 10);
#       pretrain (stage 4): the decided recipe of "pretrain_recipe" as
#         S_M_half and S_M_full (half and full length), k-NN every epoch,
#         RESUME and SAVE_ENCODER on both; and S_random_init (folder
#         random_init), which saves the set's untrained encoder as
#         encoders/S_random_init.pt;
#       pretrain_double: for each model listed under "pretrain_t3":
#         to_double, S_M_double, the full run at twice its length;
#       pretrain_double2 (amendment 18): for each model that
#         V2_PRETRAIN_SECOND_DOUBLE lists and "pretrain_t3": to_double lists
#         (the DAE only), S_M_double2 in folder pretrain_double2, the full
#         run at four times its length, every other setting as the double
#         has it, in the same key order; nothing for any other model.
# Why:  the steps of plan section 5.5 for the AE and the DAE, which go
#       through the same procedure (T0). SAVE_ENCODER on the half runs keeps
#       the shorter run's encoder that stage pretrain_gain evaluates
#       (amendment 8). RESUME protects the long runs (plan 9.3). With
#       --smoke, the toy full DAE run gets INTERRUPT_AFTER_EPOCH, so the
#       resume path is tested (plan 9.5); no real config ever carries it.
#       The second doubling is the user's decision of 1/12 after the DAE's
#       double still failed T3 (plan 8.3); a setting that names the model,
#       not a rule, so no other model can get the run. The config is built
#       like the double's, so it equals byte for byte the file the real run
#       was started from by hand.
# =============================================================================
elif args.stage in ("bracket", "pretrain_alt", "pretrain", "pretrain_double", "pretrain_double2"):
    common = {
        "MODE": "pretrain", **set_block,
        "OPTIMIZER": pretrain["OPTIMIZER"], "WEIGHT_DECAY": pretrain["WEIGHT_DECAY"],
        "LR_SCHEDULE": pretrain["LR_SCHEDULE"], "WARMUP_FRACTION": pretrain["WARMUP_FRACTION"],
        "VAL_EVERY_N_EPOCHS": pretrain_epochs[3], **clean_pass,
    }
    base_batch, other_batch = pretrain["batch_sizes"][S]
    if args.stage == "pretrain":
        planned.append((os.path.join(config_root, S, "random_init", f"{S}_random_init.yaml"), {
            "RUN_NAME": f"{S}_random_init", "GROUP": "v2_random_init", "MODE": "random_init", **set_block,
            "SAVE_ENCODER_AS": f"encoders/{S}_random_init.pt", **toy_settings}))
    for model in ("dae", "ae"):
        trial = decisions["search"][model]
        corruption = {"CORRUPTION": trial["corruption"], "CORRUPTION_STRENGTH": trial["strength"],
                      "MASK_PATCH_SIZE": trial["patch_size"]}
        if args.stage == "bracket":
            r = trial["learning_rate"]
            ratio = pretrain["bracket_ratio"]
            run_name = f"{S}_bracket_{model}"
            planned.append((os.path.join(config_root, S, "bracket", f"{run_name}.yaml"), {
                "RUN_NAME": run_name, "GROUP": "v2_bracket", **common, **corruption,
                "BATCH_SIZE": base_batch,
                "LEARNING_RATES": [float(f"{r / ratio:.4g}"), r, float(f"{r * ratio:.4g}")],
                "LR_AUTO_EXTEND": True, **toy_extensions,
                "NUM_EPOCHS": pretrain_epochs[0], "KNN_EVERY_N_EPOCHS": 1, **toy_settings}))
        elif args.stage == "pretrain_alt":
            rate = decisions["pretrain_lr"][model]["learning_rate"]
            alternatives = {"aug": {"AUGMENT": True, "BATCH_SIZE": base_batch}, "batch": {"BATCH_SIZE": other_batch}}
            for name, change in alternatives.items():
                run_name = f"{S}_alt_{model}_{name}"
                planned.append((os.path.join(config_root, S, "pretrain_alt", f"{run_name}.yaml"), {
                    "RUN_NAME": run_name, "GROUP": "v2_pretrain_alt", **common, **corruption, **change,
                    "LEARNING_RATES": [rate],
                    "NUM_EPOCHS": pretrain_epochs[0], "KNN_EVERY_N_EPOCHS": 1, **toy_settings}))
        else:
            decided = decisions["pretrain_recipe"][model]
            final = {**common, **corruption, "AUGMENT": decided["augment"], "BATCH_SIZE": decided["batch_size"],
                     "LEARNING_RATES": [decided["learning_rate"]], "KNN_EVERY_N_EPOCHS": 1,
                     "RESUME": True, "SAVE_ENCODER": True}
            if args.stage == "pretrain":
                lengths = (("half", pretrain_epochs[1]), ("full", pretrain_epochs[2]))
                folder = "pretrain"
            elif args.stage == "pretrain_double":
                lengths = (("double", 2 * pretrain_epochs[2]),) if model in decisions["pretrain_t3"]["to_double"] else ()
                folder = "pretrain_double"
            else:
                doubled_twice = model in second_double and model in decisions["pretrain_t3"]["to_double"]
                lengths = (("double2", 4 * pretrain_epochs[2]),) if doubled_twice else ()
                folder = "pretrain_double2"
            for length, epochs in lengths:
                run_name = f"{S}_{model}_{length}"
                settings = {"RUN_NAME": run_name, "GROUP": f"v2_{folder}", **final, "NUM_EPOCHS": epochs,
                            **toy_settings}
                if args.smoke and run_name in config.SMOKE_OVERRIDES_V2["INTERRUPT_AFTER_EPOCH"]:
                    settings["INTERRUPT_AFTER_EPOCH"] = config.SMOKE_OVERRIDES_V2["INTERRUPT_AFTER_EPOCH"][run_name]
                planned.append((os.path.join(config_root, S, folder, f"{run_name}.yaml"), settings))

# =============================================================================
# SECTION 9: The cell stages "ft_tune", "ft_alt", "ft_half", "ft_full", "ft_double"
# What: one block for the five stages of the fine-tuning and from-scratch
#       cells of one dataset (--dataset). Per cell (starting encoder ST and
#       label fraction F of V2_CELLS): the starting encoder (the reported
#       DAE or AE encoder of "pretrain_models", or encoders/S_random_init.pt
#       for scratch), the cell recipe (SGD with momentum, cosine, warm-up,
#       crop and flip, no early stopping, the clean training pass), the
#       epochs of V2_EPOCHS ("ft" on Tiny-ImageNet, "ft_transfer" on
#       CIFAR-100) scaled by the supervised ratio, and the weight decay,
#       batch size and augmentation the cell tunes with: the base values
#       (Tiny-ImageNet, and CIFAR-100 under the full procedure) or, in the
#       reduced CIFAR-100 procedure, the values the same cell decided on
#       Tiny-ImageNet. Under SGD a grid is multiplied by (batch / base
#       batch) for another batch size. Then:
#       ft_tune (stage 5 / 9): S_fttune_D_ST_F, the grid with LR_AUTO_EXTEND,
#         tuning length;
#       ft_alt (stage 6): at the rate of "ft_lr_D", S_ftalt_D_ST_F_A for each
#         alternative of V2_FT (wdlow, wdhigh, aug = rrc_flip, batch with the
#         rate scaled), tuning length;
#       ft_half (stage 7): the 100% cells only, the decided recipe of
#         "ft_recipe_D" at half length, one run per name in V2_FT
#         half_augmentations: S_fthalf_D_ST_100_light (crop and flip) and
#         _strong (rrc_flip); any list other than ["light", "strong"] or
#         ["light"] stops the stage;
#       ft_half_lr (X5a, only when V2_HALF_LENGTH_LR lists "sup"; Tiny-
#         ImageNet only): the scratch 100% cell's half run of the decided
#         augmentation ("ft_aug_D") once more as ONE run with two rates, a
#         quarter and four times the decided rate: S_fthalflr_D_scratch_100
#         in folder ft_half_lr_D, with LR_AUTO_EXTEND false (no further rate:
#         the price is fixed). Only the names, the group, the list of rates
#         and that switch differ from the half run (no RESUME, no weights
#         kept, as there). Two rates in one run, not two one-rate runs: a
#         run whose only rate diverges writes no result and stops the chain,
#         while a several-rate run records a diverged rate and goes on. With
#         the setting off it writes nothing;
#       ft_full (stage 8 / 10): S_ft_D_ST_F at full length with the decided
#         recipe ("ft_recipe_D" and, for 100% cells, "ft_aug_D"; in the
#         reduced CIFAR-100 procedure the rate of "ft_lr_cifar" with the
#         Tiny-ImageNet recipe of the cell; under X5a the scratch 100%
#         Tiny-ImageNet cell at the rate of "ft_half_lr_tiny"), KEEP_WEIGHTS, RESUME on the 100%
#         cells, and SAVE_ENCODER_AS encoders/S_ft_D_scratch_100_encoder.pt
#         on the scratch 100% cell;
#       ft_double: for each cell listed under "ft_t3_D": to_double, the full
#         config at twice its length, S_ft_D_ST_F_double (the supervised
#         encoder then under encoders/<that name>_encoder.pt); a double whose
#         name is in V2_FAILED_RUNS is not written, with the notice
#         "skipped <run>: listed in V2_FAILED_RUNS" (amendment 19).
#       Tuning, alternative and half runs keep no weights.
# Why:  the steps of plan section 5.5 for every cell of a column alike (T0).
#       A toy CIFAR-100 cell that has no Tiny-ImageNet counterpart (the toy
#       lists differ, plan 7.4) falls back to the base recipe with a notice,
#       so the toy chain can run; this fallback exists only with --smoke. In
#       a real run such a cell stops the script, naming the cell. A run that
#       failed at every rate would fail again in the same way, so a listed
#       double is left out; its cell is then reported at its full run.
# =============================================================================
elif args.stage in CELL_STAGES:
    if D == "cifar" and reduced and args.stage in ("ft_alt", "ft_half"):
        raise SystemExit(f"Stopped: the reduced CIFAR-100 procedure has no stage {args.stage} "
                         "(V2_TRANSFER_PROCEDURE is 'reduced'). Nothing was written.")
    # The half-length runs of a 100% cell (plan 3.5 cut 5 and 7.2): the one place that names them.
    half_augmentations = cell_ft["half_augmentations"]
    allowed_half_augmentations = [["light", "strong"], ["light"]]
    if args.stage == "ft_half" and half_augmentations not in allowed_half_augmentations:
        raise SystemExit(f"Stopped: V2_FT['half_augmentations'] is {half_augmentations!r}; allowed values are "
                         f"{allowed_half_augmentations}. Nothing was written.")
    ft_epochs = epochs_of_set["ft" if D == "tiny" else "ft_transfer"]
    sgd = cell_ft["OPTIMIZER"] == "sgd"
    for start, fractions in recipe["V2_CELLS"][D].items():
        for fraction in fractions:
            # --- Step 1: what every config of this cell shares -----------------------------------
            cell = f"{start}_{fraction}"
            epochs = scale_epochs(ft_epochs[fraction], ratio_sup)
            base_batch, other_batch = cell_ft["batch_sizes"][fraction]
            weight_decays = cell_ft["weight_decays"][fraction]
            if start == "scratch":
                encoder_file = f"encoders/{S}_random_init.pt"
            else:
                encoder_file = decisions["pretrain_models"][start]["encoder_file"]
            shared = {
                "MODE": "finetune", **set_block, "DATASET": datasets[D], "LABEL_FRACTION": fraction,
                "ENCODER_PATH": encoder_file,
                "OPTIMIZER": cell_ft["OPTIMIZER"], "MOMENTUM": cell_ft["MOMENTUM"],
                "LR_SCHEDULE": cell_ft["LR_SCHEDULE"], "WARMUP_FRACTION": cell_ft["WARMUP_FRACTION"],
                "AUGMENT": True, "EARLY_STOPPING_PATIENCE": None, "VAL_EVERY_N_EPOCHS": epochs[3], **clean_pass,
            }

            # --- Step 2: the weight decay, batch size and augmentation this cell tunes with ----------
            weight_decay, batch, augment_kind = weight_decays[0], base_batch, "crop_flip"
            if D == "cifar" and reduced:
                if cell in decisions["ft_recipe_tiny"]:
                    tiny_recipe = decisions["ft_recipe_tiny"][cell]
                    weight_decay, batch = tiny_recipe["weight_decay"], tiny_recipe["batch_size"]
                    augment_kind = (decisions["ft_aug_tiny"][cell]["augment_kind"] if fraction == 100
                                    else tiny_recipe["augment_kind"])
                elif args.smoke:
                    print(f"Notice: the cell {cell} has no Tiny-ImageNet recipe (toy cell lists differ); "
                          "it uses the base weight decay, batch size and augmentation")
                else:
                    raise SystemExit(f"Stopped: the CIFAR-100 cell {cell} has no Tiny-ImageNet recipe in "
                                     "'ft_recipe_tiny', which the reduced procedure needs. Nothing was written.")
            grid = [float(f"{rate * batch / base_batch:.6g}") if sgd else rate for rate in cell_ft["learning_rates"]]
            tuning = {**shared, "WEIGHT_DECAY": weight_decay, "BATCH_SIZE": batch, "AUGMENT_KIND": augment_kind,
                      "KEEP_WEIGHTS": False, "NUM_EPOCHS": epochs[0]}

            # --- Step 3: the runs of the stage -------------------------------------------------------
            runs = []  # (folder, run name, settings)
            if args.stage == "ft_tune":
                runs.append((f"ft_tune_{D}", f"{S}_fttune_{D}_{cell}", {
                    **tuning, "LEARNING_RATES": grid, "LR_AUTO_EXTEND": True, **toy_extensions}))
            elif args.stage == "ft_alt":
                rate = decisions[f"ft_lr_{D}"][cell]["learning_rate"]
                changes = {
                    "wdlow": {"WEIGHT_DECAY": weight_decays[1], "LEARNING_RATES": [rate]},
                    "wdhigh": {"WEIGHT_DECAY": weight_decays[2], "LEARNING_RATES": [rate]},
                    "aug": {"AUGMENT_KIND": "rrc_flip", "LEARNING_RATES": [rate]},
                    "batch": {"BATCH_SIZE": other_batch,
                              "LEARNING_RATES": [float(f"{rate * other_batch / base_batch:.6g}") if sgd else rate]},
                }
                for name in cell_ft["alternatives"][fraction]:
                    runs.append((f"ft_alt_{D}", f"{S}_ftalt_{D}_{cell}_{name}", {**tuning, **changes[name]}))
            elif args.stage == "ft_half":
                if fraction == 100:
                    decided = decisions[f"ft_recipe_{D}"][cell]
                    kinds = {"light": "crop_flip", "strong": "rrc_flip"}
                    for name in half_augmentations:
                        kind = kinds[name]
                        runs.append((f"ft_half_{D}", f"{S}_fthalf_{D}_{cell}_{name}", {
                            **tuning, "WEIGHT_DECAY": decided["weight_decay"], "BATCH_SIZE": decided["batch_size"],
                            "LEARNING_RATES": [decided["learning_rate"]], "AUGMENT_KIND": kind,
                            "NUM_EPOCHS": epochs[1]}))
            elif args.stage == "ft_half_lr":
                # X5a: the half run of the decided augmentation, one run at a quarter and at four times its rate.
                if half_lr_sup and cell == "scratch_100":
                    decided = decisions[f"ft_recipe_{D}"][cell]
                    rate = decided["learning_rate"]
                    runs.append((f"ft_half_lr_{D}", f"{S}_fthalflr_{D}_{cell}", {
                        **tuning, "WEIGHT_DECAY": decided["weight_decay"], "BATCH_SIZE": decided["batch_size"],
                        "LEARNING_RATES": [float(f"{rate * 0.25:.6g}"), float(f"{rate * 4.0:.6g}")],
                        "AUGMENT_KIND": decisions[f"ft_aug_{D}"][cell]["augment_kind"],
                        "NUM_EPOCHS": epochs[1], "LR_AUTO_EXTEND": False}))
            else:
                if D == "cifar" and reduced:
                    final = {"WEIGHT_DECAY": weight_decay, "BATCH_SIZE": batch, "AUGMENT_KIND": augment_kind,
                             "LEARNING_RATES": [decisions["ft_lr_cifar"][cell]["learning_rate"]]}
                else:
                    decided = decisions[f"ft_recipe_{D}"][cell]
                    final = {"WEIGHT_DECAY": decided["weight_decay"], "BATCH_SIZE": decided["batch_size"],
                             "AUGMENT_KIND": (decisions[f"ft_aug_{D}"][cell]["augment_kind"] if fraction == 100
                                              else decided["augment_kind"]),
                             "LEARNING_RATES": [decided["learning_rate"]]}
                    if D == "tiny" and half_lr_sup and cell in decisions["ft_half_lr_tiny"]:
                        final["LEARNING_RATES"] = [decisions["ft_half_lr_tiny"][cell]["learning_rate"]]
                final.update({"KEEP_WEIGHTS": True, "NUM_EPOCHS": epochs[2]})
                if fraction == 100:
                    final["RESUME"] = True
                run_name = f"{S}_ft_{D}_{cell}"
                folder = f"ft_{D}"
                if args.stage == "ft_double":
                    final["NUM_EPOCHS"] = 2 * epochs[2]
                    run_name, folder = run_name + "_double", f"ft_double_{D}"
                if start == "scratch" and fraction == 100:
                    final["SAVE_ENCODER_AS"] = f"encoders/{run_name}_encoder.pt"
                # Amendment 19: a double listed in V2_FAILED_RUNS (every rate diverged) is not written again.
                listed = args.stage == "ft_double" and run_name in recipe["V2_FAILED_RUNS"]
                if listed and cell in decisions[f"ft_t3_{D}"]["to_double"]:
                    print(f"skipped {run_name}: listed in V2_FAILED_RUNS")
                elif args.stage == "ft_full" or cell in decisions[f"ft_t3_{D}"]["to_double"]:
                    runs.append((folder, run_name, {**shared, **final}))
            for folder, run_name, settings in runs:
                planned.append((os.path.join(config_root, S, folder, f"{run_name}.yaml"),
                                {"RUN_NAME": run_name, "GROUP": f"v2_{folder}", **settings, **toy_settings}))

# =============================================================================
# SECTION 9b: Stage "ft_short" - the reruns of rule R3 (amendment 19)
# What: for every cell of the dataset (--dataset) that "ft_t3_D" does not
#       list under to_double: shorter_run_candidate on the cell's stored
#       entry names the half-length run that rule R3 asks to be run again,
#       or nothing. The rerun is <the entry's full_run>_short in folder
#       ft_short_D (GROUP v2_ft_short_D); a name in V2_FAILED_RUNS is
#       skipped with the notice "skipped <run>: listed in V2_FAILED_RUNS".
#       Its settings are those of the half-length run's own config file
#       (exactly one file <config root>/S/*/<half run>.yaml; none or several
#       stop the stage), with RUN_NAME, GROUP, LEARNING_RATES (the one rate
#       of the full run's config file <config root>/S/ft_D/<full run>.yaml; a
#       list of another length stops the stage), KEEP_WEIGHTS true,
#       LR_AUTO_EXTEND false (only where the source has the key) and, for a
#       from-scratch 100% cell, SAVE_ENCODER_AS encoders/<rerun>_encoder.pt.
#       No other key is added, removed or changed. With nothing to write it
#       prints "0 written, 0 unchanged" and creates no folder.
# Why:  rule R3 (plan 5.4): a half-length run that was higher than its full
#       run by SHORTER_RUN_MARGIN was a tuning run and kept no weights, so
#       it is run once more as it was, at the cell's one rate and with its
#       weights kept, and the rerun's own value decides in "ft_models".
#       Copying the source's own file keeps every setting of the run that
#       asked for it; the full run's file gives the rate the cell uses.
#       Stage, decision and budget call the same helper on the same stored
#       entry, so they agree on which reruns exist. A from-scratch 100% cell
#       saves its encoder, which the sup rows read (only the toy run reaches
#       this).
# =============================================================================
elif args.stage == "ft_short":
    t3 = decisions[f"ft_t3_{D}"]
    for start, fractions in recipe["V2_CELLS"][D].items():
        for fraction in fractions:
            cell = f"{start}_{fraction}"
            if cell in t3["to_double"]:
                continue
            half = shorter_run_candidate(t3["models"][cell], False, recipe["SHORTER_RUN_MARGIN"])
            if half is None:
                continue
            full = t3["models"][cell]["full_run"]
            run_name = f"{full}_short"
            if run_name in recipe["V2_FAILED_RUNS"]:
                print(f"skipped {run_name}: listed in V2_FAILED_RUNS")
                continue
            sources = sorted(glob.glob(os.path.join(config_root, S, "*", f"{half}.yaml")))
            if len(sources) != 1:
                raise SystemExit(f"Stopped: the rerun {run_name} needs exactly one config file of {half}, and "
                                 f"{len(sources)} were found. Nothing was written.")
            full_path = os.path.join(config_root, S, f"ft_{D}", f"{full}.yaml")
            if not os.path.exists(full_path):
                raise SystemExit(f"Stopped: the rerun {run_name} needs {full_path}, which does not exist. "
                                 "Nothing was written.")
            with open(sources[0]) as f:
                settings = yaml.safe_load(f)
            with open(full_path) as f:
                rates = yaml.safe_load(f)["LEARNING_RATES"]
            if len(rates) != 1:
                raise SystemExit(f"Stopped: the full run {full} lists {len(rates)} learning rates, not one, so the "
                                 f"rate of the rerun {run_name} is not known. Nothing was written.")
            settings.update({"RUN_NAME": run_name, "GROUP": f"v2_ft_short_{D}", "LEARNING_RATES": list(rates),
                             "KEEP_WEIGHTS": True})
            if "LR_AUTO_EXTEND" in settings:
                settings["LR_AUTO_EXTEND"] = False
            if start == "scratch" and fraction == 100:
                settings["SAVE_ENCODER_AS"] = f"encoders/{run_name}_encoder.pt"
            planned.append((os.path.join(config_root, S, f"ft_short_{D}", f"{run_name}.yaml"), settings))

# =============================================================================
# SECTION 10: The probe stages "probe_tune", "probe_alt", "probe_full", "probe_double"
# What: one block for the four stages of the linear probes (stage 11). Per
#       dataset D and row E of frozen_rows(V2_ROWS, BN_RECALIBRATE): the
#       frozen encoder (the set's untrained encoder for "random", its
#       default-statistics file encoders/S_random_init_rawbn.pt for
#       "random_raw", amendment 9; the reported AE or DAE encoder of
#       "pretrain_models", the supervised encoder of the same dataset from
#       "ft_models_D" for "sup"), the probe recipe (SGD, cosine, warm-up,
#       CACHE_FEATURES, no early stopping, the clean training pass), and
#       the epochs of V2_EPOCHS "probe" (ratio 1.0). Then:
#       probe_tune: S_lptune_D_E, the grid with LR_AUTO_EXTEND, base batch
#         size and weight decay, tuning (= half) length;
#       probe_alt: at the rate of "probe_lr", S_lpalt_D_E_A for each
#         alternative (wdlow, wdhigh, batch with the rate scaled);
#       probe_full: S_lp_D_E, the decided recipe of "probe_recipe" at full
#         length, KEEP_WEIGHTS;
#       probe_double: for each probe listed under "probe_t3": to_double,
#         S_lp_D_E_double at twice the full length.
# Why:  the four probes of a dataset go through the same procedure (T0). A
#       probe trains on cached features, so its epochs do not depend on the
#       encoder (plan section 6.2).
# =============================================================================
elif args.stage in ("probe_tune", "probe_alt", "probe_full", "probe_double"):
    base_batch, other_batch = probe["batch_sizes"]
    for dataset in ("tiny", "cifar"):
        for row in frozen_rows(recipe["V2_ROWS"][dataset], set_block["BN_RECALIBRATE"]):
            # --- Step 1: the encoder and the shared settings ----------------------------------------
            model = f"{dataset}_{row}"
            if row == "random":
                encoder_file = f"encoders/{S}_random_init.pt"
            elif row == "random_raw":
                encoder_file = f"encoders/{S}_random_init_rawbn.pt"
            elif row == "sup":
                encoder_file = decisions[f"ft_models_{dataset}"]["scratch_100"]["encoder_file"]
            else:
                encoder_file = decisions["pretrain_models"][row]["encoder_file"]
            shared = {
                "MODE": "linear_probe", **set_block, "DATASET": datasets[dataset], "ENCODER_PATH": encoder_file,
                "OPTIMIZER": probe["OPTIMIZER"], "MOMENTUM": probe["MOMENTUM"], "LR_SCHEDULE": probe["LR_SCHEDULE"],
                "WARMUP_FRACTION": probe["WARMUP_FRACTION"], "CACHE_FEATURES": True,
                "EARLY_STOPPING_PATIENCE": None, "VAL_EVERY_N_EPOCHS": probe_epochs[3], **clean_pass,
            }
            tuning = {**shared, "WEIGHT_DECAY": probe["weight_decays"][0], "BATCH_SIZE": base_batch,
                      "KEEP_WEIGHTS": False, "NUM_EPOCHS": probe_epochs[0]}

            # --- Step 2: the runs of the stage ----------------------------------------------------------
            runs = []  # (folder, run name, settings)
            if args.stage == "probe_tune":
                runs.append(("probe_tune", f"{S}_lptune_{model}", {
                    **tuning, "LEARNING_RATES": list(probe["learning_rates"]), "LR_AUTO_EXTEND": True,
                    **toy_extensions}))
            elif args.stage == "probe_alt":
                rate = decisions["probe_lr"][model]["learning_rate"]
                changes = {
                    "wdlow": {"WEIGHT_DECAY": probe["weight_decays"][1], "LEARNING_RATES": [rate]},
                    "wdhigh": {"WEIGHT_DECAY": probe["weight_decays"][2], "LEARNING_RATES": [rate]},
                    "batch": {"BATCH_SIZE": other_batch,
                              "LEARNING_RATES": [float(f"{rate * other_batch / base_batch:.6g}")]},
                }
                for name in probe["alternatives"]:
                    runs.append(("probe_alt", f"{S}_lpalt_{model}_{name}", {**tuning, **changes[name]}))
            else:
                decided = decisions["probe_recipe"][model]
                final = {**shared, "WEIGHT_DECAY": decided["weight_decay"], "BATCH_SIZE": decided["batch_size"],
                         "LEARNING_RATES": [decided["learning_rate"]], "KEEP_WEIGHTS": True,
                         "NUM_EPOCHS": probe_epochs[2]}
                if args.stage == "probe_full":
                    runs.append(("probe", f"{S}_lp_{model}", final))
                elif model in decisions["probe_t3"]["to_double"]:
                    runs.append(("probe_double", f"{S}_lp_{model}_double", {**final, "NUM_EPOCHS": 2 * probe_epochs[2]}))
            for folder, run_name, settings in runs:
                planned.append((os.path.join(config_root, S, folder, f"{run_name}.yaml"),
                                {"RUN_NAME": run_name, "GROUP": f"v2_{folder}", **settings, **toy_settings}))

# =============================================================================
# SECTION 10b: Stage "second_seed" - the second seed of the AE and the DAE (X4a)
# What: only when V2_SECOND_SEED lists "ae_dae" (otherwise it writes
#       nothing). Per autoencoder M (dae, ae), with SEED 43 and names ending
#       in _s43:
#       folder second_seed_a: a copy of the reported pretraining config of
#         "pretrain_models" (the double's config when M was doubled), with
#         only RUN_NAME (<reported run>_s43), GROUP and SEED changed (and,
#         on the toy problem, INTERRUPT_AFTER_EPOCH left out). The run saves
#         its encoder as encoders/<that run name>.pt, as every pretraining
#         run with SAVE_ENCODER does;
#       folder second_seed_b: the hold-out k-NN of that encoder on
#         Tiny-ImageNet, S_knn_tiny_M_s43 (the settings of S_knn_tiny_M of
#         stage frozen), and for each dataset whose V2_ROWS lists M a
#         full-length probe, S_lp_D_M_s43: a copy of the full probe config
#         <config root>/S/probe/S_lp_D_M.yaml (the decided probe recipe at
#         full length) with only RUN_NAME, GROUP, SEED, ENCODER_PATH and
#         KEEP_WEIGHTS (false) changed. A missing probe config stops the
#         stage before anything is written.
# Why:  plan 8.3, X4a: whether the difference between the AE and the DAE is
#       larger than the difference between two seeds of the same model.
#       Copying the configs of the reported runs keeps every setting of the
#       first seed; only the seed differs. The interruption is a test of the
#       resume path of r18_dae_full, not part of its settings, so a copy
#       does not take it. No config of this stage reads the test split, and
#       no decision reads its results.
# =============================================================================
elif args.stage == "second_seed":
    runs = []  # (folder, run name, settings)
    if second_seed_ae_dae:
        for model in ("dae", "ae"):
            with open(decisions["pretrain_models"][model]["config_file"]) as f:
                settings = yaml.safe_load(f)
            run_name = f"{settings['RUN_NAME']}_s43"
            settings.pop("INTERRUPT_AFTER_EPOCH", None)
            settings.update({"RUN_NAME": run_name, "GROUP": "v2_second_seed_a", "SEED": 43})
            planned.append((os.path.join(config_root, S, "second_seed_a", f"{run_name}.yaml"), settings))
            encoder_file = f"encoders/{run_name}.pt"
            runs.append(("second_seed_b", f"{S}_knn_tiny_{model}_s43", {
                "MODE": "knn", **set_block, "DATASET": datasets["tiny"], "ENCODER_PATH": encoder_file, "SEED": 43}))
            for dataset in ("tiny", "cifar"):
                if model not in recipe["V2_ROWS"][dataset]:
                    continue
                probe_file = os.path.join(config_root, S, "probe", f"{S}_lp_{dataset}_{model}.yaml")
                if not os.path.exists(probe_file):
                    raise SystemExit(f"Stopped: the stage second_seed needs the probe config {probe_file}, which "
                                     "does not exist. Nothing was written.")
                with open(probe_file) as f:
                    probe_settings = yaml.safe_load(f)
                probe_settings.update({"RUN_NAME": f"{S}_lp_{dataset}_{model}_s43", "GROUP": "v2_second_seed_b",
                                       "ENCODER_PATH": encoder_file, "KEEP_WEIGHTS": False, "SEED": 43})
                planned.append((os.path.join(config_root, S, "second_seed_b", f"{S}_lp_{dataset}_{model}_s43.yaml"),
                                probe_settings))
    for folder, run_name, settings in runs:
        planned.append((os.path.join(config_root, S, folder, f"{run_name}.yaml"),
                        {"RUN_NAME": run_name, "GROUP": f"v2_{folder}", **settings, **toy_settings}))

# =============================================================================
# SECTION 10c: Stage "evidence" - the three evidence runs (amendment 19)
# What: only when V2_EVIDENCE lists "sup_strong" (otherwise it writes
#       nothing). For tiny and for cifar the source is the config of the
#       from-scratch 100% cell, <config root>/S/ft_D/S_ft_D_scratch_100.yaml
#       (a missing file stops the stage, naming it). Each copy drops
#       SAVE_ENCODER_AS and sets RUN_NAME S_evidence_D_sup_strong, GROUP
#       v2_evidence and AUGMENT_KIND rrc_flip; for tiny a second copy,
#       S_evidence_tiny_sup_strong_double, also sets NUM_EPOCHS to twice the
#       source's. KEEP_WEIGHTS and RESUME stay as the source has them.
#       Folder evidence. It needs no decision and no freeze file.
# Why:  plan 8.3: the from-scratch 100% cell has the light augmentation,
#       the DAE's 100% cell the strong one (and on Tiny-ImageNet twice the
#       length), so the reported difference could come from the recipe and
#       not from the start. These runs are that cell with the DAE cell's
#       recipe. They run after the test read, on the hold-out only; no
#       decision, no reported model and no main table reads them. Without
#       SAVE_ENCODER_AS no encoder file is written, so the frozen encoders
#       of the from-scratch cells cannot be written over; RESUME lets an
#       interrupted run go on from its last finished epoch, which needs the
#       kept weights.
# =============================================================================
elif args.stage == "evidence":
    if "sup_strong" in recipe["V2_EVIDENCE"]:
        for dataset in ("tiny", "cifar"):
            source_path = os.path.join(config_root, S, f"ft_{dataset}", f"{S}_ft_{dataset}_scratch_100.yaml")
            if not os.path.exists(source_path):
                raise SystemExit(f"Stopped: the stage evidence needs {source_path} (stage ft_full). "
                                 "Nothing was written.")
            with open(source_path) as f:
                source = yaml.safe_load(f)
            source.pop("SAVE_ENCODER_AS", None)
            copies = [(f"{S}_evidence_{dataset}_sup_strong", source["NUM_EPOCHS"])]
            if dataset == "tiny":
                copies.append((f"{S}_evidence_tiny_sup_strong_double", 2 * source["NUM_EPOCHS"]))
            for run_name, epochs in copies:
                settings = {**source, "RUN_NAME": run_name, "GROUP": "v2_evidence", "AUGMENT_KIND": "rrc_flip",
                            "NUM_EPOCHS": epochs}
                planned.append((os.path.join(config_root, S, "evidence", f"{run_name}.yaml"), settings))

# =============================================================================
# SECTION 11: The evaluation stages "pretrain_gain", "frozen", "severity_pilot", "test"
# What: Step 1 names, per dataset and row, the encoder file, and per model
#       the reported classifier file (from the decisions). Step 2 makes the
#       k-NN template (MODE knn on the dataset, the set's block, hold-out
#       only) and the robustness template (MODE robustness on Tiny-ImageNet,
#       the DAE's own corruption of "pretrain_recipe" as the seen control,
#       V2_ROBUSTNESS_SEVERITIES, and BATCH_SIZE = FEATURE_BATCH_SIZE because
#       run_robustness batches by BATCH_SIZE). Then:
#       pretrain_gain (stage 11b): for each autoencoder row of a dataset,
#         S_gain_lp_D_M, the reported probe's own config file with only the
#         run name, the group, ENCODER_PATH (the shorter run's encoder of
#         "pretrain_models": shorter_encoder_path) and KEEP_WEIGHTS false
#         changed; and for each autoencoder row of CIFAR-100,
#         S_gain_knn_cifar_M, the k-NN template with that encoder;
#       The rows are those of frozen_rows: with BN_RECALIBRATE the row
#         random_raw (encoders/S_random_init_rawbn.pt, the untrained encoder
#         with default statistics) follows random (amendment 9); stage
#         pretrain_gain and the retrieval run keep V2_ROWS.
#       frozen (stage 12): S_knn_D_E for every row, S_knn_tiny_E_rawbn (the
#         encoder's _rawbn file) when the set re-estimates batch-norm, for
#         every row but random and random_raw (row random_raw is that twin), the
#         layer check S_layers_E on Tiny-ImageNet with the candidates of plan
#         5.2, and the severity check S_severity_pilot (the supervised
#         Tiny-ImageNet probe on the hold-out);
#       severity_pilot: S_severity_pilot_b with the current
#         V2_ROBUSTNESS_SEVERITIES (only if Gate D asks for it);
#       test (stage 13): only with the freeze file (Section 3), 44 configs for r18
#         that each set USE_TEST_SPLIT and REQUIRE_FREEZE_FILE:
#         S_test_ft_D_ST_F and S_test_lp_D_E (mode test_classifier on the
#         reported classifiers), S_test_knn_D_E, S_test_retrieval (the DAE,
#         the AE and the supervised Tiny-ImageNet encoders) and
#         S_test_robust_E (the Tiny-ImageNet probes, with the severities
#         stored by "standard": the second severity pilot's when it exists).
# Why:  every number of stages 11b and 12 is measured on the hold-out, the
#       same way as the number it is set beside (plan 5.4). The test configs
#       are the only ones that unlock the test split, and each one refuses
#       to start without the freeze file (plan 5.10).
# =============================================================================
elif args.stage in ("pretrain_gain", "frozen", "severity_pilot", "test"):
    # --- Step 1: encoders and classifiers --------------------------------------------------
    row_encoders = {}
    for dataset in ("tiny", "cifar"):
        for row in frozen_rows(recipe["V2_ROWS"][dataset], set_block["BN_RECALIBRATE"]):
            if row == "random":
                row_encoders[(dataset, row)] = f"encoders/{S}_random_init.pt"
            elif row == "random_raw":
                row_encoders[(dataset, row)] = f"encoders/{S}_random_init_rawbn.pt"
            elif row == "sup":
                row_encoders[(dataset, row)] = decisions[f"ft_models_{dataset}"]["scratch_100"]["encoder_file"]
            else:
                row_encoders[(dataset, row)] = decisions["pretrain_models"][row]["encoder_file"]
    probes = decisions["probe_models"]

    # --- Step 2: the k-NN and robustness templates ---------------------------------------------
    dae = decisions["pretrain_recipe"]["dae"]
    robustness = {
        "MODE": "robustness", **set_block, "DATASET": "tiny_imagenet", "BATCH_SIZE": set_block["FEATURE_BATCH_SIZE"],
        "SEEN_CORRUPTION": dae["corruption"], "SEEN_STRENGTH": dae["strength"], "SEEN_PATCH_SIZE": dae["patch_size"],
        "ROBUSTNESS_SEVERITIES": recipe["V2_ROBUSTNESS_SEVERITIES"],
    }
    runs = []  # (folder, run name, settings)

    # --- Step 3: the runs of the stage -----------------------------------------------------------
    if args.stage == "pretrain_gain":
        for dataset in ("tiny", "cifar"):
            for model in ("ae", "dae"):
                if model not in recipe["V2_ROWS"][dataset]:
                    continue
                shorter = decisions["pretrain_models"][model]["shorter_encoder_path"]
                with open(probes[f"{dataset}_{model}"]["config_file"]) as f:
                    settings = yaml.safe_load(f)
                settings.pop("RUN_NAME")  # the run name and the group are set below, like every other run's
                settings.pop("GROUP")
                settings.update({"ENCODER_PATH": shorter, "KEEP_WEIGHTS": False})
                runs.append(("pretrain_gain", f"{S}_gain_lp_{dataset}_{model}", settings))
                if dataset == "cifar":
                    runs.append(("pretrain_gain", f"{S}_gain_knn_cifar_{model}", {
                        "MODE": "knn", **set_block, "DATASET": datasets["cifar"], "ENCODER_PATH": shorter}))
    elif args.stage == "frozen":
        for dataset in ("tiny", "cifar"):
            for row in frozen_rows(recipe["V2_ROWS"][dataset], set_block["BN_RECALIBRATE"]):
                encoder_file = row_encoders[(dataset, row)]
                runs.append(("knn", f"{S}_knn_{dataset}_{row}", {
                    "MODE": "knn", **set_block, "DATASET": datasets[dataset], "ENCODER_PATH": encoder_file}))
                if dataset == "tiny" and set_block["BN_RECALIBRATE"] and row not in ("random", "random_raw"):
                    runs.append(("knn", f"{S}_knn_tiny_{row}_rawbn", {
                        "MODE": "knn", **set_block, "DATASET": datasets["tiny"],
                        "ENCODER_PATH": encoder_file[: -len(".pt")] + "_rawbn.pt"}))
        candidates = (["stage1_gap", "stage2_gap", "stage3_gap", "stage4_pool2", "latent"]
                      if set_block["ENCODER"].startswith("resnet18") else list(recipe["LAYER_CANDIDATES"]))
        for row in frozen_rows(recipe["V2_ROWS"]["tiny"], set_block["BN_RECALIBRATE"]):
            runs.append(("layer_check", f"{S}_layers_{row}", {
                "MODE": "layer_check", **set_block, "DATASET": datasets["tiny"],
                "ENCODER_PATH": row_encoders[("tiny", row)], "LAYER_CANDIDATES": candidates}))
        runs.append(("severity_pilot", f"{S}_severity_pilot", {
            **robustness, "CLASSIFIER_PATH": probes["tiny_sup"]["classifier_file"]}))
    elif args.stage == "severity_pilot":
        runs.append(("severity_pilot", f"{S}_severity_pilot_b", {
            **robustness, "CLASSIFIER_PATH": probes["tiny_sup"]["classifier_file"]}))
    else:
        lock = {"USE_TEST_SPLIT": True, "REQUIRE_FREEZE_FILE": freeze_file}
        for dataset in ("tiny", "cifar"):
            for cell, entry in decisions[f"ft_models_{dataset}"].items():
                runs.append(("test_classifier", f"{S}_test_ft_{dataset}_{cell}", {
                    "MODE": "test_classifier", **set_block, "DATASET": datasets[dataset],
                    "LABEL_FRACTION": entry["label_fraction"], "CLASSIFIER_PATH": entry["classifier_file"], **lock}))
            for row in frozen_rows(recipe["V2_ROWS"][dataset], set_block["BN_RECALIBRATE"]):
                runs.append(("test_classifier", f"{S}_test_lp_{dataset}_{row}", {
                    "MODE": "test_classifier", **set_block, "DATASET": datasets[dataset],
                    "CLASSIFIER_PATH": probes[f"{dataset}_{row}"]["classifier_file"], **lock}))
                runs.append(("test_knn", f"{S}_test_knn_{dataset}_{row}", {
                    "MODE": "knn", **set_block, "DATASET": datasets[dataset],
                    "ENCODER_PATH": row_encoders[(dataset, row)], **lock}))
        names = {"dae": "DAE", "ae": "Plain AE", "sup": "Supervised"}
        runs.append(("test_retrieval", f"{S}_test_retrieval", {
            "MODE": "retrieval", **set_block, "DATASET": datasets["tiny"],
            "ENCODER_PATHS": {names[row]: row_encoders[("tiny", row)] for row in ("dae", "ae", "sup")
                              if row in recipe["V2_ROWS"]["tiny"]}, **lock}))
        severity = decisions.get("severity_pilot_b") or decisions["severity_pilot"]
        for row in frozen_rows(recipe["V2_ROWS"]["tiny"], set_block["BN_RECALIBRATE"]):
            runs.append(("test_robustness", f"{S}_test_robust_{row}", {
                **robustness, "ROBUSTNESS_SEVERITIES": severity["severities"],
                "CLASSIFIER_PATH": probes[f"tiny_{row}"]["classifier_file"], **lock}))
    for folder, run_name, settings in runs:
        planned.append((os.path.join(config_root, S, folder, f"{run_name}.yaml"),
                        {"RUN_NAME": run_name, "GROUP": f"v2_{folder}", **settings, **toy_settings}))

# =============================================================================
# SECTION 12: Check, then write the planned files
# What: hands the planned files to write_config_files, which writes only the
#       new or changed ones and prints the counts. A stage with nothing to
#       write (a double stage whose list is empty) prints "0 written".
# Why:  one helper holds the rules for every stage: a file is rewritten only
#       if its content changes, and a finished real run's config is never
#       changed.
# =============================================================================
label = f"make_configs_v2.py {args.stage}"
for flag, value in (("--set", S), ("--dataset", D), ("--round", args.round), ("--variant", args.variant)):
    if value is not None:
        label += f" {flag} {value}"
write_config_files(planned, label + (" --smoke" if args.smoke else ""))
