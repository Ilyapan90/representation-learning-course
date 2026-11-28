"""Write the config files of one stage: python make_configs.py {tuning|final|evaluation|bonus} [--smoke]

Every run of the project has its own YAML file under configs/<group>/. This
script writes them from the recipe settings in config.py, so the files can be
regenerated and checked at any time. With --smoke the same run list is shrunk
by config.SMOKE_OVERRIDES and written under configs/smoke/<group>/.
Stages: "tuning" (the search trials), "final" (selects the DAE from the tuning
results and writes the two final pretraining runs and results/selection.json),
"evaluation" (random init, pilots, fine-tuning, k-NN, probes, layer check,
retrieval), "bonus" (the two severity pilots and the robustness runs, from
the selection).
"""

# =============================================================================
# SECTION 1: Imports, arguments and the recipe
# What: reads the stage and the --smoke flag, and builds the recipe: every
#       upper-case setting of config.py, with SMOKE_OVERRIDES on top for
#       --smoke.
# Why:  one recipe dictionary means the smoke path uses exactly the same
#       code as the real stage, only with smaller numbers.
# =============================================================================
import argparse
import json
import math
import os

import numpy as np
import yaml

import config
from helpers.load_results import load_results

parser = argparse.ArgumentParser(description="Write the config files of one stage.")
parser.add_argument("stage", choices=["tuning", "final", "evaluation", "bonus"], help="which stage's config files to write")
parser.add_argument("--smoke", action="store_true", help="write the toy-sized copies under configs/smoke/")
args = parser.parse_args()

recipe = {name: getattr(config, name) for name in dir(config) if name.isupper()}
if args.smoke:
    recipe.update(config.SMOKE_OVERRIDES)
config_root = os.path.join("configs", "smoke") if args.smoke else "configs"
# The smoke overrides that are run settings: they go into every toy config file,
# so a toy run reads 10 classes and writes under smoke_outputs/.
SMOKE_RUN_SETTINGS = ("OUTPUT_ROOT", "CLASS_LIMIT", "IMAGE_LOG_EVERY_N_EPOCHS", "LOG_EVERY_N_STEPS")
smoke_settings = {name: config.SMOKE_OVERRIDES[name] for name in SMOKE_RUN_SETTINGS} if args.smoke else {}
planned = []  # (path, settings) of every file this call should write

# =============================================================================
# SECTION 2: Stage "tuning" - the 30 search trials, the timing trial, the reproduction check
# What: seeded, stratified random search: for each of the six families, the
#       learning-rate range (log scale) and the strength range are each cut
#       into TUNING_ROUNDS equal strata; each round takes one stratum of each
#       in a random pairing and draws a uniform value inside it.
# Why:  with five trials per family, plain random sampling can put several
#       trials at almost the same learning rate; stratifying guarantees even
#       coverage of each range (Latin hypercube sampling within the family).
#       The draw order is the one written in plan section 4.4 (u2 is drawn for
#       "none" too), so the files can be regenerated and checked exactly.
# =============================================================================
if args.stage == "tuning":
    rng = np.random.default_rng(recipe["TUNING_SEED"])
    rounds = recipe["TUNING_ROUNDS"]
    lr_low, lr_high = recipe["TUNING_LR_RANGE"]
    for family in sorted(recipe["TUNING_FAMILIES"]):
        corruption, patch_size = recipe["TUNING_FAMILIES"][family]
        lr_strata = rng.permutation(rounds)
        strength_strata = rng.permutation(rounds)
        for r in range(rounds):
            u1, u2 = rng.random(), rng.random()
            log_lr = math.log10(lr_low) + (int(lr_strata[r]) + u1) / rounds * (math.log10(lr_high) - math.log10(lr_low))
            learning_rate = float(f"{10 ** log_lr:.4g}")
            if corruption == "none":
                strength = 0.0
            else:
                low, high = recipe["TUNING_STRENGTH_RANGES"][corruption]
                strength = round(float(low + (int(strength_strata[r]) + u2) / rounds * (high - low)), 3)
            run_name = f"tune_r{r}_{family}"
            settings = {
                "RUN_NAME": run_name,
                "GROUP": "tuning",
                "MODE": "pretrain",
                "NUM_EPOCHS": recipe["PROXY_EPOCHS"],
                "BATCH_SIZE": recipe["PRETRAIN_BATCH_SIZE"],
                "LEARNING_RATES": [learning_rate],
                "CORRUPTION": corruption,
                "CORRUPTION_STRENGTH": strength,
                "MASK_PATCH_SIZE": patch_size,
                **smoke_settings,
            }
            planned.append((os.path.join(config_root, "tuning", f"{run_name}.yaml"), settings))

    # --- The timing trial and the reproduction check (real stage only) ----------
    # What: one epoch on the whole pool with a mask trial's settings, written to
    #       pilot_outputs/; and an exact copy of tune_r0_gaussian under another
    #       name and group.
    # Why:  the timing trial measures the seconds per epoch before the queue is
    #       launched (Gate A); the copy measures run-to-run differences on this
    #       machine with the final code (WP10).
    if not args.smoke:
        planned.append((os.path.join("configs", "timing", "timing_pretrain_one_epoch.yaml"), {
            "RUN_NAME": "timing_pretrain_one_epoch",
            "GROUP": "timing",
            "MODE": "pretrain",
            "OUTPUT_ROOT": "pilot_outputs",
            "NUM_EPOCHS": 1,
            "BATCH_SIZE": recipe["PRETRAIN_BATCH_SIZE"],
            "LEARNING_RATES": [0.001],
            "CORRUPTION": "mask",
            "CORRUPTION_STRENGTH": 0.5,
            "MASK_PATCH_SIZE": 4,
        }))
        source = next(settings for path, settings in planned if settings["RUN_NAME"] == "tune_r0_gaussian")
        planned.append((os.path.join("configs", "repro", "repro_tune_r0_gaussian.yaml"),
                        dict(source, RUN_NAME="repro_tune_r0_gaussian", GROUP="repro")))

# =============================================================================
# SECTION 3: Stage "final" - select the DAE, plan the two final pretraining runs
# What: reads the results of the expected tuning trials (those that exist),
#       applies the selection rule of plan section 4.4, plans
#       configs/final/dae_final.yaml (the selected trial's settings, full
#       setting) and configs/final/ae_final.yaml (the same with no
#       corruption), and prepares results/selection.json, which Section 7
#       writes after the configs.
#       Rule: among the trials of the five corrupting families, the highest
#       final-epoch validation k-NN top-1 under the headline vote; ties go to
#       the lower clean-input MSE, then to the run name. The plain-AE trials
#       ("none") are never selected. A trial whose numbers are missing
#       (null: it diverged) is counted and left out.
# Why:  the rule was fixed before any trial ran, so the choice cannot follow
#       the results. The selection file also records what the other vote
#       would select and whether a plain-AE trial ties or beats the DAE,
#       because the report must state both.
# =============================================================================
elif args.stage == "final":
    # --- Step 1: the expected trials and the ones that finished ----------------
    # What: the names follow the tuning stage (tune_r<round>_<family>); a
    #       trial counts as found when its results file exists.
    headline = recipe["KNN_HEADLINE_WEIGHTING"]
    other = "exp" if headline == "cosine" else "cosine"
    results_dir = os.path.join(recipe["OUTPUT_ROOT"], "results")
    expected = [f"tune_r{r}_{family}" for r in range(recipe["TUNING_ROUNDS"]) for family in sorted(recipe["TUNING_FAMILIES"])]
    records = {record["run_name"]: record for record in load_results(results_dir, "tuning")}
    trials = []
    for run_name in expected:
        if run_name not in records:
            continue
        settings, summary = records[run_name]["config"], records[run_name]["summary"]
        trial = {
            "run_name": run_name,
            "family": run_name.split("_", 2)[2],
            "corruption": settings["CORRUPTION"],
            "strength": settings["CORRUPTION_STRENGTH"],
            "patch_size": settings["MASK_PATCH_SIZE"],
            "learning_rate": settings["LEARNING_RATES"][0],
            "final_epoch": summary["final_epoch"],
        }
        for name in ("train_loss", "val_loss", "val_clean_mse", "val_knn_top1_cosine", "val_knn_top1_exp",
                     "val_knn_top5_cosine", "val_knn_top5_exp"):
            trial[name] = summary[name]
        trial["diverged"] = any(trial[name] is None for name in ("val_loss", "val_clean_mse", "val_knn_top1_cosine", "val_knn_top1_exp"))
        trials.append(trial)

    # --- Step 2: apply the rule under each vote ------------------------------------
    # What: sort by (higher k-NN, lower clean MSE, name) and take the first.
    corrupting = [t for t in trials if t["family"] != "none" and not t["diverged"]]
    plain = [t for t in trials if t["family"] == "none" and not t["diverged"]]
    if not corrupting:
        raise SystemExit(f"Stopped: no finished corrupting trial in {results_dir}/tuning. Nothing was written.")
    selected = sorted(corrupting, key=lambda t: (-t[f"val_knn_top1_{headline}"], t["val_clean_mse"], t["run_name"]))[0]
    other_selected = sorted(corrupting, key=lambda t: (-t[f"val_knn_top1_{other}"], t["val_clean_mse"], t["run_name"]))[0]
    best_none = sorted(plain, key=lambda t: (-t[f"val_knn_top1_{headline}"], t["val_clean_mse"], t["run_name"]))[0] if plain else None
    selection = {
        "headline_weighting": headline,
        "selected_run": selected["run_name"],
        "selected_family": selected["family"],
        "selected_corruption": selected["corruption"],
        "selected_strength": selected["strength"],
        "selected_patch_size": selected["patch_size"],
        "selected_learning_rate": selected["learning_rate"],
        "selected_val_knn_top1": selected[f"val_knn_top1_{headline}"],
        "other_weighting_selected_run": other_selected["run_name"],
        "weightings_agree": other_selected["run_name"] == selected["run_name"],
        "best_none_run": best_none["run_name"] if best_none else None,
        "best_none_val_knn_top1": best_none[f"val_knn_top1_{headline}"] if best_none else None,
        "none_beats_selected": (best_none[f"val_knn_top1_{headline}"] >= selected[f"val_knn_top1_{headline}"]) if best_none else None,
        "num_trials": len(trials),
        "num_diverged": sum(t["diverged"] for t in trials),
        "trials": trials,
    }
    selection_path = os.path.normpath(os.path.join(results_dir, "selection.json"))

    # --- Step 3: the two final pretraining runs ----------------------------------------
    # What: the selected trial's corruption, strength, patch size and learning
    #       rate with FULL_EPOCHS epochs, saving the best-k-NN encoder; the plain
    #       AE is the same config with no corruption.
    # Why:  the plain AE differs from the DAE only in the corruption, so the
    #       comparison isolates the effect of denoising.
    final_settings = {
        "GROUP": "final",
        "MODE": "pretrain",
        "NUM_EPOCHS": recipe["FULL_EPOCHS"],
        "BATCH_SIZE": recipe["PRETRAIN_BATCH_SIZE"],
        "LEARNING_RATES": [selected["learning_rate"]],
        "SAVE_ENCODER": True,
        **smoke_settings,
    }
    planned.append((os.path.join(config_root, "final", "dae_final.yaml"), {
        "RUN_NAME": "dae_final", **final_settings,
        "CORRUPTION": selected["corruption"],
        "CORRUPTION_STRENGTH": selected["strength"],
        "MASK_PATCH_SIZE": selected["patch_size"],
    }))
    planned.append((os.path.join(config_root, "final", "ae_final.yaml"), {
        "RUN_NAME": "ae_final", **final_settings,
        "CORRUPTION": "none",
        "CORRUPTION_STRENGTH": 0.0,
        "MASK_PATCH_SIZE": 1,
    }))

# =============================================================================
# SECTION 4: Stage "evaluation" - every run that evaluates the encoders
# What: plans the configs of plan section 7.1: random init (1), fine-tuning
#       (18), k-NN (8), linear probe (8), layer check (4), retrieval (1), and
#       for the real stage the four pilots (hold-out only, under
#       pilot_outputs/). The encoder file names are fixed, so nothing has to
#       exist yet.
# Why:  the recipes of plan section 4.7 live in config.py; every run's own
#       file states the exact values it uses. All runs that report test
#       numbers set USE_TEST_SPLIT; the pilots and the layer check never do.
#       The smoke stage has no pilots: they only measure the real recipe.
# =============================================================================
elif args.stage == "evaluation":
    # --- Step 1: names used by several groups --------------------------------------
    # What: short dataset names, and the encoder file of each model. "sup"
    #       is the encoder of that dataset's own 100% from-scratch run.
    datasets = {"tiny": "tiny_imagenet", "cifar": "cifar100"}
    encoder_files = {"random": "encoders/random_init.pt", "ae": "encoders/ae_final.pt", "dae": "encoders/dae_final.pt"}
    supervised_files = {"tiny": "encoders/supervised_tiny.pt", "cifar": "encoders/supervised_cifar.pt"}
    finetune_recipe = {
        "BATCH_SIZE": recipe["FINETUNE_BATCH_SIZE"],
        "LEARNING_RATES": list(recipe["FINETUNE_LEARNING_RATES"]),
        "EARLY_STOPPING_PATIENCE": recipe["FINETUNE_PATIENCE"],
        "AUGMENT": recipe["FINETUNE_AUGMENT"],
    }
    probe_recipe = {
        "BATCH_SIZE": recipe["PROBE_BATCH_SIZE"],
        "LEARNING_RATES": list(recipe["PROBE_LEARNING_RATES"]),
        "NUM_EPOCHS": recipe["PROBE_MAX_EPOCHS"],
        "VAL_EVERY_N_EPOCHS": 1,
        "EARLY_STOPPING_PATIENCE": recipe["PROBE_PATIENCE"],
    }

    # --- Step 2: random init ----------------------------------------------------------
    planned.append((os.path.join(config_root, "random_init", "random_init.yaml"), {
        "RUN_NAME": "random_init", "GROUP": "random_init", "MODE": "random_init", **smoke_settings,
    }))

    # --- Step 3: the pilots (real stage only, hold-out only) ------------------------------
    # What: pilot1 saves a random-init encoder under pilot_outputs/, which
    #       pilot2 (a probe), pilot3 (2 epochs of 100% fine-tuning at one
    #       learning rate, 0.001, to measure the step time) and pilot4 (the
    #       full 1% recipe) start from; the queue runs them in name order.
    # Why:  Gate C checks the probe's convergence, the 1% recipe and the
    #       step time before any run touches the test split.
    if not args.smoke:
        pilot = {"GROUP": "pilot", "OUTPUT_ROOT": "pilot_outputs"}
        tiny_scratch = {"DATASET": "tiny_imagenet", "ENCODER_PATH": "encoders/random_init.pt"}
        planned.append((os.path.join("configs", "pilot", "pilot1_random_init.yaml"), {
            "RUN_NAME": "pilot1_random_init", **pilot, "MODE": "random_init",
        }))
        planned.append((os.path.join("configs", "pilot", "pilot2_lp_tiny_random.yaml"), {
            "RUN_NAME": "pilot2_lp_tiny_random", **pilot, "MODE": "linear_probe", **tiny_scratch, **probe_recipe,
        }))
        planned.append((os.path.join("configs", "pilot", "pilot3_ft_tiny_scratch_100.yaml"), {
            "RUN_NAME": "pilot3_ft_tiny_scratch_100", **pilot, "MODE": "finetune", **tiny_scratch,
            "LABEL_FRACTION": 100, **finetune_recipe, "LEARNING_RATES": [0.001],
            "NUM_EPOCHS": 2, "VAL_EVERY_N_EPOCHS": recipe["FINETUNE_VAL_EVERY"][100],
        }))
        planned.append((os.path.join("configs", "pilot", "pilot4_ft_tiny_scratch_1.yaml"), {
            "RUN_NAME": "pilot4_ft_tiny_scratch_1", **pilot, "MODE": "finetune", **tiny_scratch,
            "LABEL_FRACTION": 1, **finetune_recipe,
            "NUM_EPOCHS": recipe["FINETUNE_MAX_EPOCHS"][1], "VAL_EVERY_N_EPOCHS": recipe["FINETUNE_VAL_EVERY"][1],
        }))

    # --- Step 4: fine-tuning, 2 datasets x 3 starting encoders x 3 label fractions --------
    # What: "scratch" starts from the random-init encoder: it is the supervised
    #       baseline, and its 100% run also saves its encoder as that
    #       dataset's supervised encoder.
    for short, dataset in datasets.items():
        for start, encoder_file in (("dae", encoder_files["dae"]), ("ae", encoder_files["ae"]), ("scratch", encoder_files["random"])):
            for fraction in (1, 10, 100):
                run_name = f"ft_{short}_{start}_{fraction}"
                settings = {
                    "RUN_NAME": run_name, "GROUP": "finetune", "MODE": "finetune",
                    "DATASET": dataset, "LABEL_FRACTION": fraction, "ENCODER_PATH": encoder_file,
                    "BATCH_SIZE": finetune_recipe["BATCH_SIZE"], "LEARNING_RATES": finetune_recipe["LEARNING_RATES"],
                    "NUM_EPOCHS": recipe["FINETUNE_MAX_EPOCHS"][fraction],
                    "VAL_EVERY_N_EPOCHS": recipe["FINETUNE_VAL_EVERY"][fraction],
                    "EARLY_STOPPING_PATIENCE": finetune_recipe["EARLY_STOPPING_PATIENCE"],
                    "AUGMENT": finetune_recipe["AUGMENT"], "USE_TEST_SPLIT": True,
                }
                if start == "scratch" and fraction == 100:
                    settings["SAVE_ENCODER_AS"] = supervised_files[short]
                planned.append((os.path.join(config_root, "finetune", f"{run_name}.yaml"), {**settings, **smoke_settings}))

    # --- Step 5: k-NN and linear probe, 2 datasets x 4 encoders -----------------------------
    for short, dataset in datasets.items():
        for model in ("random", "ae", "dae", "sup"):
            encoder_file = supervised_files[short] if model == "sup" else encoder_files[model]
            planned.append((os.path.join(config_root, "knn", f"knn_{short}_{model}.yaml"), {
                "RUN_NAME": f"knn_{short}_{model}", "GROUP": "knn", "MODE": "knn",
                "DATASET": dataset, "ENCODER_PATH": encoder_file, "USE_TEST_SPLIT": True, **smoke_settings,
            }))
            planned.append((os.path.join(config_root, "linear_probe", f"lp_{short}_{model}.yaml"), {
                "RUN_NAME": f"lp_{short}_{model}", "GROUP": "linear_probe", "MODE": "linear_probe",
                "DATASET": dataset, "ENCODER_PATH": encoder_file, **probe_recipe, "USE_TEST_SPLIT": True, **smoke_settings,
            }))

    # --- Step 6: layer check (Tiny-ImageNet hold-out) and retrieval (Tiny-ImageNet test queries) ----
    for model in ("random", "ae", "dae", "sup"):
        encoder_file = supervised_files["tiny"] if model == "sup" else encoder_files[model]
        planned.append((os.path.join(config_root, "layer_check", f"layers_{model}.yaml"), {
            "RUN_NAME": f"layers_{model}", "GROUP": "layer_check", "MODE": "layer_check",
            "DATASET": "tiny_imagenet", "ENCODER_PATH": encoder_file, **smoke_settings,
        }))
    planned.append((os.path.join(config_root, "retrieval", "retrieval_tiny.yaml"), {
        "RUN_NAME": "retrieval_tiny", "GROUP": "retrieval", "MODE": "retrieval", "DATASET": "tiny_imagenet",
        "ENCODER_PATHS": {"DAE": encoder_files["dae"], "Plain AE": encoder_files["ae"], "Supervised": supervised_files["tiny"]},
        "USE_TEST_SPLIT": True, **smoke_settings,
    }))

# =============================================================================
# SECTION 5: Stage "bonus" - the robustness runs
# What: reads results/selection.json (under the output root) and plans
#       configs/robustness/robust_<random|ae|dae|sup>.yaml: each loads that
#       encoder's saved Tiny-ImageNet linear-probe classifier and measures it
#       on the test split under the 15 conditions of plan section 4.9. The
#       seen control is the selected trial's corruption. For the real stage it
#       also plans two severity pilots on the hold-out:
#       configs/pilot/pilot5_robust_random.yaml (the pilot probe of the
#       random-init encoder, results under pilot_outputs/) and
#       configs/robustness_pilot/pilot6_robust_sup.yaml (the real supervised
#       probe classifiers/lp_tiny_sup.pt, results under
#       results/robustness_pilot/). pilot6 has a folder of its own because it
#       needs a classifier of the evaluation stage: in configs/pilot/ it would
#       start with the other pilots, before that classifier exists.
# Why:  the seen corruption is only known after the selection, so this stage
#       cannot be written earlier. The pilots check on the hold-out that the
#       fixed severities span a useful range before any robustness run
#       touches the test split. The random-init probe proved too weak a
#       gauge (about 5% clean accuracy), so the supervised probe, the
#       reference model and not one of the two models the bonus compares,
#       is the second gauge.
# =============================================================================
elif args.stage == "bonus":
    selection_file = os.path.join(recipe["OUTPUT_ROOT"], "results", "selection.json")
    if not os.path.exists(selection_file):
        raise SystemExit(f"Stopped: {selection_file} does not exist; run make_configs.py final first. Nothing was written.")
    with open(selection_file) as f:
        selection = json.load(f)
    seen = {
        "SEEN_CORRUPTION": selection["selected_corruption"],
        "SEEN_STRENGTH": selection["selected_strength"],
        "SEEN_PATCH_SIZE": selection["selected_patch_size"],
    }
    for model in ("random", "ae", "dae", "sup"):
        planned.append((os.path.join(config_root, "robustness", f"robust_{model}.yaml"), {
            "RUN_NAME": f"robust_{model}", "GROUP": "robustness", "MODE": "robustness", "DATASET": "tiny_imagenet",
            "CLASSIFIER_PATH": f"classifiers/lp_tiny_{model}.pt", **seen, "USE_TEST_SPLIT": True, **smoke_settings,
        }))
    if not args.smoke:
        planned.append((os.path.join("configs", "pilot", "pilot5_robust_random.yaml"), {
            "RUN_NAME": "pilot5_robust_random", "GROUP": "pilot", "OUTPUT_ROOT": "pilot_outputs", "MODE": "robustness",
            "DATASET": "tiny_imagenet", "CLASSIFIER_PATH": "classifiers/pilot2_lp_tiny_random.pt", **seen,
        }))
        planned.append((os.path.join("configs", "robustness_pilot", "pilot6_robust_sup.yaml"), {
            "RUN_NAME": "pilot6_robust_sup", "GROUP": "robustness_pilot", "MODE": "robustness",
            "DATASET": "tiny_imagenet", "CLASSIFIER_PATH": "classifiers/lp_tiny_sup.pt", **seen,
        }))

# =============================================================================
# SECTION 6: Check, then write the planned files
# What: turns each planned file into YAML text; a file whose text is already
#       on disk counts as unchanged. A real run's file (output root ".") that
#       would change while its results file exists stops the script before
#       anything is written. Then the new or changed files are written and the
#       counts printed.
# Why:  a results file must always describe the config that is on disk, so a
#       finished run's config is never silently rewritten. Toy and pilot
#       configs can always be rewritten: their results are never reported.
#       No file is ever removed. Every file has one setting per line: PyYAML
#       writes a config without any list or map on one line in braces, so
#       such a config is written again in block style. Configs that already
#       come out one setting per line keep exactly their earlier text.
# =============================================================================
texts = []
for path, settings in planned:
    body = yaml.safe_dump(settings, sort_keys=False, default_flow_style=None)
    if body.startswith("{"):
        body = yaml.safe_dump(settings, sort_keys=False, default_flow_style=False)
    text = "# Written by make_configs.py; regenerate instead of editing by hand.\n" + body
    texts.append((path, settings, text))

for path, settings, text in texts:
    unchanged = os.path.exists(path) and open(path).read() == text
    output_root = settings.get("OUTPUT_ROOT", ".")
    results_file = os.path.join(output_root, "results", settings["GROUP"], f"{settings['RUN_NAME']}.json")
    if not unchanged and output_root == "." and os.path.exists(results_file):
        raise SystemExit(f"Stopped: {path} would change, but its run has finished ({results_file}). Nothing was written.")

written, unchanged_count = 0, 0
for path, settings, text in texts:
    if os.path.exists(path) and open(path).read() == text:
        unchanged_count += 1
        continue
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w") as f:
        f.write(text)
    written += 1
print(f"make_configs.py {args.stage}{' --smoke' if args.smoke else ''}: {written} written, {unchanged_count} unchanged")

# =============================================================================
# SECTION 7: Stage "final" - write the selection file and print its summary
# What: writes results/selection.json (under the output root) and prints the
#       facts the orchestrator checks at Gate B: trials found out of those
#       expected, the selected trial and its settings, what the other vote
#       would select, the best plain-AE trial and whether it ties or beats
#       the selection.
# Why:  it is written only after Section 6 has passed its check, so a stopped
#       call leaves the old selection in place together with its configs.
# =============================================================================
if args.stage == "final":
    os.makedirs(os.path.dirname(selection_path), exist_ok=True)
    with open(selection_path + ".tmp", "w") as f:
        json.dump(selection, f, indent=1)
    os.replace(selection_path + ".tmp", selection_path)
    print(f"Tuning results: {selection['num_trials']} found, {len(expected)} expected, {selection['num_diverged']} diverged")
    print(f"Selected ({headline} vote): {selected['run_name']} | {selected['corruption']} strength {selected['strength']} "
          f"patch {selected['patch_size']} | learning rate {selected['learning_rate']} "
          f"| final-epoch validation k-NN top-1 {selection['selected_val_knn_top1']:.2f}")
    print(f"The {other} vote would select: {selection['other_weighting_selected_run']} | votes agree: {selection['weightings_agree']}")
    if best_none is None:
        print("Best plain-AE trial: none finished")
    else:
        print(f"Best plain-AE trial: {best_none['run_name']} | validation k-NN top-1 {selection['best_none_val_knn_top1']:.2f} "
              f"| ties or beats the selected trial: {selection['none_beats_selected']}")
    print("Wrote " + ", ".join(path for path, settings in planned) + f", {selection_path}")
