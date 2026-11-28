"""Write the report's tables and number macros from the results files.

    python make_tables.py [--results results] [--out report/assets]

Every table of the report and every number quoted in its text comes from here
(plus make_figures.py): nothing is typed in by hand. A result that does not
exist yet is printed as a dash, so the script works on partial results. At the
end it lists the files it wrote and the expected results it did not find.
"""

# =============================================================================
# SECTION 1: Imports, arguments, and the results that exist
# What: reads --results and --out; loads every results file under --results
#       into a dictionary keyed by (group, run name); loads selection.json if
#       it exists; lists the runs the tables expect.
# Why:  looking runs up by group and expected name means other folders in the
#       same place (for example the dev checks under smoke_outputs/results)
#       can never slip into a table.
# =============================================================================
import argparse
import json
import os

import numpy as np
import pandas as pd

import config
from helpers.bootstrap_difference import bootstrap_difference
from helpers.load_results import load_results
from helpers.write_latex_table import write_latex_table

parser = argparse.ArgumentParser(description="Write the LaTeX tables and number macros of the report.")
parser.add_argument("--results", default="results", help="folder of the results files (smoke: smoke_outputs/results)")
parser.add_argument("--out", default=os.path.join("report", "assets"), help="folder the .tex files are written to")
args = parser.parse_args()

records = {(r["group"], r["run_name"]): r for r in load_results(args.results)}
summaries = {key: record["summary"] for key, record in records.items()}
selection_path = os.path.join(args.results, "selection.json")
selection = json.load(open(selection_path)) if os.path.exists(selection_path) else None
headline = config.KNN_HEADLINE_WEIGHTING
other_vote = "exp" if headline == "cosine" else "cosine"

# Names used by several tables. "sup" is the supervised encoder; its
# fine-tuning cells are the from-scratch runs ("scratch").
DATASETS = (("tiny", "Tiny-ImageNet", "Tiny"), ("cifar", "CIFAR-100", "Cifar"))
MODELS = (("random", "Random init", "Random"), ("ae", "Plain AE", "Ae"), ("dae", "DAE (ours)", "Dae"), ("sup", "Supervised", "Sup"))
FRACTIONS = ((1, "One"), (10, "Ten"), (100, "Hundred"))
FAMILIES = sorted(config.TUNING_FAMILIES)
expected_runs = [("tuning", f"tune_r{r}_{family}") for r in range(config.TUNING_ROUNDS) for family in FAMILIES]
expected_runs += [("repro", "repro_tune_r0_gaussian"), ("final", "dae_final"), ("final", "ae_final")]
for short, _, _ in DATASETS:
    for start in ("dae", "ae", "scratch"):
        expected_runs += [("finetune", f"ft_{short}_{start}_{fraction}") for fraction, _ in FRACTIONS]
    for model, _, _ in MODELS:
        expected_runs += [("knn", f"knn_{short}_{model}"), ("linear_probe", f"lp_{short}_{model}")]
expected_runs += [("layer_check", f"layers_{model}") for model, _, _ in MODELS] + [("retrieval", "retrieval_tiny")]

numbers = []  # (macro name, value, digits): digits None means the value is already text
written = []

# =============================================================================
# SECTION 2: Main comparison tables (tab_main_tiny.tex, tab_main_cifar.tex)
# What: one row per encoder (random init, plain AE, DAE, supervised), and the
#       test top-1 and top-5 of k-NN (headline vote), the linear probe and
#       fine-tuning at 1%, 10% and 100% of the labels. The supervised row's
#       fine-tuning cells are the from-scratch runs; the random-init row has
#       none (a dash), because fine-tuning it is the supervised baseline.
#       The top-1 of every cell also becomes a macro, e.g. \TinyDaeKnn.
# Why:  these are the two tables of A3 and A4 in the main text.
# =============================================================================
for short, dataset_label, dataset_macro in DATASETS:
    header = [
        ["", "\\multicolumn{2}{c}{k-NN}", "\\multicolumn{2}{c}{Linear probe}"]
        + [f"\\multicolumn{{2}}{{c}}{{Fine-tune {fraction}\\%}}" for fraction, _ in FRACTIONS],
        "\\cmidrule(lr){2-3}\\cmidrule(lr){4-5}\\cmidrule(lr){6-7}\\cmidrule(lr){8-9}\\cmidrule(lr){10-11}",
        ["Encoder"] + ["top-1", "top-5"] * 5,
    ]
    rows = []
    for model, model_label, model_macro in MODELS:
        knn = summaries.get(("knn", f"knn_{short}_{model}"), {})
        probe = summaries.get(("linear_probe", f"lp_{short}_{model}"), {})
        row = [model_label, knn.get(f"test_{headline}_top1"), knn.get(f"test_{headline}_top5"),
               probe.get("test_top1"), probe.get("test_top5")]
        numbers += [(f"{dataset_macro}{model_macro}Knn", knn.get(f"test_{headline}_top1"), 2),
                    (f"{dataset_macro}{model_macro}Probe", probe.get("test_top1"), 2)]
        for fraction, fraction_macro in FRACTIONS:
            if model == "random":
                row += [None, None]
                continue
            start = "scratch" if model == "sup" else model
            finetune = summaries.get(("finetune", f"ft_{short}_{start}_{fraction}"), {})
            row += [finetune.get("test_top1"), finetune.get("test_top5")]
            numbers.append((f"{dataset_macro}{model_macro}Ft{fraction_macro}", finetune.get("test_top1"), 2))
        rows.append(row)
    path = os.path.join(args.out, f"tab_main_{short}.tex")
    write_latex_table(path, header, rows, "l" + "rr" * 5)
    written.append(path)

# =============================================================================
# SECTION 3: Ranks under each protocol (tab_ranks.tex)
# What: for each dataset and evaluation (k-NN, probe, fine-tuning at each
#       fraction), the rank of each encoder by test top-1 (1 = best; equal
#       values share the better rank). Missing values are left out of the
#       ranking and shown as a dash.
# Why:  A5b asks whether the protocols agree on which representation is best.
# =============================================================================
rows = []
for short, dataset_label, _ in DATASETS:
    evaluations = [("k-NN", "knn", f"knn_{short}_{{model}}", f"test_{headline}_top1"),
                   ("Linear probe", "linear_probe", f"lp_{short}_{{model}}", "test_top1")]
    evaluations += [(f"Fine-tune {fraction}\\%", "finetune", f"ft_{short}_{{model}}_{fraction}", "test_top1") for fraction, _ in FRACTIONS]
    for evaluation_label, group, name_pattern, key in evaluations:
        values = {}
        for model, _, _ in MODELS:
            if group == "finetune" and model == "random":
                continue
            run_model = "scratch" if (group == "finetune" and model == "sup") else model
            values[model] = summaries.get((group, name_pattern.format(model=run_model)), {}).get(key)
        ranks = pd.Series(values, dtype="float64").dropna().rank(ascending=False, method="min")
        rows.append([dataset_label, evaluation_label] + [str(int(ranks[model])) if model in ranks else None for model, _, _ in MODELS])
    if short == "tiny":
        rows.append("\\midrule")
path = os.path.join(args.out, "tab_ranks.tex")
write_latex_table(path, [["Dataset", "Evaluation"] + [label for _, label, _ in MODELS]], rows, "llrrrr")
written.append(path)

# =============================================================================
# SECTION 4: Paired bootstrap of test top-1 differences (tab_bootstrap.tex)
# What: for each run with saved test predictions, marks every test image as
#       correct or not (the top-1 class against the dataset's test labels,
#       with the run's own CLASS_LIMIT). Then compares: DAE against plain AE,
#       random init and supervised under k-NN and the probe; fine-tuned DAE
#       and plain AE against from-scratch, and fine-tuned DAE against
#       fine-tuned plain AE, at each label fraction; both datasets. Each comparison gives the difference with a 95% interval
#       (BOOTSTRAP_RESAMPLES resamples, BOOTSTRAP_SEED), also as macros.
# Why:  A5a: is the difference larger than what test-sampling noise alone
#       would produce? The interval does not cover seed-to-seed noise.
# =============================================================================
test_labels = {}
correct = {}
for (group, run_name), record in sorted(records.items()):
    predictions_path = os.path.join(args.results, group, f"{run_name}_test_top5.npy")
    if group not in ("knn", "linear_probe", "finetune") or not os.path.exists(predictions_path):
        continue
    cfg = record["config"]
    labels_key = (cfg["DATA_DIR"], cfg["DATASET"], cfg["CLASS_LIMIT"])
    if labels_key not in test_labels:
        labels = np.load(os.path.join(cfg["DATA_DIR"], cfg["DATASET"], "test_labels.npy"))
        test_labels[labels_key] = labels[labels < cfg["CLASS_LIMIT"]] if cfg["CLASS_LIMIT"] is not None else labels
    predictions = np.load(predictions_path)
    if len(predictions) != len(test_labels[labels_key]):
        print(f"WARNING: {predictions_path} has {len(predictions)} rows, the test labels {len(test_labels[labels_key])}; left out")
        continue
    correct[run_name] = predictions[:, 0] == test_labels[labels_key]

comparisons = []
for short, dataset_label, dataset_macro in DATASETS:
    for evaluation_label, prefix, evaluation_macro in (("k-NN", "knn", "Knn"), ("Linear probe", "lp", "Probe")):
        for model, opponent_label, model_macro in (("ae", "plain AE", "Ae"), ("random", "random init", "Random"), ("sup", "supervised", "Sup")):
            comparisons.append((dataset_label, evaluation_label, f"DAE vs {opponent_label}",
                                f"{prefix}_{short}_dae", f"{prefix}_{short}_{model}", f"Boot{dataset_macro}{evaluation_macro}DaeVs{model_macro}"))
    for fraction, fraction_macro in FRACTIONS:
        for start, start_label, start_macro in (("dae", "DAE", "Dae"), ("ae", "Plain AE", "Ae")):
            comparisons.append((dataset_label, f"Fine-tune {fraction}\\%", f"{start_label} vs from scratch",
                                f"ft_{short}_{start}_{fraction}", f"ft_{short}_scratch_{fraction}",
                                f"Boot{dataset_macro}Ft{fraction_macro}{start_macro}VsScratch"))
        comparisons.append((dataset_label, f"Fine-tune {fraction}\\%", "DAE vs plain AE",
                            f"ft_{short}_dae_{fraction}", f"ft_{short}_ae_{fraction}", f"Boot{dataset_macro}Ft{fraction_macro}DaeVsAe"))
rows = []
for dataset_label, evaluation_label, comparison_label, run_a, run_b, macro in comparisons:
    if run_a in correct and run_b in correct:
        difference, lower, upper = bootstrap_difference(correct[run_a], correct[run_b],
                                                        num_resamples=config.BOOTSTRAP_RESAMPLES, seed=config.BOOTSTRAP_SEED)
        interval = "[" + f"{lower:.2f}".replace("-", "$-$") + ", " + f"{upper:.2f}".replace("-", "$-$") + "]"
    else:
        difference, lower, upper, interval = None, None, None, None
    rows.append([dataset_label, evaluation_label, comparison_label, difference, interval])
    numbers += [(macro, difference, 2), (f"{macro}Low", lower, 2), (f"{macro}High", upper, 2)]
path = os.path.join(args.out, "tab_bootstrap.tex")
write_latex_table(path, [["Dataset", "Evaluation", "Comparison", "Difference", "95\\% interval"]], rows, "lllrr")
written.append(path)

# =============================================================================
# SECTION 5: All tuning trials (tab_trials.tex)
# What: one row per trial in selection.json, grouped by family: strength,
#       patch size, learning rate, its own denoising validation loss, the
#       clean-input MSE, and validation k-NN top-1 under both votes (final
#       epoch). A star marks the selected trial; a dagger marks the trial the
#       other vote would have selected, when it differs.
# Why:  the appendix shows the whole search, so the selection can be checked.
# =============================================================================
trials = sorted(selection["trials"], key=lambda t: (FAMILIES.index(t["family"]), t["run_name"])) if selection else []
rows = []
for trial in trials:
    mantissa, exponent = f"{trial['learning_rate']:.2e}".split("e")
    mark = ""
    if trial["run_name"] == selection["selected_run"]:
        mark += "$\\star$"
    if trial["run_name"] == selection["other_weighting_selected_run"] and not selection["weightings_agree"]:
        mark += "$\\dagger$"
    rows.append([
        trial["family"],
        trial["run_name"].split("_")[1][1:],
        f"{trial['strength']:.3f}" if trial["family"] != "none" else None,
        str(trial["patch_size"]) if trial["corruption"] == "mask" else None,
        f"${mantissa}\\times10^{{{int(exponent)}}}$",
        f"{trial['val_loss']:.4f}" if trial["val_loss"] is not None else None,
        f"{trial['val_clean_mse']:.4f}" if trial["val_clean_mse"] is not None else None,
        trial["val_knn_top1_cosine"],
        trial["val_knn_top1_exp"],
        mark,
    ])
path = os.path.join(args.out, "tab_trials.tex")
write_latex_table(path, [["Family", "Round", "Strength", "Patch", "Learning rate", "Own val.\\ loss", "Clean MSE",
                          "k-NN (cosine)", "k-NN (exp)", ""]], rows, "lrrrrrrrrl")
written.append(path)

# =============================================================================
# SECTION 6: Layer check (tab_layers.tex)
# What: validation k-NN top-1 (headline vote) of the four candidate layers
#       for the four encoders, with each layer's dimension in the header
#       (taken from the results). Also as macros, e.g. \LayerDaeLatent.
# Why:  A2d: evidence for taking the encoder output as h.
# =============================================================================
layer_labels = {"conv1_pool4": ("conv1, 4$\\times$4 pool", "ConvOnePool"), "conv2_pool4": ("conv2, 4$\\times$4 pool", "ConvTwoPool"),
                "conv2_gap": ("conv2, global pool", "ConvTwoGap"), "latent": ("encoder output $h$", "Latent")}
dimensions = {}
for model, _, _ in MODELS:
    for layer, values in summaries.get(("layer_check", f"layers_{model}"), {}).get("layers", {}).items():
        dimensions[layer] = values["dimension"]
header = [["Encoder"] + [f"{layer_labels[layer][0]} ({dimensions[layer]})" if layer in dimensions else layer_labels[layer][0]
                         for layer in config.LAYER_CANDIDATES]]
rows = []
for model, model_label, model_macro in MODELS:
    layers = summaries.get(("layer_check", f"layers_{model}"), {}).get("layers", {})
    row = [model_label]
    for layer in config.LAYER_CANDIDATES:
        value = layers.get(layer, {}).get(f"val_{headline}_top1")
        row.append(value)
        numbers.append((f"Layer{model_macro}{layer_labels[layer][1]}", value, 2))
    rows.append(row)
path = os.path.join(args.out, "tab_layers.tex")
write_latex_table(path, header, rows, "l" + "r" * len(config.LAYER_CANDIDATES))
written.append(path)

# =============================================================================
# SECTION 7: Fine-tuning learning rates (tab_finetune_lr.tex)
# What: for every fine-tuning cell and learning rate: best hold-out top-1,
#       its epoch, the epochs run, the epoch limit, and a star on the
#       learning rate that was selected. A missing cell is one row of dashes.
#       Two counts over the cells become macros: how often the selected
#       learning rate is the largest of those tried (\FtLargestLrCells), and
#       how often the selected run used all its epochs instead of stopping
#       early (\FtAtLimitCells, \FtAtLimitPretrainedCells for the cells that
#       start from a pretrained encoder), out of \FtCells cells.
# Why:  shows that every starting encoder got the same search and that the
#       choice was made on the hold-out. The two counts are the limits of the
#       fixed recipe that the report must state: a selected learning rate at
#       the top of the grid, or a run stopped by the epoch limit, may not
#       have reached its best.
# =============================================================================
rows = []
cells, largest_lr_cells, at_limit_cells, at_limit_pretrained_cells = 0, 0, 0, 0
for short, dataset_label, _ in DATASETS:
    for start, start_label in (("dae", "DAE"), ("ae", "Plain AE"), ("scratch", "From scratch")):
        for fraction, _ in FRACTIONS:
            summary = summaries.get(("finetune", f"ft_{short}_{start}_{fraction}"))
            if summary is None:
                rows.append([dataset_label, start_label, f"{fraction}\\%", None, None, None, None, None, ""])
                continue
            epoch_limit = records[("finetune", f"ft_{short}_{start}_{fraction}")]["config"]["NUM_EPOCHS"]
            for entry in summary["per_learning_rate"]:
                selected = entry["learning_rate"] == summary["selected_learning_rate"]
                rows.append([dataset_label, start_label, f"{fraction}\\%", f"{entry['learning_rate']:g}", entry["best_val_top1"],
                             entry["best_epoch"], entry["epochs_run"], epoch_limit, "$\\star$" if selected else ""])
                if selected:
                    at_limit = entry["epochs_run"] >= epoch_limit
                    at_limit_cells += at_limit
                    at_limit_pretrained_cells += at_limit and start != "scratch"
            cells += 1
            largest_lr_cells += summary["selected_learning_rate"] == max(e["learning_rate"] for e in summary["per_learning_rate"])
    if short == "tiny":
        rows.append("\\midrule")
path = os.path.join(args.out, "tab_finetune_lr.tex")
write_latex_table(path, [["Dataset", "Start", "Labels", "Learning rate", "Best val.\\ top-1", "Best epoch", "Epochs run",
                          "Epoch limit", ""]], rows, "lllrrrrrl")
written.append(path)
numbers += [("FtCells", cells, None), ("FtLargestLrCells", largest_lr_cells, None),
            ("FtAtLimitCells", at_limit_cells, None), ("FtAtLimitPretrainedCells", at_limit_pretrained_cells, None)]

# =============================================================================
# SECTION 8: The two k-NN votes (tab_knn_weighting.tex)
# What: test k-NN top-1 and top-5 under the cosine and the exp vote, for all
#       encoders on both datasets.
# Why:  the headline vote is one reading of "similarity-weighted"; this table
#       shows whether the other reading would change the picture.
# =============================================================================
rows = []
for short, dataset_label, _ in DATASETS:
    for model, model_label, _ in MODELS:
        knn = summaries.get(("knn", f"knn_{short}_{model}"), {})
        rows.append([dataset_label, model_label, knn.get("test_cosine_top1"), knn.get("test_cosine_top5"),
                     knn.get("test_exp_top1"), knn.get("test_exp_top5")])
    if short == "tiny":
        rows.append("\\midrule")
header = [["", "", "\\multicolumn{2}{c}{cosine vote}", "\\multicolumn{2}{c}{exp vote}"],
          "\\cmidrule(lr){3-4}\\cmidrule(lr){5-6}",
          ["Dataset", "Encoder", "top-1", "top-5", "top-1", "top-5"]]
path = os.path.join(args.out, "tab_knn_weighting.tex")
write_latex_table(path, header, rows, "llrrrr")
written.append(path)

# =============================================================================
# SECTION 9: Best and worst classes of the DAE's probe (tab_per_class.tex)
# What: per-class test accuracy of the DAE's Tiny-ImageNet linear probe; the
#       5 best and the 5 worst classes (ties: the lower class index first),
#       each with its short name and WordNet id, beside the supervised
#       encoder's probe accuracy on the same class, as whole percentages (a
#       class has 50 test images). The number of classes each probe gets
#       entirely wrong becomes a macro (\DaeProbeZeroClasses,
#       \SupProbeZeroClasses, out of \ProbeNumClasses).
# Why:  A5c: where the representation helps and where it fails. The worst
#       five are only the first of the classes tied at zero, so the text
#       needs the count of those ties.
# =============================================================================
with open(os.path.join(config.SPLITS_DIR, "tiny_imagenet_class_names.json")) as f:
    class_names = {entry["index"]: entry for entry in json.load(f)}
rows = []
if "lp_tiny_dae" in correct and "lp_tiny_sup" in correct:
    labels_key = next(key for key in test_labels if key[1] == "tiny_imagenet")
    labels = test_labels[labels_key]
    classes = sorted(int(c) for c in np.unique(labels))
    dae_accuracy = {c: 100.0 * float(correct["lp_tiny_dae"][labels == c].mean()) for c in classes}
    sup_accuracy = {c: 100.0 * float(correct["lp_tiny_sup"][labels == c].mean()) for c in classes}
    best = sorted(classes, key=lambda c: (-dae_accuracy[c], c))[:5]
    zero_classes = {"Dae": sum(dae_accuracy[c] == 0 for c in classes), "Sup": sum(sup_accuracy[c] == 0 for c in classes)}
    numbers += [("ProbeNumClasses", len(classes), None), ("DaeProbeZeroClasses", zero_classes["Dae"], None),
                ("SupProbeZeroClasses", zero_classes["Sup"], None)]
    worst = sorted(classes, key=lambda c: (dae_accuracy[c], c))[:5]
    for part, part_classes in (("best", best), ("worst", worst)):
        for c in part_classes:
            name = class_names[c]["short_name"]
            for special in ("&", "%", "_", "#", "$"):
                name = name.replace(special, "\\" + special)
            rows.append([part, name, class_names[c]["wnid"], f"{dae_accuracy[c]:.0f}", f"{sup_accuracy[c]:.0f}"])
        if part == "best":
            rows.append("\\midrule")
else:
    rows.append([None, None, None, None, None])
    numbers += [("ProbeNumClasses", None, None), ("DaeProbeZeroClasses", None, None), ("SupProbeZeroClasses", None, None)]
path = os.path.join(args.out, "tab_per_class.tex")
write_latex_table(path, [["", "Class", "WordNet id", "DAE probe", "Supervised probe"]], rows, "lllrr")
written.append(path)

# =============================================================================
# SECTION 10: Hyperparameters (tab_hyperparameters.tex)
# What: every hyperparameter of pretraining and evaluation: the search range
#       (tuned) or the fixed value, read from config.py, and the selected
#       value from selection.json. The number of trials is the number the
#       selection found.
#       The selected family is printed by name ("Gaussian"), and the mask
#       patch size as "not used" when the selected corruption is not masking.
# Why:  the assignment asks for every hyperparameter and its selected value;
#       reading config.py means a reduction (R1 to R4) changes the table
#       automatically.
# =============================================================================
low_lr, high_lr = config.TUNING_LR_RANGE
strength_ranges = config.TUNING_STRENGTH_RANGES
selected_lr = None
if selection:
    mantissa, exponent = f"{selection['selected_learning_rate']:.2e}".split("e")
    selected_lr = f"${mantissa}\\times10^{{{int(exponent)}}}$"
family_labels = {"gaussian": "Gaussian", "mask1": "mask, patch 1", "mask4": "mask, patch 4", "mask8": "mask, patch 8",
                 "saltpepper": "salt-and-pepper", "none": "none"}
rows = [
    ["Corruption family", "none, Gaussian, mask, salt-and-pepper (tuned)", family_labels[selection["selected_family"]] if selection else None],
    ["Corruption strength", f"Gaussian $\\sigma\\in[{strength_ranges['gaussian'][0]:.2f}, {strength_ranges['gaussian'][1]:.2f}]$; "
     f"mask fraction $\\in[{strength_ranges['mask'][0]:.2f}, {strength_ranges['mask'][1]:.2f}]$; "
     f"salt-and-pepper fraction $\\in[{strength_ranges['salt_pepper'][0]:.2f}, {strength_ranges['salt_pepper'][1]:.2f}]$ (tuned)",
     f"{selection['selected_strength']:.3f}" if selection else None],
    ["Mask patch size", ", ".join(str(patch) for corruption, patch in config.TUNING_FAMILIES.values() if corruption == "mask") + " (tuned)",
     (str(selection["selected_patch_size"]) if selection["selected_corruption"] == "mask" else "not used") if selection else None],
    ["Pretraining learning rate", f"log-uniform in $[{low_lr:g}, {high_lr:g}]$ (tuned)", selected_lr],
    ["Search", f"stratified random search, {config.TUNING_ROUNDS} trials per family", f"{selection['num_trials']} trials" if selection else None],
    ["Pretraining epochs", f"{config.PROXY_EPOCHS} per trial; {config.FULL_EPOCHS} for the final runs (best k-NN epoch kept)", ""],
    ["Pretraining optimiser and batch", f"Adam, constant learning rate, batch {config.PRETRAIN_BATCH_SIZE}", ""],
    ["Width of $h$", str(config.LATENT_DIM), ""],
    ["k-NN", f"$k={config.KNN_K}$, cosine similarity, headline vote: {headline}, exp temperature {config.KNN_TEMPERATURE:g}", ""],
    ["Linear probe", f"Adam, learning rate {', '.join(f'{v:g}' for v in config.PROBE_LEARNING_RATES)}, batch {config.PROBE_BATCH_SIZE}, "
     f"at most {config.PROBE_MAX_EPOCHS} epochs, patience {config.PROBE_PATIENCE}", ""],
    ["Fine-tuning", f"Adam, learning rates {', '.join(f'{v:g}' for v in config.FINETUNE_LEARNING_RATES)} (chosen per cell on the hold-out), "
     f"batch {config.FINETUNE_BATCH_SIZE}, patience {config.FINETUNE_PATIENCE}", ""],
    ["Fine-tuning epochs", "; ".join(f"{fraction}\\%: at most {config.FINETUNE_MAX_EPOCHS[fraction]}, validated every "
                                     f"{config.FINETUNE_VAL_EVERY[fraction]}" for fraction, _ in FRACTIONS), ""],
    ["Fine-tuning augmentation", f"random crop (padding {config.AUGMENT_PADDING}) and horizontal flip" if config.FINETUNE_AUGMENT else "none", ""],
]
path = os.path.join(args.out, "tab_hyperparameters.tex")
write_latex_table(path, [["Hyperparameter", "Range or fixed value", "Selected"]], rows, "lp{0.585\\linewidth}l")
written.append(path)

# =============================================================================
# SECTION 11: Robustness (tab_robustness.tex, written only when results exist)
# What: one column per encoder; rows: clean test top-1 of the linear probe,
#       mean relative top-1 (corrupted / clean) over the seen and over the
#       unseen conditions, then the top-1 under each of the 15 conditions.
#       The clean accuracy, the number of test images it stands for, the
#       two means, and the number of clean test images each probe classifies
#       correctly also become macros, e.g. \RobustDaeUnseen and
#       \RobustDaeCleanCorrect, which are defined (as a dash) even without
#       results.
# Why:  the bonus result in numbers; the report includes the table only when
#       the file exists, so it is not written before the robustness runs.
#       The count of correct clean images shows how few images a relative
#       accuracy rests on for the weak encoders.
# =============================================================================
robust = {model: summaries[("robustness", f"robust_{model}")] for model, _, _ in MODELS if ("robustness", f"robust_{model}") in summaries}
robust_images = None
if robust:
    robust_cfg = records[("robustness", f"robust_{next(iter(robust))}")]["config"]
    robust_labels = np.load(os.path.join(robust_cfg["DATA_DIR"], robust_cfg["DATASET"], "test_labels.npy"))
    if robust_cfg["CLASS_LIMIT"] is not None:
        robust_labels = robust_labels[robust_labels < robust_cfg["CLASS_LIMIT"]]
    robust_images = len(robust_labels)
numbers.append(("RobustTestImages", robust_images, None))
for model, _, model_macro in MODELS:
    summary = robust.get(model, {})
    clean_correct = round(summary["clean_top1"] * robust_images / 100) if summary and robust_images else None
    numbers += [(f"Robust{model_macro}Clean", summary.get("clean_top1"), 2),
                (f"Robust{model_macro}CleanCorrect", clean_correct, None),
                (f"Robust{model_macro}Seen", summary.get("mean_relative_top1_seen"), 2),
                (f"Robust{model_macro}Unseen", summary.get("mean_relative_top1_unseen"), 2)]
if robust:
    condition_labels = {"gaussian_blur": "Gaussian blur, $\\sigma$ = {:g}", "contrast": "contrast, factor {:g}",
                        "jpeg": "JPEG, quality {:g}", "pixelate": "pixelate to {:g} px"}
    rows = [
        ["Clean top-1 (\\%)"] + [robust.get(model, {}).get("clean_top1") for model, _, _ in MODELS],
        ["Mean relative top-1, seen"] + [robust.get(model, {}).get("mean_relative_top1_seen") for model, _, _ in MODELS],
        ["Mean relative top-1, unseen"] + [robust.get(model, {}).get("mean_relative_top1_unseen") for model, _, _ in MODELS],
        "\\midrule",
    ]
    reference = next(iter(robust.values()))["conditions"]
    for i, condition in enumerate(reference):
        if condition["kind"] == "seen":
            label = f"seen: {condition['family'].replace('_', '-')}, strength {condition['severity']:g}"
        else:
            label = condition_labels.get(condition["family"], condition["family"] + " {:g}").format(condition["severity"])
        row = [label]
        for model, _, _ in MODELS:
            conditions = robust.get(model, {}).get("conditions", [])
            row.append(conditions[i]["top1"] if i < len(conditions) else None)
        rows.append(row)
    path = os.path.join(args.out, "tab_robustness.tex")
    write_latex_table(path, [["Condition"] + [label for _, label, _ in MODELS]], rows, "lrrrr")
    written.append(path)

# =============================================================================
# SECTION 12: Remaining numbers quoted in the text, then numbers.tex
# What: the selection, the Spearman correlations of the required plot, the
#       reproduction difference, the final runs' best epochs, the retrieval
#       grid in numbers, the total compute time; then every collected number as one \newcommand, a dash
#       when the result is missing.
# Why:  the report's sentences use these macros, so no number in the text is
#       typed by hand and every macro exists at every stage. A negative number
#       is written with a typeset minus sign ("$-$"), not a hyphen.
# =============================================================================
# --- Step 1: the selection -------------------------------------------------------
yes_no = {True: "yes", False: "no", None: None}
numbers += [
    ("SelFamily", selection["selected_family"] if selection else None, None),
    ("SelCorruption", selection["selected_corruption"].replace("_", "-") if selection else None, None),
    ("SelCorruptionLabel", {"gaussian": "Gaussian noise", "mask": "masking", "salt_pepper": "salt-and-pepper noise",
                            "none": "no corruption"}[selection["selected_corruption"]] if selection else None, None),
    ("SelStrength", selection["selected_strength"] if selection else None, 3),
    ("SelPatch", selection["selected_patch_size"] if selection else None, None),
    ("SelLearningRate", selected_lr, None),
    ("SelValKnn", selection["selected_val_knn_top1"] if selection else None, 2),
    ("SelRun", selection["selected_run"].replace("_", "\\_") if selection else None, None),
    ("OtherVoteRun", selection["other_weighting_selected_run"].replace("_", "\\_") if selection else None, None),
    ("VotesAgree", yes_no[selection["weightings_agree"]] if selection else None, None),
    ("BestNoneRun", selection["best_none_run"].replace("_", "\\_") if selection and selection["best_none_run"] else None, None),
    ("BestNoneValKnn", selection["best_none_val_knn_top1"] if selection else None, 2),
    ("NoneBeatsSelected", yes_no[selection["none_beats_selected"]] if selection else None, None),
    ("NumTrials", selection["num_trials"] if selection else None, None),
    ("NumExpectedTrials", config.TUNING_ROUNDS * len(FAMILIES), None),
    ("NumDiverged", selection["num_diverged"] if selection else None, None),
    ("HeadlineVote", headline, None),
]

# --- Step 2: Spearman correlations of the required plot -------------------------------
# What: ranks with pandas, then numpy's correlation of the ranks, over the
#       trials that did not diverge: k-NN top-1 against the clean-input MSE,
#       the trial's own loss, and its learning rate.
# Why:  Series.corr(method="spearman") would import scipy, which is not installed.
usable = [t for t in trials if not t["diverged"]]
knn_ranks = pd.Series([t[f"val_knn_top1_{headline}"] for t in usable], dtype="float64").rank()
for macro, key in (("SpearmanCleanMse", "val_clean_mse"), ("SpearmanOwnLoss", "val_loss"), ("SpearmanLearningRate", "learning_rate")):
    value = None
    if len(usable) >= 3:
        value = float(np.corrcoef(pd.Series([t[key] for t in usable], dtype="float64").rank(), knn_ranks)[0, 1])
    numbers.append((macro, value, 2))

# --- Step 3: reproduction check and final runs ---------------------------------------------
original = summaries.get(("tuning", "tune_r0_gaussian"), {})
repeat = summaries.get(("repro", "repro_tune_r0_gaussian"), {})
repro_knn, repro_mse = None, None
if original and repeat:
    repro_knn = abs(original["val_knn_top1"] - repeat["val_knn_top1"])
    repro_mse = 100.0 * abs(original["val_clean_mse"] - repeat["val_clean_mse"]) / original["val_clean_mse"]
numbers += [("ReproKnnDifference", repro_knn, 2), ("ReproMsePercentDifference", repro_mse, 2)]
for run_name, macro in (("dae_final", "DaeFinal"), ("ae_final", "AeFinal")):
    record = records.get(("final", run_name))
    numbers += [(f"{macro}BestEpoch", record["summary"]["best_epoch"] if record else None, None),
                (f"{macro}Epochs", len(record["history"]) if record else None, None),
                (f"{macro}BestValKnn", record["summary"]["best_val_knn_top1"] if record else None, 2)]

# --- Step 4: the retrieval grid in numbers ------------------------------------------------------
# What: per encoder of the retrieval run, how many of the retrieved pool
#       images share the query's class (out of queries x neighbours), and how
#       many of the DAE's neighbours are also the plain AE's.
# Why:  the text describes the grid with numbers instead of impressions.
retrieval = summaries.get(("retrieval", "retrieval_tiny"))
retrieval_macros = {"DAE": "Dae", "Plain AE": "Ae", "Supervised": "Sup"}
retrieved = None
for name, macro in retrieval_macros.items():
    matches = None
    if retrieval and name in retrieval["encoders"]:
        rows_of_labels = retrieval["encoders"][name]["neighbor_label"]
        matches = sum(label == query for row, query in zip(rows_of_labels, retrieval["query_label"]) for label in row)
        retrieved = sum(len(row) for row in rows_of_labels)
    numbers.append((f"Retrieval{macro}SameClass", matches, None))
shared = None
if retrieval and "DAE" in retrieval["encoders"] and "Plain AE" in retrieval["encoders"]:
    shared = sum(len(set(a) & set(b)) for a, b in zip(retrieval["encoders"]["DAE"]["neighbor_index"],
                                                       retrieval["encoders"]["Plain AE"]["neighbor_index"]))
numbers += [("RetrievalNeighbours", retrieved, None), ("RetrievalSharedDaeAe", shared, None)]

# --- Step 5: total compute time of the project's runs ------------------------------------------
# What: the sum of duration_seconds over every results file of the groups in
#       the run list (timing and pilot runs live elsewhere and are not counted).
project_groups = {group for group, _ in expected_runs} | {"robustness"}
total_seconds = sum(record["duration_seconds"] for (group, _), record in records.items() if group in project_groups)
numbers.append(("ComputeHours", total_seconds / 3600 if records else None, 1))

# --- Step 6: write numbers.tex -----------------------------------------------------------------
lines = ["% Written by make_tables.py; regenerate instead of editing by hand."]
for name, value, digits in numbers:
    if value is None:
        text = "--"
    elif digits is None:
        text = str(value)
    else:
        text = f"{value:.{digits}f}".replace("-", "$-$")
    lines.append(f"\\newcommand{{\\{name}}}{{{text}}}")
path = os.path.join(args.out, "numbers.tex")
os.makedirs(args.out, exist_ok=True)
with open(path, "w") as f:
    f.write("\n".join(lines) + "\n")
written.append(path)

# =============================================================================
# SECTION 13: Report what was written and what is missing
# What: the list of files written, and the expected results not found.
# Why:  on partial results the tables still compile; this list says which
#       dashes are waiting for which runs.
# =============================================================================
print(f"make_tables.py wrote {len(written)} files:")
for path in written:
    print("  " + path)
missing = [f"{group}/{run_name}" for group, run_name in expected_runs if (group, run_name) not in records]
if selection is None:
    missing.insert(0, "selection.json")
print(f"missing results ({len(missing)}): " + (", ".join(missing) if missing else "none"))
