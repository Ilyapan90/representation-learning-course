"""Write the second version's report tables and number macros from the results and decision files.

    python make_tables_v2.py [--set r18] [--second-set sm|v1] [--results results] [--out report/assets_v2]

Every table of the second report and every number quoted in its text comes
from here (plus make_figures_v2.py): nothing is typed in by hand. The script
started as a copy of make_tables.py; its sources are the v2 result groups and
the decision files that decide_v2.py writes into the folder v2_decisions beside
the results folder (plan 6.1). A result or a decision that does not exist yet
is printed as a dash, so the script works on partial results and always writes
the same 23 files (22 tables and numbers.tex), plus tab_seeds.tex when
V2_SECOND_SEED lists "ae_dae" and tab_evidence.tex when V2_EVIDENCE lists
"sup_strong" (the evidence runs, amendment 19). Last, it checks the test
discipline of plan 5.10: "TEST DISCIPLINE: OK", or the list of problems and
exit code 1.
"""

# =============================================================================
# SECTION 1: Imports, arguments, and what exists
# What: reads the arguments; loads every results file under --results into a
#       dictionary keyed by (group, run name) and a second one keyed by run
#       name; loads the set's decision file and pilots.json from the folder
#       v2_decisions beside the results folder; fixes the names, labels and
#       macro names that several tables share.
# Why:  run names of the second version are unique (they start with the set
#       or with a pilot prefix), so a run is looked up by its name; the v1
#       results stay under their own groups and are read only for the second
#       set's table when that set is the first version (--second-set v1).
#       The decision files hold the outcome of every rule, so the tables print
#       what was decided instead of deciding again. A value of
#       V2_SECOND_SEED, V2_HALF_LENGTH_LR, V2_PRETRAIN_SECOND_DOUBLE or
#       V2_EVIDENCE whose code does not exist (only X4a, X5a, the DAE's
#       second doubling and the evidence runs were built) stops the script
#       before it writes anything.
# =============================================================================
import argparse
import datetime
import hashlib
import json
import os
import sys

import numpy as np
import pandas as pd

import config
from helpers.bootstrap_difference import bootstrap_difference
from helpers.extended_lists_message import extended_lists_message
from helpers.frozen_rows import frozen_rows
from helpers.load_results import load_results
from helpers.steady_epoch_seconds import steady_epoch_seconds
from helpers.write_latex_table import write_latex_table

parser = argparse.ArgumentParser(description="Write the LaTeX tables and number macros of the second report.")
parser.add_argument("--set", default="r18", choices=sorted(config.V2_SETS), help="the headline set")
parser.add_argument("--second-set", choices=["sm", "v1"], default=None,
                    help="the set of the second-set tables; default: sm if it is frozen and tested, otherwise v1")
parser.add_argument("--results", default="results", help="folder of the results files (smoke: smoke_outputs/results)")
parser.add_argument("--out", default=os.path.join("report", "assets_v2"), help="folder the .tex files are written to")
args = parser.parse_args()
if extended_lists_message(vars(config)) is not None:
    print(extended_lists_message(vars(config)))
    sys.exit(1)

S = args.set
records = {(r["group"], r["run_name"]): r for r in load_results(args.results)}
summaries = {key: record["summary"] for key, record in records.items()}
by_name = {run_name: record for (group, run_name), record in records.items() if group.startswith("v2_")}
decisions_dir = os.path.join(os.path.dirname(os.path.abspath(args.results)), "v2_decisions")
decision_path = os.path.join(decisions_dir, f"{S}.json")
decisions = json.load(open(decision_path)) if os.path.exists(decision_path) else {}
pilots_path = os.path.join(decisions_dir, "pilots.json")
pilots = json.load(open(pilots_path)) if os.path.exists(pilots_path) else {}
recalibrate = config.V2_SETS[S]["BN_RECALIBRATE"]
headline = config.KNN_HEADLINE_WEIGHTING
os.makedirs(args.out, exist_ok=True)

DATASETS = (("tiny", "Tiny-ImageNet", "Tiny"), ("cifar", "CIFAR-100", "Cifar"))
ROW_LABELS = {"random": ("Untrained", "Random"), "random_raw": ("Untrained, default statistics", "RandomRaw"),
              "ae": ("Plain AE", "Ae"), "dae": ("DAE (ours)", "Dae"), "sup": ("Supervised", "Sup")}
START_LABELS = {"dae": "DAE", "ae": "Plain AE", "scratch": "From scratch"}
FRACTIONS = ((1, "One"), (10, "Ten"), (100, "Hundred"))
MODEL_RUN_START = {"dae": "dae", "ae": "ae", "sup": "scratch"}  # the cell that fills a row's fine-tuning columns
standard_rows = {(row["kind"], row["model"]): row for row in decisions.get("standard", {}).get("table", [])}
variant = pilots.get("variant", {})
# The encoder in play: the final choice once it is stored, before that the rule's outcome (plan 9.7).
variant_letter = {"resnet18_a": "a", "resnet18_b": "b"}.get(variant.get("encoder") or pilots.get("variant_rule", {}).get("encoder"))

# Labels of every trained model, in the order of the standard's tables.
standard_order = [("pretrain", "ae", "Plain AE, pretraining"), ("pretrain", "dae", "DAE, pretraining")]
for short, dataset_label, _ in DATASETS:
    for start in ("dae", "ae", "scratch"):
        for fraction in config.V2_CELLS[short].get(start, []):
            standard_order.append((f"cell {short}", f"{start}_{fraction}", f"{dataset_label}: {START_LABELS[start]}, {fraction}\\%"))
for short, dataset_label, _ in DATASETS:
    for row in frozen_rows(config.V2_ROWS[short], recalibrate):
        standard_order.append(("probe", f"{short}_{row}", f"{dataset_label}: probe on {ROW_LABELS[row][0]}"))
model_labels = {(kind, model): label for kind, model, label in standard_order}

# The lines of the untrained row in the frozen columns of the main tables (amendment 9, decision U8).
if not recalibrate:
    untrained_lines = ["random"]
elif config.V2_UNTRAINED_HEADLINE == "re_estimated":
    untrained_lines = ["random"]
elif config.V2_UNTRAINED_HEADLINE == "default":
    untrained_lines = ["random_raw"]
else:
    untrained_lines = ["random", "random_raw"]

numbers = []  # (macro name, value, digits): digits None means the value is already text
written = []
missing = []

# =============================================================================
# SECTION 2: Main comparison tables and the second set (tab_main_tiny,
#            tab_main_cifar, tab_second_set_tiny, tab_second_set_cifar)
# What: v1's layout: one row per encoder and the test top-1 and top-5 of
#       k-NN (headline vote), the linear probe and fine-tuning at 1%, 10% and
#       100%. The supervised row's fine-tuning cells are the from-scratch
#       cells. The untrained row has one line per statistic in the two frozen
#       columns ("re-estimated statistics" first, then "default statistics"),
#       unless V2_UNTRAINED_HEADLINE names one; its fine-tuning columns are
#       dashes on its first line only. In the headline set a dagger marks a
#       number whose model did not meet the standard: for k-NN the encoder's
#       own model (the pretraining run; the 100% from-scratch cell for the
#       supervised row), for the probe the probe, for fine-tuning the cell.
#       The second set is the sm set when it is frozen and tested (or named
#       with --second-set sm), otherwise the first version's results.
#       The headline set's top-1 values also become macros, e.g. \TinyDaeKnn;
#       both untrained lines get their macros even when U8 shows only one.
# Why:  the two main tables of the report, and the same layout for the second
#       set in the appendix (plan 10, 11.2).
# =============================================================================
second_set = args.second_set
if second_set is None:
    sm_tested = any(group.startswith("v2_test_") and run_name.startswith("sm_") for group, run_name in records)
    second_set = "sm" if os.path.exists(os.path.join(decisions_dir, "sm_freeze.json")) and sm_tested else "v1"
sm_decision_path = os.path.join(decisions_dir, "sm.json")
sm_standard = {}
if second_set == "sm" and os.path.exists(sm_decision_path):
    sm_standard = {(row["kind"], row["model"]): row for row in json.load(open(sm_decision_path)).get("standard", {}).get("table", [])}
numbers += [("SecondSet", "the small encoder (sm)" if second_set == "sm" else "the first version", None),
            ("SecondSetIsVOne", "yes" if second_set == "v1" else "no", None)]

table_specs = (("tab_main", S, untrained_lines, standard_rows, True),
               ("tab_second_set", second_set, ["random"], sm_standard, False))
for prefix, set_name, lines, verdicts, write_macros in table_specs:
    for short, dataset_label, dataset_macro in DATASETS:
        header = [
            ["", "\\multicolumn{2}{c}{k-NN}", "\\multicolumn{2}{c}{Linear probe}"]
            + [f"\\multicolumn{{2}}{{c}}{{Fine-tune {fraction}\\%}}" for fraction, _ in FRACTIONS],
            "\\cmidrule(lr){2-3}\\cmidrule(lr){4-5}\\cmidrule(lr){6-7}\\cmidrule(lr){8-9}\\cmidrule(lr){10-11}",
            ["Encoder"] + ["top-1", "top-5"] * 5,
        ]
        if set_name == "v1":
            row_names = ["random", "ae", "dae", "sup"]
        else:
            row_names = [row for row in frozen_rows(config.V2_ROWS[short], config.V2_SETS[set_name]["BN_RECALIBRATE"])
                         if row not in ("random", "random_raw") or row in lines]
        rows = []
        for model in row_names:
            if set_name == "v1":
                knn = summaries.get(("knn", f"knn_{short}_{model}"), {})
                probe = summaries.get(("linear_probe", f"lp_{short}_{model}"), {})
            else:
                knn = by_name.get(f"{set_name}_test_knn_{short}_{model}", {}).get("summary", {})
                probe = by_name.get(f"{set_name}_test_lp_{short}_{model}", {}).get("summary", {})
            # The verdicts behind the k-NN and the probe numbers of this row.
            knn_verdict = None
            if model in ("ae", "dae"):
                knn_verdict = verdicts.get(("pretrain", model))
            elif model == "sup":
                knn_verdict = verdicts.get((f"cell {short}", "scratch_100"))
            probe_verdict = verdicts.get(("probe", f"{short}_{model}"))
            cells = [knn.get(f"test_{headline}_top1"), knn.get(f"test_{headline}_top5"), probe.get("test_top1"), probe.get("test_top5")]
            marks = [knn_verdict, knn_verdict, probe_verdict, probe_verdict]
            if model in ("random", "random_raw"):
                # The untrained row's fine-tuning columns: dashes on its first line, empty on its second.
                first_untrained_line = model == "random" or "random" not in row_names
                cells += [None] * 6 if first_untrained_line else [""] * 6
                marks += [None] * 6
            else:
                for fraction, fraction_macro in FRACTIONS:
                    start = MODEL_RUN_START[model]
                    if set_name == "v1":
                        finetune = summaries.get(("finetune", f"ft_{short}_{start}_{fraction}"), {})
                    else:
                        finetune = by_name.get(f"{set_name}_test_ft_{short}_{start}_{fraction}", {}).get("summary", {})
                    cells += [finetune.get("test_top1"), finetune.get("test_top5")]
                    marks += [verdicts.get((f"cell {short}", f"{start}_{fraction}"))] * 2
                    if write_macros:
                        numbers.append((f"{dataset_macro}{ROW_LABELS[model][1]}Ft{fraction_macro}", finetune.get("test_top1"), 2))
            if write_macros:
                numbers += [(f"{dataset_macro}{ROW_LABELS[model][1]}Knn", knn.get(f"test_{headline}_top1"), 2),
                            (f"{dataset_macro}{ROW_LABELS[model][1]}Probe", probe.get("test_top1"), 2)]
            # Numbers as text, with the dagger where the model did not meet the standard.
            texts = []
            for value, verdict in zip(cells, marks):
                if value is None or value == "":
                    texts.append(value)
                    continue
                texts.append(f"{value:.2f}" + ("$^{\\dagger}$" if verdict is not None and not verdict["met"] else ""))
            label = ROW_LABELS[model][0]
            if model == "random" and "random_raw" in row_names:
                label = "Untrained, re-estimated statistics"
            elif model == "random_raw" and "random" not in row_names:
                label = "Untrained, default statistics"
            rows.append([label] + texts)
        path = os.path.join(args.out, f"{prefix}_{short}.tex")
        write_latex_table(path, header, rows, "l" + "rr" * 5)
        written.append(path)

# The macros of an untrained line that U8 left out of the main tables, so the
# report text can quote both lines whatever V2_UNTRAINED_HEADLINE says.
for short, dataset_label, dataset_macro in DATASETS:
    for model in frozen_rows(config.V2_ROWS[short], recalibrate):
        if model in ("random", "random_raw") and model not in untrained_lines:
            knn = by_name.get(f"{S}_test_knn_{short}_{model}", {}).get("summary", {})
            probe = by_name.get(f"{S}_test_lp_{short}_{model}", {}).get("summary", {})
            numbers += [(f"{dataset_macro}{ROW_LABELS[model][1]}Knn", knn.get(f"test_{headline}_top1"), 2),
                        (f"{dataset_macro}{ROW_LABELS[model][1]}Probe", probe.get("test_top1"), 2)]

# The note under the main tables when the user named one line of the untrained row (U8).
headline_notes = {
    "both": "",
    "re_estimated": "The untrained row shows the encoder with re-estimated batch-norm statistics; its line with default statistics is in the appendix.",
    "default": "The untrained row shows the encoder with default batch-norm statistics; its line with re-estimated statistics is in the appendix.",
}
numbers += [("UntrainedHeadline", config.V2_UNTRAINED_HEADLINE.replace("_", "-"), None),
            ("UntrainedHeadlineNote", headline_notes[config.V2_UNTRAINED_HEADLINE] if recalibrate else "", None)]

# =============================================================================
# SECTION 3: Ranks under each protocol (tab_ranks.tex)
# What: v1's table for the headline set: per dataset and evaluation, the rank
#       of each row by test top-1 (1 = best; equal values share the better
#       rank); both lines of the untrained row are ranked. A missing value is
#       left out of the ranking and shown as a dash.
# Why:  do the protocols agree on which representation is best (v1 A5b)?
# =============================================================================
rank_rows = ["random", "random_raw", "ae", "dae", "sup"] if recalibrate else ["random", "ae", "dae", "sup"]
rows = []
for short, dataset_label, _ in DATASETS:
    evaluations = [("k-NN", f"{S}_test_knn_{short}_{{model}}", f"test_{headline}_top1"),
                   ("Linear probe", f"{S}_test_lp_{short}_{{model}}", "test_top1")]
    evaluations += [(f"Fine-tune {fraction}\\%", f"{S}_test_ft_{short}_{{model}}_{fraction}", "test_top1") for fraction, _ in FRACTIONS]
    for evaluation_label, name_pattern, key in evaluations:
        values = {}
        for model in rank_rows:
            finetune = "_ft_" in name_pattern
            if finetune and model in ("random", "random_raw"):
                continue
            run_model = MODEL_RUN_START[model] if finetune else model
            values[model] = by_name.get(name_pattern.format(model=run_model), {}).get("summary", {}).get(key)
        ranks = pd.Series(values, dtype="float64").dropna().rank(ascending=False, method="min")
        rows.append([dataset_label, evaluation_label] + [str(int(ranks[model])) if model in ranks else None for model in rank_rows])
    if short == "tiny":
        rows.append("\\midrule")
path = os.path.join(args.out, "tab_ranks.tex")
write_latex_table(path, [["Dataset", "Evaluation"] + [ROW_LABELS[model][0] for model in rank_rows]], rows, "ll" + "r" * len(rank_rows))
written.append(path)

# =============================================================================
# SECTION 4: Paired bootstrap of test top-1 differences (tab_bootstrap.tex)
# What: v1's table for the headline set. Every test run of the set with saved
#       predictions marks each test image as correct or not (top-1 class
#       against the dataset's test labels, with the run's CLASS_LIMIT). Then:
#       the DAE against the plain AE, both untrained lines and the supervised
#       encoder under k-NN and the probe; the DAE and the plain AE against
#       from scratch, and the DAE against the plain AE, in every fine-tuning
#       column; both datasets. Each comparison gives the difference with a 95%
#       interval (BOOTSTRAP_RESAMPLES, BOOTSTRAP_SEED), also as macros.
# Why:  is a difference larger than test-sampling noise alone (v1 A5a)? The
#       labels file is read as in v1; the test images are not.
# =============================================================================
test_labels = {}
correct = {}
for (group, run_name), record in sorted(records.items()):
    predictions_path = os.path.join(args.results, group, f"{run_name}_test_top5.npy")
    if group not in ("v2_test_knn", "v2_test_classifier") or not run_name.startswith(f"{S}_") or not os.path.exists(predictions_path):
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
        for model in ("ae", "random", "random_raw", "sup"):
            if model == "random_raw" and not recalibrate:
                continue
            comparisons.append((dataset_label, evaluation_label, f"DAE vs {ROW_LABELS[model][0].lower().replace('plain ae', 'plain AE')}",
                                f"{S}_test_{prefix}_{short}_dae", f"{S}_test_{prefix}_{short}_{model}",
                                f"Boot{dataset_macro}{evaluation_macro}DaeVs{ROW_LABELS[model][1]}"))
    for fraction, fraction_macro in FRACTIONS:
        for start, start_macro in (("dae", "Dae"), ("ae", "Ae")):
            comparisons.append((dataset_label, f"Fine-tune {fraction}\\%", f"{START_LABELS[start]} vs from scratch",
                                f"{S}_test_ft_{short}_{start}_{fraction}", f"{S}_test_ft_{short}_scratch_{fraction}",
                                f"Boot{dataset_macro}Ft{fraction_macro}{start_macro}VsScratch"))
        comparisons.append((dataset_label, f"Fine-tune {fraction}\\%", "DAE vs plain AE",
                            f"{S}_test_ft_{short}_dae_{fraction}", f"{S}_test_ft_{short}_ae_{fraction}", f"Boot{dataset_macro}Ft{fraction_macro}DaeVsAe"))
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
# SECTION 5: Best and worst classes of the DAE's probe (tab_per_class.tex)
# What: v1's table for the headline set: per-class test accuracy of the DAE's
#       Tiny-ImageNet probe, the 5 best and the 5 worst classes (ties: the
#       lower class index first) beside the supervised probe on the same
#       class; the counts of classes each probe gets entirely wrong as macros.
# Why:  where the representation helps and where it fails (v1 A5c).
# =============================================================================
with open(os.path.join(config.SPLITS_DIR, "tiny_imagenet_class_names.json")) as f:
    class_names = {entry["index"]: entry for entry in json.load(f)}
rows = []
dae_probe, sup_probe = f"{S}_test_lp_tiny_dae", f"{S}_test_lp_tiny_sup"
if dae_probe in correct and sup_probe in correct:
    labels_key = next(key for key in test_labels if key[1] == "tiny_imagenet")
    labels = test_labels[labels_key]
    classes = sorted(int(c) for c in np.unique(labels))
    dae_accuracy = {c: 100.0 * float(correct[dae_probe][labels == c].mean()) for c in classes}
    sup_accuracy = {c: 100.0 * float(correct[sup_probe][labels == c].mean()) for c in classes}
    best = [c for _, c in sorted((-dae_accuracy[c], c) for c in classes)][:5]
    worst = [c for _, c in sorted((dae_accuracy[c], c) for c in classes)][:5]
    numbers += [("ProbeNumClasses", len(classes), None),
                ("DaeProbeZeroClasses", sum(dae_accuracy[c] == 0 for c in classes), None),
                ("SupProbeZeroClasses", sum(sup_accuracy[c] == 0 for c in classes), None)]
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
# SECTION 6: The two k-NN votes (tab_knn_weighting.tex)
# What: test k-NN top-1 and top-5 under the cosine and the exp vote, for every
#       frozen row of the headline set on both datasets.
# Why:  the headline vote is one reading of "similarity-weighted"; this table
#       shows whether the other reading changes the picture (as in v1).
# =============================================================================
rows = []
for short, dataset_label, _ in DATASETS:
    for model in frozen_rows(config.V2_ROWS[short], recalibrate):
        knn = by_name.get(f"{S}_test_knn_{short}_{model}", {}).get("summary", {})
        rows.append([dataset_label, ROW_LABELS[model][0], knn.get("test_cosine_top1"), knn.get("test_cosine_top5"),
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
# SECTION 7: Layer check (tab_layers.tex)
# What: hold-out k-NN top-1 (headline vote) of every candidate layer of the
#       set's encoder, for every frozen row. The layer names and dimensions
#       are read from the results (ResNet-18 has other layers than the small
#       encoder). Macros per row: the value of h (layer "latent"), and the
#       best-scoring layer with its value, e.g. \LayerDaeLatent,
#       \LayerDaeBestLayer, \LayerDaeBestValue.
# Why:  h is fixed in advance; a better-scoring layer is reported beside it
#       (plan 11.3 item 6).
# =============================================================================
layer_rows = frozen_rows(config.V2_ROWS["tiny"], recalibrate)
layer_names, dimensions = [], {}
for model in layer_rows:
    for layer, values in by_name.get(f"{S}_layers_{model}", {}).get("summary", {}).get("layers", {}).items():
        if layer not in layer_names:
            layer_names.append(layer)
        dimensions[layer] = values["dimension"]
header = [["Encoder"] + [("output $h$" if layer == "latent" else layer.replace("_", "\\_")) + f" ({dimensions[layer]})" for layer in layer_names]]
rows = []
for model in layer_rows:
    layers = by_name.get(f"{S}_layers_{model}", {}).get("summary", {}).get("layers", {})
    values = [layers.get(layer, {}).get(f"val_{headline}_top1") for layer in layer_names]
    rows.append([ROW_LABELS[model][0]] + values)
    scored = [(value, layer) for value, layer in zip(values, layer_names) if value is not None]
    best_value, best_layer = max(scored) if scored else (None, None)
    numbers += [(f"Layer{ROW_LABELS[model][1]}Latent", layers.get("latent", {}).get(f"val_{headline}_top1"), 2),
                (f"Layer{ROW_LABELS[model][1]}BestLayer", best_layer.replace("_", "\\_") if best_layer else None, None),
                (f"Layer{ROW_LABELS[model][1]}BestValue", best_value, 2)]
if not layer_names:
    header = [["Encoder", "Layers"]]
    rows = [[ROW_LABELS[model][0], None] for model in layer_rows]
path = os.path.join(args.out, "tab_layers.tex")
write_latex_table(path, header, rows, "l" + "r" * max(1, len(layer_names)))
written.append(path)

# =============================================================================
# SECTION 8: Robustness (tab_robustness.tex)
# What: v1's table for the headline set, one column per frozen row: clean test
#       top-1 of the probe, mean relative top-1 over the seen and the unseen
#       conditions, then the top-1 under each condition. Written in every run
#       (a row of dashes without results). Macros as in v1, e.g.
#       \RobustDaeUnseen and \RobustDaeCleanCorrect, and the severity pilot's
#       outcome (\SeverityAllPass).
# Why:  the bonus result in numbers; the second version always writes the
#       file, so the report includes it without a file test.
# =============================================================================
robust_rows = frozen_rows(config.V2_ROWS["tiny"], recalibrate)
robust = {model: by_name[f"{S}_test_robust_{model}"]["summary"] for model in robust_rows if f"{S}_test_robust_{model}" in by_name}
robust_images = None
if robust:
    robust_cfg = by_name[f"{S}_test_robust_{next(iter(robust))}"]["config"]
    robust_labels = np.load(os.path.join(robust_cfg["DATA_DIR"], robust_cfg["DATASET"], "test_labels.npy"))
    if robust_cfg["CLASS_LIMIT"] is not None:
        robust_labels = robust_labels[robust_labels < robust_cfg["CLASS_LIMIT"]]
    robust_images = len(robust_labels)
numbers.append(("RobustTestImages", robust_images, None))
for model in robust_rows:
    summary = robust.get(model, {})
    clean_correct = round(summary["clean_top1"] * robust_images / 100) if summary and robust_images else None
    numbers += [(f"Robust{ROW_LABELS[model][1]}Clean", summary.get("clean_top1"), 2),
                (f"Robust{ROW_LABELS[model][1]}CleanCorrect", clean_correct, None),
                (f"Robust{ROW_LABELS[model][1]}Seen", summary.get("mean_relative_top1_seen"), 2),
                (f"Robust{ROW_LABELS[model][1]}Unseen", summary.get("mean_relative_top1_unseen"), 2)]
rows = [
    ["Clean top-1 (\\%)"] + [robust.get(model, {}).get("clean_top1") for model in robust_rows],
    ["Mean relative top-1, seen"] + [robust.get(model, {}).get("mean_relative_top1_seen") for model in robust_rows],
    ["Mean relative top-1, unseen"] + [robust.get(model, {}).get("mean_relative_top1_unseen") for model in robust_rows],
]
if robust:
    rows.append("\\midrule")
    condition_labels = {"gaussian_blur": "Gaussian blur, $\\sigma$ = {:g}", "contrast": "contrast, factor {:g}",
                        "jpeg": "JPEG, quality {:g}", "pixelate": "pixelate to {:g} px"}
    reference = next(iter(robust.values()))["conditions"]
    for i, condition in enumerate(reference):
        if condition["kind"] == "seen":
            label = f"seen: {condition['family'].replace('_', '-')}, strength {condition['severity']:g}"
        else:
            label = condition_labels.get(condition["family"], condition["family"].replace("_", "-") + " {:g}").format(condition["severity"])
        row = [label]
        for model in robust_rows:
            conditions = robust.get(model, {}).get("conditions", [])
            row.append(conditions[i]["top1"] if i < len(conditions) else None)
        rows.append(row)
path = os.path.join(args.out, "tab_robustness.tex")
write_latex_table(path, [["Condition"] + [ROW_LABELS[model][0] for model in robust_rows]], rows, "l" + "r" * len(robust_rows))
written.append(path)
severity = decisions.get("severity_pilot", {})
numbers.append(("SeverityAllPass", {True: "yes", False: "no"}.get(severity.get("all_pass")), None))
numbers.append(("SeverityFailedFamilies", ", ".join(family.replace("_", "-") for family, entry in severity.get("families", {}).items()
                                                    if not entry["pass"]) or "none" if severity else None, None))

# =============================================================================
# SECTION 9: Hyperparameters (tab_hyperparameters.tex)
# What: per family of trained models: what was tuned, over which values (read
#       from config.py and from the configs of the runs), and what was
#       selected (read from the decision files). Cells and probes select per
#       model; their column shows the distinct selected values.
# Why:  the assignment asks for every hyperparameter and its selected value;
#       reading config.py and the decisions keeps the table true at every
#       stage.
# =============================================================================
search = decisions.get("search", {})
recipe = decisions.get("pretrain_recipe", {})
pretrain_lr = decisions.get("pretrain_lr", {})
family_labels = {"none": "none", "gaussian": "Gaussian", "mask4": "mask, patch 4", "mask8": "mask, patch 8"}
low_lr, high_lr = config.V2_SEARCH_LR_RANGE
strength_ranges = config.V2_SEARCH_STRENGTH_RANGES
epochs_of = {}
for model in ("dae", "ae"):
    for stage, run_name in (("tune", f"{S}_bracket_{model}"), ("half", f"{S}_{model}_half"), ("full", f"{S}_{model}_full")):
        epochs_of[(model, stage)] = by_name.get(run_name, {}).get("config", {}).get("NUM_EPOCHS")
selected_ft = {"learning_rate": set(), "weight_decay": set(), "batch_size": set(), "augment": set()}
for short, _, _ in DATASETS:
    for cell in decisions.get(f"ft_models_{short}", {}).values():
        selected_ft["learning_rate"].add(f"{cell['learning_rate']:g}")
    for entry in decisions.get(f"ft_recipe_{short}", {}).values():
        selected_ft["weight_decay"].add(f"{entry['weight_decay']:g}")
        selected_ft["batch_size"].add(str(entry["batch_size"]))
        selected_ft["augment"].add(entry["augment_kind"].replace("_", " "))
    for entry in decisions.get(f"ft_aug_{short}", {}).values():
        selected_ft["augment"].add("strong" if entry["choice"] == "strong" else "crop flip")
selected_probe = {"learning_rate": set(), "weight_decay": set(), "batch_size": set()}
for entry in decisions.get("probe_recipe", {}).values():
    selected_probe["learning_rate"].add(f"{entry['learning_rate']:g}")
    selected_probe["weight_decay"].add(f"{entry['weight_decay']:g}")
    selected_probe["batch_size"].add(str(entry["batch_size"]))
dae_search, ae_search = search.get("dae"), search.get("ae")
rows = [
    ["Encoder", "ResNet-18 variants A and B (variant pilot); the small encoder in the second set",
     f"{variant['encoder'].replace('_', '-')} ({variant['source']}, {variant['scaling'].replace('_', ' ')})" if variant else None],
    ["Width of $h$", "pooled encoder output, fixed in advance", str(config.V2_SETS[S]["LATENT_DIM"])],
    ["Corruption family (DAE)", "; ".join(family_labels.get(family, family) for family in config.V2_SEARCH_FAMILIES if family != "none")
     + f" (tuned, {config.V2_SEARCH_ROUNDS} trials each)", family_labels.get(dae_search["family"]) if dae_search else None],
    ["Corruption strength (DAE)", f"Gaussian $\\sigma\\in[{strength_ranges['gaussian'][0]:g}, {strength_ranges['gaussian'][1]:g}]$; "
     f"mask fraction $\\in[{strength_ranges['mask'][0]:g}, {strength_ranges['mask'][1]:g}]$ (tuned)",
     f"{dae_search['strength']:g}" if dae_search else None],
    ["Pretraining learning rate", f"search log-uniform in $[{low_lr:g}, {high_lr:g}]$, then a bracket of ratio {config.V2_PRETRAIN['bracket_ratio']:g}",
     (f"DAE {pretrain_lr['dae']['learning_rate']:g}" if "dae" in pretrain_lr else "DAE --") + "; "
     + (f"AE {pretrain_lr['ae']['learning_rate']:g}" if "ae" in pretrain_lr else "AE --")],
    ["Pretraining batch, augmentation", "batch " + " or ".join(str(b) for b in config.V2_PRETRAIN["batch_sizes"][S]) + "; crop and flip off or on",
     "; ".join(f"{model.upper()} {recipe[model]['batch_size']}, {'on' if recipe[model]['augment'] else 'off'}" for model in ("dae", "ae") if model in recipe) or None],
    ["Pretraining schedule", f"Adam, weight decay {config.V2_PRETRAIN['WEIGHT_DECAY']:g}, {100 * config.V2_PRETRAIN['WARMUP_FRACTION']:g}\\% warm-up, cosine to zero; "
     f"epochs tune / half / full: {epochs_of[('dae', 'tune')] or '--'} / {epochs_of[('dae', 'half')] or '--'} / {epochs_of[('dae', 'full')] or '--'}",
     "best hold-out k-NN epoch kept"],
    ["Cells: learning rate", "grid " + ", ".join(f"{v:g}" for v in config.V2_FT["learning_rates"]) + ", extended at an edge",
     ", ".join(sorted(selected_ft["learning_rate"])) or None],
    ["Cells: weight decay", "; ".join(f"{fraction}\\%: " + ", ".join(f"{v:g}" for v in config.V2_FT["weight_decays"][fraction]) for fraction, _ in FRACTIONS),
     ", ".join(sorted(selected_ft["weight_decay"])) or None],
    ["Cells: batch, augmentation", "; ".join(f"{fraction}\\%: " + " or ".join(str(b) for b in config.V2_FT["batch_sizes"][fraction]) for fraction, _ in FRACTIONS)
     + "; crop and flip, or strong", ", ".join(sorted(selected_ft["batch_size"] | selected_ft["augment"])) or None],
    ["Linear probes", "learning rate " + ", ".join(f"{v:g}" for v in config.V2_PROBE["learning_rates"]) + "; weight decay "
     + ", ".join(f"{v:g}" for v in config.V2_PROBE["weight_decays"]) + "; batch " + " or ".join(str(b) for b in config.V2_PROBE["batch_sizes"]),
     ", ".join(sorted(selected_probe["learning_rate"])) + "; " + ", ".join(sorted(selected_probe["weight_decay"])) + "; "
     + ", ".join(sorted(selected_probe["batch_size"])) if selected_probe["learning_rate"] else None],
    ["k-NN", f"$k={config.KNN_K}$, cosine similarity, headline vote: {headline}, exp temperature {config.KNN_TEMPERATURE:g}", ""],
]
path = os.path.join(args.out, "tab_hyperparameters.tex")
write_latex_table(path, [["Hyperparameter", "Range or fixed value", "Selected"]], rows, "lp{0.52\\linewidth}p{0.2\\linewidth}")
written.append(path)

# =============================================================================
# SECTION 10: The gaps between rows beside what doubling added (tab_gaps.tex,
#             tab_gaps_cifar.tex)
# What: per dataset, four blocks of four lines (plan 10, amendment 8):
#       DAE minus plain AE; DAE minus the untrained encoder (frozen columns)
#       and minus from scratch (fine-tuning columns); plain AE minus the same;
#       supervised minus DAE (frozen columns only). Lines: (1) the hold-out
#       gap; (2) the larger g of the two models trained in the column (a
#       dash under k-NN); (3) the larger d of doubling the pretraining
#       (pretrain_gain) in the frozen columns, "not measured" in the
#       fine-tuning columns; (4) line 1 divided by the larger of lines 2 and
#       3, a divisor below 0.1 counting as 0.1 and printed with ">=", "no g"
#       without a divisor. "$^{\ast}$": only one model of the pair has that
#       number. In the frozen columns the untrained encoder is the higher of
#       its two lines on the hold-out, chosen per column; "$^{r}$" or "$^{d}$"
#       in line 1 says which (re-estimated or default statistics).
#       Hold-out values: the k-NN runs of stage frozen (v2_knn), the probes
#       and cells as their decision keys hold them.
# Why:  the table that answers the user's bottom line: is a difference
#       between two rows larger than what more training could add?
# =============================================================================
gain = decisions.get("pretrain_gain", {})
probe_models = decisions.get("probe_models", {})
for short, dataset_label, dataset_macro in DATASETS:
    ft_models = decisions.get(f"ft_models_{short}", {})
    members = {}
    for column, measure in (("knn", "knn"), ("probe", "linear_probe")):
        for model in ("random", "random_raw", "ae", "dae", "sup"):
            probe = probe_models.get(f"{short}_{model}", {})
            t3 = probe.get("T3", {})
            if column == "knn":
                value = by_name.get(f"{S}_knn_{short}_{model}", {}).get("summary", {}).get(f"val_{headline}_top1")
            else:
                value = probe.get("value")
            members[(column, model)] = {"value": value, "g": t3.get("g") if column == "probe" and t3.get("applied") else None,
                                        "d": gain.get(model, {}).get(short, {}).get(measure, {}).get("d"),
                                        "exists": value is not None or bool(probe), "mark": ""}
        best = dict(members[(column, "random")])
        if recalibrate:
            best["mark"] = "$^{r}$" if best["value"] is not None else ""
            raw = members[(column, "random_raw")]
            if raw["value"] is not None and (best["value"] is None or raw["value"] > best["value"]):
                best = {**raw, "mark": "$^{d}$"}
        best["d"] = None
        members[(column, "untrained")] = best
    for fraction, _ in FRACTIONS:
        for start in ("dae", "ae", "scratch"):
            cell = ft_models.get(f"{start}_{fraction}", {})
            t3 = cell.get("T3", {})
            members[(f"ft{fraction}", start)] = {"value": cell.get("value"), "g": t3.get("g") if t3.get("applied") else None,
                                                 "d": None, "exists": bool(cell), "mark": ""}
    blocks = (("DAE $-$ plain AE", ("dae", "ae"), ("dae", "ae")),
              ("DAE $-$ untrained encoder (frozen columns), $-$ from scratch (fine-tuning columns)", ("dae", "untrained"), ("dae", "scratch")),
              ("Plain AE $-$ untrained encoder (frozen columns), $-$ from scratch (fine-tuning columns)", ("ae", "untrained"), ("ae", "scratch")),
              ("Supervised $-$ DAE (frozen columns only)", ("sup", "dae"), None))
    columns = ["knn", "probe", "ft1", "ft10", "ft100"]
    rows = []
    for block_index, (title, frozen_pair, finetune_pair) in enumerate(blocks):
        if block_index > 0:
            rows.append("\\midrule")
        rows.append(f"\\multicolumn{{6}}{{l}}{{\\emph{{{title}}}}} \\\\")
        lines = {"gap": [], "own": [], "pre": [], "ratio": []}
        for column in columns:
            frozen = column in ("knn", "probe")
            pair = frozen_pair if frozen else finetune_pair
            if pair is None:
                for key in lines:
                    lines[key].append(None)
                continue
            a, b = members[(column, pair[0])], members[(column, pair[1])]
            # --- Line 1: the hold-out gap -----------------------------------
            gap = a["value"] - b["value"] if a["value"] is not None and b["value"] is not None else None
            lines["gap"].append(None if gap is None else f"{gap:+.2f}".replace("-", "$-$").replace("+", "$+$") + a["mark"] + b["mark"])
            # --- Line 2: the larger g of the two models trained in the column ---
            own = None
            if column == "knn":
                lines["own"].append(None)
            else:
                gs = [m["g"] for m in (a, b) if m["g"] is not None]
                own = max(gs) if gs else None
                if gs:
                    lines["own"].append(f"{own:+.2f}".replace("-", "$-$").replace("+", "$+$") + ("$^{\\ast}$" if len(gs) == 1 else ""))
                else:
                    lines["own"].append("no g" if a["exists"] or b["exists"] else None)
            # --- Line 3: the larger d of doubling the pretraining -------------
            pre = None
            if frozen:
                ds = [m["d"] for m in (a, b) if m["d"] is not None]
                pre = max(ds) if ds else None
                lines["pre"].append(f"{pre:+.2f}".replace("-", "$-$").replace("+", "$+$") + ("$^{\\ast}$" if len(ds) == 1 else "") if ds else None)
            else:
                lines["pre"].append("not measured")
            # --- Line 4: the gap over the larger of lines 2 and 3 --------------
            divisors = [x for x in (own, pre) if x is not None]
            if gap is None:
                lines["ratio"].append(None)
            elif not divisors:
                lines["ratio"].append("no g")
            elif max(divisors) < 0.1:
                lines["ratio"].append("$\\geq$ " + f"{gap / 0.1:.2f}".replace("-", "$-$"))
            else:
                lines["ratio"].append(f"{gap / max(divisors):.2f}".replace("-", "$-$"))
        rows += [["gap"] + lines["gap"], ["doubling its own training added"] + lines["own"],
                 ["doubling the pretraining added"] + lines["pre"], ["gap / larger of the two"] + lines["ratio"]]
    path = os.path.join(args.out, "tab_gaps.tex" if short == "tiny" else "tab_gaps_cifar.tex")
    write_latex_table(path, [["", "k-NN", "Linear probe", "Fine-tune 1\\%", "Fine-tune 10\\%", "Fine-tune 100\\%"]], rows, "lrrrrr")
    written.append(path)

# =============================================================================
# SECTION 11: The training standard (tab_standard_short.tex, tab_standard.tex)
# What: from the decision key "standard" (plan 5.4). The short table: one line
#       per trained Tiny-ImageNet model (the AE, the DAE, every cell, every
#       probe): reported hold-out value, T1 in words, g, met or not. The full
#       table: every trained model on both datasets: selected rate, T1 with
#       the length it was established at ("interior, at proxy length" or
#       "edge, at proxy length"; "at half length" where a proxy-tuned model
#       was tuned at half length), T2's rise and T3's g with their signs,
#       T3's threshold ("not doubled: ceiling" where X1's ceiling left the
#       model out; "doubled twice" or "doubled twice: lower bound" for a
#       model doubled twice, amendment 18, by whether its last pair met T3;
#       and, amendment 19, "longer run <value>" for a model reported at a
#       shorter run, "doubled: lower bound" for a full run and its double
#       that fail T3, "double failed" for a cell whose double failed), T4,
#       the verdict and beside it the stored not_applied list,
#       and for the AE and the DAE the best epoch and the final-epoch k-NN
#       (amendment 12). A model without a stored row is a line of dashes.
#       A model reported at a shorter run under rule R3 (amendment 19) has
#       its hold-out value marked with a raised s in both tables.
#       Macros: how many models meet the standard, and the names of those
#       that do not, that X1 left out, or that were doubled twice (joined
#       with "; ", because a label holds commas of its own); amendment 19:
#       the names and values of the models reported at a shorter run, the
#       names and values of the models that had a rerun (tuning run, rerun,
#       full-length run; "rerun failed" when it failed); for the
#       DAE and the AE the epochs and best hold-out k-NN of the half, full
#       and double runs and the gains of each length over the one before
#       (from "lengths" of pretrain_models; "--" for a model without them);
#       and for each of the two, three stored readings: the hold-out clean
#       reconstruction error at the kept epoch and at the last epoch of the
#       reported run, and the last-epoch k-NN of the run of half its length.
# Why:  per trained model, whether the standard was met (plan 11.3 item 2);
#       the three readings give numbers to the report's sentence that an
#       autoencoder's reconstruction goes on improving while its k-NN falls.
#       A model doubled twice is reported at its longest run whatever its
#       value; when its last pair still fails T3 its g is a lower bound, and
#       the table says so where it gives the threshold (plan 5.4). Rule R3
#       (plan 5.4, amendment 19) can report a model at a shorter run; the
#       mark and the longer run's value beside T3's threshold keep both values
#       of such a model in the tables, and every value is a stored field.
# =============================================================================
pretrain_models = decisions.get("pretrain_models", {})
short_rows, full_rows = [], []
previous_kind = None
for kind, model, label in standard_order:
    row = standard_rows.get((kind, model))
    proxy_tuned = kind == "pretrain" or model.endswith("_100")
    if row is None:
        t1_text, rise_text, g_text, threshold_text, t4_text, verdict, not_applied = None, None, None, None, None, None, None
        value, rate = None, None
    else:
        t1 = row["T1"]
        t1_text = "interior" if t1["interior"] else "edge"
        if t1.get("length") == "proxy":
            t1_text += ", at proxy length"
        elif t1.get("length") == "half" and proxy_tuned:
            t1_text += ", at half length"
        rise_text = f"{row['T2']['rise']:+.2f}".replace("-", "$-$").replace("+", "$+$") if row["T2"].get("rise") is not None else None
        t3 = row["T3"]
        if not t3.get("applied"):
            g_text, threshold_text = "not applied", ""
        else:
            g_text = f"{t3['g']:+.2f}".replace("-", "$-$").replace("+", "$+$") if t3.get("g") is not None else None
            threshold_text = f"{t3['threshold']:.2f}".replace("-", "$-$") if t3.get("threshold") is not None else None
            if t3.get("left_out"):
                threshold_text = (threshold_text or "") + "; not doubled: ceiling"
            if t3.get("doubled_twice"):
                threshold_text = (threshold_text or "") + ("; doubled twice" if t3.get("met") else "; doubled twice: lower bound")
            # Amendment 19: the longer run of a model reported at a shorter run, a full run and its double that
            # fail T3, and a cell whose double failed.
            if row.get("R3", {}).get("switched"):
                threshold_text = (threshold_text or "") + f"; longer run {row['R3']['longest_value']:.2f}"
            pair = t3.get("pair") or ["", ""]
            if pair[1] == pair[0] + "_double" and not t3.get("met"):
                threshold_text = (threshold_text or "") + "; doubled: lower bound"
            if t3.get("double_failed"):
                threshold_text = (threshold_text or "") + "; double failed"
        t4 = row["T4"]
        t4_text = ("done" if t4.get("done") else "not done") if t4.get("applied") else "not applied"
        verdict = "met" if row["met"] else "not met"
        not_applied = "; ".join(row.get("not_applied", [])) or "none"
        value, rate = row["value"], f"{row['learning_rate']:g}" if row.get("learning_rate") is not None else None
        if row.get("R3", {}).get("switched") and value is not None:
            value = f"{value:.2f}$^{{s}}$"  # amendment 19: reported at a shorter run (rule R3)
    best_epoch, final_knn = None, None
    if kind == "pretrain":
        best_epoch = pretrain_models.get(model, {}).get("best_epoch")
        final_knn = by_name.get(pretrain_models.get(model, {}).get("run"), {}).get("summary", {}).get("val_knn_top1")
    if previous_kind is not None and kind != previous_kind:
        full_rows.append("\\midrule")
        if kind.endswith("tiny") or (kind == "probe" and model.startswith("tiny")):
            short_rows.append("\\midrule")
    previous_kind = kind
    full_rows.append([label, value, rate, t1_text, rise_text, g_text, threshold_text, t4_text, verdict, not_applied, best_epoch, final_knn])
    if kind in ("pretrain", "cell tiny") or (kind == "probe" and model.startswith("tiny_")):
        short_rows.append([label, value, t1_text, g_text, verdict])
path = os.path.join(args.out, "tab_standard_short.tex")
write_latex_table(path, [["Model", "Hold-out", "T1 (learning rate)", "g (T3)", "Standard"]], short_rows, "lrlrl")
written.append(path)
path = os.path.join(args.out, "tab_standard.tex")
write_latex_table(path, [["Model", "Hold-out", "Rate", "T1", "T2 rise", "T3 g", "T3 threshold", "T4", "Verdict", "Not applied or not done",
                          "Best epoch", "Final-epoch k-NN"]], full_rows, "lrrlrrllllrr")
written.append(path)
met_rows = [row for row in standard_rows.values() if row["met"]]
numbers += [("StandardModels", len(standard_rows) if standard_rows else None, None),
            ("StandardMet", len(met_rows) if standard_rows else None, None),
            ("StandardMetWithNotApplied", sum(1 for row in met_rows if row.get("not_applied")) if standard_rows else None, None),
            ("StandardNotMetNames", "; ".join(model_labels.get((row["kind"], row["model"]), row["model"]).replace("_", "\\_")
                                              for row in standard_rows.values() if not row["met"]) or "none" if standard_rows else None, None),
            ("StandardLeftOutNames", "; ".join(model_labels.get((row["kind"], row["model"]), row["model"]).replace("_", "\\_")
                                               for row in standard_rows.values() if row["T3"].get("left_out")) or "none" if standard_rows else None, None),
            ("StandardDoubledTwiceNames", "; ".join(model_labels.get((row["kind"], row["model"]), row["model"]).replace("_", "\\_")
                                                    for row in standard_rows.values() if row["T3"].get("doubled_twice")) or "none" if standard_rows else None, None)]
# Amendment 19: the models reported at a shorter run and the models that had a rerun (rule R3), with their stored values.
shown = lambda value: "--" if value is None else f"{value:.2f}"
shorter_rows = [row for row in standard_rows.values() if row.get("R3", {}).get("switched")]
rerun_rows = [row for row in standard_rows.values() if row.get("R3", {}).get("tuning_run")]
shorter_names = [model_labels.get((row["kind"], row["model"]), row["model"]).replace("_", "\\_") for row in shorter_rows]
rerun_names = [model_labels.get((row["kind"], row["model"]), row["model"]).replace("_", "\\_") for row in rerun_rows]
shorter_values = [f"{name}: {shown(row['R3']['shorter_value'])} at {row['R3']['shorter_epochs']} epochs "
                  f"({shown(row['R3']['longest_value'])} at {row['R3']['longest_epochs']})"
                  for name, row in zip(shorter_names, shorter_rows)]
rerun_values = [f"{name}: tuning run {shown(row['R3']['tuning_value'])}, "
                + ("rerun failed" if row["R3"]["rerun_failed"] else f"rerun {shown(row['R3']['shorter_value'])}")
                + f", full-length run {shown(row['R3']['longest_value'])}"
                for name, row in zip(rerun_names, rerun_rows)]
numbers += [("StandardShorterNames", "; ".join(shorter_names) or "none" if standard_rows else None, None),
            ("StandardShorterValues", "; ".join(shorter_values) or "none" if standard_rows else None, None),
            ("StandardRerunNames", "; ".join(rerun_names) or "none" if standard_rows else None, None),
            ("StandardRerunValues", "; ".join(rerun_values) or "none" if standard_rows else None, None)]
for model, macro in (("dae", "Dae"), ("ae", "Ae")):
    entry = pretrain_models.get(model, {})
    run_summary = by_name.get(entry.get("run"), {}).get("summary", {})
    numbers += [(f"{macro}BestEpoch", entry.get("best_epoch"), None),
                (f"{macro}Epochs", run_summary.get("final_epoch"), None),
                (f"{macro}BestValKnn", entry.get("value"), 2),
                (f"{macro}FinalValKnn", run_summary.get("val_knn_top1"), 2)]
    # Amendment 18: the shorter lengths of a model doubled twice (half, full, double) and the gain of each length.
    lengths = entry.get("lengths") or [{}, {}, {}, {}]
    for row, name in zip(lengths[:3], ("Half", "Full", "Double")):
        numbers += [(f"{macro}Epochs{name}", row.get("epochs"), None), (f"{macro}Val{name}", row.get("value"), 2)]
    numbers += [(f"{macro}GainFull", lengths[1].get("g"), 2), (f"{macro}GainDouble", lengths[2].get("g"), 2),
                (f"{macro}GainDoubleTwo", lengths[3].get("g"), 2), (f"{macro}ThresholdDoubleTwo", lengths[3].get("threshold"), 2)]
    # Three stored readings, printed as they are (nothing is computed): the hold-out clean reconstruction error
    # at the kept epoch and at the last epoch of the reported run, and the last-epoch k-NN of the run of half its length.
    numbers += [(f"{macro}BestValMse", entry.get("val_clean_mse"), 4),
                (f"{macro}FinalValMse", run_summary.get("val_clean_mse"), 4),
                (f"{macro}FinalValDouble", lengths[2].get("final_value"), 2)]

# =============================================================================
# SECTION 12: Over-fitting (tab_overfit.tex)
# What: from the decision key "standard" (its over-fitting table, plan 5.8):
#       per classifier the clean-training top-1, the hold-out top-1, their gap
#       (clean training minus hold-out) and the test top-1, at the reported
#       epoch; per autoencoder the clean-training and the hold-out
#       reconstruction error and their gap (hold-out minus clean training).
#       The column heads state the direction of each gap (review D11).
# Why:  both gaps are then positive when a model over-fits; the report reads
#       over-fitting from this table (plan 11.3 item 5).
# =============================================================================
overfit = decisions.get("standard", {}).get("overfit", [])
rows = []
for entry in overfit:
    if entry["kind"] == "pretrain":
        continue
    if entry["kind"] == "probe":
        test_run = f"{S}_test_lp_{entry['model']}"
    else:
        test_run = f"{S}_test_ft_{entry['kind'].split()[1]}_{entry['model']}"
    rows.append([model_labels.get((entry["kind"], entry["model"]), entry["model"].replace("_", "\\_")), entry.get("train_eval_top1"),
                 entry.get("val_top1"), entry.get("gap"), by_name.get(test_run, {}).get("summary", {}).get("test_top1")])
if not rows:
    rows.append([None, None, None, None, None])
rows += ["\\midrule", "Autoencoder & Clean-training MSE & Hold-out MSE & Gap (hold-out $-$ clean training) & \\\\", "\\midrule"]
autoencoder_rows = [entry for entry in overfit if entry["kind"] == "pretrain"]
for entry in autoencoder_rows:
    rows.append([model_labels.get(("pretrain", entry["model"])), f"{entry['train_clean_mse']:.4f}", f"{entry['val_clean_mse']:.4f}",
                 f"{entry['gap']:.4f}".replace("-", "$-$"), ""])
if not autoencoder_rows:
    rows.append([None, None, None, None, ""])
path = os.path.join(args.out, "tab_overfit.tex")
write_latex_table(path, [["Classifier", "Clean-training top-1", "Hold-out top-1", "Gap (clean training $-$ hold-out)", "Test top-1"]],
                  rows, "lrrrr")
written.append(path)

# =============================================================================
# SECTION 13: The batch-norm experiment (tab_bn.tex) and its two checks
#             (tab_bn_checks.tex)
# What: tab_bn: per arm of pilots.json "bn_experiment" the encoder, the
#       optimiser, the selected rate (and whether it is interior), the first
#       epochs reaching BN_TARGETS ("not reached" is an entry), the median
#       seconds per epoch, the final and the best hold-out top-1 with its
#       epoch, and the clean-training top-1 at that epoch.
#       tab_bn_checks: hold-out k-NN with re-estimated statistics and with
#       the statistics as trained (default buffers for an untrained encoder),
#       and their difference: check 1 for the pilot DAEs, the search trials
#       and the set's AE, DAE and supervised encoder (their _rawbn twins);
#       check 2 for the pilot's untrained encoders and the set's own untrained
#       row (S_knn_tiny_random and S_knn_tiny_random_raw). When the user named
#       one line of the untrained row (U8), the test numbers of the other line
#       are added here.
# Why:  plan 5.7: both numbers of each check go into the appendix whatever
#       they show.
# =============================================================================
bn_experiment = pilots.get("bn_experiment", {})
rows = []
bn_macros = {"small": "Plain", "small_bn": "Bn"}
for optimizer in ("sgd", "adam"):
    for encoder in ("small", "small_bn"):
        arm = bn_experiment.get(f"bn_sup_{encoder}_{optimizer}", {})
        reached = [arm.get("first_epoch_reaching", {}).get(f"{target:g}") for target in config.BN_TARGETS]
        rows.append([encoder.replace("_", "\\_"), "SGD" if optimizer == "sgd" else "Adam",
                     f"{arm['selected_learning_rate']:g}" + ("" if arm["lr_interior"] else " (edge)") if arm else None]
                    + [(str(epoch) if epoch is not None else "not reached") if arm else None for epoch in reached]
                    + [arm.get("median_seconds_per_epoch"), arm.get("final_val_top1"),
                       f"{arm['best_val_top1']:.2f} ({arm['best_epoch']})" if arm else None, arm.get("train_eval_top1")])
        macro = f"Bn{bn_macros[encoder]}{optimizer.title()}"
        numbers += [(f"{macro}FirstLow", reached[0] if arm else None, None), (f"{macro}FirstHigh", reached[-1] if arm else None, None),
                    (f"{macro}Seconds", arm.get("median_seconds_per_epoch"), 2), (f"{macro}Best", arm.get("best_val_top1"), 2)]
numbers += [("BnTargetLow", config.BN_TARGETS[0], 0), ("BnTargetHigh", config.BN_TARGETS[-1], 0)]
path = os.path.join(args.out, "tab_bn.tex")
write_latex_table(path, [["Encoder", "Optimiser", "Rate", f"Epoch to {config.BN_TARGETS[0]:g}\\%", f"Epoch to {config.BN_TARGETS[-1]:g}\\%",
                          "s / epoch", "Final hold-out", "Best hold-out (epoch)", "Clean-training at best"]], rows, "llrrrrrrr")
written.append(path)

bn_checks = pilots.get("bn_checks", {})
check_rows = []  # (check, encoder, corruption, re-estimated, as trained)
for run_name, values in bn_checks.get("dae", {}).items():
    check_rows.append(("1: pilot DAE", "small\\_bn", run_name.split("_")[-1], values.get("val_knn_top1"), values.get("val_knn_top1_rawbn")))
for trial in search.get("trials", []):
    summary = by_name.get(trial["run"], {}).get("summary", {})
    check_rows.append(("1: search trial", variant.get("encoder", "").replace("_", "-"), family_labels.get(trial["family"], trial["family"]),
                       summary.get("val_knn_top1"), summary.get("val_knn_top1_rawbn")))
for model in ("ae", "dae", "sup"):
    check_rows.append((f"1: {S} final", ROW_LABELS[model][0], "--",
                       by_name.get(f"{S}_knn_tiny_{model}", {}).get("summary", {}).get(f"val_{headline}_top1"),
                       by_name.get(f"{S}_knn_tiny_{model}_rawbn", {}).get("summary", {}).get(f"val_{headline}_top1")))
for encoder, values in bn_checks.get("untrained", {}).items():
    check_rows.append(("2: pilot untrained", encoder.replace("_", "\\_").replace("resnet18\\_", "resnet18-"), "--",
                       values.get("re_estimated"), values.get("default_statistics")))
own_re = by_name.get(f"{S}_knn_tiny_random", {}).get("summary", {}).get(f"val_{headline}_top1")
own_default = by_name.get(f"{S}_knn_tiny_random_raw", {}).get("summary", {}).get(f"val_{headline}_top1")
check_rows.append((f"2: {S} untrained", "Untrained", "--", own_re, own_default))
numbers += [("BnCheckUntrainedReEstimated", own_re, 2), ("BnCheckUntrainedDefault", own_default, 2)]
rows = [[check, encoder, corruption, re, raw, raw - re if re is not None and raw is not None else None]
        for check, encoder, corruption, re, raw in check_rows]
if recalibrate and config.V2_UNTRAINED_HEADLINE != "both":
    other = "random_raw" if config.V2_UNTRAINED_HEADLINE == "re_estimated" else "random"
    rows.append("\\midrule")
    for short, dataset_label, _ in DATASETS:
        knn = by_name.get(f"{S}_test_knn_{short}_{other}", {}).get("summary", {}).get(f"test_{headline}_top1")
        probe = by_name.get(f"{S}_test_lp_{short}_{other}", {}).get("summary", {}).get("test_top1")
        for measure, value in (("test k-NN", knn), ("test probe", probe)):
            rows.append(["untrained line not in the main table", dataset_label, measure,
                         value if other == "random" else "", value if other == "random_raw" else "", None])
path = os.path.join(args.out, "tab_bn_checks.tex")
write_latex_table(path, [["Check", "Encoder", "Corruption", "Re-estimated", "As trained (default)", "As trained $-$ re-estimated"]],
                  rows, "lllrrr")
written.append(path)

# =============================================================================
# SECTION 14: The variant pilot and the batch measurement (tab_variant.tex)
# What: from pilots.json "variant_rule", per variant: seconds per epoch and
#       epochs of its supervised and DAE pilot runs, S with the clean-training
#       top-1 of the same run and epoch beside it, K, the DAE's hold-out and
#       clean-training error, the untrained k-NN, the recorded memory, the
#       sanity check; then the rule's outcome and the final choice ("variant":
#       encoder, source, scaling); then the batch measurement of Gate B
#       (amendment 10): the recorded memory and the steady epoch of
#       bc_<v>_dae_b<n> beside those of ab_<v>_dae, and the batch size of the
#       config of S_alt_dae_batch.
# Why:  the hours and the encoder were decided on these numbers (plan 5.2,
#       9.7); the report shows them.
# =============================================================================
rule = pilots.get("variant_rule", {})
variants = ("resnet18_a", "resnet18_b")
measures = (("Supervised pilot: seconds per epoch", "seconds_per_epoch_sup"), ("Supervised pilot: epochs", "epochs_sup"),
            ("Supervised pilot: learning rate of S", "S_learning_rate"), ("S: hold-out top-1", "S"),
            ("Clean-training top-1, same run and epoch", "S_train"), ("DAE pilot: seconds per epoch", "seconds_per_epoch_dae"),
            ("DAE pilot: epochs", "epochs_dae"), ("K: DAE hold-out k-NN (best epoch)", "K"),
            ("DAE hold-out MSE", "dae_val_clean_mse"), ("DAE clean-training MSE", "dae_train_clean_mse"),
            ("Untrained hold-out k-NN", "untrained_knn"), ("Recorded memory (MiB)", "memory_mib"), ("Sanity check", "sanity_ok"))
rows = []
for label, key in measures:
    row = [label]
    for name in variants:
        value = rule.get(name, {}).get(key)
        if isinstance(value, bool):
            value = "passed" if value else "failed"
        elif key in ("dae_val_clean_mse", "dae_train_clean_mse") and value is not None:
            value = f"{value:.4f}"
        elif key in ("S_learning_rate", "epochs_sup", "epochs_dae") and value is not None:
            value = f"{value:g}"
        elif key == "memory_mib" and value is not None:
            value = f"{value:.0f}"
        row.append(value)
    rows.append(row)
rows.append("\\midrule")
rows.append("Rule's outcome & \\multicolumn{2}{l}{" + (rule["encoder"].replace("_", "-") if rule else "--") + "} \\\\")
rows.append("Final choice & \\multicolumn{2}{l}{" + (f"{variant['encoder'].replace('_', '-')}, chosen by the {variant['source']}, "
                                                     f"{variant['scaling'].replace('_', ' ')}" if variant else "--") + "} \\\\")
batch_runs = sorted(run_name for (group, run_name) in records if group == "v2_pilot_batch" and variant_letter
                    and run_name.startswith(f"bc_{variant_letter}_dae_b"))
batch_record = records.get(("v2_pilot_batch", batch_runs[0])) if batch_runs else None
pilot_record = records.get(("v2_pilot_variant", f"ab_{variant_letter}_dae")) if variant_letter else None
rows.append("\\midrule")
for label, record in (("DAE pilot run, batch " + str(pilot_record["config"]["BATCH_SIZE"]) if pilot_record else "DAE pilot run", pilot_record),
                      ("Batch measurement, batch " + str(batch_record["config"]["BATCH_SIZE"]) if batch_record else "Batch measurement", batch_record)):
    memory = record["summary"].get("mps_driver_memory_mib") if record else None
    steady = steady_epoch_seconds(record["history"]) if record else None
    rows.append(f"{label}: memory, steady epoch & \\multicolumn{{2}}{{l}}{{"
                + (f"{memory:.0f} MiB, {steady:.1f} s" if memory is not None and steady is not None else "--") + "} \\\\")
alt_batch = by_name.get(f"{S}_alt_dae_batch", {}).get("config", {}).get("BATCH_SIZE")
rows.append("Batch alternative used in the tuning & \\multicolumn{2}{l}{" + (str(alt_batch) if alt_batch else "--") + "} \\\\")
numbers += [("VariantEncoder", variant["encoder"].replace("_", "-") if variant else None, None),
            ("VariantSource", variant.get("source"), None),
            ("VariantScaling", variant["scaling"].replace("_", " ") if variant else None, None),
            ("RuleEncoder", rule["encoder"].replace("_", "-") if rule else None, None),
            ("PretrainBatchAlternative", alt_batch, None)]
path = os.path.join(args.out, "tab_variant.tex")
write_latex_table(path, [["", "Variant A", "Variant B"]], rows, "lrr")
written.append(path)

# =============================================================================
# SECTION 15: Every proxy-length pretraining run (tab_trials.tex)
# What: the search trials, every rate of the two brackets and the four
#       alternatives: stage, model and family, strength, patch, learning rate,
#       batch, augmentation, the final-epoch hold-out and clean-training
#       reconstruction errors, the final-epoch k-NN with re-estimated and with
#       as-trained statistics, and the best-epoch k-NN with its epoch, the
#       value every selection read (amendment 12). A star marks what was
#       selected. Also the Spearman correlations of the required plot as
#       macros (final-epoch pairs; search trials and all points).
# Why:  the appendix shows the whole tuning of the autoencoders.
# =============================================================================
trial_points = []  # (stage, final hold-out MSE, final k-NN) for the Spearman macros
rows = []
selected_trials = {search.get(model, {}).get("run") for model in ("dae", "ae")}
# The trials ordered by family (in the order of V2_SEARCH_FAMILIES), then by run name.
family_order = list(config.V2_SEARCH_FAMILIES)
trial_order = sorted((family_order.index(t["family"]) if t["family"] in family_order else len(family_order), t["run"], i)
                     for i, t in enumerate(search.get("trials", [])))
for _, _, index in trial_order:
    trial = search["trials"][index]
    record = by_name.get(trial["run"], {})
    summary, cfg = record.get("summary", {}), record.get("config", {})
    rows.append(["search", family_labels.get(trial["family"], trial["family"]), f"{trial['strength']:g}" if trial["family"] != "none" else None,
                 str(trial["patch_size"]) if trial["corruption"] == "mask" else None, f"{trial['learning_rate']:.2e}".replace("e-0", "e-"),
                 cfg.get("BATCH_SIZE"), "on" if cfg.get("AUGMENT") else "off",
                 f"{summary['val_clean_mse']:.4f}" if summary.get("val_clean_mse") is not None else None,
                 f"{summary['train_eval_clean_mse']:.4f}" if summary.get("train_eval_clean_mse") is not None else None,
                 summary.get("val_knn_top1"), summary.get("val_knn_top1_rawbn"),
                 trial.get("best_val_knn_top1"), trial.get("best_epoch"), "$\\star$" if trial["run"] in selected_trials else ""])
    if not trial.get("diverged") and summary.get("val_clean_mse") is not None and summary.get("val_knn_top1") is not None:
        trial_points.append(("search", summary["val_clean_mse"], summary["val_knn_top1"]))
for model in ("dae", "ae"):
    family = search.get(model, {}).get("family")
    record = by_name.get(f"{S}_bracket_{model}", {})
    cfg = record.get("config", {})
    rows.append("\\midrule")
    entries = record.get("summary", {}).get("per_learning_rate", [])
    for entry in [entries[i] for _, i in sorted((e["learning_rate"], i) for i, e in enumerate(entries))]:
        rows.append([f"bracket, {ROW_LABELS[model][0]}", family_labels.get(family, family), f"{cfg['CORRUPTION_STRENGTH']:g}" if cfg.get("CORRUPTION") not in (None, "none") else None,
                     str(cfg["MASK_PATCH_SIZE"]) if cfg.get("CORRUPTION") == "mask" else None, f"{entry['learning_rate']:.2e}".replace("e-0", "e-"),
                     cfg.get("BATCH_SIZE"), "on" if cfg.get("AUGMENT") else "off",
                     f"{entry['val_clean_mse']:.4f}" if entry.get("val_clean_mse") is not None else None,
                     f"{entry['train_eval_clean_mse']:.4f}" if entry.get("train_eval_clean_mse") is not None else None,
                     entry.get("val_knn_top1"), entry.get("val_knn_top1_rawbn"), entry.get("best_val_knn_top1"), entry.get("best_epoch"),
                     "$\\star$" if entry["learning_rate"] == pretrain_lr.get(model, {}).get("learning_rate") else ""])
        if not entry.get("diverged") and entry.get("val_clean_mse") is not None and entry.get("val_knn_top1") is not None:
            trial_points.append(("bracket", entry["val_clean_mse"], entry["val_knn_top1"]))
    for alternative in ("aug", "batch"):
        record = by_name.get(f"{S}_alt_{model}_{alternative}", {})
        summary, cfg = record.get("summary", {}), record.get("config", {})
        rows.append([f"alternative {alternative}, {ROW_LABELS[model][0]}", family_labels.get(family, family),
                     f"{cfg['CORRUPTION_STRENGTH']:g}" if cfg.get("CORRUPTION") not in (None, "none") else None,
                     str(cfg["MASK_PATCH_SIZE"]) if cfg.get("CORRUPTION") == "mask" else None,
                     f"{cfg['LEARNING_RATES'][0]:.2e}".replace("e-0", "e-") if cfg.get("LEARNING_RATES") else None,
                     cfg.get("BATCH_SIZE"), ("on" if cfg.get("AUGMENT") else "off") if cfg else None,
                     f"{summary['val_clean_mse']:.4f}" if summary.get("val_clean_mse") is not None else None,
                     f"{summary['train_eval_clean_mse']:.4f}" if summary.get("train_eval_clean_mse") is not None else None,
                     summary.get("val_knn_top1"), summary.get("val_knn_top1_rawbn"), summary.get("best_val_knn_top1"), summary.get("best_epoch"),
                     "$\\star$" if recipe.get(model, {}).get("choice") == alternative else ""])
        if summary.get("val_clean_mse") is not None and summary.get("val_knn_top1") is not None:
            trial_points.append(("alternative", summary["val_clean_mse"], summary["val_knn_top1"]))
path = os.path.join(args.out, "tab_trials.tex")
header = [["", "", "", "", "", "", "", "\\multicolumn{2}{c}{Final MSE}", "\\multicolumn{2}{c}{Final k-NN}", "\\multicolumn{2}{c}{Best k-NN}", ""],
          "\\cmidrule(lr){8-9}\\cmidrule(lr){10-11}\\cmidrule(lr){12-13}",
          ["Stage", "Family", "Strength", "Patch", "Learning rate", "Batch", "Aug.", "hold-out", "clean train",
           "re-est.", "as trained", "value", "epoch", ""]]
write_latex_table(path, header, rows, "llrrrrlrrrrrrl")
written.append(path)
for macro, stages in (("SpearmanSearch", ("search",)), ("SpearmanAll", ("search", "bracket", "alternative"))):
    points = [(mse, knn) for stage, mse, knn in trial_points if stage in stages]
    value = None
    if len(points) >= 3:
        value = float(np.corrcoef(pd.Series([p[0] for p in points], dtype="float64").rank(),
                                  pd.Series([p[1] for p in points], dtype="float64").rank())[0, 1])
    numbers += [(macro, value, 2), (f"{macro}Points", len(points), None)]
numbers += [("NumTrials", len(search.get("trials", [])) if search else None, None),
            ("NumExpectedTrials", config.V2_SEARCH_ROUNDS * len(config.V2_SEARCH_FAMILIES), None),
            ("NumDiverged", search.get("num_diverged"), None),
            ("NoneTiesOrBeatsDae", {True: "yes", False: "no"}.get(search.get("none_ties_or_beats_dae")), None),
            ("SelFamily", family_labels.get(search["dae"]["family"]) if search.get("dae") else None, None),
            ("SelStrength", search["dae"]["strength"] if search.get("dae") else None, 3),
            ("SelValKnn", search["dae"]["best_val_knn_top1"] if search.get("dae") else None, 2),
            ("BestNoneValKnn", search["ae"]["best_val_knn_top1"] if search.get("ae") else None, 2),
            ("ReproDaeDifference", pretrain_lr.get("dae", {}).get("centre_difference"), 2),
            ("ReproAeDifference", pretrain_lr.get("ae", {}).get("centre_difference"), 2)]

# =============================================================================
# SECTION 16: Learning rates and alternatives (tab_lr.tex, tab_alternatives.tex)
# What: tab_lr: per trained model every rate tried with its value (the
#       selected one starred) and whether it is interior; the values of the
#       two autoencoders are best-epoch k-NN (amendment 12). Under X5a a
#       further line gives the scratch 100% Tiny-ImageNet cell's three
#       half-length rates of "ft_half_lr_tiny" ("at half length").
#       tab_alternatives:
#       per model the base and each alternative with its hold-out value, its
#       gap, whether it was a candidate, and the one chosen; for the cells and
#       probes the gap is clean-training minus hold-out top-1, for the two
#       autoencoders hold-out minus clean-training reconstruction error (it
#       does not enter their rule). The column head states both directions.
# Why:  the tuning records of plan 10 (review D11 for the directions).
# =============================================================================
lr_sources = [("pretrain", model, entry) for model, entry in pretrain_lr.items()]
for short, _, _ in DATASETS:
    lr_sources += [(f"cell {short}", model, entry) for model, entry in decisions.get(f"ft_lr_{short}", {}).items()]
lr_sources += [("probe", model, entry) for model, entry in decisions.get("probe_lr", {}).items()]
lr_sources = [(kind, model, entry, "") for kind, model, entry in lr_sources]
lr_sources += [("cell tiny", model, {"learning_rate": entry["learning_rate"], "interior": entry["interior"],
                                     "tried": entry["rates"]}, " (at half length)")
               for model, entry in decisions.get("ft_half_lr_tiny", {}).items()]
rows = []
for kind, model, entry, length_note in lr_sources:
    tried = sorted((t["learning_rate"], t["value"]) for t in entry["tried"] if t["value"] is not None)
    tried_text = "; ".join(f"{rate:g}: {value:.2f}" + ("$^{\\star}$" if rate == entry["learning_rate"] else "") for rate, value in tried)
    diverged = sum(1 for t in entry["tried"] if t["value"] is None)
    if diverged:
        tried_text += f"; {diverged} diverged"
    label = model_labels.get((kind, model), model.replace("_", "\\_")) + length_note
    rows.append([label, tried_text, f"{entry['learning_rate']:g}", "yes" if entry["interior"] else "no"])
if not rows:
    rows.append([None, None, None, None])
path = os.path.join(args.out, "tab_lr.tex")
write_latex_table(path, [["Model", "Rates tried: hold-out value ($\\star$ selected)", "Selected", "Interior"]], rows, "lp{0.55\\linewidth}rl")
written.append(path)

setting_labels = {"base": "base", "wdlow": "low weight decay", "wdhigh": "high weight decay", "aug": "augmentation",
                  "batch": "other batch size", "strong": "strong augmentation"}
alternative_sources = [("pretrain", model, entry, "recipe") for model, entry in recipe.items()]
for short, _, _ in DATASETS:
    alternative_sources += [(f"cell {short}", model, entry, "recipe") for model, entry in decisions.get(f"ft_recipe_{short}", {}).items()]
    alternative_sources += [(f"cell {short}", model, entry, "half-length augmentation") for model, entry in decisions.get(f"ft_aug_{short}", {}).items()]
alternative_sources += [("probe", model, entry, "recipe") for model, entry in decisions.get("probe_recipe", {}).items()]
rows = []
for kind, model, entry, part in alternative_sources:
    for name, setting in entry["settings"].items():
        gap = setting.get("gap")
        if gap is None:
            gap_text = None
        elif kind == "pretrain":
            gap_text = f"{gap:.4f}".replace("-", "$-$") + " (MSE)"
        else:
            gap_text = f"{gap:.2f}".replace("-", "$-$")
        label = model_labels.get((kind, model), model.replace("_", "\\_")) + (" (augmentation, half length)" if part != "recipe" else "")
        rows.append([label, setting_labels.get(name, name) + (" (light)" if part != "recipe" and name == "base" else ""),
                     "diverged" if setting.get("diverged") else setting.get("value"), gap_text,
                     "yes" if setting.get("candidate") else "no", "$\\star$" if name == entry["choice"] else ""])
if not rows:
    rows.append([None, None, None, None, None, ""])
path = os.path.join(args.out, "tab_alternatives.tex")
write_latex_table(path, [["Model", "Setting", "Hold-out", "Gap: clean training $-$ hold-out top-1 (AEs: hold-out $-$ clean-training MSE)",
                          "Candidate", "Chosen"]], rows, "llrp{0.3\\linewidth}ll")
written.append(path)

# =============================================================================
# SECTION 16b: The second seed (tab_seeds.tex, X4a only)
# What: written only when V2_SECOND_SEED lists "ae_dae". One row per measure:
#       hold-out k-NN on Tiny-ImageNet (S_knn_tiny_M against
#       S_knn_tiny_M_s43, headline vote) and the hold-out top-1 of the
#       full-length linear probe on each dataset whose V2_ROWS lists the
#       model (S_lp_D_M against S_lp_D_M_s43, at the selected rate). Columns:
#       DAE at seed 42, seed 43 and their difference (43 minus 42); the same
#       for the plain AE; then DAE minus AE at seed 42 and at seed 43. A
#       missing number is a dash.
# Why:  plan 8.3 and 10: whether the difference between the AE and the DAE
#       is larger than the difference between two seeds of the same model.
#       Seed 42 is read from the full-length probe, not from a double, so
#       both seeds are compared at the same length.
# =============================================================================
if "ae_dae" in config.V2_SECOND_SEED:
    seed_measures = [("k-NN, Tiny-ImageNet", "knn", "tiny")] + [
        (f"Linear probe, {dataset_label}", "probe", short) for short, dataset_label, _ in DATASETS]
    rows = []
    for measure_label, measure, short in seed_measures:
        if measure == "probe" and not any(model in config.V2_ROWS[short] for model in ("dae", "ae")):
            continue
        values = {}
        for model in ("dae", "ae"):
            for seed, suffix in ((42, ""), (43, "_s43")):
                run_name = f"{S}_knn_tiny_{model}{suffix}" if measure == "knn" else f"{S}_lp_{short}_{model}{suffix}"
                summary = by_name.get(run_name, {}).get("summary", {})
                if measure == "knn":
                    value = summary.get(f"val_{headline}_top1")
                else:
                    selected = [p for p in summary.get("per_learning_rate", [])
                                if p["learning_rate"] == summary.get("selected_learning_rate") and not p.get("diverged")]
                    value = selected[0]["best_val_top1"] if selected else None
                values[(model, seed)] = value
                if value is None:
                    missing.append(run_name)
        row = [measure_label]
        for model in ("dae", "ae"):
            first, second = values[(model, 42)], values[(model, 43)]
            row += [first, second, None if first is None or second is None else second - first]
        for seed in (42, 43):
            dae_value, ae_value = values[("dae", seed)], values[("ae", seed)]
            row.append(None if dae_value is None or ae_value is None else dae_value - ae_value)
        rows.append(row)
    header = [["", "\\multicolumn{3}{c}{DAE}", "\\multicolumn{3}{c}{Plain AE}", "\\multicolumn{2}{c}{DAE $-$ plain AE}"],
              "\\cmidrule(lr){2-4}\\cmidrule(lr){5-7}\\cmidrule(lr){8-9}",
              ["Hold-out measure", "seed 42", "seed 43", "43 $-$ 42", "seed 42", "seed 43", "43 $-$ 42", "seed 42", "seed 43"]]
    path = os.path.join(args.out, "tab_seeds.tex")
    write_latex_table(path, header, rows, "l" + "r" * 8)
    written.append(path)

# =============================================================================
# SECTION 16c: The evidence runs (tab_evidence.tex, amendment 19)
# What: written only when V2_EVIDENCE lists "sup_strong". Seven rows: for
#       Tiny-ImageNet the reported from-scratch 100% cell, the evidence run
#       S_evidence_tiny_sup_strong, its double
#       S_evidence_tiny_sup_strong_double and the reported DAE 100% cell; for
#       CIFAR-100 the reported from-scratch 100% cell, S_evidence_cifar_sup_strong
#       and the reported DAE 100% cell. Columns: dataset, start, augmentation
#       and epochs (AUGMENT_KIND and NUM_EPOCHS in the config of the run's
#       record), hold-out top-1, clean-training top-1, their gap (clean
#       training minus hold-out), best epoch. A reported cell is read from its
#       ft_models entry; an evidence run from its record, as decide_v2.py
#       reads a classifier record (the selected rate's best hold-out value and
#       the clean-training value at that epoch). A run without a result, and
#       a cell the set does not have, is a line of dashes. Six macros, always
#       written (a dash when the run has no result or the runs are switched
#       off): the hold-out and the clean-training top-1 of the three evidence
#       runs. An evidence run without a result joins the missing list.
# Why:  the three runs are hold-out-only evidence (the user's "Yes, all
#       three" of 2/12): whether the from-scratch model, trained with the
#       strong augmentation, closes its distance to the DAE start, and at
#       what over-fitting. No key that starts with test_ is read: the
#       evidence runs have no test read.
# =============================================================================
evidence_values = {}
if "sup_strong" in config.V2_EVIDENCE:
    evidence_rows = [("tiny", "cell", "scratch_100"), ("tiny", "run", f"{S}_evidence_tiny_sup_strong"),
                     ("tiny", "run", f"{S}_evidence_tiny_sup_strong_double"), ("tiny", "cell", "dae_100"),
                     ("cifar", "cell", "scratch_100"), ("cifar", "run", f"{S}_evidence_cifar_sup_strong"),
                     ("cifar", "cell", "dae_100")]
    dataset_labels = {short: dataset_label for short, dataset_label, _ in DATASETS}
    rows = []
    for short, source, name in evidence_rows:
        start = "DAE" if name == "dae_100" else "from scratch"
        if source == "cell":
            cell = decisions.get(f"ft_models_{short}", {}).get(name, {})
            record = by_name.get(cell.get("run"), {})
            value, train, gap, best = cell.get("value"), cell.get("train_eval_top1"), cell.get("gap"), cell.get("best_epoch")
        else:
            record = by_name.get(name, {})
            summary = record.get("summary") or {}
            selected = [p for p in summary.get("per_learning_rate", [])
                        if p["learning_rate"] == summary.get("selected_learning_rate") and not p.get("diverged")]
            value = selected[0].get("best_val_top1") if selected else None
            train = selected[0].get("train_eval_top1") if selected else None
            gap = None if value is None or train is None else train - value
            best = selected[0].get("best_epoch") if selected else None
            evidence_values[name] = (value, train)
            if not record:
                missing.append(name)
        if not record or value is None:
            rows.append([dataset_labels[short], start, None, None, None, None, None, None])
            continue
        augmentation = record["config"].get("AUGMENT_KIND", "").replace("_", "\\_")
        rows.append([dataset_labels[short], start, augmentation, record["config"].get("NUM_EPOCHS"), value, train, gap, best])
    path = os.path.join(args.out, "tab_evidence.tex")
    write_latex_table(path, [["Dataset", "Start", "Augmentation", "Epochs", "Hold-out top-1", "Clean-training top-1",
                              "Gap (clean training $-$ hold-out)", "Best epoch"]], rows, "llllrrrr")
    written.append(path)
for name, macro in ((f"{S}_evidence_tiny_sup_strong", "EvidenceTinyStrongFull"),
                    (f"{S}_evidence_tiny_sup_strong_double", "EvidenceTinyStrongDouble"),
                    (f"{S}_evidence_cifar_sup_strong", "EvidenceCifarStrong")):
    value, train = evidence_values.get(name, (None, None))
    numbers += [(macro, value, 2), (f"{macro}Train", train, 2)]

# =============================================================================
# SECTION 17: Remaining numbers quoted in the text, then numbers.tex
# What: the settings the Methods text quotes (thresholds of the standard, the
#       margin, the epochs), the retrieval grid in numbers, the resumed runs
#       and the compute hours of the set and of the pilots; then every
#       collected number as one \newcommand, "--" when it is missing.
# Why:  the report's sentences use only these macros, so no number in the
#       text is typed by hand (check V5.3) and every macro exists at every
#       stage. A negative number gets a typeset minus sign.
# =============================================================================
numbers += [("StandardFlatMaxRise", config.STANDARD_FLAT_MAX_RISE, 1),
            ("StandardFlatWindowPercent", 100 * config.STANDARD_FLAT_WINDOW, 0),
            ("StandardGainAbs", config.STANDARD_DOUBLING_MAX_GAIN_ABS, 1),
            ("StandardGainRelPercent", 100 * config.STANDARD_DOUBLING_MAX_GAIN_REL, 0),
            ("AlternativeMargin", config.ALTERNATIVE_MARGIN, 1),
            ("ShorterRunMargin", config.SHORTER_RUN_MARGIN, 1),
            ("LrMaxExtensions", config.LR_MAX_EXTENSIONS, None),
            ("BnRecalImages", config.BN_RECAL_IMAGES, None),
            ("KnnK", config.KNN_K, None),
            ("LatentDim", config.V2_SETS[S]["LATENT_DIM"], None),
            ("VariantMinGain", config.VARIANT_MIN_GAIN, 1),
            ("VariantMaxLoss", config.VARIANT_MAX_LOSS, 1),
            ("HeadlineVote", headline, None),
            ("SetName", S, None),
            ("TransferProcedure", config.V2_TRANSFER_PROCEDURE, None)]

# --- The retrieval grid in numbers ------------------------------------------------
retrieval = by_name.get(f"{S}_test_retrieval", {}).get("summary")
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

# --- Resumed runs and compute hours -------------------------------------------------
set_records = [record for (group, run_name), record in records.items() if group.startswith("v2_") and run_name.startswith(f"{S}_")]
pilot_records = [record for (group, run_name), record in records.items() if group.startswith("v2_pilot_")]
resumed = sorted(record["run_name"] for record in set_records if record["summary"].get("resumed_from_epoch") is not None)
numbers += [("ComputeHoursSet", sum(record["duration_seconds"] for record in set_records) / 3600 if set_records else None, 1),
            ("ComputeHoursPilots", sum(record["duration_seconds"] for record in pilot_records) / 3600 if pilot_records else None, 1),
            ("ResumedRuns", ", ".join(name.replace("_", "\\_") for name in resumed) or "none", None),
            ("NumResumedRuns", len(resumed), None)]

# --- Write numbers.tex ---------------------------------------------------------------
lines = ["% Written by make_tables_v2.py; regenerate instead of editing by hand."]
for name, value, digits in numbers:
    if value is None:
        text = "--"
    elif digits is None:
        text = str(value)
    else:
        text = f"{value:.{digits}f}".replace("-", "$-$")
    lines.append(f"\\newcommand{{\\{name}}}{{{text}}}")
path = os.path.join(args.out, "numbers.tex")
with open(path, "w") as f:
    f.write("\n".join(lines) + "\n")
written.append(path)

# =============================================================================
# SECTION 18: Report what was written and what is missing
# What: the files written, and the decision keys and result files the tables
#       read that do not exist yet.
# Why:  on partial results the tables still compile; this list says which
#       dashes are waiting for which runs or decisions.
# =============================================================================
print(f"make_tables_v2.py wrote {len(written)} files:")
for path in written:
    print("  " + path)
expected_keys = ["search", "pretrain_lr", "pretrain_recipe", "pretrain_models", "probe_models", "probe_lr", "probe_recipe",
                 "pretrain_gain", "standard", "severity_pilot", "ft_models_tiny", "ft_models_cifar", "ft_lr_tiny", "ft_lr_cifar"]
missing += [f"{S}.json: {key}" for key in expected_keys if key not in decisions]
missing += [f"pilots.json: {key}" for key in ("bn_experiment", "bn_checks", "variant_rule", "variant") if key not in pilots]
for short, _, _ in DATASETS:
    for model in frozen_rows(config.V2_ROWS[short], recalibrate):
        missing += [name for name in (f"{S}_knn_{short}_{model}", f"{S}_test_knn_{short}_{model}", f"{S}_test_lp_{short}_{model}")
                    if name not in by_name]
    for start in ("dae", "ae", "scratch"):
        missing += [f"{S}_test_ft_{short}_{start}_{fraction}" for fraction in config.V2_CELLS[short].get(start, [])
                    if f"{S}_test_ft_{short}_{start}_{fraction}" not in by_name]
missing += [name for name in (f"{S}_test_retrieval",) if name not in by_name]
if variant_letter and not batch_record:
    missing.append(f"v2_pilot_batch/bc_{variant_letter}_dae_b*")
print(f"missing results or decisions ({len(missing)}): " + (", ".join(missing) if missing else "none"))

# =============================================================================
# SECTION 19: Test discipline (plan 5.10, 10)
# What: for the headline set (and the sm set when it is the second set): the
#       freeze file must exist; the SHA-256 of the set's decision file must
#       equal decision_sha256 in it; at least one test result of the set must
#       exist; every test result (groups v2_test_*, run names starting with
#       the set) must have started after frozen_at. Prints
#       "TEST DISCIPLINE: OK", or each problem and then exits with code 1.
# Why:  the single test read happens after the freeze and on the decisions
#       that were frozen; the tables state it. It runs after every file is
#       written, so a failing check never leaves the assets half written.
# =============================================================================
problems = []
for set_name in [S] + (["sm"] if second_set == "sm" else []):
    freeze_path = os.path.join(decisions_dir, f"{set_name}_freeze.json")
    tests = [record for (group, run_name), record in records.items() if group.startswith("v2_test_") and run_name.startswith(f"{set_name}_")]
    if not os.path.exists(freeze_path):
        problems.append(f"{set_name}: no freeze file {freeze_path}")
        continue
    freeze = json.load(open(freeze_path))
    set_decision_path = os.path.join(decisions_dir, f"{set_name}.json")
    digest = hashlib.sha256(open(set_decision_path, "rb").read()).hexdigest() if os.path.exists(set_decision_path) else None
    if digest != freeze["decision_sha256"]:
        problems.append(f"{set_name}: the decision file {set_decision_path} changed after the freeze (SHA-256 {digest}, frozen {freeze['decision_sha256']})")
    if not tests:
        problems.append(f"{set_name}: no test result yet")
    frozen_at = datetime.datetime.strptime(freeze["frozen_at"], "%Y-%m-%d %H:%M:%S")
    for started, run_name in sorted((record["started_at"], record["run_name"]) for record in tests):
        if datetime.datetime.strptime(started, "%Y-%m-%d %H:%M:%S") <= frozen_at:
            problems.append(f"{set_name}: {run_name} started at {started}, not after the freeze at {freeze['frozen_at']}")
if problems:
    print("TEST DISCIPLINE: PROBLEMS")
    for problem in problems:
        print("  " + problem)
    sys.exit(1)
print("TEST DISCIPLINE: OK")
