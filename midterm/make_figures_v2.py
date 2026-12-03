"""Draw the second version's report figures from the results and decision files.

    python make_figures_v2.py [--set r18] [--results results] [--out report/assets_v2]

Writes six figures into report/assets_v2/ (plan 10): fig_recon_vs_knn.pdf (the
required plot), fig_label_efficiency.pdf, fig_retrieval.pdf, fig_robustness.pdf,
fig_bn_curves.pdf (the batch-norm experiment) and fig_curves.pdf (hold-out and
clean-training curves of the T3 pairs). It started as a copy of
make_figures.py and keeps its style. Every figure is written in every run: a
panel whose results do not exist yet says "no results yet", so the report
always compiles. Every series is told apart by marker shape and line style as
well as by colour, so the figures read in grey print.
"""

# =============================================================================
# SECTION 1: Imports, arguments, style and what exists
# What: reads the arguments; loads the results files (keyed by group and run
#       name, and by run name for the v2 groups) and the decision files from
#       the folder v2_decisions beside the results folder; sets v1's plot
#       style: white surface, near-black text, recessive hairline grid, the
#       three categorical hues of v1 (checked there with the dataviz palette
#       validator) plus neutral greys for the untrained encoder.
# Why:  one style makes the figures of both versions read as one set. No new
#       hue is added, so v1's validation still holds; a fourth or fifth series
#       is carried by marker and line style. Saving with CreationDate=None
#       makes a regenerated file identical.
# =============================================================================
import argparse
import json
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.ticker import MaxNLocator
import pandas as pd

import config
from helpers.load_results import load_results

parser = argparse.ArgumentParser(description="Draw the figures of the second report.")
parser.add_argument("--set", default="r18", choices=sorted(config.V2_SETS), help="the headline set")
parser.add_argument("--results", default="results", help="folder of the results files (smoke: smoke_outputs/results)")
parser.add_argument("--out", default=os.path.join("report", "assets_v2"), help="folder the .pdf files are written to")
args = parser.parse_args()

S = args.set
records = {(r["group"], r["run_name"]): r for r in load_results(args.results)}
by_name = {run_name: record for (group, run_name), record in records.items() if group.startswith("v2_")}
decisions_dir = os.path.join(os.path.dirname(os.path.abspath(args.results)), "v2_decisions")
decision_path = os.path.join(decisions_dir, f"{S}.json")
decisions = json.load(open(decision_path)) if os.path.exists(decision_path) else {}
pilots_path = os.path.join(decisions_dir, "pilots.json")
pilots = json.load(open(pilots_path)) if os.path.exists(pilots_path) else {}
recalibrate = config.V2_SETS[S]["BN_RECALIBRATE"]
headline = config.KNN_HEADLINE_WEIGHTING
os.makedirs(args.out, exist_ok=True)

INK, SECONDARY, MUTED, GRID, AXIS = "#0b0b0b", "#52514e", "#898781", "#e1e0d9", "#c3c2b7"
BLUE, ORANGE, AQUA = "#2a78d6", "#eb6834", "#1baf7a"
FIGURE_WIDTH = 6.7  # inches: the text width of an A4 page with 2 cm margins
SAVE_OPTIONS = {"metadata": {"CreationDate": None}, "dpi": 300, "bbox_inches": "tight"}
plt.rcParams.update({
    "font.size": 8, "axes.labelsize": 8, "xtick.labelsize": 7, "ytick.labelsize": 7, "legend.fontsize": 7,
    "text.color": INK, "axes.labelcolor": INK, "xtick.color": SECONDARY, "ytick.color": SECONDARY,
    "axes.edgecolor": AXIS, "axes.linewidth": 0.8, "axes.spines.top": False, "axes.spines.right": False,
    "axes.grid": True, "axes.grid.axis": "y", "grid.color": GRID, "grid.linewidth": 0.6, "grid.linestyle": "-",
    "axes.axisbelow": True, "figure.facecolor": "white", "axes.facecolor": "white",
    "legend.frameon": False, "pdf.fonttype": 42,
})
written = []

# =============================================================================
# SECTION 2: Reconstruction against representation (fig_recon_vs_knn.pdf)
# What: one point per proxy-length pretraining run of the set: the search
#       trials, every rate of the two brackets and the four alternatives.
#       x: final-epoch hold-out clean-input MSE; y: final-epoch hold-out k-NN
#       top-1 (the final-epoch pair is kept, plan 5.5). Family = colour and
#       marker (as in v1); stage = fill: search filled, bracket hollow,
#       alternative hollow with a dark edge and a centre dot. The selected DAE trial is
#       circled. The title prints the Spearman correlation over the search
#       trials and over all points (ranks with pandas, numpy's correlation).
# Why:  the required plot (plan 5.9): does better reconstruction mean a
#       better representation? Diverged runs have no numbers and are left out.
# =============================================================================
family_style = {  # family: (label, colour, marker)
    "none": ("none (plain AE)", SECONDARY, "o"),
    "gaussian": ("Gaussian", ORANGE, "^"),
    "mask4": ("mask, patch 4", BLUE, "D"),
    "mask8": ("mask, patch 8", BLUE, "P"),
}
search = decisions.get("search", {})
points = []  # (stage, family, mse, knn, run)
for trial in search.get("trials", []):
    summary = by_name.get(trial["run"], {}).get("summary", {})
    if not trial.get("diverged") and summary.get("val_clean_mse") is not None and summary.get("val_knn_top1") is not None:
        points.append(("search", trial["family"], summary["val_clean_mse"], summary["val_knn_top1"], trial["run"]))
for model in ("dae", "ae"):
    family = search.get(model, {}).get("family")
    for entry in by_name.get(f"{S}_bracket_{model}", {}).get("summary", {}).get("per_learning_rate", []):
        if not entry.get("diverged") and entry.get("val_clean_mse") is not None and entry.get("val_knn_top1") is not None:
            points.append(("bracket", family, entry["val_clean_mse"], entry["val_knn_top1"], f"{S}_bracket_{model}"))
    for alternative in ("aug", "batch"):
        summary = by_name.get(f"{S}_alt_{model}_{alternative}", {}).get("summary", {})
        if summary.get("val_clean_mse") is not None and summary.get("val_knn_top1") is not None:
            points.append(("alternative", family, summary["val_clean_mse"], summary["val_knn_top1"], f"{S}_alt_{model}_{alternative}"))
figure, axis = plt.subplots(figsize=(FIGURE_WIDTH * 0.62, 2.8))
axis.set_xlabel("Final-epoch hold-out clean-input MSE")
axis.set_ylabel(f"Final-epoch hold-out k-NN top-1 (%, {headline} vote)")
if not points:
    axis.text(0.5, 0.5, "no results yet", transform=axis.transAxes, ha="center", va="center", color=MUTED)
else:
    for family, (label, colour, marker) in family_style.items():
        for stage, face, edge in (("search", colour, "white"), ("bracket", "white", colour), ("alternative", "white", INK)):
            chosen = [p for p in points if p[0] == stage and p[1] == family]
            axis.scatter([p[2] for p in chosen], [p[3] for p in chosen], s=36, marker=marker, facecolors=face, edgecolors=edge,
                         linewidths=0.6 if stage == "search" else 1.1, label=label if stage == "search" else None, zorder=3)
    # The alternatives get a second cue besides their dark edge: a dot in the centre.
    alternatives = [p for p in points if p[0] == "alternative"]
    axis.scatter([p[2] for p in alternatives], [p[3] for p in alternatives], s=4, marker="o", color=INK, zorder=4)
    selected = [p for p in points if p[0] == "search" and p[4] == search.get("dae", {}).get("run")]
    axis.scatter([p[2] for p in selected], [p[3] for p in selected], s=150, marker="o", facecolors="none", edgecolors=INK,
                 linewidths=1.0, label="selected DAE trial", zorder=4)
    axis.scatter([], [], s=36, marker="o", facecolors="white", edgecolors=SECONDARY, linewidths=1.1, label="bracket (hollow)")
    axis.scatter([], [], s=36, marker="$\\odot$", color=INK, linewidths=0.4, label="alternative (hollow, dark edge, dot)")
    rho = {}
    for name, stages in (("search", ("search",)), ("all", ("search", "bracket", "alternative"))):
        chosen = [p for p in points if p[0] in stages]
        rho[name] = float("nan")
        if len(chosen) >= 3:
            rho[name] = np.corrcoef(pd.Series([p[2] for p in chosen], dtype="float64").rank(),
                                    pd.Series([p[3] for p in chosen], dtype="float64").rank())[0, 1]
    # A typeset minus sign (U+2212), as on the axes, not a hyphen.
    axis.set_title(f"Spearman $\\rho$: search trials {rho['search']:.2f}, all points {rho['all']:.2f}".replace("-", "−"),
                   loc="left", fontsize=8, color=INK)
    axis.legend(loc="upper left", bbox_to_anchor=(1.02, 1.0), handletextpad=0.3)
path = os.path.join(args.out, "fig_recon_vs_knn.pdf")
figure.savefig(path, **SAVE_OPTIONS)
plt.close(figure)
written.append(path)

# =============================================================================
# SECTION 3: Label efficiency (fig_label_efficiency.pdf)
# What: v1's figure on the set's test runs: two panels (Tiny-ImageNet,
#       CIFAR-100), test top-1 after fine-tuning against the label fraction
#       (log axis) for the DAE, the plain AE and from scratch. The line names
#       sit in a column to the right of the last points, spread so their
#       centres are at least 10 points apart, joined by thin leader lines.
# Why:  the label-efficiency plot of the assignment (plan 5.9).
# =============================================================================
series = (("dae", "DAE", BLUE, "o", "-"), ("ae", "Plain AE", ORANGE, "s", "--"), ("scratch", "Supervised", AQUA, "^", ":"))
fractions = (1, 10, 100)
LABEL_GAP_POINTS = 10  # distance between the centres of two end labels; the text is 7 points high
figure, axes = plt.subplots(1, 2, figsize=(FIGURE_WIDTH, 2.5))
ends_by_axis = []
for axis, (short, title) in zip(axes, (("tiny", "Tiny-ImageNet"), ("cifar", "CIFAR-100"))):
    axis.set_title(title, fontsize=8, color=INK)
    axis.set_xscale("log")
    axis.set_xticks(fractions)
    axis.set_xticklabels([f"{fraction}%" for fraction in fractions])
    axis.minorticks_off()
    axis.set_xlim(0.7, 1000)  # room inside the panel for the label column
    axis.set_xlabel("Labelled training images (fraction)")
    ends = []
    for start, label, colour, marker, line_style in series:
        values = [by_name.get(f"{S}_test_ft_{short}_{start}_{fraction}", {}).get("summary", {}).get("test_top1") for fraction in fractions]
        line_points = [(fraction, value) for fraction, value in zip(fractions, values) if value is not None]
        if not line_points:
            continue
        axis.plot([p[0] for p in line_points], [p[1] for p in line_points], color=colour, linestyle=line_style, linewidth=1.5,
                  marker=marker, markersize=5, markeredgecolor="white", markeredgewidth=0.6, label=label, zorder=3)
        ends.append([line_points[-1][1], line_points[-1][1], label, line_points[-1][0]])  # label position, true value, name, x
    if not ends:
        axis.text(0.5, 0.5, "no results yet", transform=axis.transAxes, ha="center", va="center", color=MUTED)
    ends_by_axis.append((axis, ends))
axes[0].set_ylabel("Test top-1 (%)")
handles, labels = axes[0].get_legend_handles_labels()
if handles:
    figure.legend(handles, labels, loc="lower center", bbox_to_anchor=(0.5, 1.0), ncol=3)
figure.tight_layout()

# --- End labels, placed after the layout is fixed (as in v1) ---------------------
for axis, ends in ends_by_axis:
    if not ends:
        continue
    low, high = axis.get_ylim()
    axis.set_ylim(low, high)  # the leader lines must not change the limits
    panel_height_points = axis.get_window_extent().height * 72 / figure.dpi
    gap = LABEL_GAP_POINTS / panel_height_points * (high - low)
    ends.sort()
    for i in range(1, len(ends)):
        ends[i][0] = max(ends[i][0], ends[i - 1][0] + gap)
    overflow = ends[-1][0] - (high - 0.5 * gap)
    if overflow > 0:
        for end in ends:
            end[0] -= overflow
    for label_y, value, label, x in ends:
        axis.plot([x * 1.15, 240], [value, label_y], color=MUTED, linewidth=0.6, zorder=2)
        axis.text(260, label_y, label, va="center", ha="left", color=INK, fontsize=7)
path = os.path.join(args.out, "fig_label_efficiency.pdf")
figure.savefig(path, **SAVE_OPTIONS)
plt.close(figure)
written.append(path)

# =============================================================================
# SECTION 4: Retrieval grid (fig_retrieval.pdf)
# What: v1's figure on the set's retrieval run: one row per query test image,
#       then its nearest pool images under the DAE, the plain AE and the
#       supervised encoder; a neighbour of the query's class gets a thick
#       black frame, any other a thin light-grey one. Images are read from the
#       dataset caches by the row numbers stored in the result.
# Why:  extra evidence: what each representation treats as similar.
# =============================================================================
retrieval = by_name.get(f"{S}_test_retrieval")
if retrieval is None:
    figure = plt.figure(figsize=(FIGURE_WIDTH, 1.0))
    figure.text(0.5, 0.5, "retrieval grid: no results yet", ha="center", va="center", color=MUTED)
else:
    summary, cfg = retrieval["summary"], retrieval["config"]
    data_dir = os.path.join(cfg["DATA_DIR"], cfg["DATASET"])
    train_images = np.load(os.path.join(data_dir, "train_images.npy"), mmap_mode="r")
    test_images = np.load(os.path.join(data_dir, "test_images.npy"), mmap_mode="r")
    encoder_names = list(summary["encoders"])
    num_queries = len(summary["query_index"])
    num_neighbors = len(summary["encoders"][encoder_names[0]]["neighbor_index"][0])
    # --- Layout: columns of images with a gap between the groups ---------------
    columns = 1 + len(encoder_names) * num_neighbors
    gaps = len(encoder_names)
    margin = 0.08  # inches left and right, so no frame is cut at the edge
    cell = (FIGURE_WIDTH - 2 * margin) / (columns + 0.5 * gaps)  # inches per image, a gap is half an image
    height = cell * num_queries + 0.25
    group_starts = [0.0] + [1 + 0.5 * (group + 1) + group * num_neighbors for group in range(len(encoder_names))]
    figure = plt.figure(figsize=(FIGURE_WIDTH, height))
    for row in range(num_queries):
        bottom = (height - 0.25 - (row + 1) * cell) / height
        tiles = [(group_starts[0], test_images[summary["query_index"][row]], None)]
        for group, name in enumerate(encoder_names):
            neighbors = summary["encoders"][name]
            for j in range(num_neighbors):
                match = neighbors["neighbor_label"][row][j] == summary["query_label"][row]
                tiles.append((group_starts[group + 1] + j, train_images[neighbors["neighbor_index"][row][j]], match))
        for column, image, match in tiles:
            axis = figure.add_axes([(margin + column * cell) / FIGURE_WIDTH, bottom, 0.92 * cell / FIGURE_WIDTH, 0.92 * cell / height])
            axis.imshow(np.asarray(image), interpolation="nearest")
            axis.set_xticks([])
            axis.set_yticks([])
            axis.grid(False)
            frame_colour, frame_width = (INK, 0.8) if match is None else ((INK, 2.2) if match else (AXIS, 0.6))
            for spine in axis.spines.values():
                spine.set_visible(True)
                spine.set_color(frame_colour)
                spine.set_linewidth(frame_width)
    top = (height - 0.2) / height
    figure.text((margin + 0.46 * cell) / FIGURE_WIDTH, top, "Query", ha="center", va="bottom", fontsize=8)
    for group, name in enumerate(encoder_names):
        centre = (margin + (group_starts[group + 1] + 0.46 * num_neighbors) * cell) / FIGURE_WIDTH
        figure.text(centre, top, f"{name}: {num_neighbors} nearest pool images", ha="center", va="bottom", fontsize=8)
path = os.path.join(args.out, "fig_retrieval.pdf")
figure.savefig(path, **{**SAVE_OPTIONS, "bbox_inches": None})
plt.close(figure)
written.append(path)

# =============================================================================
# SECTION 5: Robustness (fig_robustness.pdf)
# What: v1's figure on the set's robustness runs: one small panel per
#       condition family (the seen control first), the probe's relative top-1
#       (corrupted / clean) against the three severities, one line per frozen
#       row. The two untrained lines are neutral greys told apart by marker
#       and line style. Without results: one "no results yet" panel.
# Why:  the bonus question: does denoising make the representation robust in
#       general, or only to the noise it was trained on?
# =============================================================================
robust_series = [("random", "Untrained, re-estimated" if recalibrate else "Untrained", SECONDARY, "D", "-."),
                 ("random_raw", "Untrained, default statistics", MUTED, "v", (0, (1, 1))),
                 ("ae", "Plain AE", ORANGE, "s", "--"), ("dae", "DAE", BLUE, "o", "-"), ("sup", "Supervised", AQUA, "^", ":")]
robust = {model: by_name[f"{S}_test_robust_{model}"]["summary"] for model, _, _, _, _ in robust_series if f"{S}_test_robust_{model}" in by_name}
if robust:
    reference = next(iter(robust.values()))["conditions"]
    panels = []  # (kind, family) in the order of the conditions
    for condition in reference:
        if (condition["kind"], condition["family"]) not in panels:
            panels.append((condition["kind"], condition["family"]))
    panel_titles = {"gaussian_blur": "Gaussian blur ($\\sigma$)", "contrast": "contrast (factor)",
                    "jpeg": "JPEG (quality)", "pixelate": "pixelate (side, px)"}
    figure, axes = plt.subplots(1, len(panels), figsize=(FIGURE_WIDTH, 1.9), sharey=True)
    for axis, (kind, family) in zip(np.atleast_1d(axes), panels):
        severities = [c["severity"] for c in reference if (c["kind"], c["family"]) == (kind, family)]
        axis.set_title(f"seen: {family.replace('_', '-')} (strength)" if kind == "seen" else panel_titles.get(family, family),
                       fontsize=7, color=INK)
        axis.set_xticks(range(1, len(severities) + 1))
        axis.set_xticklabels([f"{severity:.2g}" if kind == "seen" else f"{severity:g}" for severity in severities])
        axis.set_xlim(0.7, len(severities) + 0.3)
        for model, label, colour, marker, line_style in robust_series:
            if model not in robust:
                continue
            values = [c["relative_top1"] for c in robust[model]["conditions"] if (c["kind"], c["family"]) == (kind, family)]
            line_points = [(i + 1, v) for i, v in enumerate(values) if v is not None]
            axis.plot([p[0] for p in line_points], [p[1] for p in line_points], color=colour, linestyle=line_style, linewidth=1.5,
                      marker=marker, markersize=4.5, markeredgecolor="white", markeredgewidth=0.5, label=label, zorder=3)
    first_axis = np.atleast_1d(axes)[0]
    first_axis.set_ylabel("Relative top-1\n(corrupted / clean)")
    handles, labels = first_axis.get_legend_handles_labels()
    figure.legend(handles, labels, loc="lower center", bbox_to_anchor=(0.5, 1.0), ncol=len(handles))
    figure.tight_layout()
else:
    figure = plt.figure(figsize=(FIGURE_WIDTH, 1.0))
    figure.text(0.5, 0.5, "robustness: no results yet", ha="center", va="center", color=MUTED)
path = os.path.join(args.out, "fig_robustness.pdf")
figure.savefig(path, **SAVE_OPTIONS)
plt.close(figure)
written.append(path)

# =============================================================================
# SECTION 6: The batch-norm experiment (fig_bn_curves.pdf)
# What: one panel: the hold-out top-1 against epoch of the four supervised
#       arms of v2_pilot_bn, each at the learning rate pilots.json says it
#       selected. Colour = encoder (orange without batch-norm, blue with),
#       line style and marker = optimiser (SGD solid with circles, Adam dashed
#       with squares). Thin dotted lines mark BN_TARGETS.
# Why:  the curves behind tab_bn: does batch-norm reach the same accuracy in
#       fewer epochs (plan 5.7)? Four series of one measure share one axis.
# =============================================================================
bn_experiment = pilots.get("bn_experiment", {})
figure, axis = plt.subplots(figsize=(FIGURE_WIDTH * 0.55, 2.4))
drawn = 0
for encoder, encoder_label, colour in (("small", "without batch-norm", ORANGE), ("small_bn", "with batch-norm", BLUE)):
    for optimizer, optimizer_label, line_style, marker in (("sgd", "SGD", "-", "o"), ("adam", "Adam", "--", "s")):
        run_name = f"bn_sup_{encoder}_{optimizer}"
        record = records.get(("v2_pilot_bn", run_name))
        rate = bn_experiment.get(run_name, {}).get("selected_learning_rate")
        if record is None or rate is None:
            continue
        rows = [row for row in record["history"] if row.get("learning_rate", rate) == rate and row.get("val_top1") is not None]
        axis.plot([row["epoch"] for row in rows], [row["val_top1"] for row in rows], color=colour, linestyle=line_style, linewidth=1.5,
                  marker=marker, markersize=4, markeredgecolor="white", markeredgewidth=0.5,
                  label=f"{encoder_label}, {optimizer_label}", zorder=3)
        drawn += 1
if drawn:
    for target in config.BN_TARGETS:
        axis.axhline(target, color=MUTED, linewidth=0.6, linestyle=":", zorder=1)
    axis.legend(loc="lower right")
else:
    axis.text(0.5, 0.5, "no results yet", transform=axis.transAxes, ha="center", va="center", color=MUTED)
axis.set_xlabel("Epoch")
axis.xaxis.set_major_locator(MaxNLocator(integer=True))
axis.set_ylabel("Hold-out top-1 (%)")
path = os.path.join(args.out, "fig_bn_curves.pdf")
figure.savefig(path, **SAVE_OPTIONS)
plt.close(figure)
written.append(path)

# =============================================================================
# SECTION 7: Training curves of the T3 pairs (fig_curves.pdf)
# What: six panels: the plain AE and the DAE (hold-out k-NN per epoch), the
#       three 100% Tiny-ImageNet cells and the DAE's 1% cell (hold-out and
#       clean-training top-1 per validation). In each panel the shorter and
#       the longer run of the model's last T3 pair are overlaid: colour = run
#       (orange shorter, blue longer), line style = measure (solid hold-out,
#       dashed clean training). A run that tried several learning rates shows
#       the rows of its selected one.
# Why:  T2 and T3 in pictures (plan 10): where the curve ends, and what the
#       longer run added. Accuracy and k-NN share the percent scale; each
#       panel has one y-axis.
# =============================================================================
panels = [("Plain AE (k-NN)", decisions.get("pretrain_models", {}).get("ae", {}), "val_knn_top1", None),
          ("DAE (k-NN)", decisions.get("pretrain_models", {}).get("dae", {}), "val_knn_top1", None)]
ft_models = decisions.get("ft_models_tiny", {})
for cell, title in (("dae_100", "DAE start, 100%"), ("ae_100", "Plain AE start, 100%"), ("scratch_100", "From scratch, 100%"),
                    ("dae_1", "DAE start, 1%")):
    panels.append((title, ft_models.get(cell, {}), "val_top1", "train_eval_top1"))
figure, axes = plt.subplots(2, 3, figsize=(FIGURE_WIDTH, 3.8))
for axis, (title, model, holdout_key, train_key) in zip(axes.flat, panels):
    axis.set_title(title, fontsize=8, color=INK)
    pair = model.get("T3", {}).get("pair") or ([model["run"]] if model.get("run") else [])
    drawn = 0
    for run_name, run_label, colour, marker in zip(pair, ("shorter run", "longer run"), (ORANGE, BLUE), ("o", "s")):
        record = by_name.get(run_name)
        if record is None:
            continue
        rate = record["summary"].get("selected_learning_rate")
        rows = [row for row in record["history"] if rate is None or row.get("learning_rate", rate) == rate]
        for key, line_style, measure in ((holdout_key, "-", "hold-out"), (train_key, "--", "clean training")):
            if key is None:
                continue
            values = [(row["epoch"], row[key]) for row in rows if row.get(key) is not None]
            if values:
                axis.plot([v[0] for v in values], [v[1] for v in values], color=colour, linestyle=line_style, linewidth=1.3,
                          marker=marker, markersize=3, markeredgecolor="white", markeredgewidth=0.4,
                          label=f"{run_label}, {measure}", zorder=3)
                drawn += 1
    if not drawn:
        axis.text(0.5, 0.5, "no results yet", transform=axis.transAxes, ha="center", va="center", color=MUTED)
        axis.set_xticks([])
        axis.set_yticks([])
    else:
        axis.xaxis.set_major_locator(MaxNLocator(integer=True))
    axis.set_xlabel("Epoch")
for axis in axes[:, 0]:
    axis.set_ylabel("Top-1 (%)")
handles, labels = [], []
for axis in axes.flat:
    for handle, label in zip(*axis.get_legend_handles_labels()):
        if label not in labels:
            handles.append(handle)
            labels.append(label)
if handles:
    figure.legend(handles, labels, loc="lower center", bbox_to_anchor=(0.5, 1.0), ncol=4)
figure.tight_layout()
path = os.path.join(args.out, "fig_curves.pdf")
figure.savefig(path, **SAVE_OPTIONS)
plt.close(figure)
written.append(path)

# =============================================================================
# SECTION 8: Report what was written
# What: the list of figure files.
# Why:  run_smoke.py and the person running the script see at once what was
#       (re)generated.
# =============================================================================
print(f"make_figures_v2.py wrote {len(written)} files:")
for path in written:
    print("  " + path)
