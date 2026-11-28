"""Draw the report's figures from the results files.

    python make_figures.py [--results results] [--out report/assets]

Writes fig_recon_vs_knn.pdf (the required plot of A2c), fig_label_efficiency.pdf
(the required plot of A4a), fig_retrieval.pdf (extra evidence, A5d) and, once
robustness results exist, fig_robustness.pdf (the bonus). The first three are
written even when their results do not exist yet, with a "no results yet" note
in the empty panel, so the report always compiles; the report includes the
robustness figure only if the file exists. The figures are made for a
printed report: every series is told apart by marker shape and line style as
well as by colour, so they still read in grey print.
"""

# =============================================================================
# SECTION 1: Imports, arguments, style and the results that exist
# What: reads --results and --out; loads the results files and
#       selection.json; sets one plot style for all figures: white surface,
#       near-black text, recessive hairline grid, three categorical hues
#       (checked with the dataviz palette validator: all pairs pass the
#       colour-vision checks) plus a neutral grey for the plain-AE reference.
# Why:  one style makes the figures read as one set. The three hues have
#       similar lightness, so in grey print the marker shapes and line styles
#       carry the identity; the colour is a second channel, never the only one.
#       Saving with CreationDate=None makes a regenerated file identical.
# =============================================================================
import argparse
import json
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

import config
from helpers.load_results import load_results

parser = argparse.ArgumentParser(description="Draw the figures of the report.")
parser.add_argument("--results", default="results", help="folder of the results files (smoke: smoke_outputs/results)")
parser.add_argument("--out", default=os.path.join("report", "assets"), help="folder the .pdf files are written to")
args = parser.parse_args()

records = {(r["group"], r["run_name"]): r for r in load_results(args.results)}
selection_path = os.path.join(args.results, "selection.json")
selection = json.load(open(selection_path)) if os.path.exists(selection_path) else None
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
# What: two panels, one point per tuning trial, validation k-NN top-1
#       (headline vote, final epoch) on the y-axis. Left x-axis: clean-input
#       validation MSE (comparable across trials). Right x-axis: each trial's
#       own denoising validation loss (what it optimised; not comparable
#       across corruption types). Colour = corruption type, marker = family;
#       the selected trial is circled; each panel prints its Spearman
#       correlation (ranks with pandas, then numpy's correlation), with a
#       real minus sign as on the axes.
# Why:  the required plot of A2c: does better reconstruction mean a better
#       representation? Diverged trials have no numbers and are left out.
# =============================================================================
family_style = {  # family: (label, colour, marker)
    "none": ("none (plain AE)", SECONDARY, "o"),
    "gaussian": ("Gaussian", ORANGE, "^"),
    "mask1": ("mask, patch 1", BLUE, "s"),
    "mask4": ("mask, patch 4", BLUE, "D"),
    "mask8": ("mask, patch 8", BLUE, "P"),
    "saltpepper": ("salt-and-pepper", AQUA, "v"),
}
trials = [t for t in selection["trials"] if not t["diverged"]] if selection else []
figure, axes = plt.subplots(1, 2, figsize=(FIGURE_WIDTH, 2.7), sharey=True)
for axis, key, x_label in ((axes[0], "val_clean_mse", "Clean-input validation MSE"),
                           (axes[1], "val_loss", "Own denoising validation loss (not comparable across types)")):
    axis.set_xlabel(x_label)
    if not trials:
        axis.text(0.5, 0.5, "no results yet", transform=axis.transAxes, ha="center", va="center", color=MUTED)
        continue
    for family, (label, colour, marker) in family_style.items():
        points = [t for t in trials if t["family"] == family]
        axis.scatter([t[key] for t in points], [t[f"val_knn_top1_{headline}"] for t in points], s=36, marker=marker,
                     color=colour, edgecolors="white", linewidths=0.6, label=label, zorder=3)
    chosen = [t for t in trials if t["run_name"] == selection["selected_run"]]
    axis.scatter([t[key] for t in chosen], [t[f"val_knn_top1_{headline}"] for t in chosen], s=150, marker="o",
                 facecolors="none", edgecolors=INK, linewidths=1.0, label="selected trial", zorder=4)
    rho = float("nan")
    if len(trials) >= 3:
        rho = np.corrcoef(pd.Series([t[key] for t in trials], dtype="float64").rank(),
                          pd.Series([t[f"val_knn_top1_{headline}"] for t in trials], dtype="float64").rank())[0, 1]
    # A typeset minus sign (U+2212), as on the axes, not a hyphen.
    axis.set_title(f"Spearman $\\rho$ = {rho:.2f}".replace("-", "\u2212"), loc="left", fontsize=8, color=INK)
axes[0].set_ylabel(f"Validation k-NN top-1 (%, {headline} vote)")
handles, labels = axes[0].get_legend_handles_labels()
if handles:
    figure.legend(handles, labels, loc="lower center", bbox_to_anchor=(0.5, 1.0), ncol=7, handletextpad=0.3, columnspacing=1.0)
path = os.path.join(args.out, "fig_recon_vs_knn.pdf")
figure.savefig(path, **SAVE_OPTIONS)
plt.close(figure)
written.append(path)

# =============================================================================
# SECTION 3: Label efficiency (fig_label_efficiency.pdf)
# What: two panels (Tiny-ImageNet, CIFAR-100): test top-1 after fine-tuning
#       against the label fraction (1%, 10%, 100%, log axis) for the DAE, the
#       plain AE and the supervised baseline (from scratch). Each line has its
#       own colour, marker and line style. Its name is written in a column to
#       the right of the last point, joined to it by a thin leader line; the
#       names are spread so that their centres are at least 10 points apart
#       on the page, and kept inside the panel.
# Why:  the required plot of A4a: how much does pretraining help when labels
#       are scarce? The end values can be equal or very close, so the names
#       cannot simply sit at their values: spacing them in page units (after
#       the layout is fixed) keeps them readable whatever the numbers are.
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
        values = [records.get(("finetune", f"ft_{short}_{start}_{fraction}"), {}).get("summary", {}).get("test_top1") for fraction in fractions]
        points = [(fraction, value) for fraction, value in zip(fractions, values) if value is not None]
        if not points:
            continue
        axis.plot([p[0] for p in points], [p[1] for p in points], color=colour, linestyle=line_style, linewidth=1.5,
                  marker=marker, markersize=5, markeredgecolor="white", markeredgewidth=0.6, label=label, zorder=3)
        ends.append([points[-1][1], points[-1][1], label, points[-1][0]])  # label position, true value, name, x
    if not ends:
        axis.text(0.5, 0.5, "no results yet", transform=axis.transAxes, ha="center", va="center", color=MUTED)
    ends_by_axis.append((axis, ends))
axes[0].set_ylabel("Test top-1 (%)")
handles, labels = axes[0].get_legend_handles_labels()
if handles:
    figure.legend(handles, labels, loc="lower center", bbox_to_anchor=(0.5, 1.0), ncol=3)
figure.tight_layout()

# --- End labels, placed after the layout is fixed --------------------------------
# What: converts the minimum gap from points to data units with the panel's
#       final height; sorts the labels by value; pushes each one up until it
#       is far enough from the one below; if the top label then leaves the
#       panel, moves all of them down by the overflow; draws a leader line
#       from each line's last point to its label.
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
# What: one row per query test image: the query, then its nearest pool
#       images under the DAE, the plain AE and the supervised encoder. A
#       neighbour of the query's class gets a thick black frame, any other a
#       thin light-grey one. Images are read from the dataset caches by the
#       row numbers stored in the retrieval results.
# Why:  extra evidence (A5d): what each representation treats as similar.
#       The frames differ in lightness and width, so they read in grey print.
# =============================================================================
retrieval = records.get(("retrieval", "retrieval_tiny"))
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
        tiles = [(group_starts[0], test_images[summary["query_index"][row]], None, None)]
        for group, name in enumerate(encoder_names):
            neighbors = summary["encoders"][name]
            for j in range(num_neighbors):
                match = neighbors["neighbor_label"][row][j] == summary["query_label"][row]
                tiles.append((group_starts[group + 1] + j, train_images[neighbors["neighbor_index"][row][j]], match, name))
        for column, image, match, name in tiles:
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
# SECTION 5: Robustness (fig_robustness.pdf, written only when results exist)
# What: five small panels side by side: the seen control (the DAE's own
#       training corruption) and the four unseen families. Each shows the
#       linear probe's relative top-1 (corrupted / clean) against the three
#       severities, one line per encoder. Colour, marker and line style follow
#       the encoder (DAE blue, plain AE orange, supervised aqua, random init
#       neutral grey), as in the label-efficiency figure; one legend above.
#       The seen panel's tick labels are rounded to two significant digits.
# Why:  the bonus question: does denoising make the representation robust in
#       general, or only to the noise it was trained on? Five panels of three
#       points are too small for end labels, so the legend and the distinct
#       markers and line styles carry the identity.
# =============================================================================
robust_series = (("random", "Random init", SECONDARY, "D", "-."), ("ae", "Plain AE", ORANGE, "s", "--"),
                 ("dae", "DAE", BLUE, "o", "-"), ("sup", "Supervised", AQUA, "^", ":"))
robust = {model: records[("robustness", f"robust_{model}")]["summary"]
          for model, _, _, _, _ in robust_series if ("robustness", f"robust_{model}") in records}
if robust:
    reference = next(iter(robust.values()))["conditions"]
    panels = []  # (kind, family) in the order of the conditions
    for condition in reference:
        if (condition["kind"], condition["family"]) not in panels:
            panels.append((condition["kind"], condition["family"]))
    panel_titles = {"gaussian_blur": "Gaussian blur ($\\sigma$)", "contrast": "contrast (factor)",
                    "jpeg": "JPEG (quality)", "pixelate": "pixelate (side, px)"}
    figure, axes = plt.subplots(1, len(panels), figsize=(FIGURE_WIDTH, 1.9), sharey=True)
    for axis, (kind, family) in zip(axes, panels):
        severities = [c["severity"] for c in reference if (c["kind"], c["family"]) == (kind, family)]
        axis.set_title(f"seen: {family.replace('_', '-')} (strength)" if kind == "seen" else panel_titles.get(family, family),
                       fontsize=7, color=INK)
        axis.set_xticks(range(1, len(severities) + 1))
        # The seen strengths are multiples of the selected strength (e.g. 0.204);
        # two significant digits keep the tick labels short enough not to touch.
        axis.set_xticklabels([f"{severity:.2g}" if kind == "seen" else f"{severity:g}" for severity in severities])
        axis.set_xlim(0.7, len(severities) + 0.3)
        for model, label, colour, marker, line_style in robust_series:
            if model not in robust:
                continue
            values = [c["relative_top1"] for c in robust[model]["conditions"] if (c["kind"], c["family"]) == (kind, family)]
            points = [(i + 1, v) for i, v in enumerate(values) if v is not None]
            axis.plot([p[0] for p in points], [p[1] for p in points], color=colour, linestyle=line_style, linewidth=1.5,
                      marker=marker, markersize=4.5, markeredgecolor="white", markeredgewidth=0.5, label=label, zorder=3)
    axes[0].set_ylabel("Relative top-1\n(corrupted / clean)")
    handles, labels = axes[0].get_legend_handles_labels()
    figure.legend(handles, labels, loc="lower center", bbox_to_anchor=(0.5, 1.0), ncol=4)
    figure.tight_layout()
    path = os.path.join(args.out, "fig_robustness.pdf")
    figure.savefig(path, **SAVE_OPTIONS)
    plt.close(figure)
    written.append(path)

# =============================================================================
# SECTION 6: Report what was written
# What: the list of figure files.
# Why:  run_smoke.py and the person running the script can see at once what
#       was (re)generated.
# =============================================================================
print(f"make_figures.py wrote {len(written)} files:")
for path in written:
    print("  " + path)
