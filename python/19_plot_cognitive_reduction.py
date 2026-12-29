"""Generate cognitive reduction figures from script 18 tables only."""
import argparse
import importlib
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator
import numpy as np
import pandas as pd

style = importlib.import_module("17_plot_linear_algorithms")
G = style.COLOURS["Cognitive"]
INK = style.INK
LIGHT = G+"33"
NAMES = ["Original", "Minimum MAE", "Reduced"]
LABELS = ["Shopping performance", "Mental demand rating", "Time between grabs",
          "Number of list rechecks", "Time rechecking the list", "Time to locate a product",
          "Focus on other objects", "Head rotation", "Reach duration", "Reach path ratio",
          "Age group", "TMT-B completion time"]


def performance(folder, out, selected):
    grid = pd.read_csv(folder/"regularisation_results.csv").query("outer_excluded == 'all'")
    limits = pd.read_csv(folder/"selection_thresholds.csv")
    limit = limits.query("outer_excluded == 'all' and model == 'Reduced'").limit.item()
    best = grid.loc[grid.groupby("size").mae.idxmin()]
    fig, axes = plt.subplots(1, 2, figsize=(176/25.4, 78/25.4), squeeze=False)
    for ax in axes.flat:
        ax.grid(axis="y", color="#dfe6ed", lw=.6)
        ax.tick_params(length=0, pad=3)
        ax.set_axisbelow(True)
    fig.subplots_adjust(left=.105, right=.985, bottom=.19, top=.78, wspace=.34)
    for ax, field, title in zip(axes.flat, ["mae", "r2"], ["(a) MAE (difficulty levels)", "(b) R²"]):
        ax.scatter(grid["size"], grid[field], s=10, color=G, alpha=.19, linewidth=0)
        ax.scatter(best["size"], best[field], s=22, color=G, label="Lowest MAE at each size")
        for model, marker, fill, size in [("Minimum MAE", "o", "none", 95), ("Reduced", "D", INK, 32)]:
            row = selected.loc[model]
            ax.scatter(row["size"], row[field], marker=marker, s=size, facecolor=fill,
                       edgecolor=INK, label=model, zorder=5)
        ax.set_ylabel(title)
        ax.set_xticks(sorted(grid["size"].unique()))
        ax.set_xlabel("Number of predictors")
        line = limit if field == "mae" else selected.loc["Original", "r2"]
        if field == "mae":
            ax.axhspan(ax.get_ylim()[0], line, color=G, alpha=.09)
        ax.axhline(line, ls="--", lw=.9, color=INK)
        ax.set_title("One-SE limit (dashed)" if field == "mae" else "Original R² (dashed)",
                     fontsize=8.5)
    fig.legend(*axes[0, 0].get_legend_handles_labels(), loc="upper center", ncol=3, frameon=False)
    style.save(fig, out/"01_performance_by_predictor_count.pdf")


def paths(folder, out, selected, labels):
    paths = pd.read_csv(folder/"coefficient_paths.csv")
    reduced = selected.loc["Reduced"]
    keep = str(reduced.predictors).split("|")
    fig, axes = style.layout(3, 1, 165)
    fig.subplots_adjust(left=.13, right=.97, top=.89, bottom=.09, hspace=.51)
    for letter, ax, (ratio, group) in zip("abc", axes.flat, paths.groupby("l1_ratio")):
        ax.axhline(0, color=INK, linewidth=.6)
        for predictor, series in group.groupby("predictor"):
            series = series.sort_values("alpha")
            active = predictor in keep
            j = keep.index(predictor) if active else 0
            ax.semilogx(series.alpha, series.standardised_coefficient,
                        color=[G, "#00664b", "#00513c"][j%3] if active else "#a5b1b8",
                        ls=["-", "--", "-.", ":"][j%4] if active else "-",
                        lw=1.6 if active else .85, zorder=3 if active else 1,
                        label=labels[predictor] if active else None)
        if ratio == reduced.l1_ratio:
            ax.axvline(reduced.alpha, color=INK, ls="--", lw=1)
        ax.set_title(f"({letter}) L1 ratio = {ratio:g}", color=G, weight="bold")
    axes[-1, 0].set_xlabel("Regularisation strength (α)")
    fig.supylabel("Standardised coefficient", fontsize=9, x=.015)
    fig.legend(*axes[0, 0].get_legend_handles_labels(), ncol=2, loc="upper center", frameon=False)
    style.save(fig, out/"02_coefficient_paths.pdf")


def frequency(folder, out, labels):
    f = pd.read_csv(folder/"predictor_stability.csv")
    fig, axes = style.layout(1, 1, 125)
    fig.subplots_adjust(left=.325, right=.94, bottom=.1, top=.91)
    ax = axes.item()
    ax.grid(False)
    ax.grid(axis="x", color="#dfe6ed", lw=.6)
    y = np.arange(len(labels))
    for model, offset, fill in [("Original", -.19, LIGHT), ("Reduced", .19, G)]:
        sub = f[f.model == model].set_index("predictor").loc[list(labels)]
        bars = ax.barh(y+offset, 100*sub.fraction, .35, color=fill, edgecolor=G, lw=.7, label=model)
        ax.bar_label(bars, labels=sub.folds.astype(str), padding=3, fontsize=8)
    ax.set_yticks(y, labels.values())
    ax.invert_yaxis()
    ax.set_xlim(0, 100)
    ax.margins(y=.025)
    ax.set_xlabel("Selection frequency (%)")
    fig.legend(loc="upper center", frameon=False, ncol=2)
    style.save(fig, out/"03_predictor_selection_frequency.pdf")


def bars(folder, out):
    scores = pd.read_csv(folder/"scores.csv").set_index(["split", "model"])
    fig, axes = plt.subplots(2, 2, figsize=(176/25.4, 115/25.4))
    for ax in axes.flat:
        ax.grid(axis="y", color="#dfe6ed", lw=.6)
        ax.tick_params(length=0, pad=3)
        ax.set_axisbelow(True)
    fig.subplots_adjust(left=.115, right=.99, top=.89, bottom=.11, wspace=.32, hspace=.45)
    fields = ["mae", "r2", "accuracy_lt_0.25", "accuracy_lt_0.50"]
    titles = ["(a) MAE\n(difficulty levels)", "(b) R²", "(c) Sessions with\n|error| < 0.25 (%)",
              "(d) Sessions with\n|error| < 0.50 (%)"]
    for ax, field, title in zip(axes.flat, fields, titles):
        for split, offset, fill in [("Training", -.19, LIGHT), (style.CV, .19, G)]:
            ax.bar(np.arange(3)+offset, scores.loc[split, field].loc[NAMES], width=.36,
                   color=fill, edgecolor=G, label=split, lw=.7)
        ax.set_xticks(range(3), ["Original", "Minimum\nMAE", "Reduced"])
        ax.set_ylabel(title)
        ax.yaxis.set_major_locator(MaxNLocator(5))
        if field.startswith("accuracy"):
            ax.set_ylim(0, 100)
    fig.legend(*axes[0, 0].get_legend_handles_labels(), loc="upper center", ncol=2, frameon=False)
    style.save(fig, out/"04_model_performance.pdf")


def differences(folder, out):
    change = pd.read_csv(folder/"prediction_differences.csv").change
    data = pd.read_csv(folder/"predictions.csv").query("split == 'Cross-validation'")
    fig, (a, b) = plt.subplots(1, 2, figsize=(176/25.4, 85/25.4), width_ratios=[1, 2.2])
    fig.subplots_adjust(left=.13, right=.99, top=.86, bottom=.16, wspace=.52)
    for ax in (a, b):
        ax.set_axisbelow(True)
        ax.grid(axis="y", color="#dfe6ed", lw=.6)
        ax.tick_params(length=0)
    style.boxes(a, [change.values], G)
    a.set_xticks([0], ["Reduced − original"])
    a.axhline(0, ls="--", color=INK, lw=.9)
    a.set_ylabel("(a) Change in participant MAE\n(difficulty levels)")
    rng = np.random.default_rng(18)
    for model, offset, fill in [("Original", -.19, LIGHT), ("Reduced", .19, G)]:
        sub = data[data.model == model]
        for level in range(4):
            pred = sub[sub.difficulty_level == level].prediction.values
            pos = level+offset
            b.boxplot(pred, positions=[pos], widths=.32, showfliers=False, patch_artist=True,
                      manage_ticks=False, boxprops=dict(facecolor=fill, edgecolor=G),
                      medianprops=dict(color=INK, lw=1.5), whiskerprops=dict(color=G),
                      capprops=dict(color=G))
            b.scatter(pos+rng.uniform(-.13, .13, len(pred)), pred, color=INK, alpha=.45,
                      s=9, linewidths=0, zorder=3)
    b.plot([0, 3], [0, 3], color=INK, ls="--", lw=.9)
    b.set_xticks(range(4))
    b.set_xlabel("Assigned difficulty level")
    b.set_ylabel("(b) Predicted difficulty level")
    fig.legend(handles=[style.Patch(facecolor=c, edgecolor=G, label=m)
                        for c, m in [(LIGHT, "Original"), (G, "Reduced")]],
               ncol=2, loc="upper center", frameon=False)
    style.save(fig, out/"05_prediction_differences.pdf")


def run(folder):
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 8.5, "pdf.fonttype": 42,
                         "axes.titlesize": 10, "axes.labelsize": 9, "text.color": INK,
                         "xtick.color": INK, "ytick.color": INK, "axes.labelcolor": INK,
                         "axes.spines.top": False, "axes.spines.right": False,
                         "axes.edgecolor": "#8693a0", "axes.linewidth": .6})
    out = folder/"figures"
    out.mkdir(exist_ok=True)
    predictors = pd.read_csv(folder/"coefficients.csv").predictor.unique()
    labels = dict(zip(predictors, LABELS, strict=True))
    selected = pd.read_csv(folder/"selected_models.csv").query("outer_excluded == 'all'").set_index("model")
    performance(folder, out, selected)
    paths(folder, out, selected, labels)
    frequency(folder, out, labels)
    bars(folder, out)
    differences(folder, out)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results", type=Path, required=True)
    run(parser.parse_args().results)
