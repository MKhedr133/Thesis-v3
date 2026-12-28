"""Draw the thesis figures from script 16 outputs without refitting any models."""
import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Patch
from matplotlib.ticker import MaxNLocator, MultipleLocator
import numpy as np
import pandas as pd

COLOURS = {"Visual": "#0072B2", "Auditory": "#8B4513", "Cognitive": "#009E73"}
NAMES = ["MLR", "Ridge", "Lasso", "Elastic Net"]
INK = "#192433"
CV = "Cross-validation"


def layout(rows, cols, height):
    fig, axes = plt.subplots(rows, cols, figsize=(176/25.4, height/25.4),
                             sharey="row", squeeze=False)
    for ax in axes.flat:
        ax.set_axisbelow(True)
        ax.grid(axis="y", color="#dfe6ed", linewidth=.6)
        ax.tick_params(length=0, pad=3)
    return fig, axes


def save(fig, path):
    fig.savefig(path, metadata={"CreationDate": None})
    plt.close(fig)


def bars(scores, fields, out):
    fig, axes = layout(2, 3, 100)
    fig.subplots_adjust(left=.115, right=.995, bottom=.14, top=.82, wspace=.09, hspace=.23)
    x = np.arange(4)
    for col, (condition, colour) in enumerate(COLOURS.items()):
        table = scores[scores.condition == condition].set_index(["split", "algorithm"])
        axes[0, col].set_title(condition, color=colour, weight="bold")
        for row, (field, label) in enumerate(fields):
            ax = axes[row, col]
            for split, offset, fill in [("Training", -.19, colour+"33"), (CV, .19, colour)]:
                values = table.loc[split, field].loc[NAMES]
                ax.bar(x+offset, values, width=.36, color=fill, edgecolor=colour, linewidth=.7)
            ax.axhline(0, color=INK, lw=.65)
            if field.startswith("accuracy"):
                ax.set_ylim(0, 100)
                ax.set_yticks(range(0, 101, 25))
            else:
                ax.yaxis.set_major_locator(MaxNLocator(5))
                ax.margins(y=.08)
            ax.set_xticks(x, ["MLR", "Ridge", "Lasso", "Elastic\nNet"], fontsize=8)
            ax.tick_params(labelbottom=bool(row))
            if not col:
                ax.set_ylabel(label)
                ax.text(-.36, 1, "(a)" if not row else "(b)", transform=ax.transAxes,
                        weight="bold", va="top")
    fig.legend(handles=[Patch(facecolor="#d7dee5", edgecolor=INK, label="Training"),
                        Patch(facecolor=INK, label=CV)], loc="upper center", ncol=2,
               frameon=False, handlelength=1.5)
    save(fig, out)


def boxes(ax, series, colour):
    rng = np.random.default_rng(42)
    for i, values in enumerate(series):
        ax.boxplot(values, positions=[i], widths=.48, patch_artist=True, showfliers=False,
                   manage_ticks=False, boxprops=dict(facecolor=colour+"20", edgecolor=colour),
                   capprops=dict(color=colour), whiskerprops=dict(color=colour),
                   medianprops=dict(color=INK, linewidth=1.5))
        ax.scatter(i+rng.uniform(-.19, .19, len(values)), values, s=12, color=colour,
                   alpha=.55, linewidths=0, zorder=3)
    ax.set_xlim(-.5, len(series)-.5)


def paired(errors, out):
    fig, axes = layout(1, 3, 70)
    fig.subplots_adjust(left=.14, right=.995, bottom=.16, top=.85, wspace=.1)
    for ax, (condition, colour) in zip(axes.flat, COLOURS.items()):
        data = errors[(errors.condition == condition) & (errors.split == CV)]
        diff = data.pivot(index="participant_id", columns="algorithm", values="difference_from_mlr")
        boxes(ax, [diff[name].values for name in NAMES[1:]], colour)
        ax.axhline(0, ls="--", lw=.9, color=INK)
        ax.set_xticks(range(3), ["Ridge", "Lasso", "Elastic\nNet"])
        ax.set_title(condition, weight="bold", color=colour)
    axes[0, 0].set_ylabel("MAE minus MLR MAE\n(difficulty levels)")
    save(fig, out)


def predictions(data, folder):
    data = data[data.split == CV]
    for i, (condition, colour) in enumerate(COLOURS.items(), 4):
        values = data.loc[data.condition == condition, "prediction"]
        low, high = min(-.2, values.min()-.12), max(3.2, values.max()+.12)
        fig, axes = layout(2, 2, 128)
        fig.subplots_adjust(left=.105, right=.99, top=.85, bottom=.11, wspace=.1, hspace=.37)
        fig.suptitle(condition, color=colour, weight="bold", fontsize=11, y=.98)
        for letter, name, ax in zip("abcd", NAMES, axes.flat):
            subset = data[(data.condition == condition) & (data.algorithm == name)]
            boxes(ax, [subset[subset.difficulty_level == level].prediction.values
                       for level in range(4)], colour)
            ax.plot([0, 3], [0, 3], color=INK, lw=.9, ls="--")
            ax.set_title(f"({letter}) {name}", weight="bold")
            ax.set_xticks(range(4))
            ax.set_ylim(low, high)
            ax.yaxis.set_major_locator(MultipleLocator(1))
        fig.supxlabel("Assigned difficulty level", fontsize=9, y=.015)
        fig.supylabel("Predicted difficulty level", fontsize=9, x=.015)
        save(fig, folder / f"{i:02}_{condition.lower()}_predictions.pdf")


def run(folder):
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 8.5, "pdf.fonttype": 42,
                         "axes.titlesize": 10, "axes.labelsize": 9, "text.color": INK,
                         "xtick.color": INK, "ytick.color": INK, "axes.labelcolor": INK,
                         "axes.spines.top": False, "axes.spines.right": False,
                         "axes.edgecolor": "#8693a0", "axes.linewidth": .6})
    out = folder / "figures"
    out.mkdir(exist_ok=True)
    scores = pd.read_csv(folder / "scores.csv")
    bars(scores, [("mae", "MAE\n(difficulty levels)"), ("r2", "R²")],
         out / "01_linear_performance.pdf")
    paired(pd.read_csv(folder / "participant_errors.csv"), out / "02_participant_error_differences.pdf")
    bars(scores, [(f"accuracy_lt_{t}", f"Sessions with\n|error| < {t} (%)") for t in ("0.25", "0.50")],
         out / "03_linear_accuracy.pdf")
    predictions(pd.read_csv(folder / "predictions.csv"), out)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results", type=Path, required=True)
    run(parser.parse_args().results)
