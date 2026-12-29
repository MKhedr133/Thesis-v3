"""Visual and auditory model comparison from script 20 CSVs."""
import argparse
import importlib
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Patch
from matplotlib.ticker import MultipleLocator
import numpy as np
import pandas as pd

style = importlib.import_module("17_plot_linear_algorithms")
INK = style.INK
CONDITIONS = ["Visual", "Auditory"]
MODELS = ["Lasso", "Decision Tree", "Random Forest", "SVR"]
LABELS = [s.replace(" ", "\n") for s in MODELS]


def layout(rows, height, share):
    fig, axes = plt.subplots(rows, 2, sharey=share, squeeze=False, figsize=(176/25.4, height/25.4))
    for ax in axes.flat:
        ax.grid(axis="y", color="#dfe6ed", lw=.6)
        ax.tick_params(pad=3, length=0)
        ax.set_axisbelow(True)
    for ax, name in zip(axes[0], CONDITIONS):
        ax.set_title(name, color=style.COLOURS[name], weight="bold")
    return fig, axes


def bars(scores, fields, path):
    fig, axes = layout(2, 100, "row")
    fig.subplots_adjust(left=.115, right=.985, bottom=.14, top=.82, wspace=.10, hspace=.23)
    for col, name in enumerate(CONDITIONS):
        colour = style.COLOURS[name]
        data = scores[scores.condition == name].set_index(["split", "algorithm"])
        for row, (field, label) in enumerate(fields):
            ax = axes[row, col]
            for split, offset, fill in [("Training", -.19, colour+"33"), (style.CV, .19, colour)]:
                ax.bar(np.arange(4)+offset, data.loc[split, field].loc[MODELS], width=.36,
                       color=fill, edgecolor=colour, linewidth=.7)
            ax.axhline(0, color=INK, lw=.65)
            if field.startswith("accuracy"):
                ax.set_ylim(0, 100)
                ax.set_yticks(range(0, 101, 25))
            ax.set_xticks(range(4), LABELS)
            ax.tick_params(labelbottom=bool(row))
            if not col:
                ax.set_ylabel(label)
    fig.legend(handles=[Patch(facecolor="#d7dee5", edgecolor=INK, label="Training"),
                        Patch(facecolor=INK, label=style.CV)], loc="upper center", ncol=2,
               frameon=False, handlelength=1.5)
    style.save(fig, path)


def predictions(data, path):
    fig, axes = layout(4, 200, "col")
    fig.subplots_adjust(left=.10, right=.98, bottom=.075, top=.945, wspace=.16, hspace=.16)
    for col, condition in enumerate(CONDITIONS):
        for row, model in enumerate(MODELS):
            ax = axes[row, col]
            group = data[(data.condition == condition) & (data.algorithm == model)]
            values = [group[group.difficulty_level == i].prediction.values for i in range(4)]
            if any(len(v) != 26 for v in values):
                raise ValueError("Incomplete level distributions")
            style.boxes(ax, values, style.COLOURS[condition])
            ax.plot([0, 3], [0, 3], color=INK, ls="--", lw=.9)
            ax.set_xticks(range(4))
            ax.yaxis.set_major_locator(MultipleLocator(1))
            if col == 0:
                ax.set_ylabel(f"({'abcd'[row]}) {model}")
    fig.supxlabel("Assigned difficulty level", fontsize=9, y=.017)
    fig.supylabel("Predicted difficulty level", fontsize=9, x=.005)
    style.save(fig, path)


def paired(data, path):
    fig, axes = layout(1, 80, "row")
    fig.subplots_adjust(left=.13, right=.985, top=.86, bottom=.17, wspace=.1)
    for ax, name in zip(axes.flat, CONDITIONS):
        sub = data[data.condition == name]
        style.boxes(ax, [sub[sub.algorithm == m].change.values for m in MODELS[1:]], style.COLOURS[name])
        ax.axhline(0, color=INK, ls="--", lw=.9)
        ax.set_xticks(range(3), LABELS[1:])
    axes[0, 0].set_ylabel("MAE minus Lasso MAE\n(difficulty levels)")
    style.save(fig, path)


def run(folder):
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 8.5, "pdf.fonttype": 42,
                         "axes.titlesize": 10, "axes.labelsize": 9, "text.color": INK,
                         "xtick.color": INK, "ytick.color": INK, "axes.labelcolor": INK,
                         "axes.spines.top": False, "axes.spines.right": False,
                         "axes.edgecolor": "#8693a0", "axes.linewidth": .6})
    out = folder/"figures"
    out.mkdir(exist_ok=True)
    scores = pd.read_csv(folder/"scores.csv")
    bars(scores, [("mae", "(a) MAE\n(difficulty levels)"), ("r2", "(b) R²")],
         out/"01_nonlinear_performance.pdf")
    p = pd.read_csv(folder/"predictions.csv")
    predictions(p[p.split == style.CV], out/"02_predictions_by_difficulty.pdf")
    paired(pd.read_csv(folder/"participant_differences.csv"), out/"03_participant_error_differences.pdf")
    bars(scores, [(f"accuracy_lt_{t}", f"({letter}) Sessions with\n|error| < {t} (%)")
                  for letter, t in zip("ab", ["0.25", "0.50"])], out/"04_prediction_accuracy.pdf")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results", type=Path, required=True)
    run(parser.parse_args().results)
