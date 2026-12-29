"""Generate thesis figures from saved development results without refitting."""
import argparse
import importlib
from pathlib import Path

import numpy as np
import pandas as pd

red = importlib.import_module("23_plot_predictor_reduction")
nonlinear = importlib.import_module("21_plot_nonlinear_models")
plt, style = red.plt, red.style


def selection(t):
    grid = t["regularisation_results"].query("outer_excluded == 'all' and size > 0")
    best = grid.groupby("size").mae.min()
    limit = t["selection_thresholds"].query("outer_excluded=='all' and model=='Reduced'").limit.item()
    selected = best[best <= limit].index.min()
    row = t["fit"].loc["Reduced"]
    if selected != row["size"] or not np.isclose(best[selected], row.mae):
        raise ValueError("Selected equation disagrees with the one-SE rule")
    return best, limit, selected


def counts(data, out):
    fig, axes = plt.subplots(3, 1, figsize=(7, 6), layout="constrained")
    for ax, (name, t) in zip(axes, data.items()):
        best, limit, k = selection(t)
        colour = red.C[name]
        ax.set_title(f"{name}     |     Selected {k} predictors", color=colour, loc="left")
        ax.set_title(f"One-SE limit  {limit:.3f}", loc="right", fontsize=9)
        ax.axhline(limit, color=red.INK, ls="--", lw=1, label="One-SE limit")
        ax.scatter(best.index, best, color=colour, s=24, label="Lowest MAE at each count")
        ax.scatter(best.idxmin(), best.min(), facecolor="none", edgecolor=red.INK,
                   s=95, label="Minimum MAE")
        ax.scatter(k, best[k], marker="D", s=58, color=red.INK, label="Selected")
        ax.set_xticks(range(1, 13))
        ax.set_xlim(.5, 12.5)
        ax.margins(y=.16)
        ax.grid(axis="x", alpha=.18)
        ax.set_axisbelow(True)
    axes[0].legend(loc="lower center", bbox_to_anchor=(.5, 1.18), ncol=4,
                   frameon=False, fontsize=8, columnspacing=1, handletextpad=.4)
    axes[-1].set_xlabel("Number of predictors with non-zero coefficients")
    fig.supylabel("Inner cross-validation MAE (difficulty levels)", fontsize=10)
    style.save(fig, out/"01_performance_by_predictor_count.pdf")


def coefficients(data, fields, out):
    fig, axes = plt.subplots(3, 1, figsize=(7, 6), layout="constrained", sharex=True)
    names = dict(zip(fields, red.labels))
    bound = 0
    for ax, (name, t) in zip(axes, data.items()):
        rows = t["coefficients"].query("outer_excluded=='all' and model=='Reduced'")
        b = rows.set_index("predictor").standardised_coefficient
        b = b[b != 0].sort_values()
        bound = max(bound, b.abs().max())
        ax.barh([names[p] for p in b.index], b, color=red.C[name], height=.55)
        ax.axvline(0, color=red.INK, lw=.9)
        ax.set_title(name, color=red.C[name], loc="left")
        for i, v in enumerate(b):
            ax.annotate(f"{v:+.3f}", (v, i), (4*np.sign(v), 0), textcoords="offset points",
                        va="center", ha="right" if v < 0 else "left")
    axes[-1].set_xlim(-1.4*bound, 1.4*bound)
    axes[-1].set_xlabel("Coefficient for a standardised predictor (difficulty levels)")
    style.save(fig, out/"03_selected_coefficients.pdf")


def estimates(data, out):
    fig, axes = plt.subplots(1, 3, figsize=(7, 3.2), sharey=True, layout="constrained")
    for ax, (name, t) in zip(axes, data.items()):
        p = t["predictions"].query("model=='Reduced' and split=='Cross-validation'")
        if p.groupby("difficulty_level").participant_id.nunique().to_dict() != dict.fromkeys(range(4), 26) or len(p) != 104:
            raise ValueError("Expected 26 participants per level")
        ax.plot([0, 3], [0, 3], "--", color=red.INK, lw=.9)
        rng = np.random.default_rng(42)
        for k, g in p.groupby("difficulty_level"):
            ax.scatter(k+rng.uniform(-.16, .16, len(g)), g.prediction, s=11,
                       color=red.C[name], alpha=.65, lw=0)
            ax.hlines(g.prediction.median(), k-.23, k+.23, color=red.INK, lw=2)
        ax.set_title(name, color=red.C[name])
        ax.set_xticks(range(4))
        ax.grid(axis="y", alpha=.25)
    axes[0].set_ylabel("Estimated difficulty level")
    axes[1].set_xlabel("Assigned difficulty level")
    style.save(fig, out/"05_validation_predictions.pdf")


def run(root, out):
    _, data, fields = red.load(root/"sensory_lasso_reduction", root/"cognitive_elastic_net_reduction")
    out.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update({"font.size": 8.5, "pdf.fonttype": 42, "axes.titlesize": 10,
                         "axes.spines.top": False, "axes.spines.right": False,
                         "text.color": red.INK, "axes.labelcolor": red.INK})
    counts(data, out)
    red.frequency(data, fields, out)
    coefficients(data, fields, out)
    red.comparison(data, out)
    estimates(data, out)
    for folder, plot, filename in [
        ("linear_algorithm_comparison", style, "06_linear_performance.pdf"),
        ("nonlinear_model_comparison", nonlinear, "07_nonlinear_performance.pdf")
    ]:
        scores = pd.read_csv(root/folder/"scores.csv")
        if not (scores.participants.eq(26) & scores.sessions.eq(104)).all():
            raise ValueError("Expected development scores only")
        plot.bars(scores, [("mae", "MAE\n(difficulty levels)"), ("r2", "R²")], out/filename)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path("outputs"))
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    run(args.root, args.out or args.root/"modelling_figures")
