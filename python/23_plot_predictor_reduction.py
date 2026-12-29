"""Combine saved sensory and cognitive results without fitting models."""
import argparse
import importlib
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Patch
import numpy as np
import pandas as pd

style = importlib.import_module("17_plot_linear_algorithms")
labels = importlib.import_module("19_plot_cognitive_reduction").LABELS
INK = style.INK
C = style.COLOURS
PAIR = ["Original", "Reduced"]
CV = style.CV


def load(sensory, cognitive):
    manifests = [json.loads((p/"run_manifest.json").read_text()) for p in (sensory, cognitive)]
    for key in ("predictors", "levels"):
        if manifests[0][key] != manifests[1][key]:
            raise ValueError(f"Inconsistent {key}")
    for name in ("trial_features_train.csv", "participant_holdout_split.csv",
                 "feature_extraction_manifest.json", "TMTB_Data.xlsx"):
        if manifests[0]["sha256"][name] != manifests[1]["sha256"][name]:
            raise ValueError(f"Different source: {name}")
    tables = {}
    for key in ("regularisation_results", "selected_models", "selection_thresholds",
                "predictor_stability", "coefficient_paths", "scores", "prediction_differences",
                "predictions", "sensitivity_results", "coefficients", "validation_folds"):
        a, b = [pd.read_csv(p/(key+".csv")) for p in (sensory, cognitive)]
        tables[key] = pd.concat([a, b.assign(condition="Cognitive")], ignore_index=True)
    data = {n: {k: v[v.condition == n] for k, v in tables.items()} for n in C}
    for n, t in data.items():
        folds = t["validation_folds"].drop(columns="condition").reset_index(drop=True)
        pd.testing.assert_frame_equal(folds, data["Cognitive"]["validation_folds"]
                                      .drop(columns="condition").reset_index(drop=True))
        t["fit"] = t["selected_models"].query("outer_excluded == 'all'").set_index("model")
    return tables, data, manifests[0]["predictors"]


def panels(rows, height, left=.115, top=.88, bottom=.12, share=False):
    fig, axes = plt.subplots(rows, 3, squeeze=False, figsize=(176/25.4, height/25.4), sharey=share)
    fig.subplots_adjust(left=left, right=.985, bottom=bottom, top=top, wspace=.13 if share else .37,
                        hspace=.30)
    for ax in axes.flat:
        ax.grid(axis="y", color="#dfe6ed", lw=.6)
        ax.set_axisbelow(True)
        ax.tick_params(length=0, pad=3)
    for ax, n in zip(axes[0], C):
        ax.set_title(n, color=C[n], weight="bold")
    return fig, axes


def legend(fig, names):
    fig.legend(handles=[Patch(facecolor=c, edgecolor=INK, label=m)
                        for c, m in zip(["#d7dee5", INK], names)], ncol=2,
               loc="upper center", frameon=False)


def performance(data, out):
    fig, axes = panels(2, 110, top=.84)
    for i, (n, t) in enumerate(data.items()):
        g = t["regularisation_results"].query("outer_excluded == 'all' and size > 0")
        best = g.loc[g.groupby("size").mae.idxmin()]
        limit = t["selection_thresholds"].query("outer_excluded=='all' and model=='Reduced'").limit.item()
        for ax, field in zip(axes[:, i], ["mae", "r2"]):
            ax.scatter(g["size"], g[field], s=10, color=C[n], alpha=.22, lw=0)
            ax.scatter(best["size"], best[field], s=16, color=C[n], label="Lowest MAE at each size")
            for m, marker, fill, size in [("Minimum MAE", "o", "none", 80), ("Reduced", "D", INK, 24)]:
                row = t["fit"].loc[m]
                ax.scatter(row["size"], row[field], marker=marker, s=size, facecolor=fill,
                           edgecolor=INK, label=m, zorder=5)
            if field == "mae":
                ax.axhline(limit, color=INK, ls="--", lw=.9, label="One-SE limit")
            ax.set_xticks([1, 3, 5, 7, 9, 12])
            ax.set_xlim(.4, 12.6)
            ax.margins(y=.10)
    axes[0, 0].set_ylabel("(a) MAE\n(difficulty levels)")
    axes[1, 0].set_ylabel("(b) R²")
    fig.supxlabel("Number of predictors", fontsize=9, y=.018)
    fig.legend(*axes[0, 0].get_legend_handles_labels(), loc="upper center",
               ncol=4, frameon=False, handletextpad=.3, columnspacing=.9)
    style.save(fig, out/"01_performance_by_predictor_count.pdf")


def frequency(data, fields, out):
    fig, axes = panels(1, 130, left=.30, top=.87, bottom=.11, share=True)
    for ax, (n, t) in zip(axes.flat, data.items()):
        ax.grid(False)
        ax.grid(axis="x", color="#dfe6ed", lw=.6)
        for m, off, fill in zip(PAIR, [-.19, .19], [C[n]+"33", C[n]]):
            f = t["predictor_stability"].set_index(["model", "predictor"]).loc[m].loc[fields]
            ax.barh(np.arange(12)+off, f.fraction*100, .35, color=fill, edgecolor=C[n], lw=.6)
        ax.set_yticks(range(12), labels)
        ax.set_ylim(11.6, -.6)
        ax.set_xlim(0, 100)
        ax.set_xticks(range(0, 101, 25))
        ax.axhline(9.5, color="#8693a0", lw=.6)
    fig.supxlabel("Selection frequency (%)", x=.65, y=.02, fontsize=9)
    legend(fig, PAIR)
    style.save(fig, out/"02_predictor_selection_frequency.pdf")


def paths(data, fields, out):
    fig, axes = plt.subplots(3, 1, figsize=(176/25.4, 170/25.4))
    fig.subplots_adjust(left=.14, right=.97, top=.95, bottom=.14, hspace=.82)
    for ax, (n, t) in zip(axes, data.items()):
        row = t["fit"].loc["Reduced"]
        path = t["coefficient_paths"]
        if n == "Cognitive":
            path = path[np.isclose(path.l1_ratio, row.l1_ratio)]
        ax.axvline(row.alpha, color=INK, ls="--", lw=.85)
        ax.axhline(0, color=INK, lw=.5)
        ax.grid(axis="y", color="#dfe6ed", lw=.6)
        keep = row.predictors.split("|")
        for field, part in path.groupby("predictor"):
            a = part.sort_values("alpha")
            active = field in keep
            j = keep.index(field) if active else 0
            ax.semilogx(a.alpha, a.standardised_coefficient, color=C[n] if active else "#bac3cb",
                        ls=["-", "--", "-.", ":"][j%4] if active else "-", lw=1.6 if active else .8,
                        label=labels[fields.index(field)] if active else None, zorder=3 if active else 1)
        ax.set_title(n, color=C[n], weight="bold")
        ax.legend(loc="upper center", bbox_to_anchor=(.5, -.16), ncol=3, fontsize=7.5, frameon=False)
    fig.supylabel("Standardised coefficient", fontsize=9)
    fig.supxlabel("Regularisation strength (α)", fontsize=9, y=.004)
    style.save(fig, out/"03_coefficient_paths.pdf")


def comparison(data, out):
    fig, axes = panels(4, 175, top=.91, bottom=.055, share="row")
    metrics = ["mae", "r2", "accuracy_lt_0.25", "accuracy_lt_0.50"]
    for i, (n, t) in enumerate(data.items()):
        table = t["scores"].set_index(["split", "model"])
        for ax, field in zip(axes[:, i], metrics):
            for split, off, fill in [("Training", -.19, C[n]+"33"), (CV, .19, C[n])]:
                ax.bar(np.arange(2)+off, table.loc[split, field].loc[PAIR], .36,
                       color=fill, edgecolor=C[n], lw=.7)
            ax.set_xticks([0, 1], PAIR)
            ax.axhline(0, color=INK, lw=.6)
            if field.startswith("accuracy"):
                ax.set_ylim(0, 100)
    for ax, title in zip(axes[:, 0], ["(a) MAE\n(difficulty levels)", "(b) R²",
                                      "(c) Sessions with\n|error| < 0.25 (%)",
                                      "(d) Sessions with\n|error| < 0.50 (%)"]):
        ax.set_ylabel(title)
    legend(fig, ["Training", CV])
    style.save(fig, out/"04_original_reduced_performance.pdf")


def differences(data, out):
    fig, axes = panels(2, 125, top=.86)
    for i, (n, t) in enumerate(data.items()):
        a, b = axes[:, i]
        style.boxes(a, [t["prediction_differences"].change.values], C[n])
        a.axhline(0, color=INK, ls="--", lw=.8)
        a.set_xticks([])
        p = t["predictions"].query("split == 'Cross-validation'")
        rng = np.random.default_rng(23)
        for m, off, fill in zip(PAIR, [-.19, .19], [C[n]+"33", C[n]]):
            for k in range(4):
                v = p[(p.model == m) & (p.difficulty_level == k)].prediction.values
                if len(v) != 26:
                    raise ValueError("Incomplete level")
                b.boxplot(v, positions=[k+off], widths=.32, showfliers=False, patch_artist=True,
                          manage_ticks=False, boxprops=dict(facecolor=fill, edgecolor=C[n]),
                          whiskerprops=dict(color=C[n]), capprops=dict(color=C[n]),
                          medianprops=dict(color=INK))
                b.scatter(k+off+rng.uniform(-.13, .13, 26), v, color=INK, alpha=.5, s=5, lw=0, zorder=3)
        b.plot([0, 3], [0, 3], ls="--", color=INK, lw=.8)
        b.set_xticks(range(4))
    axes[0, 0].set_ylabel("(a) Change in MAE\n(difficulty levels)")
    axes[1, 0].set_ylabel("(b) Predicted\ndifficulty level")
    fig.supxlabel("Assigned difficulty level", fontsize=9, y=.02)
    legend(fig, PAIR)
    style.save(fig, out/"05_prediction_differences.pdf")


def run(args):
    tables, data, fields = load(args.sensory, args.cognitive)
    out = args.out/"figures"
    out.mkdir(parents=True, exist_ok=True)
    summary = tables["sensitivity_results"]
    summary.to_csv(args.out/"selection_sensitivity.csv", index=False)
    summary[summary.model.isin(PAIR)].to_csv(args.out/"model_comparison.csv", index=False)
    coef = tables["coefficients"].query("outer_excluded=='all' and model=='Reduced'")
    wide = coef.pivot(index="predictor", columns="condition", values="coefficient").loc[fields, list(C)]
    wide.loc["Intercept"] = coef.groupby("condition").intercept.first()
    wide[wide.ne(0).any(axis=1)].to_csv(args.out/"final_coefficients.csv")
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 8.5, "pdf.fonttype": 42,
                         "axes.titlesize": 10, "axes.labelsize": 9, "text.color": INK,
                         "xtick.color": INK, "ytick.color": INK, "axes.labelcolor": INK,
                         "axes.spines.top": False, "axes.spines.right": False,
                         "axes.edgecolor": "#8693a0", "axes.linewidth": .6})
    performance(data, out)
    frequency(data, fields, out)
    paths(data, fields, out)
    comparison(data, out)
    differences(data, out)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("sensory", "cognitive", "out"):
        parser.add_argument("--"+key, type=Path, required=True)
    run(parser.parse_args())
