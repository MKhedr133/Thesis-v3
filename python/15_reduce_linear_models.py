"""Compare full and reduced linear models on development participants."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from hashlib import sha256
import importlib
import json
from pathlib import Path
import warnings

import numpy as np
import pandas as pd
import sklearn
from sklearn.exceptions import ConvergenceWarning
from sklearn.linear_model import enet_path
from sklearn.model_selection import GroupKFold
from sklearn.preprocessing import StandardScaler

base = importlib.import_module("14_compare_linear_models")
FAMILIES = ("OLS", "Ridge", "LASSO", "Elastic Net")
FEATURES = base.ALL
GRIDS = {f: base.parameter_grid(f) for f in FAMILIES}


def grid_predictions(family, x, y, valid):
    """Fit the same grid as script 14, sharing one decomposition or path per fold."""
    grid = GRIDS[family]
    if family == "OLS":
        return valid @ np.linalg.lstsq(x, y, rcond=None)[0][:, None]
    alpha = np.array([p["alpha"] for p in grid])
    if family == "Ridge":
        u, s, vt = np.linalg.svd(x, full_matrices=False)
        weights = (s * (u.T @ y))[:, None] / (s[:, None] ** 2 + alpha)
        return (valid @ vt.T) @ weights
    ratios = np.array([p.get("l1_ratio", 1.) for p in grid])
    pred = np.empty((len(valid), len(grid)))
    for ratio in np.unique(ratios):
        mask = ratios == ratio
        _, coef, _ = enet_path(x, y, alphas=alpha[mask][::-1], l1_ratio=ratio,
                               max_iter=100000, tol=1e-8, precompute=False)
        pred[:, mask] = valid @ coef[:, ::-1]
    return pred


def inner_data(x, y, groups):
    for tr, va in GroupKFold(5).split(x, y, groups):
        scaler = StandardScaler().fit(x[tr])
        mean = y[tr].mean()
        yield va, scaler.transform(x[tr]), y[tr] - mean, scaler.transform(x[va]), mean


def evaluate(family, cols, folds, y, people):
    pred = np.empty((len(y), len(GRIDS[family])))
    for va, x, target, valid, mean in folds:
        pred[va] = grid_predictions(family, x[:, cols], target, valid[:, cols]) + mean
    errors = np.abs(pred - y[:, None])
    # Each participant has exactly one session at every level.
    idx = int(errors.mean(axis=0).argmin())
    err = errors[:, idx][people]
    mae = err.mean(axis=1)
    r2 = 1 - (err ** 2).sum(axis=1) / 5  # sum((level - 1.5)**2) = 5
    return dict(mae=mae.mean(), r2=r2.mean(), se_mae=mae.std(ddof=1)/np.sqrt(len(mae)),
                se_r2=r2.std(ddof=1)/np.sqrt(len(r2)), params=GRIDS[family][idx],
                columns=cols, size=len(cols), family=family)


def choose(rows):
    low = min(rows, key=lambda r: r["mae"])
    high = max(rows, key=lambda r: r["r2"])
    ceiling = low["mae"] + low["se_mae"]
    floor = high["r2"] - high["se_r2"]
    eligible = [r for r in rows if r["mae"] <= ceiling and r["r2"] >= floor]
    if eligible:
        winner = min(eligible, key=lambda r: (r["nonzero"], r["mae"], r["size"]))
    else:
        winner = min((r for r in rows if r["r2"] >= floor), key=lambda r: r["mae"])
    return winner, dict(mae_limit=ceiling, r2_limit=floor, fallback=not eligible)


def reduce_family(family, x, y, people, folds):
    remaining = tuple(range(x.shape[1]))
    history, path = [], []
    while remaining:
        subsets = ([remaining] if not path else
                   [tuple(j for j in remaining if j != i) for i in remaining])
        candidates = [evaluate(family, cols, folds, y, people) for cols in subsets]
        best = min(candidates, key=lambda r: r["mae"])
        for row in candidates:
            row["kept"] = row is best
            row["removed"] = next((FEATURES[i] for i in remaining if i not in row["columns"]), "")
            history.append(row.copy())
        remaining = best["columns"]
        model = base.fit(family, best["params"], x[:, remaining], y)
        intercept, coefficients = base.coefficients(model, [FEATURES[i] for i in remaining])
        best.update(intercept=intercept, coefficients=coefficients,
                    nonzero=sum(c["nonzero"] for c in coefficients))
        path.append(best)
        if len(remaining) == 1:
            break
    return history, path


def analyse(data, held):
    warnings.simplefilter("error", ConvergenceWarning)
    train = data if held is None else data[data.Participant != held]
    x = train[list(FEATURES)].to_numpy(float)
    y = train.difficulty_level.to_numpy(float)
    groups = train.Participant.to_numpy()
    people = np.array([np.flatnonzero(groups == p) for p in np.unique(groups)])
    if not np.all(np.sort(y[people], axis=1) == np.arange(4)):
        raise ValueError("Expected levels 0–3 for each participant")
    folds = list(inner_data(x, y, groups))
    histories, paths, reduced, decisions = [], [], [], []
    for family in FAMILIES:
        history, path = reduce_family(family, x, y, people, folds)
        histories.extend(history)
        paths.extend(path)
        winner, limits = choose(path)
        reduced.append(winner)
        decisions.append(dict(scope=family, **limits, **winner))
    winner, limits = choose(reduced)
    decisions.append(dict(scope="Overall", **limits, **winner))
    return histories, paths, decisions


def flatten(row):
    fields = {k: v for k, v in row.items() if k not in ("coefficients", "columns", "params")}
    return dict(**fields, predictors="|".join(FEATURES[i] for i in row["columns"]),
                params=json.dumps(row["params"]))


def predict(row, data):
    return row["intercept"] + sum(c["coefficient"] * data[c["predictor"]].to_numpy()
                                  for c in row["coefficients"])


def export(data, results, out):
    history, paths, decisions, coefs, predictions = [], [], [], [], []
    equations = {}
    for (condition, held), (attempts, path, choices) in results:
        key = dict(condition=condition, held_out=held or "refit")
        history.extend({**key, **flatten(r)} for r in attempts)
        decisions.extend({**key, **r} for r in choices)
        for r in path:
            paths.append({**key, **flatten(r)})
            coefs.extend(dict(**key, family=r["family"], size=r["size"], **c)
                         for c in r["coefficients"])
        if held is None:
            equations[condition] = {r["scope"]: {**flatten(r), "coefficients": r["coefficients"]}
                                    for r in choices}
        test = data[data.condition_name == condition]
        if held is not None:
            test = test[test.Participant == held]
        for r in path + choices:
            scope = r.get("scope", r["family"])
            stage = "selected" if "scope" in r else f"size_{r['size']}"
            for p, session, level, estimate in zip(test.Participant, test.session_id,
                                                    test.difficulty_level, predict(r, test)):
                predictions.append(dict(condition=condition, participant_id=p, session_id=session,
                                        level=level, prediction=estimate, scope=scope, stage=stage,
                                        split="training" if held is None else "LOPO",
                                        nonzero=r["nonzero"], family=r["family"], size=r["size"]))
    pred = pd.DataFrame(predictions)
    keys = ["condition", "split", "scope", "stage"]
    scores = []
    for group, frame in pred.groupby(keys):
        metrics = base.metrics(frame.level, frame.prediction, frame.participant_id)
        metrics.pop("accuracy_lt_0.75")
        scores.append({**dict(zip(keys, group)), **metrics, "mean_nonzero": frame.nonzero.mean()})
    scores = pd.DataFrame(scores)
    counts = []
    for (condition, scope), frame in pd.DataFrame(decisions).query(
            "held_out != 'refit'").groupby(["condition", "scope"]):
        for name in FEATURES:
            n = sum(any(c["predictor"] == name and c["nonzero"]
                        for c in coefficients) for coefficients in frame.coefficients)
            counts.append(dict(condition=condition, scope=scope, predictor=name,
                               retained=n, folds=len(frame), percent=100*n/len(frame)))
    stability = pd.DataFrame(counts)
    tables = dict(elimination_history=history, predictor_paths=paths,
                  selected_models=[flatten(r) for r in decisions],
                  coefficients=coefs, predictions=pred, scores=scores, predictor_stability=stability)
    for name, table in tables.items():
        pd.DataFrame(table).to_csv(out / f"{name}.csv", index=False)
    (out / "selected_equations.json").write_text(json.dumps(equations, indent=2))
    figures(scores, stability, out)


def figures(scores, stability, out):
    import matplotlib.pyplot as plt
    conditions = base.fe.CONDITIONS
    labels = ["MLR", "Ridge", "LASSO", "Elastic Net"]
    colors = ["#0072B2", "#B24A00", "#008564", "#843D94"]
    cv = scores[scores.split == "LOPO"]
    for title, measures in [
        ("initial_models", [("mae", "MAE (levels)"), ("r2", "Pooled R²")]),
        ("reduction", [("mae", "MAE (levels)"), ("r2", "Pooled R²"), ("mean_nonzero", "Mean predictor count")]),
        ("accuracy", [("accuracy_lt_0.25", "|Error| < 0.25 (%)"),
                      ("accuracy_lt_0.50", "|Error| < 0.50 (%)")])]:
        fig, axes = plt.subplots(len(measures), 3, figsize=(10, 2.5*len(measures)), sharey="row", sharex=True)
        for col, condition in enumerate(conditions):
            axes[0, col].set_title(condition)
            frame = scores[scores.condition == condition]
            pairs = ([("training", "size_12"), ("LOPO", "size_12")] if title == "initial_models"
                     else [("LOPO", "size_12"), ("LOPO", "selected")])
            for row, (metric, label) in enumerate(measures):
                ax = axes[row, col]
                for i, (split, stage) in enumerate(pairs):
                    values = frame[(frame.split == split) & (frame.stage == stage)]
                    ax.bar(np.arange(4) + (i-.5)*.37, values.set_index("scope").loc[list(FAMILIES), metric],
                           width=.37, color=["#a1bdcc", "#155579"][i])
                ax.set_xticks(range(4), labels, fontsize=9)
                ax.axhline(0, color="grey", lw=.6)
                if col == 0:
                    ax.set_ylabel(label)
                if title == "accuracy":
                    ax.set_ylim(0, 100)
        legend = ["Training", "Leave-one-participant-out"] if title == "initial_models" else [
            "All 12 candidates", "After selection"]
        fig.legend(axes[0, 0].containers, legend, loc="upper center", ncol=2, frameon=False)
        fig.tight_layout(rect=(0, 0, 1, .92))
        fig.savefig(out / f"{title}.pdf")
        plt.close(fig)
    fig, axes = plt.subplots(2, 3, figsize=(10, 5.3), sharey="row", sharex=True)
    for col, condition in enumerate(conditions):
        axes[0, col].set_title(condition)
        for family, label, colour, marker in zip(FAMILIES, labels, colors, "os^D"):
            s = cv[(cv.condition == condition) & (cv.scope == family) &
                   (cv.stage != "selected")].copy()
            s["count"] = s.stage.str[5:].astype(int)
            s = s.sort_values("count")
            for ax, metric in zip(axes[:, col], ["mae", "r2"]):
                ax.plot(s["count"], s[metric], color=colour, marker=marker,
                        markersize=4, label=label)
                ax.set_xticks([1, 2, 4, 6, 8, 10, 12])
        axes[1, col].set_xlabel("Candidate predictors")
    axes[0, 0].set_ylabel("MAE (levels)")
    axes[1, 0].set_ylabel("Pooled R²")
    fig.legend(*axes[0, 0].get_legend_handles_labels(), loc="upper center", ncol=4, frameon=False)
    fig.tight_layout(rect=(0, 0, 1, .92))
    fig.savefig(out / "validation_by_predictor_count.pdf")
    plt.close(fig)
    fig, axes = plt.subplots(1, 3, figsize=(11, 5), sharey=True, layout="constrained")
    for ax, condition in zip(axes, conditions):
        frame = stability[stability.condition == condition].pivot(
            index="predictor", columns="scope", values="percent").loc[list(FEATURES), list(FAMILIES)]
        ax.imshow(frame, vmin=0, vmax=100, cmap="Blues", aspect="auto")
        ax.set_title(condition)
        ax.set_xticks(range(4), labels, rotation=30, ha="right")
        ax.set_yticks(range(12), [*base.fe.MEASURES.values(), "Age group", "TMT-B time (s)"])
        for (i, j), value in np.ndenumerate(frame.values):
            ax.text(j, i, f"{value:.0f}%", ha="center", va="center", fontsize=9,
                    color="white" if value > 55 else "black")
    fig.savefig(out / "selection_frequency.pdf")
    plt.close(fig)


def run(args):
    inputs = [args.features, args.split, args.workbook, args.manifest]
    data = base.load_data(*inputs)
    args.out.mkdir(parents=True, exist_ok=False)
    with ProcessPoolExecutor(max_workers=4) as pool:
        jobs = {(c, held): pool.submit(analyse, data[data.condition_name == c], held)
                for c in base.fe.CONDITIONS for held in [None, *data.Participant.unique()]}
        export(data, ((k, job.result()) for k, job in jobs.items()), args.out)
    files = inputs + [Path(__file__), Path(base.__file__), Path(base.fe.__file__)]
    info = dict(sha256={p.name: sha256(p.read_bytes()).hexdigest() for p in files},
                sklearn=sklearn.__version__, numpy=np.__version__, pandas=pd.__version__,
                grid=GRIDS, features=FEATURES, age_group_old="Young=0, Old=1",
                target="Assigned level 0–3, unrounded predictions",
                validation="Outer LOPO, inner GroupKFold(5), fixed extraction settings",
                selection="Minimise inner MAE per removal. Apply both one-SE limits within each "
                          "family, then across family winners. If disjoint, minimise MAE above "
                          "the R² floor. SE is participant SD / sqrt(n), a heuristic.",
                accuracy="Percentage of sessions with absolute error strictly below 0.25 or 0.50")
    (args.out / "run_manifest.json").write_text(json.dumps(info, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("features", "split", "workbook", "manifest", "out"):
        parser.add_argument("--" + name, required=True, type=Path)
    run(parser.parse_args())
