"""Development-only linear difficulty-model comparison using the approved FE-09 measurements."""
import argparse
import hashlib
import importlib
import json
from pathlib import Path
import warnings

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import sklearn
from sklearn.exceptions import ConvergenceWarning
from sklearn.linear_model import ElasticNet, Lasso, LinearRegression, Ridge
from sklearn.metrics import r2_score
from sklearn.model_selection import GroupKFold, LeaveOneGroupOut
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

# Reuse FE-11's frozen split validation, measurement names and TMT-B join.
fe = importlib.import_module("13_plot_participant_measurements")
SHOP = tuple(fe.MEASURES)
ALL = SHOP + ("age_group_old", "TMTB")
MODELS = {
    "OLS performance + demand": ("OLS", SHOP[:2]),
    "OLS behaviour": ("OLS", SHOP[2:]),
    "OLS shopping": ("OLS", SHOP),
    "OLS shopping + age": ("OLS", SHOP + ("age_group_old",)),
    "OLS shopping + TMT-B": ("OLS", SHOP + ("TMTB",)),
    "OLS full": ("OLS", ALL),
    "Ridge": ("Ridge", ALL),
    "LASSO": ("LASSO", ALL),
    "Elastic Net": ("Elastic Net", ALL),
}
CODE_MAP = {0: 0, 2: 1, 6: 2, 10: 3}
SETTINGS = dict(grab_duration_s=.2, grab_merge_s=.1, list_focus_s=.06,
                target_focus_s=.06, reach_floor_m_s=.05, reach_peak_fraction=.05,
                reach_sustained_s=.1, path_displacement_m=.02,
                use_previous_grab_release=False)
TOLERANCES = (.25, .50, .75)


def load_data(features, split, workbook, manifest):
    info = json.loads(Path(manifest).read_text())
    if (info["reach_method"] != "bridge_zero_20ms"
            or info["extraction_settings"] != SETTINGS
            or info["recorded_code_to_study_level"] != {str(k): v for k, v in CODE_MAP.items()}
            or info["schema_version"] != "fe04_all_grabs_v1"):
        raise ValueError("Expected the approved FE-09 extraction settings")
    raw = pd.read_csv(features)
    if len(raw) != 312:
        raise ValueError("Supply the development-only 312-session trial_features_train.csv")
    d, _ = fe.load(features, split, workbook)
    codes = pd.to_numeric(d.recorded_difficulty_code, errors="raise")
    if not codes.map(CODE_MAP).eq(d.difficulty_level).all():
        raise ValueError("Recorded difficulty codes do not match levels 0–3")
    d["age_group_old"] = d.Group.map({"Young": 0, "Old": 1})
    if not np.isfinite(d[list(ALL)].to_numpy(dtype=float)).all():
        raise ValueError("Missing or invalid predictors")
    return d.reset_index(drop=True)


def parameter_grid(family):
    if family == "OLS":
        return [{}]
    if family == "Ridge":
        return [{"alpha": float(a)} for a in np.logspace(-3, 4, 15)]
    alphas = np.logspace(-4, 0, 13)
    if family == "LASSO":
        return [{"alpha": float(a)} for a in alphas]
    return [{"alpha": float(a), "l1_ratio": ratio}
            for a in alphas for ratio in (.25, .5, .75)]


def fit(family, params, x, y):
    estimators = {"OLS": LinearRegression, "Ridge": Ridge,
                  "LASSO": Lasso, "Elastic Net": ElasticNet}
    options = dict(params)
    if family in ("LASSO", "Elastic Net"):
        options.update(max_iter=100000, tol=1e-8)
    model = make_pipeline(StandardScaler(), estimators[family](**options))
    with warnings.catch_warnings():
        warnings.simplefilter("error", ConvergenceWarning)
        model.fit(x, y)
    return model


def metrics(y, pred, groups):
    error = np.abs(np.asarray(y) - np.asarray(pred))
    result = {"mae": float(pd.Series(error).groupby(np.asarray(groups)).mean().mean()),
              "r2": float(r2_score(y, pred)),
              "participants": int(len(np.unique(groups))), "sessions": len(error)}
    result.update({f"accuracy_lt_{t:.2f}": float(100 * np.mean(error < t))
                   for t in TOLERANCES})
    return result


def tune(family, x, y, groups, folds):
    """Score each setting over all inner out-of-fold predictions."""
    best = None
    for params in parameter_grid(family):
        pred = np.empty(len(y))
        for tr, va in folds:
            pred[va] = fit(family, params, x[tr], y[tr]).predict(x[va])
        score = metrics(y, pred, groups)["mae"]
        if best is None or score < best[0]:
            best = (score, params)
    return best


def coefficients(model, features):
    scaler, estimator = model.steps[0][1], model.steps[1][1]
    raw = estimator.coef_ / scaler.scale_
    intercept = float(estimator.intercept_ - scaler.mean_ @ raw)
    return intercept, [
        {"predictor": name, "coefficient": float(b), "standardised_coefficient": float(z),
         "nonzero": bool(z != 0)}
        for name, b, z in zip(features, raw, estimator.coef_)
    ]


def compare_condition(d):
    y = d.difficulty_level.to_numpy(dtype=float)
    g = d.Participant.to_numpy()
    xs = {name: d[list(cols)].to_numpy(dtype=float) for name, (_, cols) in MODELS.items()}
    predictions = {name: np.empty(len(y)) for name in MODELS}
    nested = np.empty(len(y))
    audit, coef_rows, final_rows, scores, selection = [], [], [], [], []
    for tr, va in LeaveOneGroupOut().split(xs["OLS full"], y, g):
        folds = list(GroupKFold(n_splits=5).split(tr, y[tr], g[tr]))
        inner_scores = {}
        for name, (family, cols) in MODELS.items():
            x = xs[name]
            score, params = tune(family, x[tr], y[tr], g[tr], folds)
            model = fit(family, params, x[tr], y[tr])
            predictions[name][va] = model.predict(x[va])
            inner_scores[name] = score
            intercept, rows = coefficients(model, cols)
            audit.append(dict(held_out=g[va][0], model=name, inner_mae=score,
                              params=json.dumps(params), intercept=intercept))
            coef_rows.extend(dict(held_out=g[va][0], model=name, **row) for row in rows)
        winner = min(inner_scores, key=inner_scores.get)
        nested[va] = predictions[winner][va]
        selection.append(dict(held_out=g[va][0], selected_model=winner,
                              inner_mae=inner_scores[winner]))

    # Repeat the same selection procedure on all development participants.
    # Outer CV is not used to tune hyperparameters or select within outer folds.
    folds = list(GroupKFold(n_splits=5).split(y, y, g))
    final = {}
    for name, (family, cols) in MODELS.items():
        x = xs[name]
        score, params = tune(family, x, y, g, folds)
        model = fit(family, params, x, y)
        train_pred = model.predict(x)
        intercept, rows = coefficients(model, cols)
        assert np.allclose(train_pred, intercept + x @ np.array([r["coefficient"] for r in rows]))
        final[name] = (score, params, intercept, rows, train_pred)
        final_rows.extend(dict(model=name, intercept=intercept, **row) for row in rows)
        for label, p in (("training", train_pred), ("LOPO", predictions[name])):
            scores.append(dict(model=name, split=label, candidate_predictors=len(cols),
                               final_nonzero=sum(r["nonzero"] for r in rows),
                               final_inner_mae=score, params=json.dumps(params), **metrics(y, p, g)))
    winner = min(final, key=lambda n: final[n][0])
    scores.append(dict(model="Nested selection", split="LOPO", **metrics(y, nested, g)))
    score, params, intercept, rows, _ = final[winner]
    model_record = {"model": winner, "family": MODELS[winner][0], "params": params,
                    "inner_mae": score, "intercept": intercept, "coefficients": rows}
    pred = d[["Participant", "session_id", "difficulty_level"]].copy()
    for name, p in predictions.items():
        pred[name] = p
    pred["Nested selection"] = nested
    for name, entry in final.items():
        pred["training: " + name] = entry[-1]
    return dict(scores=pd.DataFrame(scores), predictions=pred, folds=pd.DataFrame(audit),
                coefficients_cv=pd.DataFrame(coef_rows), coefficients_final=pd.DataFrame(final_rows),
                selection=pd.DataFrame(selection), selected=model_record)


def plot_scores(scores, out):
    comparisons = {"predictor_groups": list(MODELS)[:6],
                   "algorithms": list(MODELS)[5:]}
    for metric, label in (("mae", "MAE (difficulty levels)"), ("r2", "Pooled R²"),
                          ("accuracy_lt_0.25", "Accuracy: |error| < 0.25 (%)"),
                          ("accuracy_lt_0.50", "Accuracy: |error| < 0.50 (%)"),
                          ("accuracy_lt_0.75", "Accuracy: |error| < 0.75 (%)")):
        groups = comparisons if metric in ("mae", "r2") else {"all": list(MODELS)}
        for comparison, names in groups.items():
            fig, axes = plt.subplots(1, 3, figsize=(10, 1.5 + .43*len(names)),
                                     sharex=True, sharey=True, layout="constrained")
            for ax, cond in zip(axes, fe.CONDITIONS):
                s = scores[scores.condition == cond]
                for i, (split, color) in enumerate((("training", "#9eb5c9"), ("LOPO", "#27658b"))):
                    vals = s[s.split == split].set_index("model").loc[names, metric]
                    ax.barh(np.arange(len(names)) + (i-.5)*.34, vals, height=.34,
                            color=color, label=split)
                ax.axvline(0, color="grey", linewidth=.6)
                ax.set(title=cond, yticks=range(len(names)), yticklabels=names)
                if metric.startswith("accuracy"):
                    ax.set_xlim(0, 100)
            axes[0].invert_yaxis()
            fig.supxlabel(label)
            axes[-1].legend(frameon=False, loc="upper right", bbox_to_anchor=(1, 1.28))
            fig.savefig(out / f"{comparison}_{metric}.pdf")
            plt.close(fig)


def run(args):
    d = load_data(args.features, args.split, args.workbook, args.manifest)
    out = args.out
    out.mkdir(parents=True, exist_ok=False)
    tables, selected = {}, {}
    for cond in fe.CONDITIONS:
        print(f"Comparing {cond}: 26 development participants", flush=True)
        subset = d[d.condition_name == cond].reset_index(drop=True)
        result = compare_condition(subset)
        selected[cond] = result.pop("selected")
        subset[list(ALL)].corr().to_csv(out / f"correlation_{cond}.csv")
        for name, frame in result.items():
            tables.setdefault(name, []).append(frame.assign(condition=cond))
    for name, frames in tables.items():
        pd.concat(frames, ignore_index=True).to_csv(out / f"{name}.csv", index=False)
    stability = pd.concat(tables["coefficients_cv"]).groupby(
        ["condition", "model", "predictor"]).agg(
        nonzero_fraction=("nonzero", "mean"),
        median_standardised=("standardised_coefficient", "median"),
        min_standardised=("standardised_coefficient", "min"),
        max_standardised=("standardised_coefficient", "max")).reset_index()
    stability.to_csv(out / "coefficient_stability.csv", index=False)
    (out / "selected_equations.json").write_text(json.dumps(selected, indent=2))
    provenance = {
        "inputs_sha256": {k: hashlib.sha256(getattr(args, k).read_bytes()).hexdigest()
                          for k in ("features", "split", "workbook", "manifest")},
        "script_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        "loader_sha256": hashlib.sha256(Path(fe.__file__).read_bytes()).hexdigest(),
        "sklearn": sklearn.__version__, "numpy": np.__version__, "pandas": pd.__version__,
        "target": "difficulty levels 0–3; continuous, unrounded and unclipped",
        "outer": "leave one participant out", "inner": "5-fold GroupKFold",
        "selection": "minimum inner participant-balanced MAE; ties in candidate/grid order",
        "parameter_grids": {f: parameter_grid(f) for f in ("OLS", "Ridge", "LASSO", "Elastic Net")},
        "accuracy": "100 * mean(abs(error) < tolerance); pooled sessions",
        "limitations": "Development only; conditional on previously chosen extraction settings. "
                       "The extraction manifest describes the full source export, not a hash of the train subset.",
    }
    (out / "run_manifest.json").write_text(json.dumps(provenance, indent=2))
    plot_scores(pd.concat(tables["scores"]), out)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("features", "split", "workbook", "manifest", "out"):
        parser.add_argument("--" + name, required=True, type=Path)
    run(parser.parse_args())
