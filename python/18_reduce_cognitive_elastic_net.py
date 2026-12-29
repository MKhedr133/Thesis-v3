"""Nested participant validation of sparse cognitive Elastic Net equations."""
import argparse
from collections import defaultdict
from hashlib import sha256
import importlib
import json
from pathlib import Path
import platform

import numpy as np
import pandas as pd
import sklearn
from sklearn.model_selection import GroupKFold, LeaveOneGroupOut

bench = importlib.import_module("16_compare_linear_algorithms")
base = bench.base
MAIN = ["Original", "Minimum MAE", "Reduced"]
MARGINS = {"1%": .01, "2.5%": .025, "5%": .05}
PARAMS = ["alpha", "l1_ratio"]
CV = "Cross-validation"


def grid():
    original = base.parameter_grid("Elastic Net")
    pairs = [(p["alpha"], p["l1_ratio"]) for p in original]
    # Keep original order and exact floats for reproducible tie breaking.
    for alpha in np.logspace(-4, 0, 100):
        for ratio in (.25, .5, .75):
            if not any(r == ratio and np.isclose(a, alpha, rtol=1e-12, atol=0)
                       for a, r in pairs):
                pairs.append((float(alpha), ratio))
    return [(dict(alpha=a, l1_ratio=r), i < len(original))
            for i, (a, r) in enumerate(pairs)]


def inner_scores(y, pred, groups):
    errors = pd.Series(abs(y - pred)).groupby(groups).mean()
    return dict(mae=errors.mean(), se=errors.sem(), r2=base.r2_score(y, pred))


def evaluate(x, y, groups, folds, held, tables):
    rows = []
    for params, original in grid():
        pred = np.full(len(y), np.nan)
        for train, valid in folds:
            model = base.fit("Elastic Net", params, x[train], y[train])
            pred[valid] = model.predict(x[valid])
        model = base.fit("Elastic Net", params, x, y)
        weights = model[-1].coef_
        active = "|".join(f for f, b in zip(base.ALL, weights) if b != 0)
        rows.append(dict(outer_excluded=held, **params, original_grid=original,
                         **inner_scores(y, pred, groups), size=np.count_nonzero(weights),
                         predictors=active))
        if held == "all":
            for name, value in zip(base.ALL, weights):
                tables["coefficient_paths"].append(dict(**params, predictor=name,
                                                       standardised_coefficient=value))
    return pd.DataFrame(rows)


def select(rows):
    best = rows.loc[rows.mae.idxmin()]
    original = rows[rows.original_grid]
    chosen = {"Original": original.loc[original.mae.idxmin()], "Minimum MAE": best}
    limits = {"Reduced": best.mae + best.se}
    limits.update({name: best.mae * (1 + margin) for name, margin in MARGINS.items()})
    for name, limit in limits.items():
        eligible = rows[rows.mae <= limit]
        chosen[name] = eligible.sort_values(["size", "mae", "r2", "alpha", "l1_ratio"],
                                            ascending=[True, True, False, True, True]).iloc[0]
    return chosen, limits


def compare(d, tables):
    x = d[list(base.ALL)].to_numpy(float)
    y = d.difficulty_level.to_numpy(float)
    people = d.Participant.to_numpy()
    equations = {}
    outer = list(LeaveOneGroupOut().split(x, y, people))
    outer.append((np.arange(len(d)), np.array([], dtype=int)))
    for train, valid in outer:
        held = people[valid[0]] if valid.size else "all"
        print("Outer exclusion", held, flush=True)
        groups = people[train]
        folds = list(GroupKFold(5).split(x[train], y[train], groups))
        for number, (a, b) in enumerate(folds, 1):
            if set(groups[a]) & set(groups[b]) or set(groups) & set(people[valid]):
                raise ValueError("Participant overlap")
            for pid in np.unique(groups[b]):
                tables["validation_folds"].append(dict(outer_excluded=held, participant_id=pid,
                                                        inner_validation_fold=number))
        rows = evaluate(x[train], y[train], groups, folds, held, tables)
        chosen, limits = select(rows)
        rows["eligible"] = rows.mae <= limits["Reduced"]
        tables["regularisation_results"].extend(rows.to_dict("records"))
        tables["performance_by_size"].extend(rows.loc[rows.groupby("size").mae.idxmin()]
                                             .to_dict("records"))
        for name, row in chosen.items():
            key = dict(model=name, outer_excluded=held)
            tables["selected_models"].append({**row.to_dict(), **key})
            if name in limits:
                best = chosen["Minimum MAE"]
                tables["selection_thresholds"].append(dict(**key, minimum=best.mae,
                                                            se=best.se, limit=limits[name]))
            model = base.fit("Elastic Net", row[PARAMS].to_dict(), x[train], y[train])
            intercept, coefs = base.coefficients(model, base.ALL)
            weights = {c["predictor"]: c["coefficient"] for c in coefs}
            if sum(c["nonzero"] for c in coefs) != row["size"]:
                raise ValueError("Inconsistent non-zero count")
            tables["coefficients"].extend(dict(**key, intercept=intercept, **c) for c in coefs)
            if not valid.size:
                equations[name] = dict(intercept=intercept, coefficients=weights)
            target = valid if valid.size else train
            pred = model.predict(x[target])
            np.testing.assert_allclose(pred, intercept + x[target] @ list(weights.values()),
                                       rtol=1e-9, atol=1e-9)
            frame = d.iloc[target][bench.KEYS].rename(columns={"Participant": "participant_id"})
            frame = frame.assign(model=name, split=CV if valid.size else "Training",
                                 prediction=pred, absolute_error=abs(y[target]-pred))
            tables["predictions"].extend(frame.to_dict("records"))
    return equations


def summarise(t):
    p = t["predictions"]
    keys = ["model", "split", "participant_id", "difficulty_level"]
    if len(p) != 104*2*(len(MAIN)+len(MARGINS)) or p.duplicated(keys).any():
        raise ValueError("Incomplete or duplicate predictions")
    t["scores"] = pd.DataFrame([
        dict(model=m, split=s, **bench.metrics(g.difficulty_level.values, g.prediction.values,
                                               g.participant_id.values))
        for (m, s), g in p.groupby(["model", "split"])])
    cv = p[p.split == CV]
    for field, table in [("participant_id", "participant_errors"),
                         ("difficulty_level", "performance_by_level")]:
        t[table] = cv.groupby(["model", field]).absolute_error.mean().reset_index(name="mae")
    paired = t["participant_errors"].pivot(index="participant_id", columns="model", values="mae")
    paired["change"] = paired.Reduced - paired.Original
    t["prediction_differences"] = paired.reset_index()
    c = t["coefficients"]
    t["predictor_stability"] = (c[c.outer_excluded != "all"].groupby(["model", "predictor"])
                                .nonzero.agg(["sum", "mean"]).reset_index()
                                .rename(columns={"sum": "folds", "mean": "fraction"}))
    sel = t["selected_models"]
    t["combination_frequency"] = (sel[sel.outer_excluded != "all"].groupby(["model", "predictors"])
                                  .size().reset_index(name="folds"))
    refit = sel[sel.outer_excluded == "all"][["model", "size", "predictors"]]
    t["sensitivity_results"] = t["scores"].query("split == 'Cross-validation'").merge(refit)


def verify(t, directory):
    def previous(name):
        frame = pd.read_csv(directory / (name+".csv"))
        frame = frame[frame.condition == "Cognitive"]
        return frame[frame.algorithm == "Elastic Net"] if "algorithm" in frame else frame

    for name, fields, values in [
        ("validation_folds", ["outer_excluded", "participant_id"], ["inner_validation_fold"]),
        ("predictions", ["split", "participant_id", "session_id", "difficulty_level"], ["prediction"]),
        ("hyperparameters", ["outer_excluded"], PARAMS),
        ("scores", ["split"], ["mae", "r2", "accuracy_lt_0.25", "accuracy_lt_0.50", "outside_0_3"])]:
        now = t["selected_models" if name == "hyperparameters" else name]
        if "model" in now:
            now = now[now.model == "Original"]
        a, b = [df.set_index(fields)[values].sort_index() for df in (now, previous(name))]
        pd.testing.assert_frame_equal(a, b, check_dtype=False, atol=1e-9, rtol=1e-9)


def run(args):
    inputs = [args.features, args.split, args.workbook, args.manifest]
    reference = args.reference / "run_manifest.json"
    hashes = json.loads(reference.read_text())["sha256"]
    for path in inputs:
        if sha256(path.read_bytes()).hexdigest() != hashes[path.name]:
            raise ValueError(f"Different benchmark input: {path.name}")
    d = base.load_data(*inputs).query("condition_name == 'Cognitive'").reset_index(drop=True)
    if len(d) != 104 or d.Participant.nunique() != 26:
        raise ValueError("Expected 104 cognitive sessions from 26 development participants")
    tables = defaultdict(list)
    equations = compare(d, tables)
    t = {name: pd.DataFrame(rows) for name, rows in tables.items()}
    summarise(t)
    verify(t, args.reference)
    args.out.mkdir(exist_ok=True, parents=True)
    for name, frame in t.items():
        frame.to_csv(args.out / (name+".csv"), index=False)
    files = inputs + [Path(m.__file__) for m in (base.fe, base, bench)] + [Path(__file__)]
    info = dict(sha256={p.name: sha256(p.read_bytes()).hexdigest() for p in files},
                reference_manifest_sha256=sha256(reference.read_bytes()).hexdigest(),
                python=platform.python_version(), numpy=np.__version__, pandas=pd.__version__,
                sklearn=sklearn.__version__, predictors=base.ALL, levels=base.CODE_MAP,
                validation="Cognitive LOPO, grouped five-fold tuning, participant MAE",
                scaling="StandardScaler per training fold", margins=MARGINS,
                original_verified=True, n_configurations=len(grid()),
                min_size=int(t["selected_models"].query("outer_excluded == 'all'")["size"].min()))
    for name, obj in [("run_manifest", info), ("equations", equations)]:
        (args.out / (name+".json")).write_text(json.dumps(obj, indent=2, allow_nan=False)+"\n",
                                              encoding="utf-8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("features", "split", "workbook", "manifest", "reference", "out"):
        parser.add_argument("--"+key, type=Path, required=True)
    run(parser.parse_args())
