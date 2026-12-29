"""Nested participant validation of sparse sensory Lasso equations."""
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
PARAMS = ["alpha"]
CV = "Cross-validation"


shared = importlib.import_module("18_reduce_cognitive_elastic_net")
CONDITIONS = ["Visual", "Auditory"]


def grid():
    original = [p["alpha"] for p in base.parameter_grid("LASSO")]
    extra = [float(a) for a in np.logspace(-4, 0, 100)
             if not np.isclose(a, original, rtol=1e-12, atol=0).any()]
    return [(dict(alpha=a), a in original) for a in original + extra]


def evaluate(x, y, groups, folds, held, tables):
    rows = []
    for params, original in grid():
        pred = np.full(len(y), np.nan)
        for train, valid in folds:
            model = base.fit("LASSO", params, x[train], y[train])
            pred[valid] = model.predict(x[valid])
        model = base.fit("LASSO", params, x, y)
        weights = model[-1].coef_
        active = "|".join(f for f, b in zip(base.ALL, weights) if b != 0)
        rows.append(dict(outer_excluded=held, **params, original_grid=original,
                         **shared.inner_scores(y, pred, groups), size=np.count_nonzero(weights),
                         predictors=active))
        if held == "all":
            for name, value in zip(base.ALL, weights):
                tables["coefficient_paths"].append(dict(**params, predictor=name,
                                                       standardised_coefficient=value))
    return pd.DataFrame(rows)


def select(rows):
    rows = rows[rows["size"] > 0]
    if not rows.original_grid.any():
        raise ValueError("No non-constant original candidate")
    best = rows.loc[rows.mae.idxmin()]
    original = rows[rows.original_grid]
    chosen = {"Original": original.loc[original.mae.idxmin()], "Minimum MAE": best}
    limits = {"Reduced": best.mae + best.se}
    limits.update({name: best.mae * (1 + margin) for name, margin in MARGINS.items()})
    for name, limit in limits.items():
        eligible = rows[rows.mae <= limit]
        chosen[name] = eligible.sort_values(["size", "mae", "r2", "alpha"],
                                            ascending=[True, True, False, True]).iloc[0]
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
        rows["eligible"] = (rows["size"] > 0) & (rows.mae <= limits["Reduced"])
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
            model = base.fit("LASSO", row[PARAMS].to_dict(), x[train], y[train])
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


def verify(t, directory, condition):
    def previous(name):
        frame = pd.read_csv(directory / (name+".csv"))
        frame = frame[frame.condition == condition]
        return frame[frame.algorithm == "Lasso"] if "algorithm" in frame else frame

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
    data = base.load_data(*inputs)
    combined = defaultdict(list)
    equations = {}
    for condition in CONDITIONS:
        d = data[data.condition_name == condition].reset_index(drop=True)
        if len(d) != 104 or d.Participant.nunique() != 26:
            raise ValueError("Expected 104 sessions per condition")
        rows = defaultdict(list)
        equations[condition] = compare(d, rows)
        t = {name: pd.DataFrame(records) for name, records in rows.items()}
        shared.summarise(t)
        verify(t, args.reference, condition)
        cv = t["predictions"].query("split == 'Cross-validation'").copy()
        cv["signed_error"] = cv.prediction - cv.difficulty_level
        cv["within_half"] = 100*(cv.absolute_error < .5)
        t["performance_by_level"] = cv.groupby(["model", "difficulty_level"]).agg(
            median_prediction=("prediction", "median"), mae=("absolute_error", "mean"),
            mean_signed_error=("signed_error", "mean"), accuracy_lt_050=("within_half", "mean")
        ).reset_index()
        if condition == "Visual":
            extreme = cv[cv.model == "Original"].nlargest(1, "prediction").iloc[0]
            if not np.isclose(extreme.prediction, 5.325601, atol=1e-5):
                raise ValueError("Unexpected extreme reference prediction")
            match = ((cv.participant_id == extreme.participant_id) &
                     (cv.session_id == extreme.session_id) &
                     (cv.difficulty_level == extreme.difficulty_level))
            t["extreme_prediction"] = cv[match]
            t["sensitivity_without_extreme"] = pd.DataFrame([
                dict(model=m, **bench.metrics(g.difficulty_level.values, g.prediction.values,
                                              g.participant_id.values))
                for m, g in cv[~match].groupby("model")])
        for name, frame in t.items():
            combined[name].append(frame.assign(condition=condition))
    args.out.mkdir(parents=True, exist_ok=True)
    for name, frames in combined.items():
        pd.concat(frames, ignore_index=True).to_csv(args.out/(name+".csv"), index=False)
    files = inputs + [Path(m.__file__) for m in (shared, bench, base, base.fe)] + [Path(__file__)]
    info = dict(sha256={p.name: sha256(p.read_bytes()).hexdigest() for p in files},
                reference_manifest_sha256=sha256(reference.read_bytes()).hexdigest(),
                python=platform.python_version(), numpy=np.__version__, pandas=pd.__version__,
                sklearn=sklearn.__version__, predictors=base.ALL, levels=base.CODE_MAP,
                validation="LOPO, grouped five-fold tuning, participant MAE, nonconstant fits only",
                scaling="StandardScaler per training fold", margins=MARGINS,
                original_verified=True, n_configurations=len(grid()))
    for name, obj in (("run_manifest", info), ("equations", equations)):
        (args.out/(name+".json")).write_text(json.dumps(obj, indent=2, allow_nan=False)+"\n",
                                           encoding="utf-8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("features", "split", "workbook", "manifest", "reference", "out"):
        parser.add_argument("--"+key, type=Path, required=True)
    run(parser.parse_args())
