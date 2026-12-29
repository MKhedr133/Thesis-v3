"""Nested visual and auditory regression using the participant folds of script 16."""
import argparse
from hashlib import sha256
import importlib
import json
from pathlib import Path
import platform

from joblib import Parallel, delayed
import numpy as np
import pandas as pd
import sklearn
from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import ParameterGrid, GroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVR
from sklearn.tree import DecisionTreeRegressor

bench = importlib.import_module("16_compare_linear_algorithms")
base = bench.base
TREE = dict(max_depth=[2, 3, 4, 5], min_samples_leaf=[2, 4, 8])
GRIDS = {"Random Forest": dict(**TREE, max_features=["sqrt", 1.0]),
         "Decision Tree": TREE,
         "SVR": dict(C=[.1, 1, 10, 100], epsilon=[.05, .1, .25], gamma=[.01, .1, 1])}
CONDITIONS = ["Visual", "Auditory"]
CV = "Cross-validation"


def estimator(name, params):
    if name == "Random Forest":
        return RandomForestRegressor(n_estimators=500, bootstrap=True, random_state=42,
                                     criterion="squared_error", n_jobs=1, **params)
    if name == "Decision Tree":
        return DecisionTreeRegressor(criterion="squared_error", random_state=42, **params)
    if name == "SVR":
        return make_pipeline(StandardScaler(), SVR(kernel="rbf", **params))
    raise ValueError(name)


def folds_for(groups, saved, held):
    members = saved[saved.outer_excluded == held].set_index("participant_id").inner_validation_fold
    if not members.index.is_unique or set(members.index) != set(groups) or held in groups:
        raise ValueError("Invalid training participant membership")
    ids = members.loc[groups].to_numpy()
    folds = list(GroupKFold(5).split(groups, groups=groups))
    for k, (_, val) in enumerate(folds, 1):
        if not (ids[val] == k).all():
            raise ValueError("Inner split differs from script 16")
    return folds


def fit_fold(data, saved, held, name):
    valid = data.Participant == held
    train = data[~valid]
    target = data[valid] if held != "all" else train
    x = train[list(base.ALL)].to_numpy(float)
    y = train.difficulty_level.to_numpy(float)
    groups = train.Participant.to_numpy()
    folds = folds_for(groups, saved, held)
    key = dict(condition=data.condition_name.iloc[0], algorithm=name, outer_excluded=held)
    tuning = []
    for params in ParameterGrid(GRIDS[name]):
        pred = np.full(len(y), np.nan)
        for tr, va in folds:
            pred[va] = estimator(name, params).fit(x[tr], y[tr]).predict(x[va])
        mae = bench.metrics(y, pred, groups)["mae"]
        tuning.append({**key, **params, "inner_mae": mae})
    best = min(tuning, key=lambda row: row["inner_mae"])
    chosen = {k: best[k] for k in GRIDS[name]}
    model = estimator(name, chosen).fit(x, y)
    result = target[bench.KEYS].rename(columns={"Participant": "participant_id"})
    result = result.assign(condition=key["condition"], algorithm=name,
                           split="Training" if held == "all" else CV,
                           prediction=model.predict(target[list(base.ALL)].to_numpy(float)))
    return result, best, tuning


def load(args):
    inputs = [args.features, args.split, args.workbook, args.manifest]
    manifest = json.loads((args.reference/"run_manifest.json").read_text())
    for path in inputs:
        if sha256(path.read_bytes()).hexdigest() != manifest["sha256"][path.name]:
            raise ValueError(f"Different input from script 16: {path.name}")
    d = base.load_data(*inputs)
    folds = pd.read_csv(args.reference/"validation_folds.csv")
    p = pd.read_csv(args.reference/"predictions.csv")
    scores = pd.read_csv(args.reference/"scores.csv")
    reference = []
    tasks = []
    for condition in CONDITIONS:
        data = d[d.condition_name == condition]
        f = folds[folds.condition == condition]
        ids = data.Participant.unique().tolist() + ["all"]
        if set(ids) != set(f.outer_excluded) or len(ids) != 27 or len(data) != 104:
            raise ValueError("Unexpected outer splits")
        for held in ids:
            folds_for(data.loc[data.Participant != held, "Participant"].values, f, held)
        for split in [CV, "Training"]:
            ref = p[(p.condition == condition) & (p.algorithm == "Lasso") & (p.split == split)]
            keys = data[bench.KEYS].rename(columns={"Participant": "participant_id"})
            ref = keys.merge(ref, validate="one_to_one")
            if len(ref) != 104:
                raise ValueError("Incomplete Lasso reference")
            row = scores[(scores.condition == condition) & (scores.algorithm == "Lasso")
                         & (scores.split == split)].iloc[0]
            values = bench.metrics(ref.difficulty_level.values, ref.prediction.values,
                                   ref.participant_id.values)
            for k, v in values.items():
                np.testing.assert_allclose(v, row[k], atol=1e-9, rtol=1e-9)
            reference.append(ref)
        tasks.extend((data, f, held, model) for model in GRIDS for held in ids)
    return reference, tasks, folds[folds.condition.isin(CONDITIONS)]


def compute(args):
    reference, tasks, folds = load(args)
    results = Parallel(n_jobs=args.jobs, verbose=5)(
        delayed(fit_fold)(*task) for task in tasks)
    frames, settings, grids = zip(*results)
    args.out.mkdir(exist_ok=True, parents=True)
    p = pd.concat([*reference, *frames], ignore_index=True)
    p["absolute_error"] = abs(p.prediction-p.difficulty_level)
    p.to_csv(args.out/"predictions.csv", index=False)
    folds.to_csv(args.out/"validation_folds.csv", index=False)
    pd.DataFrame(settings).to_csv(args.out/"hyperparameters.csv", index=False)
    pd.DataFrame([r for grid in grids for r in grid]).to_csv(args.out/"tuning_results.csv", index=False)


def score_table(p):
    rows = []
    for (condition, name, split), g in p.groupby(["condition", "algorithm", "split"]):
        scores = bench.metrics(g.difficulty_level.values, g.prediction.values, g.participant_id.values)
        rows.append(dict(condition=condition, algorithm=name, split=split, **scores))
    return pd.DataFrame(rows)


def summarise(args):
    out = args.out
    p = pd.read_csv(out/"predictions.csv")
    keys = ["condition", "algorithm", "split", "participant_id", "difficulty_level"]
    if len(p) != 1664 or p.duplicated(keys).any() or not np.isfinite(p.prediction).all():
        raise ValueError("Missing or repeated predictions")
    scores = score_table(p)
    cv = p[p.split == CV].copy()
    cv["signed_error"] = cv.prediction - cv.difficulty_level
    cv["within_half"] = 100*(cv.absolute_error < .5)
    level = cv.groupby(["condition", "algorithm", "difficulty_level"]).agg(
        median_prediction=("prediction", "median"), mae=("absolute_error", "mean"),
        mean_signed_error=("signed_error", "mean"), accuracy_lt_050=("within_half", "mean"))
    paired = cv.groupby(["condition", "algorithm", "participant_id"]).absolute_error.mean()
    errors = paired.reset_index(name="mae")
    ref = errors[errors.algorithm == "Lasso"].drop(columns="algorithm").rename(columns={"mae": "lasso"})
    diff = errors[errors.algorithm != "Lasso"].merge(ref, validate="many_to_one")
    diff["change"] = diff.mae - diff.lasso
    comparison = diff.groupby(["condition", "algorithm"]).agg(
        delta_mae=("change", "mean"), median_change=("change", "median"),
        best_change=("change", "min"), worst_change=("change", "max"),
        improved=("change", lambda x: (x < 0).sum()), worse=("change", lambda x: (x > 0).sum()),
        lasso_mae=("lasso", "mean")).reset_index()
    comparison["improvement_percent"] = -100*comparison.delta_mae/comparison.lasso_mae
    visual = cv[cv.condition == "Visual"]
    # Identify the previously documented session from the frozen baseline alone.
    case = visual[visual.algorithm == "Lasso"].nlargest(1, "prediction").iloc[0]
    if case.difficulty_level != 3 or not np.isclose(case.prediction, 5.325601, atol=1e-5):
        raise ValueError("Unexpected Lasso reference for the visual sensitivity analysis")
    mask = (visual.participant_id == case.participant_id) & (visual.session_id == case.session_id)
    mask &= visual.difficulty_level == case.difficulty_level
    if mask.sum() != 4:
        raise ValueError("Expected one matched prediction per algorithm")
    settings = pd.read_csv(out/"hyperparameters.csv")
    boundaries = []
    for (condition, name), group in settings[settings.outer_excluded != "all"].groupby(
            ["condition", "algorithm"]):
        for param, values in GRIDS[name].items():
            if param == "max_features":
                continue
            column = pd.to_numeric(group[param])
            boundaries.append(dict(condition=condition, algorithm=name, parameter=param,
                                   low=min(values), high=max(values), folds=len(group),
                                   at_low=int((column == min(values)).sum()),
                                   at_high=int((column == max(values)).sum())))
    outputs = dict(grid_boundaries=pd.DataFrame(boundaries), scores=scores, model_comparison=comparison, participant_errors=errors,
                   participant_differences=diff, performance_by_level=level.reset_index(),
                   extreme_prediction=visual[mask], sensitivity_results=score_table(visual[~mask]))
    for key, frame in outputs.items():
        frame.to_csv(out/(key+".csv"), index=False)
    files = [args.features, args.split, args.workbook, args.manifest, Path(__file__),
             Path(base.__file__), Path(base.fe.__file__), Path(bench.__file__)]
    files.extend(args.reference/n for n in ("scores.csv", "predictions.csv", "validation_folds.csv",
                                            "run_manifest.json"))
    info = dict(sha256={p.name: sha256(p.read_bytes()).hexdigest() for p in files},
                python=platform.python_version(), sklearn=sklearn.__version__,
                numpy=np.__version__, pandas=pd.__version__, predictors=base.ALL,
                validation="LOPO with grouped five-fold tuning by participant MAE",
                seed=42, trees=500, grids=GRIDS, levels=base.CODE_MAP,
                sensitivity="One visual session omitted from scoring only. MAE weighted by participant.")
    (out/"run_manifest.json").write_text(json.dumps(info, indent=2)+"\n", encoding="utf-8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("features", "split", "workbook", "manifest", "reference", "out"):
        parser.add_argument("--"+key, type=Path, required=True)
    parser.add_argument("--jobs", type=int, default=-1)
    args = parser.parse_args()
    compute(args)
    summarise(args)
