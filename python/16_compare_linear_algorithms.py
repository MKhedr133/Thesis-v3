"""Compare four regressions separately for each condition using development data."""
import argparse
from hashlib import sha256
import importlib
import json
from pathlib import Path
import platform

import numpy as np
import pandas as pd
import sklearn
from sklearn.model_selection import GroupKFold, LeaveOneGroupOut

base = importlib.import_module("14_compare_linear_models")
ALGORITHMS = {"MLR": "OLS", "Ridge": "Ridge", "Lasso": "LASSO", "Elastic Net": "Elastic Net"}
KEYS = ["Participant", "session_id", "difficulty_level"]


def metrics(y, pred, groups):
    values = base.metrics(y, pred, groups)
    values.pop("accuracy_lt_0.75", None)
    values["outside_0_3"] = int(np.count_nonzero((pred < 0) | (pred > 3)))
    return values


def tune(family, x, y, groups, folds, context, log):
    """Pool inner predictions before averaging errors by participant."""
    if family == "OLS":
        return {}
    candidates = []
    for params in base.parameter_grid(family):
        pred = np.full(len(y), np.nan)
        for train, valid in folds:
            model = base.fit(family, params, x[train], y[train])
            pred[valid] = model.predict(x[valid])
        mae = metrics(y, pred, groups)["mae"]
        log.append({**context, **params, "inner_mae": mae})
        candidates.append((mae, params))
    return min(candidates, key=lambda pair: pair[0])[1]


def compare(data, tables, equations):
    condition = data.condition_name.iloc[0]
    x = data[list(base.ALL)].to_numpy(float)
    y = data.difficulty_level.to_numpy(float)
    groups = data.Participant.to_numpy()
    predictions = {name: np.full(len(y), np.nan) for name in ALGORITHMS}
    equations[condition] = {}
    splits = list(LeaveOneGroupOut().split(x, y, groups))
    # The last fit uses all development participants for the exported equation.
    splits.append((np.arange(len(y)), np.array([], dtype=int)))
    for train, valid in splits:
        fold = str(groups[valid[0]]) if valid.size else "all"
        inner = list(GroupKFold(5).split(x[train], y[train], groups[train]))
        for number, (_, check) in enumerate(inner, 1):
            for participant in np.unique(groups[train][check]):
                tables["validation_folds"].append(dict(
                    condition=condition, outer_excluded=fold,
                    participant_id=participant, inner_validation_fold=number))
        for name, family in ALGORITHMS.items():
            key = dict(condition=condition, algorithm=name)
            context = dict(**key, outer_excluded=fold)
            params = tune(family, x[train], y[train], groups[train], inner,
                          context, tables["tuning_results"])
            model = base.fit(family, params, x[train], y[train])
            intercept, rows = base.coefficients(model, base.ALL)
            weights = {row["predictor"]: row["coefficient"] for row in rows}
            tables["hyperparameters"].append({
                **context, **params, "nonzero": sum(row["nonzero"] for row in rows)})
            target = valid if valid.size else train
            pred = model.predict(x[target])
            np.testing.assert_allclose(pred, intercept + x[target] @ list(weights.values()),
                                       rtol=1e-9, atol=1e-9)
            if valid.size:
                predictions[name][valid] = pred
                continue
            equations[condition][name] = dict(intercept=intercept, coefficients=weights)
            tables["coefficients"].extend({**key, "intercept": intercept, **row}
                                          for row in rows)
            for split, estimates in (("Training", pred), ("Cross-validation", predictions[name])):
                info = dict(**key, split=split)
                tables["scores"].append({**info, **metrics(y, estimates, groups)})
                frame = data[KEYS].rename(columns={"Participant": "participant_id"})
                frame = frame.assign(**info, prediction=estimates, absolute_error=abs(y-estimates))
                tables["predictions"].extend(frame.to_dict("records"))
                for pid, error in frame.groupby("participant_id").absolute_error.mean().items():
                    tables["participant_errors"].append(dict(**info, participant_id=pid, mae=error))


def run(args):
    inputs = [args.features, args.split, args.workbook, args.manifest]
    data = base.load_data(*inputs)
    tables = {name: [] for name in ("scores", "participant_errors", "predictions",
                                    "coefficients", "validation_folds", "tuning_results",
                                    "hyperparameters")}
    equations = {}
    for condition in base.fe.CONDITIONS:
        print(condition, flush=True)
        compare(data[data.condition_name == condition], tables, equations)
    out = args.out
    out.mkdir(parents=True, exist_ok=True)
    for name, rows in tables.items():
        frame = pd.DataFrame(rows)
        if name == "participant_errors":
            keys = ["condition", "split", "participant_id"]
            ref = frame[frame.algorithm == "MLR"][keys + ["mae"]].rename(columns={"mae": "mlr"})
            frame = frame.merge(ref, on=keys, validate="many_to_one")
            frame["difference_from_mlr"] = frame.mae - frame.mlr
        frame.to_csv(out / f"{name}.csv", index=False)
    files = inputs + [Path(m.__file__) for m in (base, base.fe)] + [Path(__file__)]
    manifest = dict(sha256={p.name: sha256(p.read_bytes()).hexdigest() for p in files},
                    python=platform.python_version(), sklearn=sklearn.__version__,
                    numpy=np.__version__, pandas=pd.__version__, predictors=base.ALL,
                    age_group_old={"Young": 0, "Old": 1}, levels=base.CODE_MAP,
                    validation="LOPO, inner GroupKFold(5), participant-balanced MAE",
                    scaling="StandardScaler fitted per training fold",
                    r2="pooled", prediction="unrounded and unclipped",
                    outer_excluded_all="refit on all development participants")
    for name, obj in (("equations", equations), ("run_manifest", manifest)):
        (out / f"{name}.json").write_text(json.dumps(obj, indent=2, allow_nan=False)+"\n",
                                         encoding="utf-8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for option in ("features", "split", "workbook", "manifest", "out"):
        parser.add_argument("--"+option, type=Path, required=True)
    run(parser.parse_args())
