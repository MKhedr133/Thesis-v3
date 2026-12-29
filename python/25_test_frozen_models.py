"""Score the three saved reduced equations without fitting or selecting models."""
import argparse
from hashlib import sha256
import importlib
import json
from pathlib import Path

import numpy as np
import pandas as pd

base = importlib.import_module("14_compare_linear_models")
style = importlib.import_module("17_plot_linear_algorithms")
plt = style.plt
KEY = ["participant_id", "session_id", "difficulty_level"]


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def predict(data, equation):
    weights = pd.Series(equation["coefficients"])
    if set(weights.index) != set(base.ALL) or weights.ne(0).sum() != 4:
        raise ValueError("Expected four active predictors from the frozen feature set")
    result = data[weights.index] @ weights + equation["intercept"]
    if not np.isfinite(result).all():
        raise ValueError("Non-finite prediction")
    return result


def score(frame):
    result = base.metrics(frame.difficulty_level, frame.prediction, frame.participant_id)
    result.pop("accuracy_lt_0.75", None)
    result["outside_0_3"] = int((~frame.prediction.between(0, 3)).sum())
    return result


def evaluate(root, inputs, measurements):
    split = inputs/"participant_holdout_split.csv"
    book = inputs/"TMTB_Data.xlsx"
    features = measurements/"trial_features.csv"
    manifest = measurements/"feature_extraction_manifest.json"
    files = [split, book, manifest, measurements/"trial_features_train.csv"]
    hashes = {p.name: digest(p) for p in files}
    if digest(features) != json.loads(manifest.read_text())["trial_features_sha256"]:
        raise ValueError("Full CSV differs from extraction manifest")
    data, _ = base.fe.load(features, split, book, cohort="all")
    data["age_group_old"] = data.Group.map({"Old": 1, "Young": 0})
    data = data.rename(columns={"Participant": "participant_id"})
    reserved = pd.read_csv(split).query("split == 'test'").participant_id
    results, scores, provenance = [], [], {}
    for name in style.COLOURS:
        cog = name == "Cognitive"
        folder = root/("cognitive_elastic_net_reduction" if cog else "sensory_lasso_reduction")
        source = json.loads((folder/"run_manifest.json").read_text())["sha256"]
        if any(source[k] != v for k, v in hashes.items()):
            raise ValueError("Development input hash mismatch")
        equations = json.loads((folder/"equations.json").read_text())
        eq = (equations if cog else equations[name])["Reduced"]
        provenance[name] = {f: digest(folder/f) for f in
                            ("equations.json", "predictions.csv", "run_manifest.json")}
        saved = pd.read_csv(folder/"predictions.csv").query("model == 'Reduced'")
        if not cog:
            saved = saved[saved.condition == name]
        d = data[data.condition_name == name]
        mask = d.participant_id.isin(reserved)
        train, test = d[~mask], d[mask]
        expected = train.set_index(KEY).sort_index()
        for label in ("Training", "Cross-validation"):
            part = saved[saved.split == label].set_index(KEY).sort_index()
            if not part.index.equals(expected.index):
                raise ValueError("Development session mismatch")
            if label == "Training":
                np.testing.assert_allclose(predict(expected, eq), part.prediction, atol=1e-9, rtol=0)
            scores.append(dict(condition=name, split=label, **score(part.reset_index())))
        frame = test[KEY].copy()
        frame["condition"] = name
        frame["prediction"] = predict(test, eq)
        frame["error"] = frame.prediction - frame.difficulty_level
        frame["absolute_error"] = frame.error.abs()
        scores.append(dict(condition=name, split="Test", **score(frame)))
        results.append(frame)
    return pd.concat(results), pd.DataFrame(scores), dict(
        inputs=hashes, full_csv=digest(features), sources=provenance, script=digest(Path(__file__)))


def plots(p, scores, out):
    out.mkdir(exist_ok=True, parents=True)
    plt.rcParams.update({"pdf.fonttype": 42, "font.size": 9, "axes.spines.top": False,
                         "axes.spines.right": False})
    fig, axes = plt.subplots(1, 2, figsize=(7, 3.2))
    fig.subplots_adjust(top=.8, bottom=.16, wspace=.34)
    for ax, metric, title in zip(axes, ["mae", "r2"], ["MAE (difficulty levels)", "Pooled R²"]):
        for i, (name, colour) in enumerate(style.COLOURS.items()):
            values = scores[scores.condition == name].set_index("split")[metric]
            for j, label in enumerate(["Training", "Cross-validation", "Test"]):
                ax.bar(i+(j-1)*.25, values[label], .22, edgecolor=colour,
                       color=[colour+"22", colour+"88", colour][j])
        ax.set_xticks(range(3), style.COLOURS.keys())
        ax.set_ylabel(title)
        ax.axhline(0, color=style.INK, lw=.7)
        ax.grid(axis="y", alpha=.25)
        ax.set_axisbelow(True)
    fig.legend(handles=[style.Patch(color=style.INK+a, label=l) for a, l in
                        zip(["22","88","ff"], ["Training", "Cross-validation", "Test"])],
               loc="upper center", ncol=3, frameon=False)
    style.save(fig, out/"08_final_performance.pdf")
    fig, axes = plt.subplots(1, 3, figsize=(7, 3.1), sharey=True, layout="constrained")
    for ax, (name, colour) in zip(axes, style.COLOURS.items()):
        ax.plot([0, 3], [0, 3], "--", color=style.INK, lw=.9)
        for k, group in p[p.condition == name].groupby("difficulty_level"):
            ax.scatter(k+np.linspace(-.16,.16,6), group.prediction, color=colour, s=22)
            ax.hlines(group.prediction.median(), k-.23, k+.23, color=style.INK, lw=1.6)
        ax.set_xticks(range(4))
        ax.set_title(name, color=colour)
        ax.grid(axis="y", alpha=.25)
    axes[0].set_ylabel("Estimated difficulty level")
    axes[1].set_xlabel("Assigned difficulty level")
    style.save(fig, out/"09_test_predictions.pdf")


def run(root, inputs, measurements):
    p, scores, info = evaluate(root, inputs, measurements)
    out = root/"final_model_test"
    out.mkdir(exist_ok=True, parents=True)
    p.to_csv(out/"test_predictions.csv", index=False)
    scores.to_csv(out/"performance.csv", index=False)
    p.groupby(["condition", "participant_id"]).absolute_error.mean().to_csv(out/"participant_mae.csv")
    p.groupby(["condition","difficulty_level"]).agg(
        mae=("absolute_error","mean"), bias=("error","mean"),
        median_prediction=("prediction","median")).to_csv(out/"by_level.csv")
    (out/"run_manifest.json").write_text(json.dumps(info, indent=2))
    plots(p, scores, root/"modelling_figures")
    print(scores.round(4).to_string(index=False))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path("outputs"))
    parser.add_argument("--inputs", type=Path, default=Path("inputs"))
    parser.add_argument("--measurements", type=Path)
    args = parser.parse_args()
    run(args.root, args.inputs, args.measurements or args.root/"measurement_extraction"/"measurements")
