"""Offline explainability pipeline. Only run on private copies."""

import json, sys, hashlib
from pathlib import Path
import numpy as np, pandas as pd
import MOD_19_grouped_output_validation as g
import MOD_19_fcm_sugeno_stage2b as z
from sklearn.metrics import r2_score
from sklearn.tree import export_text
import matplotlib.pyplot as plt

p = Path(__file__).resolve().parents[1] / "outputs/explainability"


def require(cond, msg):
    if not cond:
        raise ValueError(msg)


def dump(name, d):
    (p / name).write_text(
        json.dumps(
            d,
            indent=2,
            allow_nan=False,
            default=lambda a: a.tolist() if hasattr(a, "tolist") else vars(a),
        )
    )


def decompose(train, x, b, a):
    require(set(train.split) == {"train"}, "reference contamination")
    means = (
        train.groupby("difficulty_level")[b.index]
        .mean()
        .loc[x.difficulty_level]
        .reset_index(drop=True)
    )
    effects = (x[b.index] - means) * b
    base = means @ b + a
    pred = x[b.index] @ b + a
    require(
        np.isfinite(pred).all() and np.isfinite(effects).all().all(),
        "Unavailable: missing measurements",
    )
    np.testing.assert_allclose(base + effects.sum(axis=1), pred, atol=1e-9, rtol=0)
    return pred, base, effects, means


def surrogate(train, evalset, b, a, tag):
    require(
        set(train.split) == {"train"} and set(train.condition_name) == {"Auditory"},
        "calibration",
    )
    train = train.copy()
    train["frozen_mlr_prediction"] = train[b.index] @ b + a
    train["difficulty_stage"] = train.difficulty_level
    train["difficulty_level"] = train.recorded_difficulty_code
    previous = g.MOD14.AUDITORY_PREDICTORS
    try:
        g.MOD14.AUDITORY_PREDICTORS = tuple(b.index)
        tree, c = g.train_one_fold(train)
    finally:
        g.MOD14.AUDITORY_PREDICTORS = previous
    y = train.frozen_mlr_prediction.to_numpy()
    vocab, centres, labels = g.SENSITIVITY.output_rule_labels(
        c["rules"], min(y), max(y), 5
    )
    grid = np.linspace(min(y), max(y), 4001)
    mg = g.SENSITIVITY.calculate_memberships(grid, centres)
    xx, maxima = z.STAGE1.scale_by_training_max(train[b.index].to_numpy())
    f = z.STAGE1.fit_fcm(xx, clusters=3)
    require(f.converged, "FCM convergence")
    constants, support = z.fit_zero_order_constants(y, f.memberships)
    u = z.STAGE1.membership_from_centres(
        evalset[b.index].to_numpy() / maxima, f.centres
    )
    np.testing.assert_allclose(u.sum(axis=1), 1)
    sug, parts = z.combine_rule_outputs(u, constants)
    np.testing.assert_allclose(sug, u @ constants)
    cart = tree.predict(evalset[b.index].to_numpy())
    out = []
    for i, (_, r) in enumerate(evalset.iterrows()):
        strengths = np.array(
            [
                g.MAMDANI.rule_strength(r, rule, c["partitions"])[0]
                for rule in c["rules"]
            ]
        )
        val, status, area = g.SENSITIVITY.infer_with_labels(
            strengths, labels, vocab, grid, mg
        )
        out.append(
            dict(
                id=r.participant_id,
                level=r.difficulty_level,
                fold=tag,
                split=r.split,
                teacher=r[b.index].astype(float) @ b + a,
                tree=cart[i],
                mamdani=val,
                status=status,
                sugeno=sug[i],
                activation=strengths.tolist(),
                memberships=u[i].tolist(),
                terms=labels,
            )
        )
        if tag == "full" and r.participant_id == "P06" and r.difficulty_level == 1:
            agg = np.maximum.reduce(
                [
                    np.minimum(w, mg[:, vocab.index(t)])
                    for w, t in zip(strengths, labels)
                ]
            )
            np.testing.assert_allclose(g.MAMDANI.centroid(grid, agg)[0], val)
            pd.DataFrame(dict(score=grid, aggregate=agg)).to_csv(
                p / "centroid.csv", index=False
            )
    dump(
        tag + ".json",
        dict(
            features=list(b.index),
            train_ids=sorted(train.participant_id.unique()),
            partitions=c["partitions"],
            rules=[
                dict(
                    rule,
                    consequent=t,
                    readable_rule=rule["readable_rule"].split(" THEN ")[0]
                    + " THEN predicted difficulty is "
                    + t,
                )
                for rule, t in zip(c["rules"], labels)
            ],
            output_centres=centres,
            vocabulary=vocab,
            cluster_centres=f.centres * maxima,
            scale=maxima,
            constants=constants,
            effective_n=support,
            objective=f.objective,
            iterations=f.iterations,
        ),
    )
    if tag == "full":
        t = tree.tree_

        def node(i):
            if t.children_left[i] < 0:
                return dict(leaf=i, value=t.value[i].item())
            return dict(
                feature=b.index[t.feature[i]],
                threshold=t.threshold[i],
                left=node(t.children_left[i]),
                right=node(t.children_right[i]),
            )

        dump("tree.json", node(0))
        (p / "tree.txt").write_text(export_text(tree, feature_names=list(b.index)))
        from sklearn.tree import plot_tree

        fig, ax = plt.subplots(figsize=(19, 6))
        plot_tree(
            tree,
            feature_names=list(b.index),
            filled=True,
            impurity=False,
            fontsize=8,
            ax=ax,
        )
        fig.savefig(p / "tree.pdf", bbox_inches="tight")
        plt.close(fig)
    return out


def run(root):
    d = root / "input"
    n = root / "new"
    p.mkdir(exist_ok=True, parents=True)
    manifest = json.loads((n / "final_model_test/run_manifest.json").read_text())
    for name, digest in {
        **manifest["inputs"],
        "trial_features.csv": manifest["full_csv"],
    }.items():
        require(
            hashlib.sha256((d / name).read_bytes()).hexdigest() == digest,
            "Frozen input mismatch: " + name,
        )
    ids = pd.read_csv(d / "participant_holdout_split.csv")
    raw = pd.read_csv(d / "trial_features.csv")
    require(
        ids.split.value_counts().to_dict() == {"train": 26, "test": 6}
        and len(raw) == 384,
        "split",
    )
    data = raw.merge(ids, validate="many_to_one").merge(
        pd.read_excel(d / "TMTB_Data.xlsx")[["Participant", "TMTB"]],
        left_on="participant_id",
        right_on="Participant",
        validate="many_to_one",
    )
    data["age_group_old"] = data.participant_group.map({"Old": 1, "Young": 0})
    require(
        len(data) == 384
        and data.groupby(
            ["participant_id", "condition_name", "difficulty_level"]
        ).ngroups
        == 384,
        "unique sessions",
    )
    require(
        data.difficulty_level.map({0: 0, 1: 2, 2: 6, 3: 10})
        .eq(data.recorded_difficulty_code)
        .all(),
        "stage",
    )
    tests = pd.read_csv(n / "final_model_test/test_predictions.csv")
    keys = ["participant_id", "session_id", "difficulty_level"]
    cv = []
    allrows = []
    params = {}
    for name in ["Auditory", "Visual", "Cognitive"]:
        folder = n / (
            "cognitive_elastic_net_reduction"
            if name == "Cognitive"
            else "sensory_lasso_reduction"
        )
        x = data[data.condition_name == name].reset_index(drop=True)
        tr = x[x.split == "train"]
        require(len(tr) == 104 and len(x) == 128, "size")
        for filename, digest in manifest["sources"][name].items():
            require(
                hashlib.sha256((folder / filename).read_bytes()).hexdigest() == digest,
                "Model mismatch: " + filename,
            )
        eq = json.loads((folder / "equations.json").read_text())
        eq = eq.get(name, eq)["Reduced"]
        b = pd.Series(eq["coefficients"])
        b = b[b != 0]
        a = eq["intercept"]
        require(len(b) == 4, "predictors")
        pred, base, effects, means = decompose(tr, x, b, a)
        if name == "Auditory":
            cases = []
            for idx, row in x.iterrows():
                cases.append(
                    dict(
                        condition=name,
                        id=row.participant_id,
                        level=row.difficulty_level,
                        split=row.split,
                        values=[dict(feature=k, value=row[k]) for k in b.index],
                    )
                )
            dump("cases.json", cases)
        params[name] = dict(
            intercept=a,
            beta=b.to_dict(),
            mean=tr[b.index].mean().to_dict(),
            sd=tr[b.index].std(ddof=0).to_dict(),
        )
        saved = tests[tests.condition == name].set_index(keys).prediction
        np.testing.assert_allclose(
            x.assign(pred=pred)
            .query('split=="test"')
            .set_index(keys)
            .pred.loc[saved.index],
            saved,
            atol=1e-9,
            rtol=0,
        )
        for j in b.index:
            allrows.append(
                x[
                    keys + ["condition_name", "split", "recorded_difficulty_code"]
                ].assign(
                    feature=j,
                    value=x[j],
                    standardised=(x[j] - tr[j].mean()) / tr[j].std(ddof=0),
                    reference=means[j],
                    base=base,
                    contribution=effects[j],
                    prediction=pred,
                )
            )
        if name != "Auditory":
            continue
        dump("auditory.json", surrogate(tr, x, b, a, "full"))
        coef = pd.read_csv(folder / "coefficients.csv").query(
            'condition=="Auditory" and model=="Reduced"'
        )
        saved = (
            pd.read_csv(folder / "predictions.csv")
            .query(
                'condition=="Auditory" and model=="Reduced" and split=="Cross-validation"'
            )
            .set_index(keys)
            .prediction
        )
        for pid in sorted(tr.participant_id.unique()):
            rows = coef[coef.outer_excluded == pid]
            beta = rows.set_index("predictor").coefficient
            beta = beta[beta != 0]
            intercept = rows.intercept.unique().item()
            v = tr[tr.participant_id == pid]
            np.testing.assert_allclose(
                v[beta.index] @ beta + intercept,
                saved.loc[v.set_index(keys).index],
                atol=1e-9,
                rtol=0,
            )
            cv.extend(surrogate(tr[tr.participant_id != pid], v, beta, intercept, pid))
    require(len(cv) == 104, "Missing outer predictions")
    dump("parameters.json", params)
    long = pd.concat(allrows)
    long.to_csv(p / "contributions.csv", index=False)
    long.query('split=="train"').groupby(
        ["condition_name", "feature", "difficulty_level"]
    ).contribution.agg(["mean", "median", lambda s: s.abs().mean()]).rename(
        columns={"<lambda_0>": "mean_abs"}
    ).to_csv(
        p / "summary.csv"
    )
    frame = pd.DataFrame(cv)
    frame.to_csv(p / "outer.csv", index=False)
    metrics = []
    for method in ["tree", "mamdani", "sugeno"]:
        f = frame.dropna(subset=[method])
        diff = (f.teacher - f[method]).abs()
        metrics.append(
            dict(
                method=method,
                n=len(f),
                mae=diff.groupby(f.id).mean().mean(),
                maximum=diff.max(),
                r2=r2_score(f.teacher, f[method]),
            )
        )
    print(metrics)
    dump("fidelity.json", metrics)
    dump(
        "inputs.json",
        {
            str(f.relative_to(root)): hashlib.sha256(f.read_bytes()).hexdigest()
            for f in [
                *d.glob("*.*"),
                *n.glob("*/equations.json"),
                *n.glob("*/coefficients.csv"),
                *n.glob("*/predictions.csv"),
                *n.glob("*/test_predictions.csv"),
            ]
        },
    )


if __name__ == "__main__":
    run(Path(sys.argv[1]))
