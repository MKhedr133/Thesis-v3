from pathlib import Path
import numpy as np, json
from sklearn.decomposition import PCA

root = Path(__file__).resolve().parents[1] / "outputs/explainability"


def load(name):
    return json.loads((root / name).read_text())


d = dict(meta=load("full.json"), cases=load("cases.json"), fuzzy=load("auditory.json"))
m = d["meta"]
s = dict(
    schema="auditory-shap-comparison-v1",
    population="development",
    model="auditory",
    developmentParticipants=26,
    developmentObservations=104,
    byReferenceStage={},
)
c = dict(
    schema="auditory-cd-exploratory-v1",
    population="reserved_test_exploratory",
    reservedTestParticipantsUsed=0,
    participants=26,
    observations=104,
    testParticipantsDisplayed=2,
    testParticipantsUsedForFitting=0,
    clusterMap=dict(type="pca-development"),
)
a = dict(
    schema="auditory-abcd-unified-exploratory-v1",
    scientificStatus="exploratory_previously_inspected_reserved_test_cases",
    participants=["P06", "P07"],
    cd=c,
    shapComparison=s,
)
keys = m["features"]
order = [
    keys.index(k)
    for k in (
        "self_reported_mental_demand",
        "age_group_old",
        "median_product_search_duration_seconds",
        "median_head_rotation_during_search_degrees",
    )
]
features = [keys[i] for i in order]
names = ["Mental demand", "Age group", "Time to locate target", "Head turning"]
units = ["score /10", "0 younger, 1 older", "seconds", "degrees"]
eq = json.loads((root / "parameters.json").read_text())["Auditory"]
b = np.array([eq["beta"][k] for k in features])
A = eq["intercept"]
rows = [x for x in d["cases"] if x["condition"] == "Auditory"]
train = [x for x in rows if x["split"] == "train"]
cases = [x for x in rows if x["id"] in ["P06", "P07"]]
assert (
    len(train) == 104 and len(cases) == 8 and all(x["split"] == "test" for x in cases)
)


def vals(x):
    return np.array(
        [next(t["value"] for t in x["values"] if t["feature"] == k) for k in features]
    )


X = np.array(list(map(vals, train)))
codes = ["0", "2", "6", "10"]
s.update(features=names, coefficients=b, intercept=A)
for i, code in enumerate(codes):
    mu = X[[x["level"] == i for x in train]].mean(axis=0)
    s["byReferenceStage"][code] = dict(
        meanFeatures=mu,
        referencePrediction=A + mu @ b,
        observations=[
            dict(stage=codes[x["level"]], values=v, contributions=(v - mu) * b)
            for v, x in zip(X, train)
        ],
    )
c["tree"] = load("tree.json")


def leaf(v):
    node = c["tree"]
    while "feature" in node:
        node = node[
            (
                "left"
                if v[features.index(node["feature"])] <= node["threshold"]
                else "right"
            )
        ]
    return node


scale = np.array(m["scale"])[order]
centres = np.array(m["cluster_centres"])[:, order]
c["features"] = [dict(key=k, maximum=v) for k, v in zip(features, scale)]
c["profiles"] = [
    dict(cluster=j + 1, centre=v, constant=m["constants"][j])
    for j, v in enumerate(centres)
]
pca = PCA(2).fit(X / scale)


def point(v):
    x, y = pca.transform([v / scale])[0]
    return dict(x=x, y=y)


def obs(x):
    return next(
        o for o in d["fuzzy"] if o["id"] == x["id"] and o["level"] == x["level"]
    )


def project(x):
    return dict(**point(vals(x)), memberships=obs(x)["memberships"])


c["clusterMap"].update(
    points=list(map(project, train)),
    selectedPoints=list(map(project, cases)),
    centres=list(map(point, centres)),
    explainedVariance=pca.explained_variance_ratio_,
)
c["cases"] = []
a["records"] = []
for j, x in enumerate(cases):
    v = vals(x)
    o = obs(x)
    i = x["level"]
    code = codes[i]
    np.testing.assert_allclose(leaf(v)["value"], o["tree"])
    group = s["byReferenceStage"][code]
    mm = [
        dict(Name=k, Observed=h, ShapContribution=w, Unit=u)
        for k, h, w, u in zip(names, v, (v - group["meanFeatures"]) * b, units)
    ]
    a["records"].append(
        dict(
            ParticipantId=x["id"],
            Case="A" if x["id"] == "P06" else "B",
            DifficultyStage=f"Difficulty Stage {i} (D{code})",
            Regression=dict(
                Prediction=o["teacher"],
                ReferencePrediction=group["referencePrediction"],
                Measurements=mm,
            ),
        )
    )
    grid = np.linspace(*np.array(m["output_centres"])[[0, -1]], 4001)
    agg = np.zeros_like(grid)
    rules = []
    for r, w in zip(m["rules"], o["activation"]):
        label = r["consequent"]
        idx = m["vocabulary"].index(label)
        agg = np.maximum(
            agg, np.minimum(w, np.interp(grid, m["output_centres"], np.eye(5)[idx]))
        )
        desc = " AND ".join(
            [
                ["Mental demand", "Age group", "Time to target", "Head turning"][
                    features.index(k)
                ]
                + " is "
                + " or ".join(options)
                for k, options in r["antecedent"]
            ]
        )
        rules.append(
            dict(
                leaf=r["source_leaf_ids"][0],
                activation=w,
                consequent=label,
                antecedent="IF " + desc + " THEN difficulty term " + label,
            )
        )
    mam = dict(
        status=o["status"],
        outputTerms=5,
        crispLeaf=leaf(v)["leaf"],
        prediction=o["mamdani"],
        rules=rules,
        outputCurve=dict(x=grid, y=agg),
    )
    sug = dict(
        status="OK",
        prediction=o["sugeno"],
        memberships=o["memberships"],
        contributions=np.array(o["memberships"]) * m["constants"],
    )
    c["cases"].append(
        dict(
            example=x["id"],
            stage=code,
            measurements=v,
            originalPrediction=o["teacher"],
            mapPointIndex=j,
            mamdani=mam,
            sugeno=sug,
        )
    )
a["provenance"] = c["provenance"] = {
    "model": "Updated auditory Lasso and refitted surrogates"
}
c["limitations"] = [
    "Exploratory examples only. Age group centres represent proportions, not individual ages."
]
data = json.dumps(a, allow_nan=False, default=lambda v: v.tolist())
(root / "updated.json").write_text(data)
folder = root.parents[1] / "prototype/updated"
html = (folder.parent / "auditory/index.html").read_text(encoding="utf-8")
import re

html = re.sub(
    "<meta http-equiv=.*?>",
    """<meta http-equiv="Content-Security-Policy" content="default-src 'none'; script-src 'unsafe-inline'; style-src 'unsafe-inline'; img-src data:; form-action 'none'">""",
    html,
)
html = html.replace(
    '<link rel="stylesheet" href="./viewer.css">',
    "<style>"
    + (folder.parent / "auditory/viewer.css").read_text(encoding="utf-8")
    + "</style>",
)
# Apply review controls to the updated export only.
def insert_once(anchor, replacement):
    global html
    if html.count(anchor) != 1:
        raise ValueError(f"Unexpected viewer template at {anchor}")
    html = html.replace(anchor, replacement)


insert_once("</head>", "<style>" + (folder / "review.css").read_text(encoding="utf-8") + "</style></head>")
anchor = html.index("</label>", html.index('id="stage"')) + len("</label>")
html = html[:anchor] + '<span>Regression estimate<strong id="session-estimate" aria-live="polite"></strong></span>' + html[anchor:]
for target, button, label in [
    ('<button id="cd-tree-expand"', "fit-path", "Fit original path"),
    ('<div id="shap-beeswarm"', "reset-comparison", "Reset comparison"),
]:
    insert_once(target, f'<button type="button" id="{button}">{label}</button>' + target)
insert_once(
    '<div id="cd-scatter"',
    '<p>Shopping sessions are grouped according to similarities in mental demand, '
    'head rotation during search, time to locate a product and age group. '
    'The clusters do not represent difficulty levels.</p><div id="cd-scatter"',
)
for original, revised in [
    ("Comparison with other observations", "Comparison with other shopping sessions"),
    ("Prediction difficulty level categories", "Predicted difficulty categories"),
    ("Reasoning / additional observations", "Reasoning and observations"),
    ("Optional clinical rationale", "Reason for your decision (optional)"),
    ("Next-session difficulty level", "Difficulty level for the next session"),
    ("</textarea>", "</textarea><small>Decisions and notes are kept separately for each session and method until you close or reload this page.</small>"),
]:
    insert_once(original, revised)
for f in ["viewer.js", "viewer-cd.js"]:
    html = html.replace(
        f'<script defer src="./{f}"></script>',
        "<script>" + (folder / f).read_text(encoding="utf-8") + "</script>",
    )
html = html.replace(
    "</body>",
    """<script>document.addEventListener("DOMContentLoaded",()=>{const t=new DataTransfer(),el=document.querySelector("#data-file");t.items.add(new File([JSON.stringify("""
    + data.replace("<", r"\u003c")
    + """)],"updated.json"));el.files=t.files;el.dispatchEvent(new Event('change'));document.querySelector('.load').hidden=true;})</script></body>""",
)
(root / "Auditory_interface.html").write_text(html, encoding="utf-8")
