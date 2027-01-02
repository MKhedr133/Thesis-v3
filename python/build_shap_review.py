"""Export a private, offline review and appendix figures from saved results."""
import json
import math
from pathlib import Path
from statistics import mean

ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "outputs/explainability"
FEATURES = ["Mental demand", "Age group", "Time to locate target", "Head turning"]
CODES = ("0", "2", "6", "10")


def require(ok, message):
    if not ok:
        raise ValueError(message)


def sessions(data):
    cmp = data["shapComparison"]
    require(cmp["features"] == FEATURES and cmp["model"] == "auditory"
            and cmp["population"] == "development"
            and cmp["developmentParticipants"] == 26
            and cmp["developmentObservations"] == 104, "Unexpected reference")
    result = {}
    for record in data["records"]:
        case = record["Case"]
        require(case in ("A", "B"), "Unexpected case")
        level = [f"Difficulty Stage {i} (D{c})" for i, c in enumerate(CODES)].index(
            record["DifficultyStage"])
        key = (case, level)
        require(key not in result, "Duplicate session")
        ref = cmp["byReferenceStage"][CODES[level]]
        rows = [r["values"] for r in ref["observations"] if r["stage"] == CODES[level]]
        require(len(rows) == 26 and all(len(row) == 4 for row in rows), "Reference size")
        reg = record["Regression"]
        measures = reg["Measurements"]
        require([m["Name"] for m in measures] == FEATURES, "Measurement order")
        values = [m["Observed"] for m in measures]
        effects = [m["ShapContribution"] for m in measures]
        means = ref["meanFeatures"]
        base, estimate = reg["ReferencePrediction"], reg["Prediction"]
        require(len(means) == 4 and all(math.isfinite(x) for x in
                values + means + effects + [base, estimate]), "Unavailable measurement")
        require(values[1] in (0, 1) and all(math.isclose(mean(col), m, abs_tol=1e-9)
                for col, m in zip(zip(*rows), means)), "Invalid comparison")
        require(math.isclose(base, ref["referencePrediction"], abs_tol=1e-9)
                and math.isclose(base + sum(effects), estimate, abs_tol=1e-9),
                "Inconsistent estimate")
        result[key] = dict(case=case, level=level, values=values, effects=effects,
                           means=means, base=base, estimate=estimate)
    require(len(result) == 8, "Incomplete session set")
    return [result[k] for k in sorted(result)]


def export(source=SOURCE):
    from playwright.sync_api import sync_playwright
    import os
    records = sessions(json.loads((source / "updated.json").read_text(encoding="utf8")))
    out = source / "shap_review"
    out.mkdir(exist_ok=True)
    template = (ROOT / "prototype/shap_review/index.html").read_text(encoding="utf8")
    page_file = out / "review.html"
    page_file.write_text(template.replace("/*DATA*/[]", json.dumps(records)), encoding="utf8")
    with sync_playwright() as pw:
        browser = pw.chromium.launch(executable_path=os.getenv("REVIEW_CHROME"))
        page = browser.new_page(viewport={"width": 1240, "height": 900}, offline=True)
        page.goto(page_file.resolve().as_uri())
        page.wait_for_selector(".bar")
        for width in (360, 1240):
            page.set_viewport_size({"width": width, "height": 900})
            for i, record in enumerate(records):
                page.select_option("#session", str(i))
                require(page.locator("#estimate").inner_text() == f"{record['estimate']:.3f}"
                        and page.locator(".bar").count() == 4
                        and page.evaluate("document.documentElement.scrollWidth <= innerWidth"),
                        "Review layout or estimate")
        page.select_option("#session", "1")
        page.locator("#next summary").click()
        page.fill("#notes", "check")
        page.select_option("#decision", "2")
        page.locator("#measurements summary").click()
        require("older group" in page.locator("#definitions").inner_text(), "Missing comparison")
        page.select_option("#session", "0")
        require(not page.input_value("#notes") and not page.input_value("#decision"), "Notes crossed sessions")
        page.select_option("#session", "1")
        require(page.input_value("#notes") == "check" and page.input_value("#decision") == "2", "Note lost")
        page.reload()
        require(not page.input_value("#notes"), "Note persisted")
        page.emulate_media(media="print")
        height = page.evaluate("document.body.offsetHeight + 20")
        page.pdf(path=str(out / "review.pdf"), width="1240px", height=f"{height}px",
                 print_background=True)
        browser.close()
    figures(source, out)


def figures(source, out):
    import matplotlib.pyplot as plt
    import numpy as np
    import pandas as pd
    outer = pd.read_csv(source / "outer.csv")
    train = pd.read_csv(source / "contributions.csv").query("split == 'train'").copy()
    require(len(outer) == 104 and outer.id.nunique() == 26
            and (outer.id == outer.fold).all() and outer.split.eq("train").all()
            and outer.status.eq("OK").all()
            and outer.groupby("id")["level"].apply(lambda x: sorted(x) == list(range(4))).all(),
            "Expected complete grouped predictions")
    names = {
        "self_reported_mental_demand": "Mental demand",
        "median_product_search_duration_seconds": "Time to locate a product",
        "median_head_rotation_during_search_degrees": "Head rotation",
        "age_group_old": "Age group",
        "median_non_task_focus_seconds": "Focus on other objects",
        "median_reach_start_to_grab_seconds": "Reach duration",
        "correct_products_collected_percent": "Shopping performance",
        "median_time_between_grabs_seconds": "Time between grabs",
        "shopping_list_recheck_total_seconds": "List rechecking time",
    }
    conditions = ["Visual", "Auditory", "Cognitive"]
    require(set(train.condition_name) == set(conditions) and
            np.isfinite(train.contribution).all(), "Unexpected training data")
    fig, axes = plt.subplots(3, 1, figsize=(7, 6.4), sharex=True, layout="constrained")
    summary = []
    for ax, cond, colour in zip(axes, conditions, ["#205779", "#00716d", "#8b5021"]):
        group = train[train.condition_name == cond]
        require(group.feature.nunique() == 4 and set(group.participant_id) == set(outer.id)
                and group.groupby(["participant_id", "difficulty_level"]).size().eq(4).all()
                and len(group) == 416 and set(group.difficulty_level) == set(range(4))
                and not group.duplicated(["participant_id", "difficulty_level", "feature"]).any(),
                "Incomplete contributions")
        vals = group.contribution.abs().groupby(group.feature).mean().sort_values()
        summary.extend((cond, names[k], v) for k, v in vals.items())
        bars = ax.barh([names[k] for k in vals.index], vals, color=colour, height=.56)
        ax.bar_label(bars, fmt="%.3f", padding=4, fontsize=9)
        ax.set_title(cond, loc="left", weight="bold", fontsize=11)
        ax.spines[["right", "top"]].set_visible(False)
    axes[-1].set_xlim(0, max(x[2] for x in summary)*1.2)
    axes[-1].set_xlabel("Mean absolute contribution (difficulty levels)")
    fig.savefig(out / "contributions.pdf")
    plt.close(fig)
    pd.DataFrame(summary, columns=["condition", "predictor", "mean_abs"]).to_csv(
        out / "mean_absolute.csv", index=False)
    fig, axes = plt.subplots(1, 3, figsize=(9, 3.5), layout="constrained")
    cols = ["teacher", "tree", "mamdani", "sugeno"]
    require(np.isfinite(outer[cols]).all().all(), "Missing prediction")
    limits = [math.floor(outer[cols].min().min()), math.ceil(outer[cols].max().max())]
    scores = []
    for ax, method in zip(axes, cols[1:]):
        x, y = outer.teacher, outer[method]
        diff = (x-y).abs()
        scores.append((method, diff.groupby(outer.id).mean().mean(), diff.max(),
                       1 - diff.pow(2).sum()/((x-x.mean())**2).sum()))
        ax.plot(limits, limits, "--", color="#6a737c", lw=1)
        ax.scatter(x, y, s=14, alpha=.62, color="#006861", edgecolors="none")
        ax.set(xlim=limits, ylim=limits, aspect="equal", title=method.title())
    axes[0].set_ylabel("Approximation (levels)")
    fig.supxlabel("Regression estimate (difficulty levels)", fontsize=11)
    fig.savefig(out / "agreement.pdf")
    plt.close(fig)
    pd.DataFrame(scores, columns=["method", "mae", "maximum", "r2"]).to_csv(
        out / "agreement.csv", index=False)


if __name__ == "__main__":
    export()
