"""Plot all-grab descriptive trial features without fitting or changing a model."""

import argparse
import importlib
import json
from hashlib import sha256
from io import BytesIO
from pathlib import Path
from textwrap import fill
from zipfile import ZipFile

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages
from matplotlib.ticker import FixedLocator, MaxNLocator
import numpy as np
import pandas as pd

CONDITIONS = ("Visual", "Auditory", "Cognitive")
COLOURS = ("#0072B2", "#9C4500", "#007454")
MARKERS = ("o", "s", "^")
LEVELS = (0, 1, 2, 3)
FEATURES = (
    ("correct_products_collected_percent", "Percentage of correct products collected", "%", (0, 104), (0, 25, 50, 75, 100)),
    ("self_reported_mental_demand", "Mental demand rating", "0–10", (-.35, 10.35), (0, 2, 4, 6, 8, 10)),
    ("median_time_between_grabs_seconds", "Median duration between product grabs", "s", (0, 35), None),
    ("shopping_list_recheck_count", "Number of shopping list rechecks", "count", (0, 140), None),
    ("shopping_list_recheck_total_seconds", "Total duration of shopping list rechecks", "s", (0, 40), None),
    ("median_product_search_duration_seconds", "Median duration to locate a product", "s", (0, 4.2), None),
    ("median_non_task_focus_seconds", "Median duration of focus on non-task objects during search", "s", (-.015, .50), None),
    ("median_head_rotation_during_search_degrees", "Median total head rotation during search", "°", (0, 250), None),
    ("median_reach_start_to_grab_seconds", "Median duration to reach a product", "s", (0, 2.8), None),
    ("median_hand_travel_to_straight_distance_ratio", "Median ratio of reach path length to straight-line distance", "dimensionless", (1, 2.5), None),
)

FILENAMES = (
    "01_correct_products_collected.pdf",
    "02_mental_demand_rating.pdf",
    "03_duration_between_grabs.pdf",
    "04_shopping_list_recheck_count.pdf",
    "05_shopping_list_recheck_duration.pdf",
    "06_product_locating_duration.pdf",
    "07_non_task_focus_duration.pdf",
    "08_head_rotation_during_search.pdf",
    "09_reach_duration.pdf",
    "10_reach_path_ratio.pdf",
)

def load_trials(path):
    manifest_name = "feature_extraction_manifest.json"
    try:
        if path.suffix.lower() == ".zip":
            with ZipFile(path) as package:
                raw = package.read("trial_features.csv")
                manifest = json.loads(package.read(manifest_name))
        else:
            raw = path.read_bytes()
            manifest = json.loads(path.with_name(manifest_name).read_text(encoding="utf-8"))
    except (FileNotFoundError, KeyError) as error:
        raise ValueError("Supply the trial CSV with its extraction manifest or a ZIP containing both.") from error
    if (manifest.get("schema_version") != "fe04_all_grabs_v1"
            or manifest.get("search_and_reach_grab_scope") != "all_valid_product_grabs"
            or manifest.get("reach_requires_target_focus") is not True):
        raise ValueError("Run the extractor with --all-grabs before plotting this version.")
    digest = sha256(raw).hexdigest()
    if manifest.get("trial_features_sha256") != digest:
        raise ValueError("Trial CSV SHA-256 does not match its extraction manifest.")
    data = pd.read_csv(BytesIO(raw), float_precision="round_trip")
    if not {f[0] for f in FEATURES} <= set(data):
        raise ValueError("The trial CSV must contain all ten measurements.")
    if manifest.get("trial_count") != len(data):
        raise ValueError("Trial count does not match the extraction manifest.")
    keys = ["participant_id", "condition_name", "difficulty_level"]
    participants = data.participant_id.unique()
    expected = pd.MultiIndex.from_product((participants, CONDITIONS, LEVELS), names=keys)
    observed = pd.MultiIndex.from_frame(data[keys])
    if (len(participants) != 32 or len(data) != 384 or data.participant_id.isna().any()
            or not observed.is_unique or not observed.difference(expected).empty):
        raise ValueError("Expected one trial for each of 32 participants, three conditions and four levels.")
    if "recorded_difficulty_code" in data and not data.recorded_difficulty_code.eq(
            data.difficulty_level.map(dict(enumerate((0, 2, 6, 10))))).all():
        raise ValueError("Recorded difficulty codes disagree with study levels.")
    data = data.sort_values(keys)
    return data, digest, manifest


def training_trials(data, split_path, split_manifest_path, extraction_manifest=None):
    """Use the original split hash and exact participant identities, not a new split."""
    saved = json.loads(split_manifest_path.read_text(encoding="utf-8-sig"))
    split_digest = sha256(split_path.read_bytes()).hexdigest()
    if split_digest != saved.get("input_sha256", {}).get("split"):
        raise ValueError("Frozen split SHA-256 disagrees with the saved sensitivity manifest.")
    split = importlib.import_module("10_compare_extraction_settings").read_split(split_path)
    if set(data.participant_id) != set(split.participant_id):
        raise ValueError("Full-cohort participants disagree with the frozen split.")
    development = set(split.loc[split.split.eq("train"), "participant_id"])
    train = data.loc[data.participant_id.isin(development)].copy()
    if len(train) != 312 or set(train.participant_id) != development:
        raise ValueError("Expected 312 development sessions from the frozen 26 participants.")
    if "selected_scenario" in saved or saved.get("threshold_selected") is True:
        sensitivity = importlib.import_module("10_compare_extraction_settings")
        final = saved.get("selected_scenario")
        if (saved.get("threshold_selected") is not True
                or saved.get("final_configuration_check", {}).get("passed") is not True
                or extraction_manifest is None
                or extraction_manifest.get("extraction_settings") != saved["scenarios"].get(final)):
            raise ValueError("Full-cohort extraction must use the checked selected configuration.")
        for key in ("performance", "correct_lists"):
            if extraction_manifest.get("input_sha256", {}).get(key) != saved["input_sha256"][key]:
                raise ValueError(f"Full-cohort extraction input differs from checked development run: {key}")
        for key in ("02_extract_selected_features.py", "09_extract_final_features.py"):
            if extraction_manifest.get("code_sha256", {}).get(key) != saved["code_sha256"][key]:
                raise ValueError(f"Full-cohort extraction code differs from checked development run: {key}")
        sweep, _ = sensitivity.checked_saved_sweep(split_manifest_path.parent, split_path)
        sensitivity.assert_same_trials(train, sweep.loc[sweep.scenario.eq(final)], sensitivity.FEATURES)
    return train, split_digest


def feature_values(data, feature, condition, level):
    values = data.loc[
        data.condition_name.eq(condition) & data.difficulty_level.eq(level), feature
    ].dropna().to_numpy(dtype=float)
    if not np.isfinite(values).all():
        raise ValueError(f"Non-finite value: {feature}, {condition}, {level}")
    return np.sort(values)


def marks(ax, x, values, colour, marker):
    # Horizontal jitter is solely for visibility. All measured values are unchanged.
    offsets = (np.random.default_rng(31 + x).permutation(np.linspace(-.19, .19, len(values)))
               if len(values) > 1 else np.zeros(len(values)))
    ax.boxplot(values, positions=[x], widths=.48, whis=1.5, showfliers=False,
               patch_artist=True, manage_ticks=False,
               boxprops={"facecolor": colour, "alpha": .18, "edgecolor": colour},
               whiskerprops={"color": colour}, capprops={"color": colour},
               medianprops={"color": "#202630", "linewidth": 1.3})
    ax.scatter(x + offsets, values, marker=marker, s=12, linewidths=0,
               color=colour, alpha=.5, zorder=3)


def quantiles(values):
    return np.quantile(values, [.25, .50, .75]) if len(values) else (np.nan, np.nan, np.nan)


def draw(data, features, row_offset):
    height = 2.70 * len(features) + .35
    fig, axs = plt.subplots(len(features), 3, figsize=(7.1, height), squeeze=False,
                            sharex="col", sharey="row", layout="constrained")
    for row, (feature, label, unit, limits, ticks) in enumerate(features):
        groups = {(condition, level): feature_values(data, feature, condition, level)
                  for condition in CONDITIONS for level in LEVELS}
        observed = np.concatenate(list(groups.values()))
        if len(observed):
            pad = .04 * max(float(np.ptp(observed)), limits[1] - limits[0])
            lo, hi = float(observed.min()), float(observed.max())
            limits = (min(lo - pad, limits[0]), max(hi + pad, limits[1]))
        ylabel = label if unit == "count" else f"{label} ({unit})"
        axs[row, 0].set_ylabel(fill(ylabel, width=26, break_long_words=False, break_on_hyphens=False),
                              fontsize=9)
        for j, (condition, colour, marker) in enumerate(zip(CONDITIONS, COLOURS, MARKERS)):
            ax = axs[row, j]
            if row == 0:
                ax.set_title(condition, fontsize=9, weight="bold", color=colour)
            ax.set(xlim=(-.42, 3.42), ylim=limits, xticks=LEVELS)
            ax.yaxis.set_major_locator(FixedLocator(ticks) if ticks is not None
                                       else MaxNLocator(4, integer=unit == "count"))
            ax.tick_params(axis="y", left=j == 0, labelleft=j == 0, length=2.5, pad=3)
            ax.tick_params(axis="x", length=2.5, pad=2, labelbottom=row == len(features) - 1)
            ax.grid(axis="y", linewidth=.55, color="#e0e4e9")
            ax.set_axisbelow(True)
            for spine in ("top", "right"):
                ax.spines[spine].set_visible(False)
            if j:
                ax.spines["left"].set_visible(False)
            for level in LEVELS:
                values = groups[condition, level]
                if len(values):
                    marks(ax, level, values, colour, marker)
                if len(values) < 32:
                    ax.text(level, .97, f"n = {len(values)}", transform=ax.get_xaxis_transform(),
                            fontsize=7.0, va="top", ha="center", color="#202630", zorder=7,
                            bbox={"facecolor": "white", "edgecolor": "none", "pad": .35})
    fig.supxlabel("Assigned difficulty level", fontsize=10)
    return fig


def captions():
    return ("# Measurement distributions\n\n"
            "The figures describe all 384 sessions from 32 participants at assigned difficulty levels 0–3. "
            "They are descriptive, not evidence of prediction accuracy, and are not used to select "
            "thresholds or models. Each dot represents one usable session. Boxes show the middle 50%, "
            "central lines show medians, and whiskers extend to observations within 1.5 IQR. "
            "All observations are shown. Each group has up to 32 observations; n = 0 indicates no usable values. "
            "Missing measurements are not replaced with zeros. Each measurement uses the same vertical "
            "scale across conditions. Every valid product grab is eligible, including repeated and off-list "
            "grabs. Search and reach require recorded focus on the grabbed product. Reaching also requires "
            "detectable movement and the path ratio requires a usable hand path.\n\n")


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("source", type=Path, help="All-grab trial_features.csv or ZIP with its extraction manifest")
    p.add_argument("output_dir", type=Path, help="New figure directory")
    p.add_argument("--holdout-split", type=Path, help="Original MOD-09 participant split CSV")
    p.add_argument("--split-manifest", type=Path, help="Saved sensitivity manifest with the original split hash")
    args = p.parse_args(argv)
    if (args.holdout_split is None) != (args.split_manifest is None):
        p.error("--holdout-split and --split-manifest must be supplied together.")
    data, digest, manifest = load_trials(args.source)
    training = (training_trials(data, args.holdout_split, args.split_manifest, manifest)
                if args.holdout_split else None)
    stats = []
    for k, *_ in FEATURES:
        for condition in CONDITIONS:
            for level in LEVELS:
                v = feature_values(data, k, condition, level)
                q1, med, q3 = quantiles(v)
                stats.append((k, condition, level, len(v), 32-len(v), med, q1, q3))

    args.output_dir.mkdir(parents=True, exist_ok=False)
    if training is not None:
        training[0].to_csv(args.output_dir / "trial_features_train.csv", index=False, na_rep="")
    style = {"font.family": "DejaVu Sans", "font.size": 8, "axes.linewidth": .65, "pdf.fonttype": 42,
             "text.color": "#202630", "xtick.color": "#202630", "ytick.color": "#202630"}
    with plt.rc_context(style), PdfPages(args.output_dir / "descriptive_features_all.pdf",
                                       metadata={"Title": "Descriptive features from VR supermarket trials"}) as all_pdf:
        for i, (name, feature) in enumerate(zip(FILENAMES, FEATURES)):
            fig = draw(data, (feature,), i)
            all_pdf.savefig(fig)
            fig.savefig(args.output_dir / name)
            plt.close(fig)
    notes = [captions()]
    for name, (feature, label, unit, *_rest) in zip(FILENAMES, FEATURES):
        notes.extend([f"## {label} ({unit})", "", f"`{name}`", "",
                      "| Condition | Assigned level | n | Missing | Median | Q1 | Q3 |",
                      "|---|---:|---:|---:|---:|---:|---:|"])
        for k, condition, level, n, missing, med, q1, q3 in stats:
            if k == feature:
                values = " | ".join(f"{v:.4g}" if pd.notna(v) else "NA" for v in (med, q1, q3))
                notes.append(f"| {condition} | {level} | {n} | {missing} | {values} |")
        notes.append("")
    (args.output_dir / "figure_captions.md").write_text("\n".join(notes)+"\n", encoding="utf-8")
    provenance = {
        "source_schema": manifest["schema_version"],
        "search_and_reach_grab_scope": manifest["search_and_reach_grab_scope"],
        "reach_requires_target_focus": manifest["reach_requires_target_focus"],
        "trial_features_sha256": digest,
        "extraction_code_sha256": manifest.get("code_sha256", {}),
        "extraction_settings": manifest.get("extraction_settings"),
        "settings_status": manifest.get("settings_status", "not recorded"),
        "trial_count": len(data),
        "participant_count": int(data.participant_id.nunique()),
        "intended_use": "descriptive_reporting_not_model_evaluation",
        "plot_code_sha256": sha256(Path(__file__).read_bytes()).hexdigest(),
    }
    if training is not None:
        selection = json.loads(args.split_manifest.read_text(encoding="utf-8-sig"))
        provenance.update(split_sha256=training[1],
                          selected_scenario=selection.get("selected_scenario"),
                          development_configuration_checked=selection.get("threshold_selected") is True,
                          sensitivity_csv_sha256=selection.get("trial_sensitivity_sha256"),
                          training_trial_count=len(training[0]),
                          training_participant_count=int(training[0].participant_id.nunique()),
                          training_csv_sha256=sha256(
                              (args.output_dir / "trial_features_train.csv").read_bytes()).hexdigest())
    (args.output_dir / "plot_manifest.json").write_text(
        json.dumps(provenance, indent=2, allow_nan=False) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
