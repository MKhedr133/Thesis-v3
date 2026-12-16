#!/usr/bin/env python3
"""Run development-only all-grab extraction comparisons without selecting a threshold."""

from __future__ import annotations

import argparse
from dataclasses import asdict, dataclass, replace
import hashlib
import importlib
import json
from pathlib import Path

import numpy as np
import pandas as pd

fe02 = importlib.import_module("09_extract_final_features")
fe01 = fe02.fe01
fe04 = importlib.import_module("11_plot_descriptive_features")

CONDITIONS = fe04.CONDITIONS
TRIAL_KEY = list(fe02.TRIAL_ID)
FEATURES = fe02.FEATURE_ORDER[2:]


@dataclass(frozen=True)
class Settings:
    grab_duration_s: float = 0.20
    grab_merge_s: float = 0.10
    list_focus_s: float = 0.0
    target_focus_s: float = 0.0
    reach_floor_m_s: float = 0.05
    reach_peak_fraction: float = 0.05
    reach_sustained_s: float = 0.10
    path_displacement_m: float = 0.02
    use_previous_grab_release: bool = False


BASELINE = Settings()
OPTIONS = {
    "grab_duration_s": (0.10, 0.30),
    "grab_merge_s": (0.06, 0.20),
    "list_focus_s": (0.06, 0.10, 0.20),
    "target_focus_s": (0.06, 0.10, 0.20),
    "reach_floor_m_s": (0.03, 0.08),
    "reach_peak_fraction": (0.025, 0.10),
    "reach_sustained_s": (0.06, 0.20),
    "path_displacement_m": (0.01, 0.03),
    "use_previous_grab_release": (True,),
}
LABELS = {
    "grab_duration_s": "Minimum grab duration (s)",
    "grab_merge_s": "Maximum grab merge gap (s)",
    "list_focus_s": "Minimum list focus duration (s)",
    "target_focus_s": "Minimum target focus duration (s)",
    "reach_floor_m_s": "Absolute reach speed floor (m/s)",
    "reach_peak_fraction": "Reach threshold (% of peak speed)",
    "reach_sustained_s": "Minimum sustained movement (s)",
    "path_displacement_m": "Minimum straight-line displacement (m)",
    "use_previous_grab_release": "Previous grab boundary",
}
PLOTS = (
    ("grab_minimum_duration", 0, "Time between grabs (s)"),
    ("grab_merge_gap", 0, "Time between grabs (s)"),
    ("list_focus_minimum_duration", 1, "List rechecks (count)"),
    ("target_focus_minimum_duration", 3, "Product search time (s)"),
    ("reach_speed_floor", 6, "Reach time (s)"),
    ("reach_peak_speed_fraction", 6, "Reach time (s)"),
    ("reach_minimum_movement_duration", 6, "Reach time (s)"),
    ("reach_minimum_straight_line_distance", 7, "Hand path ratio (unitless)"),
    ("search_start_boundary", 3, "Product search time (s)"),
)
COLOURS = fe04.COLOURS
KEY = [*TRIAL_KEY, "recorded_difficulty_code"]


def digest(path):
    with Path(path).open("rb") as stream:
        result = hashlib.sha256()
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            result.update(block)
        return result.hexdigest()


def development_ids(split_path, historical):
    """Use the archived FE-03 input hash to catch even same-group ID swaps."""
    if (historical["participant_partition"] != "MOD-09 train only"
            or historical["development_participants"] != 26 or historical["trials"] != 312
            or historical["reserved_tracker_reads"] != 0
            or historical["scenarios"] != {n: asdict(cfg) for n, _, _, cfg, _ in scenarios()}):
        raise ValueError("Invalid historical sweep.")
    if digest(split_path) != historical["input_sha256"]["split"]:
        raise ValueError("Frozen split differs from the original FE-03 input.")
    manifest = json.loads(split_path.with_name("mod09_manifest.json").read_text(encoding="utf-8"))
    if (manifest["method_id"] != "age_stratified_26_train_6_test_holdout_v1"
            or manifest["random_seed"] != 20260920 or manifest["participant_count"] != 32
            or manifest["test_set_locked_for_final_evaluation"] is not True
            or manifest["test_set_allowed_during_model_development"] is not False
            or any(manifest[f"{key}_used_for_split_selection"] is not False
                   for key in ("outcomes", "condition", "difficulty", "tmt_b"))):
        raise ValueError("Unexpected MOD-09 manifest.")
    split = pd.read_csv(split_path, dtype=str)
    if not {"participant_id", "split"} <= set(split):
        raise ValueError("MOD-09 split requires participant_id and split columns.")
    if not split["participant_id"].fillna("").str.strip().str.fullmatch(r"[Pp]?[0-9]+").all():
        raise ValueError("MOD-09 split has invalid participant IDs.")
    ids = split["participant_id"].map(fe01.normalize_participant)
    labels = split["split"].str.strip().str.lower()
    if ids.duplicated().any() or labels.value_counts(dropna=False).to_dict() != {"train": 26, "test": 6}:
        raise ValueError("Expected the existing MOD-09 manifest with 26 unique train and 6 unique test IDs.")
    for label, role, n in (("train", "training", 13), ("test", "test", 3)):
        counts = split.loc[labels.eq(label), "participant_group"].value_counts().to_dict()
        if (counts != {"Old": n, "Young": n} or counts != manifest[role + "_group_counts"]
                or manifest[role + "_participant_count"] != 2 * n):
            raise ValueError("Unexpected MOD-09 age groups.")
    return set(ids[labels.eq("train")])


def development_trials(performance, dev_ids):
    trials = fe01.standardize_trial_table(fe01.read_table(performance))
    dev = trials.loc[trials["participant_id"].isin(dev_ids)].copy()
    cells = list(zip(dev["participant_id"], dev["condition_name"], dev["difficulty_level"]))
    expected = {(p, c, d) for p in dev_ids for c in CONDITIONS for d in fe02.STUDY_LEVEL}
    if len(cells) != len(expected) or set(cells) != expected:
        raise ValueError("Expected exactly one trial for each development participant, condition and difficulty (312 trials).")
    if (dev.duplicated(TRIAL_KEY[:3]).any()
            or not dev.session_id.str.fullmatch(r"S[0-9]+").all()
            or not dev.source_tracker_csv_filename.str.fullmatch(r"data_collector_vr_sample_T[0-9]+\.csv").all()):
        raise ValueError("Invalid or repeated tracker identity.")
    return dev


def scenarios():
    yield "baseline", "baseline", None, BASELINE, ()
    for setting, values in OPTIONS.items():
        for value in values:
            yield (f"{setting}={value}", setting, value, replace(BASELINE, **{setting: value}), (setting,))
    # A short event can pass duration filtering after merging. Reach speed
    # floor and peak fraction likewise interact via the detector's max rule.
    for first, second in (("grab_duration_s", "grab_merge_s"),
                          ("reach_floor_m_s", "reach_peak_fraction")):
        for x in OPTIONS[first]:
            for y in OPTIONS[second]:
                yield (f"{first}={x},{second}={y}", "interaction", None,
                       replace(BASELINE, **{first: x, second: y}), (first, second))


def median(values):
    return float(np.median(values)) if len(values) else np.nan


def minimum_duration(episodes, threshold):
    return tuple(e for e in episodes if e.focus_duration_seconds >= threshold - 1e-9)


def measure_trial(meta, tracker, catalogue, labelled_reaches=None):
    """Read each development tracker once and reuse unchanged signal stages."""
    cache = fe01._TrialSignalCache(tracker)
    focus = fe01._detect_focus_episodes_with_cache(tracker, catalogue, cache=cache)
    grab_cache, visit_cache, target_cache, search_cache, locating_cache, reach_cache, path_cache = (
        {} for _ in range(7)
    )
    for name, family, value, settings, _ in scenarios():
        g_key = (settings.grab_duration_s, settings.grab_merge_s)
        if g_key not in grab_cache:
            grab_cache[g_key] = fe01._detect_product_grab_events_with_cache(
                tracker, catalogue, meta["difficulty_level"], meta["language"],
                fe01.GrabDetectionConfig(*g_key), cache=cache,
            )
        grab_result = grab_cache[g_key]
        grabs = grab_result.events
        if settings.list_focus_s not in visit_cache:
            visit_cache[settings.list_focus_s] = fe01.detect_list_visits(
                minimum_duration(focus.episodes, settings.list_focus_s)
            )
        visits = visit_cache[settings.list_focus_s]
        if settings.target_focus_s not in target_cache:
            target_cache[settings.target_focus_s] = minimum_duration(
                focus.episodes, settings.target_focus_s
            )
        s_key = (g_key, settings.list_focus_s, settings.target_focus_s,
                 settings.use_previous_grab_release)
        if s_key not in search_cache:
            search_cache[s_key] = fe01._detect_search_intervals_with_cache(
                tracker, grabs, visits, target_cache[settings.target_focus_s], cache=cache,
                all_grabs=True, use_previous_grab_release=settings.use_previous_grab_release,
            )
            # Target filtering changes search boundaries only, not which
            # non-task focus episodes contribute within those boundaries.
            locating_cache[s_key] = fe01._aggregate_trial_locating_features_with_cache(
                search_cache[s_key].intervals, focus.episodes, tracker, catalogue, cache=cache
            )
        search, locating = search_cache[s_key], locating_cache[s_key]
        reach_params = (settings.reach_floor_m_s, settings.reach_peak_fraction,
                        settings.reach_sustained_s)
        r_key = (s_key, reach_params)
        if r_key not in reach_cache:
            reach_cache[r_key] = fe01._detect_reach_intervals_with_cache(
                tracker, grabs, fe01.ReachDetectionConfig(*reach_params),
                search_intervals=search.intervals, cache=cache, all_grabs=True,
            )
        reaches = reach_cache[r_key]
        path_key = (r_key, settings.path_displacement_m)
        if path_key not in path_cache:
            warnings = []
            durations, ratios = [], []
            for e in reaches.intervals:
                if e.is_valid:
                    durations.append(e.grab_start_seconds - e.reach_start_seconds)
                    ratio = fe01._reach_path_ratio(
                        tracker, e.hand, e.reach_start_seconds, e.grab_start_seconds,
                        settings.path_displacement_m, warnings, motion=cache.hand_motion(e.hand)
                    )
                    if ratio is not None:
                        ratios.append(ratio)
                else:
                    fe01.add_unique_warning(warnings, "reach_duration_unavailable")
            path_cache[path_key] = (median(durations), median(ratios), len(ratios), warnings)
        duration, ratio, n_ratios, path_warnings = path_cache[path_key]
        annotations = [] if labelled_reaches is None else labelled_reaches
        reach_errors = []
        for product, hand, start, grab, tolerance in annotations:
            matches = [e for e in reaches.intervals
                       if e.canonical_product_name == product and e.hand == hand
                       and abs(e.grab_start_seconds - grab) <= tolerance]
            error = (matches[0].reach_start_seconds - start
                     if len(matches) == 1 and matches[0].is_valid else None)
            reach_errors.append({"product": product, "hand": hand, "reference_grab_s": grab,
                                 "reach_onset_error_s": error})
        rechecks = [v for v in visits if not v.is_initial_view]
        values = (
            median(np.diff([g.grab_start_seconds for g in grabs])),
            len(rechecks) if focus.episodes else np.nan,
            sum(v.list_visit_duration_seconds for v in rechecks) if focus.episodes else np.nan,
            locating.median_time_to_target_seconds, locating.median_irrelevant_focus_duration_seconds,
            locating.median_head_turning_degrees, duration, ratio,
        )
        warnings = (*focus.warnings, *grab_result.warnings, *search.warnings, *reaches.warnings,
                    *locating.warnings, *path_warnings)
        qc = {
            "valid_grabs": len(grabs), "list_visits": len(visits) if focus.episodes else np.nan,
            "qualifying_grabs": len(search.intervals),
            "valid_searches": sum(e.is_valid for e in search.intervals),
            "valid_reaches": sum(e.is_valid for e in reaches.intervals),
            "valid_path_ratios": n_ratios,
            "warning_codes": ";".join(sorted({w.split(":", 1)[0] for w in warnings})),
        }
        yield name, family, value, dict(zip(FEATURES, values)), qc, reach_errors


def read_reference(path: Path, allowed_trials: pd.DataFrame) -> dict:
    """Read independently annotated reach times already aligned to the tracker clock."""
    ref = pd.read_csv(path)
    keys = ["participant_id", "session_id", "source_tracker_csv_filename"]
    numeric = ["reach_start_seconds", "grab_start_seconds", "match_tolerance_seconds"]
    required = {*keys, "product_name", "hand", *numeric}
    if not required <= set(ref) or ref.empty or ref[list(required)].isna().any().any():
        raise ValueError("Reference requires a nonempty, complete tracker-aligned reach annotation CSV.")
    ref["participant_id"] = ref["participant_id"].map(fe01.normalize_participant)
    ref["hand"] = ref["hand"].str.strip().str.lower()
    for field in numeric:
        ref[field] = pd.to_numeric(ref[field], errors="raise")
    if (not np.isfinite(ref[numeric]).all().all()
            or not ref["hand"].isin(["left", "right"]).all()
            or (ref["match_tolerance_seconds"] <= 0).any()
            or (ref["reach_start_seconds"] >= ref["grab_start_seconds"]).any()):
        raise ValueError("Invalid reach annotation hand, timing or matching tolerance.")
    if allowed_trials.duplicated(keys).any():
        raise ValueError("Tracker identity is ambiguous in the development trials.")
    allowed = set(allowed_trials[keys].itertuples(index=False, name=None))
    if not set(ref[keys].itertuples(index=False, name=None)) <= allowed:
        raise ValueError("Reach references must belong to the selected development trials only.")
    return {
        key: list(group[["product_name", "hand", *numeric]].itertuples(index=False, name=None))
        for key, group in ref.groupby(keys, sort=False)
    }


def verify_baseline(rows, reference, features=FEATURES):
    baseline = rows.loc[rows.scenario.eq("baseline")].set_index(KEY).sort_index()
    expected = reference.set_index(KEY).sort_index()
    if (not baseline.index.is_unique or list(baseline.index) != list(expected.index)
            or not np.allclose(baseline[list(features)], expected[list(features)],
                               equal_nan=True, atol=1e-10, rtol=1e-10)):
        raise ValueError("Baseline differs from saved FE-04 measurements or session identities.")


def paired_changes(trials):
    """Match complete session keys before subtraction. Missing pairs remain missing."""
    keys = ["participant_id", "condition_name", "difficulty_level"]
    base = trials.loc[trials.scenario.eq("baseline")]
    expected = pd.MultiIndex.from_product([base.participant_id.unique(), CONDITIONS, range(4)])
    if (len(base) != 312 or len(expected) != 312
            or not expected.difference(pd.MultiIndex.from_frame(base[keys])).empty
            or not trials.recorded_difficulty_code.map(fe02.STUDY_LEVEL).eq(trials.difficulty_level).all()
            or trials.duplicated(["scenario", *KEY]).any()
            or trials.scenario.value_counts().to_dict() != {name: 312 for name, *_ in scenarios()}):
        raise ValueError("Incomplete, duplicate or invalid scenario cells.")
    indexed = base.set_index(KEY)[list(FEATURES)]
    aligned = trials.join(indexed, on=KEY, rsuffix="_baseline", validate="many_to_one")
    if not pd.MultiIndex.from_frame(trials[KEY]).isin(indexed.index).all():
        raise ValueError("Unpaired session identity.")
    for feature in FEATURES:
        aligned["delta_" + feature] = aligned[feature] - aligned[feature + "_baseline"]
    return aligned


def compare(aligned):
    rows = []
    for (scenario, condition), group in aligned.groupby(["scenario", "condition_name"], sort=False):
        for feature in FEATURES:
            before, after = group[feature + "_baseline"], group[feature]
            valid = before.notna() & after.notna()
            delta = group.loc[valid, "delta_" + feature]
            signed, absolute = participant_changes(group, feature)
            rows.append({
                "scenario": scenario, "family": group["family"].iloc[0],
                "setting_value": group["setting_value"].iloc[0], "condition": condition,
                "feature": feature, "n_trials": len(group), "baseline_valid": int(before.notna().sum()),
                "setting_valid": int(after.notna().sum()), "paired_n": int(valid.sum()),
                "lost_n": int((before.notna() & after.isna()).sum()),
                "gained_n": int((before.isna() & after.notna()).sum()),
                "median_change": delta.median() if len(delta) else np.nan,
                "q25_change": delta.quantile(.25) if len(delta) else np.nan,
                "q75_change": delta.quantile(.75) if len(delta) else np.nan,
                "median_absolute_change": delta.abs().median() if len(delta) else np.nan,
                "participants": len(signed),
                "participant_mean_absolute_change": absolute.mean() if len(absolute) else np.nan,
                "participant_median_change": signed.median() if len(signed) else np.nan,
                "participant_median_absolute_change": absolute.median() if len(absolute) else np.nan,
                "n_changed": int((delta.abs() > 1e-9).sum()),
            })
    return pd.DataFrame(rows)


def summarise_references(reaches: list[dict]) -> pd.DataFrame:
    frame = pd.DataFrame(reaches)
    if frame.empty:
        return frame
    rows = []
    for (scenario, condition), g in frame.groupby(["scenario", "condition_name"], sort=False):
        error = g["reach_onset_error_s"].dropna()
        rows.append({
            "scenario": scenario, "condition": condition, "annotated_n": len(g),
            "matched_n": len(error), "unmatched_or_ambiguous_n": len(g) - len(error),
            "median_signed_error_s": error.median() if len(error) else np.nan,
            "median_absolute_error_s": error.abs().median() if len(error) else np.nan,
        })
    return pd.DataFrame(rows)


def participant_changes(group, feature):
    paired = group.dropna(subset=["delta_" + feature])
    delta = paired["delta_" + feature]
    return (delta.groupby(paired.participant_id).mean(),
            delta.abs().groupby(paired.participant_id).mean())


def run(performance, raw_root, correct_lists, split, fe03_manifest, fe04_trials,
        output_dir, reach_reference=None):
    output_dir = Path(output_dir)
    if output_dir.exists():
        raise FileExistsError("Choose a new sensitivity output directory.")
    historical = json.loads(fe03_manifest.read_text(encoding="utf-8"))
    dev_ids = development_ids(split, historical)
    dev = development_trials(performance, dev_ids)
    saved, _, info = fe04.load_trials(fe04_trials)
    saved = saved.loc[saved.participant_id.isin(dev_ids), KEY + list(FEATURES)]
    expected = fe02.display_levels(dev)
    if sorted(expected[KEY].itertuples(index=False, name=None)) != sorted(saved[KEY].itertuples(index=False, name=None)):
        raise ValueError("FE-04 development identities differ from the master table.")
    for name, path in (("performance", performance), ("correct_lists", correct_lists)):
        if not (digest(path) == historical["input_sha256"][name] == info["input_sha256"][name]):
            raise ValueError(f"{name} differs from archived inputs.")
    tracker_hashes = {}
    reference = read_reference(reach_reference, dev) if reach_reference else {}
    catalogue = fe01.parse_correct_lists(correct_lists)
    configs = list(scenarios())
    rows, reference_rows = [], []
    counts = ["valid_grabs", "list_visits", "qualifying_grabs",
              "valid_searches", "valid_reaches", "valid_path_ratios"]
    for i, meta in enumerate(dev.to_dict("records"), 1):
        tracker_path = fe01.build_trial_paths(meta, raw_root).tracker
        identity = {k: meta[k] for k in TRIAL_KEY}
        lookup = tuple(meta[k] for k in TRIAL_KEY[:3])
        labelled = [(catalogue.canonicalize(p), h, start, grab, tol)
                    for p, h, start, grab, tol in reference.get(lookup, ())]
        for j, (p, h, _, grab, tol) in enumerate(labelled):
            if any((p, h) == (p2, h2) and abs(grab - g2) <= tol+t2
                   for p2, h2, _, g2, t2 in labelled[:j]):
                raise ValueError("Two annotations for one product/hand have overlapping matching windows.")
        tracker_hashes[str(tracker_path.relative_to(raw_root))] = digest(tracker_path)
        tracker = fe01.load_tracker_table(tracker_path)
        for name, family, value, features, qc, errors in measure_trial(
                meta, tracker.table, catalogue, labelled):
            qc["warning_codes"] = ";".join(sorted(
                set(filter(None, qc["warning_codes"].split(";"))) |
                {w.split(":", 1)[0] for w in tracker.warnings}
            ))
            rows.append({**identity, "scenario": name, "family": family, "setting_value": value,
                         **features, **qc, "tracker_loaded": True})
            reference_rows.extend({**identity, "scenario": name, **error} for error in errors)
        if i % 26 == 0:
            print(f"Development trials processed: {i}/{len(dev)}", flush=True)
    trial_rows = fe02.display_levels(pd.DataFrame(rows))
    verify_baseline(trial_rows, saved)
    aligned = paired_changes(trial_rows)
    combined = compare(aligned)
    trial_rows = aligned.drop(columns=[f + "_baseline" for f in FEATURES])
    reference_summary = summarise_references(reference_rows)
    output_dir.mkdir(parents=True, exist_ok=False)
    trial_rows.to_csv(output_dir / "trial_sensitivity.csv", index=False)
    combined.to_csv(output_dir / "paired_feature_sensitivity.csv", index=False)
    qc_columns = [*counts, "tracker_loaded"]
    qc = trial_rows.groupby(["scenario", "condition_name"], sort=False)[qc_columns].sum(min_count=1)
    qc.columns = [*counts, "trackers_loaded"]
    qc.to_csv(output_dir / "event_qc_summary.csv")
    if reference_rows:
        fe02.display_levels(pd.DataFrame(reference_rows)).to_csv(
            output_dir / "reach_reference_matches.csv", index=False
        )
        reference_summary.to_csv(output_dir / "reach_reference_summary.csv", index=False)
    inputs = {"performance": performance, "split": split, "correct_lists": correct_lists,
              "mod09": split.with_name("mod09_manifest.json"), "fe03": fe03_manifest,
              "fe04": fe04_trials}
    if fe04_trials.suffix.lower() != ".zip":
        inputs["fe04_manifest"] = fe04_trials.with_name("feature_extraction_manifest.json")
    if reach_reference:
        inputs["reach_reference"] = reach_reference
    manifest = {
        "participant_partition": "MOD-09 train only",
        "development_participants": 26, "trials": len(dev),
        "reserved_tracker_reads": 0,
        "threshold_selected": False, "detector_validation": "manual onset comparison" if reference_rows else "not performed",
        "scope": "fe04_all_grabs_v1", "baseline_verified_sessions": len(saved),
        "tracker_sha256": tracker_hashes, "output_dir": str(output_dir.resolve()),
        "outputs": {p.name: digest(p) for p in sorted(output_dir.glob("*.csv"))},
        "figures": "threshold_figures/extraction_setting_comparisons.pdf",
        "scenarios": {name: asdict(settings) for name, _, _, settings, _ in configs},
        "input_sha256": {label: digest(path) for label, path in inputs.items()},
        "code_sha256": {Path(path).name: digest(path)
                       for path in (__file__, fe01.__file__, fe02.__file__, fe04.__file__)},
    }
    (output_dir / "sensitivity_manifest.json").write_text(json.dumps(manifest, indent=2)+"\n", encoding="utf-8")
    render_threshold_figures(aligned, output_dir / "threshold_figures")
    print(f"Sensitivity outputs: {output_dir}")


def threshold_tick(setting, value):
    if setting == "use_previous_grab_release":
        return "Release" if value else "Start"
    if setting == "reach_peak_fraction":
        return f"{100 * value:g}"
    if setting in ("list_focus_s", "target_focus_s") and value == 0:
        return "None"
    return f"{value:.2f}"



def render_threshold_figures(aligned, output_dir, *, upstream_only=False):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.backends.backend_pdf import PdfPages
    from matplotlib.ticker import MaxNLocator

    output_dir.mkdir(parents=True, exist_ok=False)
    captions = ["# Extraction setting comparisons", ""]
    common = (
        "Each dot shows one participant’s mean paired change across up to four levels "
        "in one condition (alternative minus reference). The 26 development participants "
        "contribute at most 104 sessions per condition. A pair requires both measurements. "
        "Missing pairs drop out and zeros remain. Boxes show the middle 50% and the median. "
        "Whiskers extend to the furthest values within 1.5 interquartile ranges of the box. "
        "Dots include values beyond the whiskers. A flat box means the quartiles coincide. "
        "The dashed line marks zero. The absolute change row gives the mean of participant "
        "means computed after taking the absolute value of each paired change. "
        "The Changed row counts sessions with an absolute difference above 10⁻⁹."
    )
    bundle = "verified_upstream_comparisons" if upstream_only else "extraction_setting_comparisons"
    with plt.rc_context({"pdf.fonttype": 42, "font.size": 9}), PdfPages(output_dir / (bundle + ".pdf")) as pdf:
        for i, (setting, (slug, index, measure)) in enumerate(zip(OPTIONS, PLOTS), 1):
            if upstream_only and i > 3:
                break
            feature = FEATURES[index]
            delta = "delta_" + feature
            values = OPTIONS[setting]
            ref = threshold_tick(setting, getattr(BASELINE, setting))
            title = LABELS[setting]
            ticks = [threshold_tick(setting, value) for value in values]
            fig, axes = plt.subplots(1, 3, figsize=(6.55, 5.1), sharey=True)
            fig.subplots_adjust(left=.148, right=.985, bottom=.39, top=.775, wspace=.105)
            fig.text(.028, .934, title, size=13, weight="bold")
            fig.text(.028, .88, f"Reference  {ref}     /     Alternative − reference")
            extent = 0.0
            for ax, condition, colour in zip(axes, CONDITIONS, COLOURS):
                ax.set_title(condition, color=colour, weight="bold", size=10)
                ax.set_axisbelow(True)
                ax.grid(axis="y", color="#e2e7eb", lw=.6)
                ax.axhline(0, color="#3b4651", lw=.9, ls="--")
                ax.spines[["right", "top", "left"]].set_visible(False)
                ax.spines["bottom"].set_color("#bac3ca")
                ax.tick_params(length=0, pad=5, labelsize=8.5)
                for x, value in enumerate(values):
                    g = aligned.loc[(aligned.scenario == f"{setting}={value}") &
                                    (aligned.condition_name == condition)]
                    signed, absolute = participant_changes(g, feature)
                    if len(signed):
                        extent = max(extent, signed.abs().max())
                        ax.boxplot(signed, positions=[x], widths=.48, whis=1.5, showfliers=False,
                                   patch_artist=True, manage_ticks=False,
                                   boxprops=dict(facecolor=colour+"25", edgecolor=colour),
                                   medianprops=dict(color="#182531", linewidth=1.4),
                                   whiskerprops=dict(color=colour), capprops=dict(color=colour))
                        offsets = np.linspace(-.30, .30, len(signed)) if len(signed) > 1 else [0.]
                        ax.scatter(x + np.random.default_rng(42).permutation(offsets), signed,
                                   s=9, color=colour, edgecolor="white", linewidth=.3, zorder=4)
                    before, after = g[feature+"_baseline"].count(), g[feature].count()
                    cells = (len(signed), g[delta].count(), f"{before}/{after}",
                             int((g[delta].abs() > 1e-9).sum()),
                             f"{absolute.mean():.3g}" if len(absolute) else "–")
                    for j, cell in enumerate(cells):
                        ax.text(x, -.215 - j*.126, str(cell), ha="center", size=8,
                                transform=ax.get_xaxis_transform())
                ax.set_xticks(range(len(values)), ticks)
                ax.set_xlim(-.5, len(values)-.5)
                ax.margins(y=.10)
            axes[0].set_ylabel("Change in " + measure.lower(), fontsize=9, labelpad=3)
            if extent == 0:
                # A shared axis containing only zero can pick up round-off from axhline.
                axes[0].set_ylim(-1, 1)
                axes[0].set_yticks([0])
            else:
                axes[0].yaxis.set_major_locator(MaxNLocator(nbins=5))
            for j, label in enumerate(("People", "Pairs", "Ref/alt", "Changed", "Abs. Δ")):
                axes[0].text(-.11, -.215 - j*.126, label, ha="right", size=8, transform=axes[0].transAxes)
            fig.text(.028, .035, "Ref/alt counts available sessions out of 104. Changed counts pairs with a change above rounding tolerance.", size=8)
            fig.savefig(output_dir / f"{i:02d}_{slug}.pdf")
            pdf.savefig(fig)
            plt.close(fig)
            alternatives = " and ".join(ticks) if len(ticks) < 3 else f"{ticks[0]}, {ticks[1]} and {ticks[2]}"
            reference = "no minimum" if ref == "None" else ref
            captions.extend([f"## {i:02d}  {title}", "",
                             f"Change in {measure.lower()} at {alternatives} compared with {reference}. " + common, ""])
    (output_dir / "captions.md").write_text("\n".join(captions), encoding="utf-8")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    flags = ("performance", "raw-root", "correct-lists", "holdout-split", "fe03-manifest", "fe04-trials")
    for name in flags:
        parser.add_argument("--"+name, type=Path)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--reach-reference", type=Path, help="Independent tracker-clock annotations.")
    parser.add_argument("--figures-from", type=Path, help="Replot a verified all-grab sweep.")
    a = parser.parse_args(argv)
    arguments = [getattr(a, flag.replace("-", "_")) for flag in flags]
    if a.figures_from is not None:
        manifest = json.loads((a.figures_from / "sensitivity_manifest.json").read_text(encoding="utf-8"))
        path = a.figures_from / "trial_sensitivity.csv"
        if any(arguments[:3]) or a.reach_reference or a.fe03_manifest:
            parser.error("--figures-from cannot be combined with extraction inputs.")
        if "scope" not in manifest:
            if not a.holdout_split or not a.fe04_trials:
                parser.error("Archived FE-03 requires --holdout-split and --fe04-trials.")
            ids = development_ids(a.holdout_split, manifest)
            saved, _, info = fe04.load_trials(a.fe04_trials)
            for name in ("performance", "correct_lists"):
                if manifest["input_sha256"][name] != info["input_sha256"][name]:
                    raise ValueError("Different FE-03 and FE-04 inputs.")
            rows = pd.read_csv(path)
            if set(rows.participant_id) != ids:
                raise ValueError("Unexpected participant in archived data.")
            # Grab timing and list visits precede the change in search scope.
            verify_baseline(rows, saved[saved.participant_id.isin(ids)], FEATURES[:3])
            render_threshold_figures(paired_changes(rows), a.output_dir, upstream_only=True)
            return
        if (a.holdout_split or a.fe04_trials or manifest.get("scope") != "fe04_all_grabs_v1"
                or manifest.get("baseline_verified_sessions") != 312
                or manifest.get("participant_partition") != "MOD-09 train only"
                or manifest.get("development_participants") != 26 or manifest.get("trials") != 312
                or manifest.get("reserved_tracker_reads") != 0
                or manifest["scenarios"] != {n: asdict(cfg) for n, _, _, cfg, _ in scenarios()}
                or digest(path) != manifest["outputs"][path.name]):
            parser.error("Expected a verified all-grab sweep with unchanged trial data.")
        render_threshold_figures(paired_changes(pd.read_csv(path)), a.output_dir)
        return
    missing = ["--"+flag for flag, value in zip(flags, arguments) if value is None]
    if missing:
        parser.error("extraction requires " + ", ".join(missing))
    run(*arguments, a.output_dir, a.reach_reference)


if __name__ == "__main__":
    main()
