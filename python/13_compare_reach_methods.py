"""Development-only FE-08 reach detector comparison; no automatic selection."""
from dataclasses import asdict
import argparse
import hashlib
import importlib
import json
from pathlib import Path

import pandas as pd

sweep = importlib.import_module("10_compare_extraction_settings")
core = sweep.fe01
METHODS = {"baseline": "raw", "bridge_zero_20ms": "bridge_zero_20ms", "window_80ms": "window_80ms"}
EVENT_KEY = [*sweep.TRIAL_KEY, "product", "hand", "grab_start_seconds"]


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def event_comparisons(events):
    if events.duplicated([*EVENT_KEY, "scenario"]).any():
        raise ValueError("Duplicate grab keys in method comparison.")
    baseline = events.loc[events.scenario.eq("baseline")].set_index(EVENT_KEY).sort_index()
    reports = []
    for name in METHODS:
        candidate = events.loc[events.scenario.eq(name)].set_index(EVENT_KEY).sort_index()
        if baseline.index.tolist() != candidate.index.tolist():
            raise ValueError("Grab identities differ between methods.")
        pair = baseline[["reach_valid", "reach_start_seconds", "path_ratio"]].join(
            candidate[["reach_valid", "reach_start_seconds", "path_ratio"]],
            lsuffix="_before", rsuffix="_after", validate="one_to_one").reset_index()
        pair["scenario"] = name
        pair["reach_recovered"] = ~pair.reach_valid_before & pair.reach_valid_after
        pair["reach_lost"] = pair.reach_valid_before & ~pair.reach_valid_after
        pair["duration_change_s"] = pair.reach_start_seconds_before - pair.reach_start_seconds_after
        pair["path_recovered"] = pair.path_ratio_before.isna() & pair.path_ratio_after.notna()
        pair["path_lost"] = pair.path_ratio_before.notna() & pair.path_ratio_after.isna()
        pair["path_change"] = pair.path_ratio_after - pair.path_ratio_before
        reports.append(pair)
    return pd.concat(reports, ignore_index=True)


def summarize(trials, pairs):
    summary = sweep.compare(trials)
    summary = summary.loc[summary.feature.isin(sweep.FEATURES[-2:])].copy()
    baseline = trials.loc[trials.scenario.eq("baseline")]
    for (name, condition), group in trials.groupby(["scenario", "condition_name"]):
        base = baseline.loc[baseline.condition_name.eq(condition)]
        matched = group.merge(base, on=sweep.TRIAL_KEY, suffixes=("", "_baseline"), validate="one_to_one")
        mask = summary.scenario.eq(name) & summary.condition.eq(condition)
        for f in sweep.FEATURES[-2:]:
            signed, absolute = sweep.participant_changes(matched, f)
            row = mask & summary.feature.eq(f)
            summary.loc[row, "participant_n"] = len(signed)
            summary.loc[row, "participant_median_change"] = signed.median()
            summary.loc[row, "participant_median_absolute_change"] = absolute.median()
    events = pairs.groupby(["scenario", "condition_name"])[
        ["reach_valid_before", "reach_valid_after", "reach_recovered", "reach_lost", "path_recovered", "path_lost"]
    ].sum().reset_index()
    counts = trials.groupby(["scenario", "condition_name"])[list(sweep.EVENT_COLUMNS)].sum().reset_index()
    result = events.merge(counts, on=["scenario", "condition_name"], validate="one_to_one")
    if not result.reach_valid_after.eq(result.valid_reaches).all():
        raise ValueError("Event audit does not match reach counts.")
    return summary, result


def run(performance, raw_root, correct_lists, split, source, output):
    if output.exists():
        raise FileExistsError("Choose a new comparison directory.")
    saved, manifest = sweep.checked_saved_sweep(source, split)
    inputs = {k: digest(v) for k,v in {"performance": performance, "correct_lists": correct_lists, "split": split}.items()}
    if (manifest.get("threshold_selected") is not True
            or manifest.get("final_configuration_check", {}).get("passed") is not True
            or manifest.get("selected_scenario") != sweep.FINAL_SCENARIO
            or manifest["input_sha256"] != inputs
            or manifest["scenarios"].get(sweep.FINAL_SCENARIO) != asdict(sweep.FINAL_SETTINGS)):
        raise ValueError("The original checked final focus settings and matching inputs are required.")
    dev = sweep.development_trials(performance, split)
    catalogue = core.parse_correct_lists(correct_lists)
    configs = [(name, "reach_method", None, sweep.FINAL_SETTINGS, ()) for name in METHODS]
    rows, events = [], []
    for i, meta in enumerate(dev.to_dict("records"), 1):
        tracker = core.load_tracker_table(core.build_trial_paths(meta, raw_root).tracker)
        for name, family, value, features, qc, _ in sweep.measure_trial(
                meta, tracker.table, catalogue, configurations=configs,
                reach_methods=METHODS, event_rows=events):
            rows.append({**{k: meta[k] for k in sweep.TRIAL_KEY}, "scenario": name,
                         "family": family, "setting_value": value, **features, **qc, "tracker_loaded": True})
        if i % 26 == 0:
            print(f"Development sessions processed: {i}/{len(dev)}", flush=True)
    trials = sweep.fe02.display_levels(pd.DataFrame(rows))
    event_table = sweep.fe02.display_levels(pd.DataFrame(events))
    sweep.validate_sweep(trials, METHODS, set(dev.participant_id))
    base = trials.loc[trials.scenario.eq("baseline")]
    sweep.assert_same_trials(base, saved.loc[saved.scenario.eq(sweep.FINAL_SCENARIO)],
                             [*sweep.FEATURES, *sweep.EVENT_COLUMNS, "tracker_loaded", "recorded_difficulty_code"])
    for name in METHODS:
        group = trials.loc[trials.scenario.eq(name)]
        sweep.assert_same_trials(group, base, [*sweep.FEATURES[:-2], *sweep.EVENT_COLUMNS[:-2]])
        if not (group.valid_path_ratios.le(group.valid_reaches).all()
                and group.valid_reaches.le(group.valid_searches).all()):
            raise ValueError("Inconsistent reach coverage.")
    pairs = event_comparisons(event_table)
    summary, counts = summarize(trials, pairs)
    output.mkdir(parents=True)
    files = {"method_trials.csv": trials, "paired_grab_changes.csv": pairs,
             "measurement_changes.csv": summary, "event_summary.csv": counts}
    for name, frame in files.items():
        frame.to_csv(output/name, index=False)
    (output/"comparison_manifest.json").write_text(json.dumps({
        "participant_partition": "MOD-09 train only", "development_participants": 26,
        "sessions": len(dev), "reserved_tracker_reads": 0, "source_sweep_sha256": manifest["trial_sensitivity_sha256"],
        "input_sha256": inputs, "settings": asdict(sweep.FINAL_SETTINGS), "methods": METHODS,
        "baseline_reproduced": True, "other_measurements_unchanged": True, "selected_method": None,
        "detector_validation": "not performed; numerical sensitivity only",
        "code_sha256": {Path(p).name: digest(p) for p in (__file__, sweep.__file__, core.__file__, sweep.fe02.__file__)},
        "output_sha256": {name: digest(output/name) for name in files}}, indent=2)+"\n", encoding="utf-8")
    print(counts.to_string(index=False))
    print("Comparison complete. No detector selected; review paired changes before full-cohort extraction.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("performance", "raw-root", "correct-lists", "holdout-split", "final-thresholds", "output-dir"):
        parser.add_argument("--"+name, type=Path, required=True)
    a = parser.parse_args()
    run(a.performance, a.raw_root, a.correct_lists, a.holdout_split, a.final_thresholds, a.output_dir)


if __name__ == "__main__":
    main()
