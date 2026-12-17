"""Synthetic checks for the development-only detector comparisons."""
import contextlib
import importlib
import io
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "python"))
sensitivity = importlib.import_module("10_compare_extraction_settings")


class SensitivityTests(unittest.TestCase):
    def synthetic_tracker(self):
        t = np.arange(80) * 0.02
        moving = np.clip(t - 0.44, 0, 0.46)
        grabbing = (t >= .9) & (t < 1.25)
        return pd.DataFrame({
            "time": t, "enableBlackout": False,
            "focus_object_name": np.select(
                [t < .20, (t >= .22) & (t < .26), (t >= .40) & (t < 1.25)],
                ["Tablet", "Tablet", "Apple"], default="Side R"),
            "focus_object_tag": np.where((t < .20) | ((t >= .22) & (t < .26)), "Tablet", "MainShelf"),
            "is_grabbing_right": grabbing, "grabbed_object_right": np.where(grabbing, "Apple", ""),
            "is_grabbing_left": False, "grabbed_object_left": "",
            "right_pos_x": moving, "right_pos_y": 0, "right_pos_z": moving**2,
            "hmd_rot_x": 0, "hmd_rot_y": 0, "hmd_rot_z": 0, "hmd_rot_w": 1,
        })

    def test_baseline_agrees_and_list_filter_is_separate(self):
        f = sensitivity.fe01
        tracker = self.synthetic_tracker()
        cat = f.ProductCatalog({(0, "EN"): ("Apple",)})
        meta = {"difficulty_level": 0, "language": "EN"}
        results = {name: (features, qc, ref) for name, _, _, features, qc, ref in
                   sensitivity.measure_trial(meta, tracker, cat, [("apple", "right", .44, .9, .02)])}
        baseline, qc, ref = results["baseline"]
        g = f.detect_product_grab_events(tracker, cat, 0, "EN").events
        focus = f.detect_focus_episodes(tracker, cat).episodes
        visits = f.detect_list_visits(focus)
        search = f._detect_search_intervals_with_cache(tracker, g, visits, focus, cache=f._TrialSignalCache(tracker), all_grabs=True).intervals
        reach = f._detect_reach_intervals_with_cache(tracker, g, search_intervals=search, cache=f._TrialSignalCache(tracker), all_grabs=True).intervals
        agg = f.aggregate_trial_reach_features(reach, tracker)
        self.assertAlmostEqual(baseline[sensitivity.FEATURES[-1]], agg.median_reach_path_ratio)
        self.assertAlmostEqual(baseline[sensitivity.FEATURES[-2]], agg.median_reach_duration_seconds)
        self.assertEqual(qc["valid_reaches"], 1)
        self.assertIsNotNone(ref[0]["reach_onset_error_s"])
        self.assertEqual(baseline[sensitivity.FEATURES[1]], 1)
        self.assertEqual(results["list_focus_s=0.06"][0][sensitivity.FEATURES[1]], 0)
        self.assertEqual(results["target_focus_s=0.06"][0][sensitivity.FEATURES[1]], 1)
        self.assertEqual(len(results), 28)

    def test_participant_changes_preserve_missingness_and_weight_participants_equally(self):
        feature = sensitivity.FEATURES[0]
        paired = pd.DataFrame({"participant_id": ["A", "A", "A", "A", "B", "B", "C"],
                               feature: [0., 4., 8., np.nan, 2., np.nan, np.nan],
                               feature + "_baseline": [4., 4., 4., 4., 1., 1., 1.]})
        signed, absolute = sensitivity.participant_changes(paired, feature)
        self.assertEqual(signed.to_dict(), {"A": 0., "B": 1.})
        self.assertEqual(absolute.to_dict(), {"A": 4., "B": 1.})

    def test_trial_comparison_accepts_csv_integer_dtype_but_rejects_changes(self):
        frame = pd.DataFrame({
            "participant_id": ["P01", "P02"], "session_id": ["S001", "S001"],
            "source_tracker_csv_filename": ["T001.csv", "T001.csv"],
            "condition_name": ["Visual", "Visual"],
            "difficulty_level": pd.Series([0, 1], dtype="Int64"),
            "trial_order": [1, 1], "measurement": [1.25, np.nan],
        })
        saved = frame.astype({"difficulty_level": "int64"}).iloc[::-1]
        sensitivity.assert_same_trials(frame, saved, ["measurement"])
        changed_key = saved.copy()
        changed_key.loc[0, "difficulty_level"] = 2
        with self.assertRaisesRegex(AssertionError, "Trial identities"):
            sensitivity.assert_same_trials(frame, changed_key, ["measurement"])
        changed_value = saved.copy()
        changed_value.loc[0, "measurement"] += 0.1
        with self.assertRaises(AssertionError):
            sensitivity.assert_same_trials(frame, changed_value, ["measurement"])
        with self.assertRaises(AssertionError):
            sensitivity.assert_same_trials(frame, pd.concat([saved, saved.iloc[:1]]), ["measurement"])
        changed_missing = saved.copy()
        changed_missing.loc[1, "measurement"] = 0.0
        with self.assertRaises(AssertionError):
            sensitivity.assert_same_trials(frame, changed_missing, ["measurement"])

    def test_split_is_applied_before_tracker_reads_and_outputs_render(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp = Path(tmp)
            holdout = tmp/"participant_holdout_split.csv"
            pd.DataFrame({"participant_id": [f"P{i:02d}" for i in range(1, 33)],
                          "participant_group": ["Young"]*13+["Old"]*13+["Young"]*3+["Old"]*3,
                          "split": ["train"]*26+["test"]*6}).to_csv(holdout, index=False)
            trials = tmp/"performance.csv"
            pd.DataFrame(
                [(i, "S001", "T001", "Young" if i <= 13 or 27 <= i <= 29 else "Old", c, "T1", d)
                 for i in range(1, 33) for c in sensitivity.CONDITIONS for d in (0, 2, 6, 10)],
                columns=["participant", "session", "trial", "group", "condition", "trial2", "level3"],
            ).to_csv(trials, index=False)
            catalogue = tmp/"CorrectLists.txt"
            catalogue.write_text("\n".join(f"correctLists.level{k}.{lang} = {{'Apple'}};"
                                  for k in (0, 2, 6, 10) for lang in ("EN", "NL")), encoding="utf-8")
            output = tmp/"sensitivity"
            opened = set()
            tracker = self.synthetic_tracker()

            def read(path):
                opened.add(path.parents[2].name)
                return sensitivity.fe01.TrackerLoadResult(tracker, [])

            # Run the true detector for one representative trial of each
            # condition. Reuse those measurements for other synthetic trials.
            original = sensitivity.measure_trial
            cached = {}
            def measure(meta, *args, **kwargs):
                key = (meta["condition_name"], tuple(c[0] for c in args[-1]),
                       tuple(sorted(kwargs.get("reach_methods", {}).items())))
                if key not in cached:
                    cached[key] = list(original(meta, *args, **kwargs))
                for name, family, value, features, qc, errors in cached[key]:
                    yield name, family, value, features, qc.copy(), errors

            with patch.object(sensitivity.fe01, "load_tracker_table", side_effect=read) as load, \
                    patch.object(sensitivity, "measure_trial", side_effect=measure), \
                    contextlib.redirect_stdout(io.StringIO()):
                sensitivity.run(trials, tmp, catalogue, holdout, output)
                self.assertEqual(load.call_count, 312)
            self.assertEqual(opened, {f"P{i:02d}" for i in range(1, 27)})
            manifest = json.loads((output/"sensitivity_manifest.json").read_text())
            self.assertEqual(manifest["reserved_tracker_reads"], 0)
            self.assertFalse(manifest["threshold_selected"])
            self.assertEqual(manifest["search_and_reach_grab_scope"], "all_valid_product_grabs")
            self.assertEqual(manifest["detector_validation"], "not performed")
            self.assertEqual(len(pd.read_csv(output/"trial_sensitivity.csv")), 312*28)
            self.assertEqual({f.name for f in output.glob("*.csv")}, {"trial_sensitivity.csv"})
            self.assertFalse((output / "feature_sensitivity.pdf").exists())
            self.assertFalse((output / "event_qc_sensitivity.pdf").exists())
            expected = {
                "01_grab_minimum_duration.pdf", "02_grab_merge_gap.pdf",
                "03_list_focus_minimum_duration.pdf", "04_target_focus_minimum_duration.pdf",
                "05_reach_speed_floor.pdf", "06_reach_peak_speed_fraction.pdf",
                "07_reach_minimum_movement_duration.pdf", "08_reach_minimum_straight_line_distance.pdf",
                "09_search_start_boundary.pdf", "extraction_setting_comparisons.pdf",
            }
            figures = output / "threshold_figures"
            self.assertEqual({f.name for f in figures.glob("*.pdf")}, expected)
            for name in expected:
                self.assertTrue((figures / name).read_bytes().startswith(b"%PDF"))
            captions = (figures / "captions.md").read_text(encoding="utf-8")
            self.assertIn("26 development participants", captions)
            self.assertIn("middle 50%", captions)
            self.assertIn("no minimum", captions.lower())

            refreshed = tmp / "refresh"
            with patch.object(sensitivity.fe01, "load_tracker_table") as load, \
                    contextlib.redirect_stdout(io.StringIO()):
                sensitivity.main(["--figures-from", str(output), "--holdout-split", str(holdout),
                                  "--output-dir", str(refreshed)])
                load.assert_not_called()
            self.assertEqual({f.name for f in refreshed.glob("*.pdf")}, expected)
            self.assertEqual((refreshed / "captions.md").read_text(encoding="utf-8"), captions)

            final = tmp / "final"
            opened.clear()
            with patch.object(sensitivity.fe01, "load_tracker_table", side_effect=read) as load, \
                    patch.object(sensitivity, "measure_trial", side_effect=measure), \
                    contextlib.redirect_stdout(io.StringIO()):
                sensitivity.run(trials, tmp, catalogue, holdout, final, finalize_from=output)
                self.assertEqual(load.call_count, 312)
            self.assertEqual(opened, {f"P{i:02d}" for i in range(1, 27)})
            final_manifest = json.loads((final / "sensitivity_manifest.json").read_text())
            self.assertTrue(final_manifest["threshold_selected"])
            self.assertTrue(final_manifest["final_configuration_check"]["passed"])
            self.assertEqual(len(pd.read_csv(final / "trial_sensitivity.csv")), 312 * 29)
            self.assertEqual(json.loads((final / "selected_settings.json").read_text()),
                             final_manifest["scenarios"][sensitivity.FINAL_SCENARIO])
            self.assertEqual({f.name for f in final.glob("*.csv")}, {"trial_sensitivity.csv"})
            selected_rows = pd.read_csv(final / "trial_sensitivity.csv", float_precision="round_trip")
            selected_rows = selected_rows.loc[selected_rows.scenario.eq(sensitivity.FINAL_SCENARIO),
                                               [*sensitivity.TRIAL_KEY, *sensitivity.FEATURES]]
            synthetic_reserved = selected_rows.loc[selected_rows.participant_id.isin(
                [f"P{i:02d}" for i in range(1, 7)])].copy()
            synthetic_reserved["participant_id"] = synthetic_reserved.participant_id.map(
                {f"P{i:02d}": f"P{i+26:02d}" for i in range(1, 7)})
            full = pd.concat([selected_rows, synthetic_reserved], ignore_index=True)
            plotter = importlib.import_module("11_plot_descriptive_features")
            extraction_manifest = {"extraction_settings": final_manifest["scenarios"][sensitivity.FINAL_SCENARIO],
                                   "input_sha256": final_manifest["input_sha256"],
                                   "code_sha256": final_manifest["code_sha256"]}
            train, _ = plotter.training_trials(full, holdout, final / "sensitivity_manifest.json",
                                               extraction_manifest)
            self.assertEqual(len(train), 312)
            self.assertEqual(set(train.participant_id), {f"P{i:02d}" for i in range(1, 27)})
            with self.assertRaisesRegex(ValueError, "selected configuration"):
                plotter.training_trials(full, holdout, final / "sensitivity_manifest.json",
                                       {**extraction_manifest, "extraction_settings": {}})
            changed = full.copy()
            changed.loc[0, sensitivity.FEATURES[1]] += 1
            with self.assertRaises(AssertionError):
                plotter.training_trials(changed, holdout, final / "sensitivity_manifest.json",
                                       extraction_manifest)

            # Exercise the approved bridge sweep through the same local gate.
            comparison = tmp / "fe08"
            comparison.mkdir()
            rows = []
            parsed = sensitivity.fe01.parse_correct_lists(catalogue)
            dev = sensitivity.development_trials(trials, holdout)
            method_map = {"baseline": "raw", "bridge_zero_20ms": "bridge_zero_20ms"}
            cfg = [(name, "reach_method", None, sensitivity.FINAL_SETTINGS, ())
                   for name in method_map]
            for meta in dev.to_dict("records"):
                for name, family, value, features, qc, _ in measure(
                        meta, tracker, parsed, None, cfg, reach_methods=method_map):
                    rows.append({**{k: meta[k] for k in sensitivity.TRIAL_KEY},
                                 "scenario": name, "family": family, "setting_value": value,
                                 **features, **qc, "tracker_loaded": True})
            path = comparison / "method_trials.csv"
            sensitivity.fe02.display_levels(pd.DataFrame(rows)).to_csv(path, index=False)
            import hashlib
            from dataclasses import asdict
            (comparison / "comparison_manifest.json").write_text(json.dumps({
                "participant_partition": "MOD-09 train only", "development_participants": 26,
                "sessions": 312, "reserved_tracker_reads": 0, "baseline_reproduced": True,
                "other_measurements_unchanged": True, "settings": asdict(sensitivity.FINAL_SETTINGS),
                "input_sha256": final_manifest["input_sha256"], "methods": method_map,
                "output_sha256": {path.name: hashlib.sha256(path.read_bytes()).hexdigest()}
            }))
            bridge = tmp / "bridge"
            opened.clear()
            with patch.object(sensitivity.fe01, "load_tracker_table", side_effect=read) as load, \
                    patch.object(sensitivity, "measure_trial", side_effect=measure), \
                    contextlib.redirect_stdout(io.StringIO()):
                sensitivity.run(trials, tmp, catalogue, holdout, bridge, bridge_comparison=comparison)
                self.assertEqual(load.call_count, 312)
            self.assertEqual(opened, {f"P{i:02d}" for i in range(1, 27)})
            bridge_manifest = json.loads((bridge / "sensitivity_manifest.json").read_text())
            self.assertEqual(bridge_manifest["reach_method"], "bridge_zero_20ms")
            self.assertTrue(bridge_manifest["final_configuration_check"]["passed"])
            self.assertEqual(len(pd.read_csv(bridge / "trial_sensitivity.csv")), 312*29)
            self.assertEqual({f.name for f in bridge.glob("*.csv")}, {
                "trial_sensitivity.csv", "paired_feature_sensitivity.csv", "event_qc_summary.csv"})
            with self.assertRaisesRegex(ValueError, "selected configuration"):
                plotter.training_trials(full, holdout, bridge / "sensitivity_manifest.json",
                                        {**extraction_manifest, "reach_method": "raw"})

            bad = pd.read_csv(holdout)
            bad.loc[0, "split"] = "test"
            bad.to_csv(holdout, index=False)
            with patch.object(sensitivity.fe01, "load_tracker_table") as load:
                with self.assertRaisesRegex(ValueError, "26 unique"):
                    sensitivity.run(trials, tmp, catalogue, holdout, tmp/"bad")
                load.assert_not_called()

