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
        search = f.detect_search_intervals(tracker, g, visits, focus).intervals
        reach = f.detect_reach_intervals(tracker, g, search_intervals=search).intervals
        agg = f.aggregate_trial_reach_features(reach, tracker)
        self.assertAlmostEqual(baseline[sensitivity.FEATURES[-1]], agg.median_reach_path_ratio)
        self.assertAlmostEqual(baseline[sensitivity.FEATURES[-2]], agg.median_reach_duration_seconds)
        self.assertEqual(qc["valid_reaches"], 1)
        self.assertIsNotNone(ref[0]["reach_onset_error_s"])
        self.assertEqual(baseline[sensitivity.FEATURES[1]], 1)
        self.assertEqual(results["list_focus_s=0.06"][0][sensitivity.FEATURES[1]], 0)
        self.assertEqual(results["target_focus_s=0.06"][0][sensitivity.FEATURES[1]], 1)
        self.assertEqual(len(results), 28)

    def test_split_is_applied_before_tracker_reads_and_outputs_render(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp = Path(tmp)
            holdout = tmp/"participant_holdout_split.csv"
            pd.DataFrame({"participant_id": [f"P{i:02d}" for i in range(1, 33)],
                          "participant_group": ["Young", "Old"]*16,
                          "split": ["train"]*26+["test"]*6}).to_csv(holdout, index=False)
            trials = tmp/"performance.csv"
            pd.DataFrame(
                [(i, f"S{j:03}", f"T{d:03}", "Young" if i % 2 else "Old", c, "T1", d)
                 for i in range(1, 33) for j, c in enumerate(sensitivity.CONDITIONS, 1)
                 for d in (0, 2, 6, 10)],
                columns=["participant", "session", "trial", "group", "condition", "trial2", "level3"],
            ).to_csv(trials, index=False)
            catalogue = tmp/"CorrectLists.txt"
            catalogue.write_text("\n".join(f"correctLists.level{k}.{lang} = {{'Apple'}};"
                                  for k in (0, 2, 6, 10) for lang in ("EN", "NL")), encoding="utf-8")
            output = tmp/"sensitivity"
            opened = set()
            tracker = self.synthetic_tracker()

            info = {"method_id": "age_stratified_26_train_6_test_holdout_v1", "random_seed": 20260920,
                    "participant_count": 32, "test_set_locked_for_final_evaluation": True,
                    "test_set_allowed_during_model_development": False,
                    "training_group_counts": {"Old": 13, "Young": 13},
                    "test_group_counts": {"Old": 3, "Young": 3},
                    "training_participant_count": 26, "test_participant_count": 6}
            for field in ("outcomes", "condition", "difficulty", "tmt_b"):
                info[field + "_used_for_split_selection"] = False
            (tmp/"mod09_manifest.json").write_text(json.dumps(info))
            archive = tmp/"sensitivity_manifest.json"
            hashes = {"split": sensitivity.digest(holdout), "performance": sensitivity.digest(trials),
                      "correct_lists": sensitivity.digest(catalogue)}
            archive.write_text(json.dumps({
                "input_sha256": hashes, "participant_partition": "MOD-09 train only",
                "development_participants": 26, "trials": 312, "reserved_tracker_reads": 0,
                "scenarios": {n: sensitivity.asdict(c) for n, _, _, c, _ in sensitivity.scenarios()}}))
            fe = sensitivity.fe01
            metadata = fe.standardize_trial_table(fe.read_table(trials))
            saved = sensitivity.fe02.display_levels(metadata[sensitivity.TRIAL_KEY])
            base = next(sensitivity.measure_trial(metadata.iloc[0], tracker, fe.parse_correct_lists(catalogue)))[3]
            for field, value in base.items():
                saved[field] = value
            baseline = tmp/"trial_features.csv"
            saved.to_csv(baseline, index=False)
            (tmp/"feature_extraction_manifest.json").write_text(json.dumps({
                "schema_version": "fe04_all_grabs_v1", "search_and_reach_grab_scope": "all_valid_product_grabs",
                "reach_requires_target_focus": True, "trial_count": len(saved), "input_sha256": hashes,
                "trial_features_sha256": sensitivity.digest(baseline)}))
            for meta in metadata[metadata.participant_id.isin(pd.read_csv(holdout).participant_id[:26])].to_dict("records"):
                path = fe.build_trial_paths(meta, tmp).tracker
                path.parent.mkdir(parents=True, exist_ok=True)
                path.touch()

            def read(path):
                opened.add(path.parents[2].name)
                return sensitivity.fe01.TrackerLoadResult(tracker, [])

            # Run the true detector for one representative trial of each
            # condition. Reuse those measurements for other synthetic trials.
            original = sensitivity.measure_trial
            cached = {}
            def measure(meta, *args):
                if meta["condition_name"] not in cached:
                    cached[meta["condition_name"]] = list(original(meta, *args))
                for name, family, value, features, qc, errors in cached[meta["condition_name"]]:
                    yield name, family, value, features, qc.copy(), errors

            with patch.object(sensitivity.fe01, "load_tracker_table", side_effect=read) as load, \
                    patch.object(sensitivity, "measure_trial", side_effect=measure), \
                    contextlib.redirect_stdout(io.StringIO()):
                sensitivity.run(trials, tmp, catalogue, holdout, archive, baseline, output)
                self.assertEqual(load.call_count, 312)
            self.assertEqual(opened, {f"P{i:02d}" for i in range(1, 27)})
            manifest = json.loads((output/"sensitivity_manifest.json").read_text())
            self.assertEqual(manifest["reserved_tracker_reads"], 0)
            self.assertFalse(manifest["threshold_selected"])
            self.assertEqual(manifest["detector_validation"], "not performed")
            self.assertEqual(len(pd.read_csv(output/"trial_sensitivity.csv")), 312*28)
            self.assertEqual(len(manifest["tracker_sha256"]), 312)
            self.assertEqual(manifest["baseline_verified_sessions"], 312)
            expected = {f"{i:02d}_{plot[0]}.pdf" for i, plot in enumerate(sensitivity.PLOTS, 1)}
            expected.add("extraction_setting_comparisons.pdf")
            figures = output / "threshold_figures"
            self.assertEqual({f.name for f in figures.glob("*.pdf")}, expected)
            for name in expected:
                self.assertTrue((figures / name).read_bytes().startswith(b"%PDF"))
            captions = (figures / "captions.md").read_text(encoding="utf-8")
            self.assertIn("26 development participants", captions)
            self.assertIn("middle 50%", captions)
            self.assertIn("compared with no minimum", captions)

            refreshed = tmp / "refresh"
            with patch.object(sensitivity.fe01, "load_tracker_table") as load, \
                    contextlib.redirect_stdout(io.StringIO()):
                sensitivity.main(["--figures-from", str(output), "--output-dir", str(refreshed)])
                load.assert_not_called()
            self.assertEqual({f.name for f in refreshed.glob("*.pdf")}, expected)
            self.assertEqual((refreshed / "captions.md").read_text(encoding="utf-8"), captions)

            rows = pd.read_csv(output/"trial_sensitivity.csv")
            shuffled = sensitivity.paired_changes(rows.sample(frac=1, random_state=4))
            for feature in sensitivity.FEATURES:
                np.testing.assert_allclose(shuffled["delta_" + feature].sort_index(),
                                           rows["delta_" + feature], equal_nan=True)
            with self.assertRaisesRegex(ValueError, "duplicate"):
                sensitivity.paired_changes(pd.concat([rows, rows.iloc[:1]]))
            rows.loc[1, "session_id"] = "S999"
            with self.assertRaisesRegex(ValueError, "Unpaired"):
                sensitivity.paired_changes(rows)
            with (output/"trial_sensitivity.csv").open("a") as stream:
                stream.write("\n")
            with self.assertRaises(SystemExit), contextlib.redirect_stderr(io.StringIO()):
                sensitivity.main(["--figures-from", str(output), "--output-dir", str(tmp/"tampered")])

            bad = pd.read_csv(holdout)
            bad.loc[[0, 26], "split"] = ["test", "train"]
            bad.to_csv(holdout, index=False)
            with patch.object(sensitivity.fe01, "load_tracker_table") as load:
                with self.assertRaisesRegex(ValueError, "Frozen split"):
                    sensitivity.run(trials, tmp, catalogue, holdout, archive, baseline, tmp/"bad")
                load.assert_not_called()

    def test_signed_cancellation_missing_pairs_and_true_zero(self):
        field = sensitivity.FEATURES[0]
        df = pd.DataFrame({"participant_id": ["A"]*4 + ["B", "C"],
                           "delta_"+field: [-3, 3, 0, np.nan, 0, np.nan]})
        signed, absolute = sensitivity.participant_changes(df, field)
        self.assertEqual(signed.to_dict(), {"A": 0, "B": 0})
        self.assertEqual(absolute.to_dict(), {"A": 2, "B": 0})

    def test_missing_is_not_zero_in_reference(self):
        data = dict.fromkeys(sensitivity.KEY, 1)
        data.update(dict.fromkeys(sensitivity.FEATURES, 0.))
        rows = pd.DataFrame([dict(data, scenario="baseline")])
        reference = rows.copy()
        reference.loc[0, sensitivity.FEATURES[0]] = np.nan
        with self.assertRaisesRegex(ValueError, "Baseline differs"):
            sensitivity.verify_baseline(rows, reference)


    def test_tracker_key_reuse_fails_before_read(self):
        meta = pd.DataFrame(
            [(1, "S001", "T001", "Young", c, "T1", d)
             for c in sensitivity.CONDITIONS for d in (0, 2, 6, 10)],
            columns=["participant", "session", "trial", "group", "condition", "trial2", "level3"])
        with patch.object(sensitivity.fe01, "read_table", return_value=meta), \
                patch.object(sensitivity.fe01, "load_tracker_table") as load:
            with self.assertRaisesRegex(ValueError, "tracker identity"):
                sensitivity.development_trials(None, {"P01"})
            load.assert_not_called()
