"""Focused synthetic tests for the worked-example renderer and selection."""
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
from matplotlib.backends.backend_pdf import PdfPages

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "python"))
worked = importlib.import_module("12_plot_worked_examples")


class WorkedExamplesTests(unittest.TestCase):
    def test_selection_uses_each_saved_grab_without_detail_gate(self):
        grabs = [
            {"grab_start_seconds": 3., "search_start_seconds": 1., "search_interval_valid": True},
            {"grab_start_seconds": 6., "search_start_seconds": 4., "search_interval_valid": False},
            {"grab_start_seconds": 9., "search_start_seconds": None},
        ]
        trace = {"grabs": grabs, "session_window": {"bounds_seconds": [0., 10.]}, "detail": None}
        for number, expected in [(None, None), (1, (1., 3.)), (2, (4., 6.)), (3, (9., 9.))]:
            trace["grab_number"] = number
            selection = worked.selection(trace)
            self.assertEqual(selection[:2] if selection else None, expected)
        trace["grab_number"] = 2
        self.assertIn("target focus unavailable", worked.selection(trace)[2])
        trace["grab_number"] = 3
        self.assertIn("grab start only", worked.selection(trace)[2])

    def test_display_categories_and_active_period(self):
        catalogue = worked.core.ProductCatalog({(0, "EN"): ("apple",)})
        def episode(name, tag):
            return worked.core.FocusEpisode(name, name, tag, tag, 0., 1., 1.)
        for name, tag, expected in [
            ("apple", "mainshelf", "Products"), ("first shelf", "mainshelf", "Shelves"),
            ("cube", "mainshelf", "Other / unclassified"), ("shopping_basket", "cart", "Shopping cart"),
            ("samsung_tab", "tablet", "Shopping list"), ("bodum", "mainshelf", "Non-task objects"),
            ("unlisted product", "mainshelf", "Products"),
            ("Blue yogurt cup (3)", "Yoghurt", "Products"),
            ("Brown sandwich", "MainShelf", "Products"),
            ("Orange Santa bottle (4)", "Soda (Santa)", "Products"),
            ("Red chips can", "Chips", "Products"),
            ("Red peanut butter jar (3)", "Pindakaas (Peb)", "Products"),
            ("White milk carton (5)", "Melk", "Products"),
            ("Yellow lemon (1)", "Citroen", "Products"),
            ("Blue pizza dough roll", "Dough", "Products"),
            ("shopping_basket (2)", "MainShelf", "Shopping cart"),
            ("unidentified name", "Cart", "Shopping cart"),
            ("NPC Alt Cart", "NPC", "Non-task objects"),
            ("Cube (2)", "MainShelf", "Other / unclassified"),
            ("destination outside", "untagged", "Other / unclassified"),
            ("unknown object", "MainShelf", "Other / unclassified"),
        ]:
            self.assertEqual(worked.display_focus_category(episode(name, tag), catalogue, {"unlisted product"}), expected)
        for name, tag in [("NPC Alt Cart", "NPC"), ("NPC Alt Cart", "Cart"),
                          ("Business man 80s (2)", "NPC")]:
            self.assertEqual(worked.display_focus_category(episode(name, tag), catalogue, set(),
                                                           separate_npc=True), "NPC")
            self.assertEqual(worked.display_focus_category(episode(name, tag), catalogue, set()),
                             "Non-task objects")
        self.assertEqual(worked.display_focus_category(episode("shopping_basket", "Cart"), catalogue, set(),
                                                       separate_npc=True), "Shopping cart")
        for condition in worked.descriptive.CONDITIONS:
            for level in range(4):
                self.assertEqual(worked.npc_row({"condition_name": condition, "difficulty_level": level}),
                                 condition == "Visual" and level > 0)
        # A catalogue-normalised name must not hide an original cart label.
        raw_cart = worked.core.FocusEpisode("different name", "shopping_basket",
                                            "mainshelf", "MainShelf", 0., 1., 1.)
        self.assertEqual(worked.display_focus_category(raw_cart, catalogue, set()), "Shopping cart")
        raw_product = worked.core.FocusEpisode("different name", "Yellow lemon (1)",
                                               "citroen", "Citroen", 0., 1., 1.)
        self.assertEqual(worked.display_focus_category(raw_product, catalogue, set()), "Products")
        class Cache:
            def __init__(self, end):
                self.times = np.arange(0., end+.01, .02)
            def time_seconds(self):
                return self.times
            def blackout_values(self):
                return np.zeros(len(self.times), dtype=bool)
        self.assertTrue(worked.active_recording(Cache(90.))["nominal_90s_verified"])
        window = worked.active_recording(Cache(103.22))
        self.assertFalse(window["nominal_90s_verified"])
        np.testing.assert_allclose(window["bounds_seconds"], [0.,103.22])

    def test_render_separate_figures_and_preserve_unavailable(self):
        trial = {key: 1. for key in worked.extractor.FEATURE_ORDER}
        trial.update(participant_id="P01", condition_name="Visual", difficulty_level=2)
        trial[worked.extractor.PACE] = 3.
        trace = {"trial": trial, "grab_number": 2, "recording_bounds_seconds": [0., 90.],
                 "session_window": {"bounds_seconds": [0., 90.], "nominal_90s_verified": True},
                 "session_focus": [[3.5, 4., "Shopping list", "tablet"], [4., 4.5, "Shelves", "first shelf"], [4.5, 6., "Products", "apple"]],
                 "grabs": [{"grab_start_seconds": 3., "grab_release_seconds": 3.4,
                            "search_start_seconds": 1., "first_target_focus_seconds": 2.,
                            "search_interval_valid": True, "reach_start_seconds": 2.4},
                           {"grab_start_seconds": 6., "grab_release_seconds": 6.4,
                            "search_start_seconds": 4., "first_target_focus_seconds": 4.5,
                            "search_interval_valid": True, "reach_start_seconds": 4.25}],
                 "visits": [{"list_visit_start_seconds": .2, "list_visit_end_seconds": 1.,
                             "list_visit_duration_seconds": .8, "is_initial_view": True},
                            {"list_visit_start_seconds": 3.5, "list_visit_end_seconds": 4.,
                             "list_visit_duration_seconds": .5, "is_initial_view": False}],
                 "detail": {"target_product": "apple", "hand": "right", "time_origin_seconds": 3.,
                            "events": {"search_start": 1., "first_target_focus": 1.5,
                                       "reach_start": 1.25, "grab_start": 3.},
                            "focus": [[.5, 1., "List focus"], [1., 1.5, "Other focus"],
                                      [1.5, 3., "Target-labelled focus"]],
                            "head_rotation": [[1., 0.], [1.5, 10.]],
                            "hand_speed": [[0., 0.], [2., .1], [2.5, .5], [3., .1]],
                            "speed_threshold_m_s": .05, "reach_path_xyz_m": [[0., 0., 0.], [.1, .1, 0.], [.2, 0., 0.]],
                            "non_task_seconds": 0., "head_rotation_degrees": 10.,
                            "path_length_m": .2828, "endpoint_distance_m": .2, "reach_path_ratio": 1.414}}
        trace["grab_details"] = [
            {"grab_number": 1, "directory": "Grab_01", "detail": None,
             "unavailable": {name: "Measurement unavailable." for name, _ in worked.FIGURES[2:]}},
            {"grab_number": 2, "directory": "Grab_02", "detail": trace["detail"], "unavailable": {}},
        ]
        trace["session_focus"].append([7., 8., "NPC", "npc alt cart"])
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            with PdfPages(root / "all.pdf") as combined:
                worked.render(trace, root / "P01", combined)
                self.assertEqual(combined.get_pagecount(), 2)
            expected = {name for name, _ in worked.FIGURES[:2]} | {"worked_example_all.pdf", "session_measurements.pdf"}
            self.assertEqual({p.name for p in (root / "P01").glob("*.pdf")}, expected)
            for item in trace["grab_details"]:
                folder = root / "P01" / item["directory"]
                self.assertEqual({p.name for p in folder.glob("*.pdf")}, {name for name, _ in worked.FIGURES})
                self.assertTrue(all(p.read_bytes().startswith(b"%PDF") for p in folder.glob("*.pdf")))
        overview = {**trace, "grab_number": None, "detail": None}
        for draw in (worked.timeline, worked.activities):
            fig = draw(overview)
            try:
                ax = fig.axes[0]
                self.assertFalse(ax.patches)
                self.assertTrue(ax.get_legend() is None or all(
                    "selected interaction" not in t.get_text() for t in ax.get_legend().texts))
            finally:
                worked.plt.close(fig)
        # Same session axis with distinct correctly located highlights.
        for n, bounds in [(1, (1., 3.)), (2, (4., 6.))]:
            for draw in (worked.timeline, worked.activities):
                fig = draw({**trace, "grab_number": n})
                try:
                    ax = fig.axes[0]
                    self.assertEqual(ax.get_xlim(), (0., 90.))
                    patch = ax.patches[0]
                    self.assertAlmostEqual(patch.get_x(), bounds[0])
                    self.assertAlmostEqual(patch.get_width(), bounds[1]-bounds[0])
                finally:
                    worked.plt.close(fig)
        fig = worked.timeline(trace)
        try:
            self.assertEqual(fig.axes[0].get_xlabel(), worked.TIME_LABEL)
            self.assertEqual(len(fig.axes[0].get_yticklabels()), 7)
            self.assertIn("NPC", [v.get_text() for v in fig.axes[0].get_yticklabels()])
        finally:
            worked.plt.close(fig)
        for condition, level in [("Visual", 0), ("Auditory", 2), ("Cognitive", 3)]:
            fig = worked.timeline({**overview, "trial": {**trial, "condition_name": condition, "difficulty_level": level}})
            try:
                self.assertNotIn("NPC", [v.get_text() for v in fig.axes[0].get_yticklabels()])
            finally:
                worked.plt.close(fig)
        fig = worked.activities(trace)
        try:
            ax = fig.axes[0]
            self.assertEqual([t.get_text() for t in ax.get_legend().texts],
                             ["Grab start (numbered in order)", "Grab 2: selected interaction"])
            self.assertEqual([t.get_text() for t in ax.texts], ["1", "2"])
        finally:
            worked.plt.close(fig)
        fig = worked.zoom(trace)
        try:
            self.assertEqual(len(fig.axes), 1)
            speed = fig.axes[0]
            self.assertEqual(speed.get_xlabel(), worked.TIME_LABEL)
            self.assertEqual(speed.get_ylabel(), "Controller speed (m/s)")
            self.assertEqual(speed.get_title(loc="left"), "Grab 2: apple (right controller)")
            self.assertEqual({t.get_text() for t in speed.get_legend().texts},
                             {v[0] for v in worked.EVENT_STYLES.values()}
                             | {"Speed threshold (0.050 m/s)", "Reaching (1.75 s)"})
            np.testing.assert_allclose(speed.lines[0].get_ydata(), [0., .1, .5, .1])
            np.testing.assert_allclose(speed.lines[0].get_xdata(), [3., 5., 5.5, 6.])
            # Reaching may start before first valid product focus; no reordering.
            np.testing.assert_allclose([line.get_xdata()[0] for line in speed.lines[1:]],
                                       [4., 4.5, 4.25, 6.])
        finally:
            worked.plt.close(fig)
        fig = worked.controller_path(trace)
        try:
            ax = fig.axes[0]
            self.assertEqual(ax.get_zlabel(), "Z position (m)")
            xyz = np.array(trace["detail"]["reach_path_xyz_m"])
            np.testing.assert_allclose(np.array(ax.lines[0].get_data_3d()).T, xyz-xyz[0])
            np.testing.assert_allclose(np.array(ax.lines[1].get_data_3d()).T, xyz[[0, -1]]-xyz[0])
            np.testing.assert_allclose(np.ptp([ax.get_xlim(), ax.get_ylim(), ax.get_zlim()], axis=1),
                                       np.ptp(ax.get_xlim()))
        finally:
            worked.plt.close(fig)
        fig = worked.trial_summary(trace)
        try:
            self.assertEqual(len(fig.axes[0].tables), 1)
            self.assertEqual(len(fig.axes[0].tables[0].get_celld()), 33)
        finally:
            worked.plt.close(fig)
        self.assertEqual(worked.finite_number(None), "Unavailable")

    def test_batch_has_all_384_unique_session_directories(self):
        # Exercise the real traversal, filtering, trace and manifest writer.
        # Stub expensive raw replay/rendering; those are tested separately.
        participants = [f"P{i:02}" for i in range(1, 33)]
        trials = pd.DataFrame([
            dict(participant_id=p, session_id="S001", source_tracker_csv_filename=f"T{j*4+l+1:03}.csv",
                 condition_name=c, difficulty_level=l, trial_order=j*4+l+1,
                 recorded_difficulty_code=(0, 2, 6, 10)[l],
                 **{key: np.nan for key in worked.extractor.FEATURE_ORDER})
            for p in participants for j, c in enumerate(worked.descriptive.CONDITIONS)
            for l in range(4)])
        train = trials[trials.participant_id.isin(participants[:26])]
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            measurement = root / "measurements"
            measurement.mkdir()
            cat = root / "catalogue.txt"
            cat.write_text("test")
            split = root / "split.csv"
            (root / "sensitivity_manifest.json").write_text(json.dumps({"threshold_selected": True}))
            settings = worked.core.ExtractionSettings()
            from dataclasses import asdict
            manifest = {"extraction_settings": asdict(settings), "grab_count": 2,
                        "input_sha256": {"correct_lists": worked.digest(cat)},
                        "code_sha256": {Path(m.__file__).name: worked.digest(m.__file__)
                                        for m in (worked.core, worked.extractor)}}
            saved_grabs = pd.DataFrame([{**trials.iloc[0][worked.KEY].to_dict(), "canonical_product_name": "apple",
                                         "hand": "right", "grab_start_seconds": 4.},
                                        {**trials.iloc[0][worked.KEY].to_dict(), "canonical_product_name": "pear",
                                         "hand": "left", "grab_start_seconds": 2.}],
                                       columns=worked.KEY + worked.GRAB_FIELDS)
            saved_grabs.to_csv(measurement / "product_grab_events.csv", index=False)
            pd.DataFrame(columns=worked.KEY + worked.LIST_FIELDS).to_csv(
                measurement / "shopping_list_visits.csv", index=False)
            qc = trials[worked.KEY].assign(tracker_loaded=False, real_product_grab_count=np.nan)
            qc.to_csv(measurement / "feature_extraction_qc.csv", index=False)

            def render_stub(trace, directory, combined):
                directory.mkdir(parents=True)
                return []

            output = root / "worked"
            with (patch.object(worked.descriptive, "load_trials", return_value=(trials, "source", manifest)),
                  patch.object(worked.descriptive, "training_trials", return_value=(train, "split")),
                  patch.object(worked.core, "parse_correct_lists"),
                  patch.object(worked, "render", side_effect=render_stub),
                  contextlib.redirect_stdout(io.StringIO())):
                worked.run(measurement, root, split, root, cat, output)
                with self.assertRaisesRegex(ValueError, "development participant"):
                    worked.run(measurement, root, split, root, cat, root/"preview", participant="P32")
            examples = json.loads((output / "worked_example_manifest.json").read_text())["examples"]
            expected = {f"{p}/{c}/Level_{l}" for p in participants
                        for c in worked.descriptive.CONDITIONS for l in range(4)}
            self.assertEqual(len(examples), 384)
            self.assertEqual({r["directory"] for r in examples}, expected)
            self.assertEqual(sum(r["partition"] == "development" for r in examples), 312)
            self.assertEqual(sum(r["partition"] == "reserved" for r in examples), 72)
            self.assertTrue(all(r["status"] == "Unavailable" for r in examples))
            self.assertEqual(sum(r["grab_count"] for r in examples), 2)
            example = next(r for r in examples if r["grab_count"])
            self.assertEqual([g["product"] for g in example["grabs"]], ["pear", "apple"])
            self.assertEqual([g["directory"] for g in example["grabs"]], ["Grab_01", "Grab_02"])
            self.assertTrue(all(f["status"] == "Unavailable" for g in example["grabs"] for f in g["figures"].values()))
            for r in examples:
                trace = json.loads((output / r["directory"] / "trace.json").read_text())
                self.assertEqual(trace["trial"]["participant_id"], r["participant_id"])
                self.assertEqual(trace["trial"]["condition_name"], r["condition"])
                self.assertEqual(trace["trial"]["difficulty_level"], r["level"])

    def test_real_extraction_and_render_without_grabs(self):
        # Real detector, saved FE-04 audit tables and raw replay (not a mock).
        # The cart is actually recorded here; no valid grabs does not erase it.
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            performance = root / "performance.csv"
            performance.write_text(
                "participant;session;trial;group;condition;trial2;level3;language;performance\n"
                "P1;S001;T001;Young;Visual;T1;2;EN;0\n", encoding="utf-8")
            lists = root / "CorrectLists.txt"
            lists.write_text("\n".join(f"correctLists.level{k}.{lang} = {{'Apple', 'Bread'}};"
                             for k in (0, 2, 6, 10) for lang in ("EN", "NL")), encoding="utf-8")
            raw = root / "raw"
            trackers = raw / "P1" / "P01_HMD_Data" / "P01" / "S001" / "trackers"
            trackers.mkdir(parents=True)
            times = np.arange(301) / 100
            tracker = pd.DataFrame({"time": times, "enableBlackout": False,
                                    "focus_object_name": np.select([times < 1., times < 2.], ["shopping_basket", "NPC Alt Cart"], default="Tablet"),
                                    "focus_object_tag": np.select([times < 1., times < 2.], ["Cart", "NPC"], default="Tablet"),
                                    "is_grabbing_right": False, "is_grabbing_left": False,
                                    "grabbed_object_right": "noObjectGrabbed",
                                    "grabbed_object_left": "noObjectGrabbed",
                                    "hmd_rot_w": 1., "hmd_rot_x": 0., "hmd_rot_y": 0., "hmd_rot_z": 0.})
            tracker.to_csv(trackers / "data_collector_vr_sample_T001.csv", index=False)
            out = root / "measurements"
            worked.extractor.run_extraction(performance, raw, lists, out, all_grabs=True)
            trial = pd.read_csv(out / "trial_features.csv").iloc[0].to_dict()
            grabs = pd.read_csv(out / "product_grab_events.csv")
            visits = pd.read_csv(out / "shopping_list_visits.csv")
            qc = pd.read_csv(out / "feature_extraction_qc.csv").iloc[0]
            self.assertEqual(len(grabs), 0)
            trace, reasons = worked.session_trace(trial, grabs, visits, qc, raw,
                worked.core.parse_correct_lists(lists), worked.core.ExtractionSettings(),
                "raw", "development", None)
            self.assertIsNone(trace["detail"])
            self.assertIn("No detected product grabs in this session.", reasons)
            self.assertTrue(any(row[2] == "Shopping cart" for row in trace["session_focus"]))
            self.assertTrue(any(row[2] == "NPC" for row in trace["session_focus"]))
            with PdfPages(root / "all.pdf") as combined:
                directory = root / "P01" / "Visual" / "Level_1"
                files = worked.render(trace, directory, combined)
                self.assertEqual(combined.get_pagecount(), 2)
            self.assertEqual(set(files), {"session_measurements.pdf", "worked_example_all.pdf",
                                          "01_session_focus.pdf", "02_session_activities.pdf"})
            self.assertEqual({p.name for p in directory.glob("*.pdf")}, set(files))
            self.assertTrue(all((directory / f).read_bytes().startswith(b"%PDF") for f in files))

            # Replay a different tracker with actual eligible product interaction.
            time = np.arange(501) / 100
            starts = [.8, 1.6, 2.4, 3.2, 4.]
            names = ["Apple", "Pear", "Apple", "Bread", "Pear"]
            segments = [(time >= t) & (time < t+.25) for t in starts]
            focus = [(time >= t-.3-1e-9) & (time < t+.25) for t in starts[:-1]]
            focus.insert(0, time < .2)
            focus.insert(1, (time >= 1.12) & (time < 1.20))
            delta = sum(np.clip(time-(t-.29), 0, .29) for t in starts)
            tracker = pd.DataFrame({
                "time": time, "enableBlackout": False,
                "focus_object_name": np.select(focus, ["Tablet", "Tablet", *names[:-1]], default="Side R"),
                "focus_object_tag": np.select(focus[:2], ["Tablet", "Tablet"], default="MainShelf"),
                "is_grabbing_right": np.logical_or.reduce(segments),
                "grabbed_object_right": np.select(segments, names, default="noObjectGrabbed"),
                "is_grabbing_left": False, "grabbed_object_left": "noObjectGrabbed",
                "right_pos_x": delta, "right_pos_y": 0., "right_pos_z": 0.,
                "hmd_rot_w": 1., "hmd_rot_x": 0., "hmd_rot_y": 0., "hmd_rot_z": 0.})
            tracker.to_csv(trackers / "data_collector_vr_sample_T001.csv", index=False)
            out = root / "measurements_available"
            worked.extractor.run_extraction(performance, raw, lists, out,
                                            all_grabs=True, reach_method="bridge_zero_20ms")
            trial = pd.read_csv(out / "trial_features.csv").iloc[0].to_dict()
            grabs = pd.read_csv(out / "product_grab_events.csv", float_precision="round_trip")
            visits = pd.read_csv(out / "shopping_list_visits.csv", float_precision="round_trip")
            qc = pd.read_csv(out / "feature_extraction_qc.csv").iloc[0]
            trace, _ = worked.session_trace(trial, grabs, visits, qc, raw,
                worked.core.parse_correct_lists(lists), worked.core.ExtractionSettings(),
                "bridge_zero_20ms", "development", None)
            self.assertIsNone(trace["detail"])
            self.assertEqual([item["grab_number"] for item in trace["grab_details"]], list(range(1, len(grabs)+1)))
            self.assertEqual(len(trace["grab_details"]), 5)
            # First grab and repeat grabs are included, even without that old median/list gate.
            self.assertEqual(trace["grab_details"][0]["unavailable"], {})
            self.assertTrue(any(not item["unavailable"] for item in trace["grab_details"]))
            self.assertTrue(trace["grab_details"][-1]["unavailable"])
            with PdfPages(root / "available.pdf") as combined:
                directory = root/"available"/"P01"/"Visual"/"Level_1"
                files = worked.render(trace, directory, combined)
                self.assertEqual(combined.get_pagecount(), 2)
            self.assertEqual(len(files), 4)
            self.assertEqual(len(list(directory.glob("Grab_*"))), len(grabs))
            for item in trace["grab_details"]:
                self.assertEqual(len(list((directory/item["directory"]).glob("*.pdf"))), 4)
            # Path unavailability must not suppress a supported speed figure.
            altered, cache, episodes, vv, gg, _ = worked.reproduce(
                trial, grabs, visits, raw, worked.core.parse_correct_lists(lists),
                worked.core.ExtractionSettings(), "bridge_zero_20ms", qc=qc)
            gg.loc[0, "reach_path_ratio"] = np.nan
            detail, unavailable = worked.detail_trace(cache, episodes, vv, gg, 0,
                worked.core.ExtractionSettings(), worked.core.parse_correct_lists(lists),
                "bridge_zero_20ms", trace["session_window"])
            self.assertNotIn("03_selected_product_interaction.pdf", unavailable)
            self.assertIn("04_controller_path.pdf", unavailable)
            self.assertTrue(detail["hand_speed"])


if __name__ == "__main__":
    unittest.main()

