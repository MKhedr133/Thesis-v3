"""Focused synthetic tests for the worked-example renderer and selection."""
import importlib
from pathlib import Path
import sys
import tempfile
import unittest

import numpy as np
import pandas as pd
from matplotlib.backends.backend_pdf import PdfPages

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "python"))
worked = importlib.import_module("12_plot_worked_examples")


class WorkedExamplesTests(unittest.TestCase):
    def test_candidate_order_and_no_previous_grab(self):
        grabs = pd.DataFrame({
            "grab_start_seconds": [3., 6., 9.], "hand": ["left", "right", "right"],
            "search_start_seconds": [1., 4., 7.], "first_target_focus_seconds": [2., 4.5, 8.5],
            "reach_start_seconds": [2., 5., 8.], "reach_path_ratio": [1.1, 1.1, 1.1]})
        visits = pd.DataFrame({"list_visit_end_seconds": [1., 4., 7.]})
        self.assertEqual(worked.eligible_grabs(grabs, visits, .6), [1, 2])
        self.assertEqual(worked.eligible_grabs(grabs, visits.iloc[:1], .6), [])
        grabs.loc[1, "reach_path_ratio"] = np.nan
        self.assertEqual(worked.eligible_grabs(grabs, visits, .6), [2])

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
                            "reach_start_seconds": 2.4},
                           {"grab_start_seconds": 6., "grab_release_seconds": 6.4,
                            "search_start_seconds": 4., "first_target_focus_seconds": 4.5,
                            "reach_start_seconds": 4.25}],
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
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            with PdfPages(root / "all.pdf") as combined:
                worked.render(trace, root / "P01", combined)
                self.assertEqual(combined.get_pagecount(), 4)
            expected = {name for name, _ in worked.FIGURES} | {"worked_example_all.pdf", "session_measurements.pdf"}
            self.assertEqual({p.name for p in (root / "P01").glob("*.pdf")}, expected)
            self.assertTrue(all(p.read_bytes().startswith(b"%PDF") for p in (root / "P01").glob("*.pdf")))
        fig = worked.timeline(trace)
        try:
            self.assertEqual(fig.axes[0].get_xlabel(), worked.TIME_LABEL)
            self.assertEqual(len(fig.axes[0].get_yticklabels()), 6)
        finally:
            worked.plt.close(fig)
        fig = worked.activities(trace)
        try:
            ax = fig.axes[0]
            self.assertEqual([t.get_text() for t in ax.get_legend().texts],
                             ["Grab start (numbered in order)", "Grab 2: interaction shown in detail"])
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


if __name__ == "__main__":
    unittest.main()

