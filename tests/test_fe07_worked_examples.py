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

    def test_render_separate_figures_and_preserve_unavailable(self):
        trial = {key: 1. for key in worked.extractor.FEATURE_ORDER}
        trial.update(participant_id="P01", condition_name="Visual", difficulty_level=2)
        trial[worked.extractor.PACE] = 3.
        trace = {"trial": trial, "grab_number": 2, "recording_bounds_seconds": [0., 8.],
                 "grabs": [{"grab_start_seconds": 3., "grab_release_seconds": 3.4,
                            "search_start_seconds": 1., "first_target_focus_seconds": 2.,
                            "reach_start_seconds": 2.4},
                           {"grab_start_seconds": 6., "grab_release_seconds": 6.4,
                            "search_start_seconds": 4., "first_target_focus_seconds": 4.5,
                            "reach_start_seconds": 5.}],
                 "visits": [{"list_visit_start_seconds": .2, "list_visit_end_seconds": 1.,
                             "list_visit_duration_seconds": .8, "is_initial_view": True},
                            {"list_visit_start_seconds": 3.5, "list_visit_end_seconds": 4.,
                             "list_visit_duration_seconds": .5, "is_initial_view": False}],
                 "detail": {"hand": "right", "time_origin_seconds": 3.,
                            "events": {"search_start": 1., "first_target_focus": 1.5,
                                       "reach_start": 2., "grab_start": 3.},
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
                self.assertEqual(combined.get_pagecount(), 8)
            expected = {name for name, _ in worked.FIGURES} | {"worked_example_all.pdf"}
            self.assertEqual({p.name for p in (root / "P01").glob("*.pdf")}, expected)
            self.assertTrue(all(p.read_bytes().startswith(b"%PDF") for p in (root / "P01").glob("*.pdf")))
        fig = worked.timeline(trace)
        try:
            self.assertEqual(fig.axes[0].get_xlabel(), worked.TIME_LABEL)
            self.assertEqual(len(fig.axes[0].get_yticklabels()), 4)
        finally:
            worked.plt.close(fig)
        figs = [draw(trace) for draw in (worked.zoom, worked.head_rotation, worked.controller_speed)]
        try:
            self.assertTrue(all(fig.axes[0].get_xlabel() == worked.TIME_LABEL for fig in figs))
            self.assertTrue(all(fig.axes[0].get_xlim() == figs[0].axes[0].get_xlim() for fig in figs))
            self.assertTrue({"Start of search", "Product focus", "Start of reaching", "Product grab"} <=
                            {t.get_text() for t in figs[0].axes[0].texts})
            self.assertAlmostEqual(figs[1].axes[0].lines[0].get_xdata()[0], 4.)
        finally:
            for fig in figs:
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
