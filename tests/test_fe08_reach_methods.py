"""Check opt-in reach methods and the paired event comparison."""
import importlib
from pathlib import Path
import sys
import unittest

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "python"))
compare = importlib.import_module("13_compare_reach_methods")
core = compare.core


class ReachMethodTests(unittest.TestCase):
    def motion(self, positions):
        t = np.arange(len(positions))*.02
        return pd.DataFrame({"time": t, "left_pos_x": positions,
                             "left_pos_y": 0., "left_pos_z": 0.})

    def test_isolated_zero_and_pauses(self):
        tracker = self.motion([0., .02, .02, .04, .04, .06, .06, .08, .08, .10, .10, .12])
        samples = core.prepare_hand_motion(tracker, "left").samples
        speed = core._reach_candidate_speeds(samples, "raw")
        mask = core._reach_movement_mask(samples, speed, .05, "bridge_zero_20ms")
        self.assertTrue(mask[1:].all())
        tracker = self.motion([0., .02, .02, .02, .04, np.nan, .05, .07])
        samples = core.prepare_hand_motion(tracker, "left").samples
        speed = core._reach_candidate_speeds(samples, "raw")
        mask = core._reach_movement_mask(samples, speed, .05, "bridge_zero_20ms")
        self.assertFalse(mask[2:4].any())
        self.assertFalse(mask[5:7].any())

    def test_trailing_speed_and_no_invalid_bridge(self):
        tracker = self.motion([0., .02, .02, .04, .04, .06, np.nan, .08, .10, .12, .14, .16])
        samples = core.prepare_hand_motion(tracker, "left").samples
        speed = core._reach_candidate_speeds(samples, "window_80ms")
        self.assertTrue(np.isnan(speed[:4]).all())
        self.assertAlmostEqual(speed[4], .5)
        self.assertTrue(np.isnan(speed[6:11]).all())
        self.assertAlmostEqual(speed[11], 1.)

    def test_detector_defaults_and_alternatives(self):
        tracker = self.motion(np.floor(np.arange(26)/2)*.04)
        cache = core._TrialSignalCache(tracker)
        grab = core.ProductGrabEvent("apple", "Apple", "left", .50, .8, .30, True, True, False)
        search = core.SearchInterval("apple", .50, 0., .10, True)
        kwargs = dict(search_intervals=[search], cache=cache, all_grabs=True)
        default = core._detect_reach_intervals_with_cache(tracker, [grab], **kwargs)
        self.assertEqual(default, core._detect_reach_intervals_with_cache(tracker, [grab], **kwargs, reach_method="raw"))
        self.assertFalse(default.intervals[0].is_valid)
        for method in ("bridge_zero_20ms", "window_80ms"):
            self.assertTrue(core._detect_reach_intervals_with_cache(
                tracker, [grab], **kwargs, reach_method=method).intervals[0].is_valid)

    def test_pairs_detect_recovered_and_lost(self):
        row = dict.fromkeys(compare.EVENT_KEY, "test")
        events = pd.DataFrame([{**row, "scenario": name, "reach_valid": name != "baseline",
                                "reach_start_seconds": np.nan if name == "baseline" else .1,
                                "path_ratio": np.nan if name == "baseline" else 1.2}
                               for name in compare.METHODS])
        pairs = compare.event_comparisons(events)
        self.assertEqual(int(pairs.reach_recovered.sum()), 2)
        self.assertEqual(int(pairs.path_recovered.sum()), 2)
        self.assertEqual(int(pairs.reach_lost.sum()), 0)
        with self.assertRaises(ValueError):
            compare.event_comparisons(events.iloc[:-1])


if __name__ == "__main__":
    unittest.main()
