"""Synthetic tests for sensory selection and paired validation."""
from collections import defaultdict
import importlib
from pathlib import Path
import sys
import unittest
from unittest.mock import patch

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/"python"))
mod = importlib.import_module("22_reduce_sensory_lasso")


class SensoryTest(unittest.TestCase):
    def test_grid(self):
        grid = mod.grid()
        self.assertEqual([p for p, original in grid if original],
                         mod.base.parameter_grid("LASSO"))
        self.assertEqual(len(set(tuple(p.values()) for p, _ in grid)), len(grid))

    def test_selection_and_ties(self):
        rows = pd.DataFrame(dict(mae=[.4, .39, .41, .41, .42], se=[.021]*5,
                                 size=[8, 7, 3, 3, 1], r2=[.8, .8, .7, .8, .6],
                                 original_grid=[True, False, False, False, False],
                                 alpha=range(5)))
        chosen, limits = mod.select(rows)
        self.assertAlmostEqual(limits["Reduced"], .411)
        self.assertEqual([chosen[k].alpha for k in mod.MAIN], [0, 1, 3])
        self.assertEqual(chosen["1%"].alpha, 1)

    def test_participant_se(self):
        scores = mod.shared.inner_scores(np.array([0., 1., 2., 3.]), np.array([0., 1., 1., 2.]),
                                  np.array(["a", "a", "b", "b"]))
        self.assertEqual(scores["mae"], .5)
        self.assertAlmostEqual(scores["se"], .5)

    def test_nested_and_raw_equation(self):
        data = pd.DataFrame(np.random.default_rng(42).normal(size=(24, 12)), columns=mod.base.ALL)
        data["Participant"] = np.repeat(list("abcdef"), 4)
        data["difficulty_level"] = np.tile(range(4), 6)
        data["session_id"] = data.difficulty_level
        tables = defaultdict(list)
        with patch.object(mod, "grid", return_value=mod.grid()[:2]):
            equations = mod.compare(data, tables)
        for row in tables["validation_folds"]:
            self.assertNotEqual(row["outer_excluded"], row["participant_id"])
        p = pd.DataFrame(tables["predictions"]).query("model == 'Reduced'")
        self.assertEqual(len(p[p.split == mod.CV]), 24)
        eq = equations["Reduced"]
        fitted = data[list(mod.base.ALL)] @ pd.Series(eq["coefficients"]) + eq["intercept"]
        np.testing.assert_allclose(fitted, p[p.split == "Training"].prediction, atol=1e-9)

    def test_constant_exclusion(self):
        rows = pd.DataFrame(dict(mae=[.3, .4], se=[.2]*2, size=[0, 3],
                                 original_grid=[True]*2, r2=[0., .1], alpha=[1., .01]))
        chosen, _ = mod.select(rows)
        self.assertTrue(all(row["size"] == 3 for row in chosen.values()))
        with self.assertRaises(ValueError):
            mod.select(rows.iloc[:1])

    def test_mismatched_sources(self):
        plots = importlib.import_module("23_plot_predictor_reduction")
        manifests = [dict(predictors=[], levels=[], sha256={"trial_features_train.csv": v})
                     for v in ("a", "b")]
        with patch.object(Path, "read_text", return_value="{}"), \
                patch.object(plots.json, "loads", side_effect=manifests):
            with self.assertRaisesRegex(ValueError, "Different source"):
                plots.load(Path("sensory"), Path("cognitive"))
