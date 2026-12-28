"""Small synthetic checks for the four-algorithm benchmark."""
import importlib
from pathlib import Path
import sys
import unittest
from unittest.mock import patch

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "python"))
bench = importlib.import_module("16_compare_linear_algorithms")


class BenchmarkTest(unittest.TestCase):
    def test_strict_tolerances_and_participant_weights(self):
        scores = bench.metrics(np.array([0., 1., 3., 0.]), np.array([-.25, 1.5, 3.1, 1.]),
                               np.array([0, 0, 0, 1]))
        self.assertAlmostEqual(scores["mae"], (.85/3 + 1)/2)
        self.assertEqual(scores["outside_0_3"], 2)
        self.assertEqual(scores["accuracy_lt_0.25"], 25)
        self.assertEqual(scores["accuracy_lt_0.50"], 50)
        self.assertNotIn("accuracy_lt_0.75", scores)

    def test_grouped_predictions_and_equations(self):
        data = pd.DataFrame(np.random.default_rng(16).normal(size=(24, 12)), columns=bench.base.ALL)
        data["condition_name"] = "Visual"
        data["Participant"] = np.repeat(list("abcdef"), 4)
        data["difficulty_level"] = np.tile(range(4), 6)
        data["session_id"] = data.difficulty_level
        tables = {k: [] for k in ("scores", "participant_errors", "predictions", "coefficients",
                                  "validation_folds", "tuning_results", "hyperparameters")}
        equations = {}
        with patch.object(bench.base, "parameter_grid", return_value=[{"alpha": .1}]):
            bench.compare(data, tables, equations)
        folds = pd.DataFrame(tables["validation_folds"])
        for excluded, group in folds.groupby("outer_excluded"):
            self.assertEqual(set(group.participant_id), set("abcdef") - {excluded})
            self.assertEqual(group.inner_validation_fold.nunique(), 5)
        pred = pd.DataFrame(tables["predictions"])
        self.assertEqual(len(pred), 24*4*2)
        self.assertFalse(pred.duplicated(["participant_id", "difficulty_level", "algorithm", "split"]).any())
        for name in bench.ALGORITHMS:
            eq = equations["Visual"][name]
            fitted = pred[(pred.algorithm == name) & (pred.split == "Training")]
            expected = data[list(bench.base.ALL)] @ pd.Series(eq["coefficients"]) + eq["intercept"]
            np.testing.assert_allclose(fitted.prediction, expected, atol=1e-9)
