"""Synthetic checks of sensory regression and paired prediction summaries."""
import argparse
import importlib
from pathlib import Path
import sys
import tempfile
import unittest

import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "python"))
mod = importlib.import_module("20_compare_nonlinear_models")


class SensoryTest(unittest.TestCase):
    def setUp(self):
        d = pd.DataFrame(np.random.default_rng(42).normal(size=(24, 12)), columns=mod.base.ALL)
        d["condition_name"] = "Visual"
        d["Participant"] = np.repeat(list("abcdef"), 4)
        d["difficulty_level"] = np.tile(range(4), 6)
        d["session_id"] = d.difficulty_level
        self.d = d
        self.f = pd.DataFrame(dict(participant_id=list("abcde"), outer_excluded="f",
                                   inner_validation_fold=[5, 4, 3, 2, 1]))

    def test_grid(self):
        self.assertEqual(sum(len(mod.ParameterGrid(g)) for g in mod.GRIDS.values()), 72)
        self.assertEqual(mod.estimator("Random Forest", {}).n_estimators, 500)
        self.assertIsInstance(mod.estimator("SVR", {})[0], StandardScaler)

    def test_membership(self):
        groups = self.d.Participant.values[:20]
        for a, b in mod.folds_for(groups, self.f, "f"):
            self.assertFalse(set(groups[a]) & set(groups[b]))
        with self.assertRaises(ValueError):
            mod.folds_for(groups, self.f, "a")
        with self.assertRaises(ValueError):
            mod.folds_for(groups, self.f.assign(inner_validation_fold=1), "f")

    def test_outer_data_never_used_for_tuning(self):
        changed = self.d.copy()
        changed.loc[20:, list(mod.base.ALL)] = 10000.
        changed.loc[20:, "difficulty_level"] = 0
        for name in ("SVR", "Decision Tree"):
            a, best, log = mod.fit_fold(self.d, self.f, "f", name)
            _, other, log2 = mod.fit_fold(changed, self.f, "f", name)
            self.assertEqual(best, other)
            self.assertEqual(log, log2)
            self.assertEqual(best["inner_mae"], min(r["inner_mae"] for r in log))
            self.assertEqual(a.participant_id.tolist(), ["f"]*4)
            self.assertEqual(a.split.unique().tolist(), [mod.CV])

    def test_weighting_and_tolerances(self):
        d = pd.DataFrame(dict(condition="Visual", algorithm="Lasso", split=mod.CV,
                              participant_id=["a", "a", "b"], difficulty_level=[0, 1, 2],
                              prediction=[.25, 1.5, 2.]))
        score = mod.score_table(d).iloc[0]
        self.assertAlmostEqual(score.mae, .1875)
        self.assertAlmostEqual(score["accuracy_lt_0.25"], 100/3)
        self.assertAlmostEqual(score["accuracy_lt_0.50"], 200/3)

    def test_matched_sensitivity(self):
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp)
            frames = []
            for name in [*mod.GRIDS, "Lasso"]:
                for split in (mod.CV, "Training"):
                    for condition in mod.CONDITIONS:
                        d = pd.DataFrame(dict(participant_id=np.repeat(range(26), 4),
                                              difficulty_level=np.tile(range(4), 26),
                                              session_id=np.tile(range(4), 26),
                                              prediction=1., condition=condition,
                                              algorithm=name, split=split))
                        if name == "Lasso":
                            d.loc[3, "prediction"] = 5.325601
                        d["absolute_error"] = abs(d.prediction-d.difficulty_level)
                        frames.append(d)
            pd.concat(frames).to_csv(out/"predictions.csv", index=False)
            args = argparse.Namespace(out=out, reference=out, features=out/"predictions.csv",
                                      split=out/"predictions.csv", workbook=out/"predictions.csv",
                                      manifest=out/"predictions.csv")
            for file in ("validation_folds.csv", "run_manifest.json"):
                (out/file).touch()
            pd.DataFrame([dict(condition="Visual", algorithm="SVR", outer_excluded="a",
                               C=1, gamma=.01, epsilon=.1)]).to_csv(out/"hyperparameters.csv", index=False)
            mod.summarise(args)
            self.assertEqual(pd.read_csv(out/"grid_boundaries.csv").at_low.sum(), 1)
            self.assertEqual(pd.read_csv(out/"sensitivity_results.csv").sessions.tolist(), [103]*4)
            self.assertEqual(len(pd.read_csv(out/"extreme_prediction.csv")), 4)
            self.assertEqual(len(pd.read_csv(out/"participant_differences.csv")), 156)
