import importlib
from pathlib import Path
import sys
import unittest
from unittest.mock import patch

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "python"))
m = importlib.import_module("15_reduce_linear_models")


class ReductionTests(unittest.TestCase):
    def test_grid_matches_individual_fits(self):
        rng = np.random.default_rng(42)
        x = rng.normal(size=(40, 4))
        y = rng.normal(size=40)
        scale = m.StandardScaler().fit(x[:32])
        for family in m.FAMILIES:
            predicted = m.grid_predictions(family, scale.transform(x[:32]),
                                           y[:32]-y[:32].mean(), scale.transform(x[32:]))
            expected = np.column_stack([m.base.fit(family, p, x[:32], y[:32]).predict(x[32:])
                                        for p in m.GRIDS[family]])
            np.testing.assert_allclose(predicted+y[:32].mean(), expected, atol=1e-6)

    def test_both_limits_and_fallback(self):
        def row(error, r2, size):
            return dict(mae=error, r2=r2, nonzero=size, size=size, se_mae=.03, se_r2=.03)
        rows = [row(.39, .81, 8), row(.398, .805, 6), row(.41, .71, 4)]
        self.assertEqual(m.choose(rows)[0]["size"], 6)
        answer, limits = m.choose([row(.3, .4, 3), row(.5, .8, 8)])
        self.assertTrue(limits["fallback"])
        self.assertEqual(answer["size"], 8)

    def test_grouping_and_scores(self):
        rng = np.random.default_rng(13)
        x = rng.normal(size=(28, 4))
        g = np.repeat(np.arange(7), 4)
        y = np.tile(np.arange(4), 7)
        folds = list(m.inner_data(x, y, g))
        pred = np.empty(len(y))
        for va, train, _, valid, _ in folds:
            tr = ~np.isin(g, g[va])
            self.assertEqual(len(train), tr.sum())
            np.testing.assert_allclose(train.mean(axis=0), 0, atol=1e-12)
            pred[va] = m.base.fit("OLS", {}, x[tr], y[tr]).predict(x[va])
        row = m.evaluate("OLS", (0, 1, 2, 3), folds, y, np.arange(28).reshape(7, 4))
        expected = m.base.metrics(y, pred, g)
        for key in ("mae", "r2"):
            self.assertAlmostEqual(row[key], expected[key])

    def test_outer_isolation_and_path(self):
        rng = np.random.default_rng(7)
        d = pd.DataFrame(rng.normal(size=(28, 12)), columns=m.FEATURES)
        d["Participant"] = np.repeat(np.arange(7), 4)
        d["difficulty_level"] = np.tile(range(4), 7)
        with patch.object(m, "FAMILIES", ("OLS",)):
            first = m.analyse(d, 1)
            d.loc[d.Participant == 1, :] = d.loc[d.Participant == 1, :].assign(
                difficulty_level=100, age_group_old=999)
            self.assertEqual(first, m.analyse(d, 1))
        self.assertEqual(len(first[0]), 78)
        self.assertEqual([r["size"] for r in first[1]], list(range(12, 0, -1)))
        for a, b in zip(first[1], first[1][1:]):
            self.assertLess(set(b["columns"]), set(a["columns"]))
