import sys
import unittest
from pathlib import Path
import pandas as pd
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "python"))
from updated_explanations import decompose, g, z
from run_updated_interfaces import stage
from tempfile import TemporaryDirectory


class InterfaceTests(unittest.TestCase):
    def test_same_stage(self):
        train = pd.DataFrame(
            dict(split=["train"] * 3, difficulty_level=[0, 1, 1], x=[99.0, 2.0, 4.0])
        )
        pred, base, effects, _ = decompose(
            train,
            pd.DataFrame(dict(difficulty_level=[1], x=[5.0])),
            pd.Series(dict(x=2.0)),
            1.0,
        )
        self.assertEqual(base.item(), 7.0)
        self.assertEqual(effects.x.item(), 4.0)
        self.assertEqual(pred.item(), 11.0)

    def test_no_test_background(self):
        with self.assertRaises(ValueError):
            decompose(pd.DataFrame({"split": ["test"]}), None, None, None)

    def test_missing_run(self):
        with TemporaryDirectory() as d:
            with self.assertRaises(ValueError):
                stage(Path(d), Path(d))

    def test_no_coverage(self):
        self.assertTrue(
            np.isnan(g.MAMDANI.centroid(np.linspace(0, 1, 4001), np.zeros(4001))[0])
        )

    def test_membership_tie(self):
        u = z.STAGE1.membership_from_centres(
            np.array([[0.0]]), np.array([[0.0], [0.0], [1.0]])
        )
        np.testing.assert_allclose(u, [[0.5, 0.5, 0]])
