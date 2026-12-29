import importlib
from pathlib import Path
import sys
import unittest

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "python"))
mod = importlib.import_module("25_test_frozen_models")


class FrozenTest(unittest.TestCase):
    def test_strict_limits_and_equal_participant_weights(self):
        frame = pd.DataFrame(dict(participant_id=["a", "a", "b"], difficulty_level=[0, 1, 3],
                                  prediction=[.25, 1.5, 3.125]))
        result = mod.score(frame)
        self.assertEqual(result["mae"], .25)
        self.assertAlmostEqual(result["accuracy_lt_0.25"], 100/3)
        self.assertAlmostEqual(result["accuracy_lt_0.50"], 200/3)
        self.assertEqual(result["outside_0_3"], 1)

    def test_unclipped_and_wrong_feature_count(self):
        data = pd.DataFrame([[1]*12], columns=mod.base.ALL)
        eq = dict(intercept=.12, coefficients={k: int(i < 4) for i, k in enumerate(mod.base.ALL)})
        self.assertAlmostEqual(mod.predict(data, eq).item(), 4.12)
        eq["coefficients"]["TMTB"] = 1
        with self.assertRaises(ValueError):
            mod.predict(data, eq)
