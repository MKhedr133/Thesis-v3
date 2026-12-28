"""Behavioural tests for the development-only linear comparison."""
import importlib
import json
from tempfile import TemporaryDirectory
from pathlib import Path
import sys
import unittest
from unittest.mock import patch

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "python"))
mod = importlib.import_module("14_compare_linear_models")


class LinearComparisonTest(unittest.TestCase):
    def test_candidate_contract(self):
        self.assertEqual(len(mod.MODELS), 9)
        self.assertEqual([len(cols) for _, cols in mod.MODELS.values()],
                         [2, 8, 10, 11, 11, 12, 12, 12, 12])
        self.assertEqual(mod.CODE_MAP, {0: 0, 2: 1, 6: 2, 10: 3})

    def test_metric_boundaries_and_weighting(self):
        result = mod.metrics([0, 1, 2], [.25, 1.5, 2], ["a", "a", "b"])
        self.assertAlmostEqual(result["mae"], .1875)
        self.assertAlmostEqual(result["accuracy_lt_0.25"], 100 / 3)
        self.assertAlmostEqual(result["accuracy_lt_0.50"], 200 / 3)
        self.assertAlmostEqual(result["accuracy_lt_0.75"], 100)

    def test_raw_equations(self):
        rng = np.random.default_rng(42)
        x = rng.normal(size=(30, 2)) * [2, 50] + [10, 100]
        y = x @ [.03, -.01] + 1
        for family in ("OLS", "Ridge", "LASSO", "Elastic Net"):
            model = mod.fit(family, mod.parameter_grid(family)[0], x, y)
            intercept, rows = mod.coefficients(model, ["a", "b"])
            np.testing.assert_allclose(model.predict(x),
                                       intercept + x @ [r["coefficient"] for r in rows])

    def test_loader_rejects_non_development_and_wrong_stage(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            manifest = root / "manifest.json"
            manifest.write_text(json.dumps({
                "reach_method": "bridge_zero_20ms",
                "extraction_settings": mod.SETTINGS,
                "recorded_code_to_study_level": mod.CODE_MAP,
                "schema_version": "fe04_all_grabs_v1",
            }))
            features = root / "features.csv"
            pd.DataFrame({"dummy": range(384)}).to_csv(features, index=False)
            with self.assertRaisesRegex(ValueError, "development-only"):
                mod.load_data(features, None, None, manifest)
            pd.DataFrame({"dummy": range(312)}).to_csv(features, index=False)
            invalid_split = root / "split.csv"
            invalid_split.write_text("invalid")
            with self.assertRaisesRegex(ValueError, "original MOD-09"):
                mod.load_data(features, invalid_split, None, manifest)
            wrong = pd.DataFrame({"recorded_difficulty_code": [6],
                                  "difficulty_level": [1]})
            with patch.object(mod.fe, "load", return_value=(wrong, {})):
                with self.assertRaisesRegex(ValueError, "codes do not match"):
                    mod.load_data(features, None, None, manifest)

    def test_outer_holdout_does_not_influence_selection_or_predictions(self):
        rng = np.random.default_rng(7)
        g = np.repeat([f"synthetic_{i}" for i in range(7)], 4)
        y = np.tile(np.arange(4), 7)
        d = pd.DataFrame(rng.normal(size=(len(y), len(mod.ALL))), columns=mod.ALL)
        d["Participant"], d["difficulty_level"] = g, y
        d["session_id"] = np.arange(len(y))
        original_grid = mod.parameter_grid

        def small_grid(family):
            return original_grid(family)[:2]

        with patch.object(mod, "parameter_grid", side_effect=small_grid):
            first = mod.compare_condition(d)
            changed = d.copy()
            changed.loc[g == "synthetic_0", "difficulty_level"] += 100
            second = mod.compare_condition(changed)
        mask = g == "synthetic_0"
        cols = [*mod.MODELS, "Nested selection"]
        np.testing.assert_allclose(first["predictions"].loc[mask, cols],
                                   second["predictions"].loc[mask, cols])
        for key in ("folds", "selection"):
            pd.testing.assert_frame_equal(
                first[key][first[key].held_out == "synthetic_0"],
                second[key][second[key].held_out == "synthetic_0"])
        self.assertEqual(len(first["scores"]), 19)
        self.assertEqual(len(first["folds"]), 7 * 9)


if __name__ == "__main__":
    unittest.main()
