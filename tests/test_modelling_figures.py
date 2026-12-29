import importlib
from pathlib import Path
import sys
import unittest

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "python"))
plots = importlib.import_module("24_modelling_figures")


class FigureTest(unittest.TestCase):
    def test_limit_inclusive_and_missing_counts(self):
        tables = {
            "regularisation_results": pd.DataFrame(dict(
                outer_excluded=["all"]*5 + ["a"], size=[0, 2, 4, 4, 9, 1],
                mae=[.1, .7, .6, .5, .45, .2])),
            "selection_thresholds": pd.DataFrame(dict(
                outer_excluded=["all"], model=["Reduced"], limit=[.5])),
            "fit": pd.DataFrame(dict(size=[4], mae=[.5]), index=["Reduced"])
        }
        best, limit, selected = plots.selection(tables)
        self.assertEqual(best.to_dict(), {2: .7, 4: .5, 9: .45})
        self.assertEqual(selected, 4)
        self.assertEqual(limit, .5)
        tables["fit"].loc["Reduced", "size"] = 9
        with self.assertRaises(ValueError):
            plots.selection(tables)
