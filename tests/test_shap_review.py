import json
import unittest

from python.build_shap_review import CODES, FEATURES, sessions


class ReviewTests(unittest.TestCase):
    def setUp(self):
        ref = {"meanFeatures": [1, 0, 1, 1], "referencePrediction": 1,
               "observations": [{"stage": c, "values": [1, 0, 1, 1]}
                                for c in CODES for _ in range(26)]}
        compare = dict(features=FEATURES, population="development", model="auditory",
                       developmentParticipants=26, developmentObservations=104,
                       byReferenceStage=dict.fromkeys(CODES, ref))
        self.data = dict(shapComparison=compare, records=[
            dict(Case=k, ParticipantId="private", DifficultyStage=f"Difficulty Stage {i} (D{c})",
                 Regression=dict(ReferencePrediction=1, Prediction=1.5, Measurements=[
                     dict(Name=n, Observed=2 if j == 0 else ref["meanFeatures"][j],
                          ShapContribution=.5 if j == 0 else 0)
                     for j, n in enumerate(FEATURES)]))
            for k in "BA" for i, c in enumerate(CODES)])

    def test_allowed_fields(self):
        result = sessions(self.data)
        self.assertNotIn("private", json.dumps(result))
        self.assertEqual((result[1]["case"], result[1]["level"]), ("A", 1))

    def test_missing_case(self):
        self.data["records"].pop()
        self.assertRaises(ValueError, sessions, self.data)

    def test_wrong_population(self):
        self.data["shapComparison"]["population"] = "test"
        self.assertRaises(ValueError, sessions, self.data)

    def test_inconsistent_estimate(self):
        self.data["records"][0]["Regression"]["Prediction"] = 2
        self.assertRaises(ValueError, sessions, self.data)

    def test_unavailable(self):
        self.data["records"][0]["Regression"]["Measurements"][0]["Observed"] = float("nan")
        self.assertRaises(ValueError, sessions, self.data)
