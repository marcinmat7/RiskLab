import json
import unittest
from unittest.mock import patch
import numpy as np
from app.fairness import acceptance_threshold, decision_summary, run_fairness

class FairnessTests(unittest.TestCase):
    def test_ties_not_split(self):
        self.assertEqual(acceptance_threshold(np.array([.1,.1,.2,.3]),.25), None)
        self.assertEqual(acceptance_threshold(np.array([.1,.1,.2,.3]),.5), .1)

    def test_groups_and_metrics(self):
        rows=[{"y":"0","p":".1","g":"A"},{"y":"1","p":".9","g":"A"},
              {"y":"0","p":".2","g":"B"},{"y":"1","p":".3","g":"B"},
              {"y":"0","p":"bad","g":"B"}]
        cfg=json.dumps({"targetColumn":"y","positiveClass":"1","predictionColumn":"p",
                        "predictionType":"pd","sensitiveColumns":["g"]})
        with patch("app.fairness.get_dataset",return_value={"columns":["y","p","g"],"rows":rows}):
            r=run_fairness("test",cfg,"g",.5)
        self.assertEqual(r["excluded"],1)
        self.assertEqual(r["actual_acceptance"],.5)
        self.assertEqual(r["summary"]["disparate_impact"],1.)
        self.assertEqual(r["summary"]["equalized_odds_gap"],0.)
        self.assertEqual(r["groups"][0]["auc"],1.)

    def test_undefined_ratios(self):
        self.assertIsNone(decision_summary([{"acceptance_rate":0,"good_acceptance":None,
          "bad_acceptance":0,"accepted_default_rate":None}])["disparate_impact"])
