import json
import unittest
from unittest.mock import patch
from fastapi import HTTPException
from app.challenger import run_challenger


class ChallengerTests(unittest.TestCase):
    def test_comparison_and_shap_additivity(self):
        rows = [{"x": str(i % 11), "category": str(i % 3), "target": str(i % 2)} for i in range(100)]
        config = json.dumps({"targetColumn": "target", "positiveClass": "1",
                             "featureColumns": ["x", "category"],
                             "semanticTypes": {"x": "continuous", "category": "categorical"}})
        with patch("app.challenger.get_dataset", return_value={"columns": list(rows[0]), "rows": rows}):
            result = run_challenger("test", config)
        self.assertEqual((result["train_rows"], result["test_rows"]), (80, 20))
        self.assertEqual(result["winner"], min(result["models"], key=lambda m: m["log_loss"])["name"]
                         if abs(result["models"][0]["log_loss"] - result["models"][1]["log_loss"]) >= 1e-10 else "Tie")
        import math
        for model in result["models"]:
            for row in model["shap_rows"]:
                logit = row["base_value"] + sum(row["values"])
                self.assertAlmostEqual(1 / (1 + math.exp(-logit)), row["probability"], places=5)
        self.assertEqual([r["row"] for r in result["models"][0]["shap_rows"]],
                         [r["row"] for r in result["models"][1]["shap_rows"]])

    def test_target_leakage_rejected(self):
        config = json.dumps({"targetColumn": "target", "positiveClass": "1", "featureColumns": ["target"]})
        with patch("app.challenger.get_dataset", return_value={"columns": ["target"], "rows": []}):
            with self.assertRaises(HTTPException):
                run_challenger("test", config)


if __name__ == "__main__":
    unittest.main()
