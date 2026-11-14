import json
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from experiment_bank_capacity import PLAN, parameters


class CapacityPlanTests(unittest.TestCase):
    def test_declared_weights_are_estimator_labels_and_do_not_modify_inference(self):
        plan = json.loads(PLAN.read_text(encoding="utf-8"))
        self.assertIsNone(parameters(plan, 1)["class_weight"])
        weighted = parameters(plan, 2)
        self.assertEqual(weighted["class_weight"], {0: 1.0, 1: 3.0})
        self.assertEqual(weighted["max_iter"], 800)
        self.assertNotIn("positive_weight", weighted)
        self.assertFalse(weighted["early_stopping"])
        with self.assertRaisesRegex(ValueError, "Undeclared"):
            parameters(plan, 3)

    def test_nonfinite_or_invalid_fitting_weight_is_rejected(self):
        plan = json.loads(PLAN.read_text(encoding="utf-8"))
        for value in (0, float("inf"), float("nan")):
            plan["configurations"][1]["positive_weight"] = value
            with self.assertRaisesRegex(ValueError, "weight"):
                parameters(plan, 2)


if __name__ == "__main__":
    unittest.main()
