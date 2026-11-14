import json
import sys
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from experiment_bank_mechanism_ablation import PLAN, ablation_indices, diagnostic_policy
from bank_window_features import FEATURE_NAMES


class MechanismAblationTests(unittest.TestCase):
    def test_ablation_removes_declared_information_and_reindexes_categories(self):
        plan = json.loads(PLAN.read_text(encoding="utf-8"))
        variants = ablation_indices(plan, FEATURE_NAMES)
        self.assertEqual(len(variants["current_amount_removed"]), 85)
        self.assertNotIn(0, variants["current_amount_removed"])
        self.assertEqual(variants["current_amount_removed"].index(2), 1)
        self.assertEqual(len(variants["all_absolute_amount_features_removed"]), 61)
        absolute = [FEATURE_NAMES[index] for index in variants["all_absolute_amount_features_removed"]]
        self.assertIn("amount_to_30d_mean", absolute)
        self.assertNotIn("window_sender_std_log", absolute)
        self.assertEqual(variants["past_context_removed"], list(range(6)) + list(range(66, 86)))
        plan["variants"]["current_amount_removed"].append("unknown_field")
        with self.assertRaisesRegex(ValueError, "feature list"):
            ablation_indices(plan, FEATURE_NAMES)

    def test_constant_scores_report_budget_failure_without_enabling_alerts(self):
        result = diagnostic_policy(np.array([0, 0, 1]), np.array([.1, .1, .1]), .02)
        self.assertFalse(result["feasible"]); self.assertIsNone(result["threshold"])


if __name__ == "__main__":
    unittest.main()
