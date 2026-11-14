import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from audit_model_readiness import assess


class ModelReadinessTests(unittest.TestCase):
    def test_high_average_performance_cannot_hide_a_missed_type_or_claim_operations(self):
        metrics = {"rows": 1000, "positives": 100, "precision": 90 / 91, "recall": .9,
                   "confusion": {"tp": 90, "fp": 1, "fn": 10, "tn": 899}}
        result = assess(metrics, {"common": {"positives": 90, "detected": 90}, "rare": {"positives": 10, "detected": 0}})
        self.assertFalse(result["measured_research_targets_passed"])
        self.assertFalse(result["operational_release_ready"])
        self.assertEqual("rare", result["failures"][0]["type"])
        with self.assertRaises(ValueError):
            assess({**metrics, "precision": 1.0}, {})


if __name__ == "__main__":
    unittest.main()
