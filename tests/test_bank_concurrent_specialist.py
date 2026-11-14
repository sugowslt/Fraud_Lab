import sys
import unittest
from pathlib import Path
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from experiment_bank_concurrent_specialist import STRUCTURE_FIELDS, policy


class ConcurrentSpecialistTest(unittest.TestCase):
    def test_operating_threshold_uses_development_precision_constraint_and_keeps_amount_free_variant_explicit(self):
        labels = np.array([0, 0, 1, 0, 1, 1])
        scores = np.array([0.1, 0.2, 0.3, 0.4, 0.8, 0.9])
        chosen = policy(labels, scores)
        self.assertTrue(chosen['precision_target_feasible'])
        self.assertEqual(0.8, chosen['threshold'])
        self.assertAlmostEqual(2/3, chosen['development_recall'])
        self.assertNotIn('amount_log', STRUCTURE_FIELDS)
        self.assertNotIn('window_sender_amount_log', STRUCTURE_FIELDS)
        impossible = policy(labels, np.ones(6))
        self.assertFalse(impossible['precision_target_feasible'])
        strict = policy(labels, scores, min_precision=0.95, minimum_score=0.85)
        self.assertEqual(0.9, strict['threshold'])
        self.assertAlmostEqual(1/3, strict['development_recall'])


if __name__ == '__main__': unittest.main()
