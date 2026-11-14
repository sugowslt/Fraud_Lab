import hashlib
import sys
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from select_bank_mechanism_policy import HEADS, apply_policy, array_digest, search_policy, threshold_grid


class MechanismPolicyTests(unittest.TestCase):
    def test_packed_policy_preserves_counts_and_does_not_promote_missed_type(self):
        y = np.zeros(1000, dtype=np.uint8); y[:4] = 1
        types = np.full(1000, b"", dtype="S16"); types[:3] = b"1.0"; types[3] = b"7.0"
        values = np.zeros(1000); values[:3] = [.99, .98, .97]
        scores = {head: values.copy() for head in HEADS}
        result = search_policy(y, types, scores, [.002, .003, .005, .02],
                               {"precision": .9, "recall": .7, "each_observed_type_recall": .5}, .02)
        self.assertIsNone(result["selected"])
        point = result["precision_constrained_diagnostic"]
        alerts = apply_policy(scores, point["thresholds"])
        self.assertEqual(int(np.count_nonzero(alerts & (y == 1))), point["tp"])
        self.assertEqual(int(np.count_nonzero(alerts & (y == 0))), point["fp"])
        self.assertEqual(point["tp"], 3)
        types[:4] = b"1.0"
        self.assertIsNotNone(search_policy(y, types, scores, [.002, .003, .005, .02],
                                          {"precision": .9, "recall": .7, "each_observed_type_recall": .5}, .02)["selected"])

    def test_tied_scores_cannot_sneak_past_alert_budget_or_infeasible_precision(self):
        y = np.zeros(1000, dtype=np.uint8); y[0] = 1
        types = np.full(1000, b"", dtype="S16"); types[0] = b"1.0"
        scores = {head: np.ones(1000) for head in HEADS}
        result = search_policy(y, types, scores, [.02], {"precision": .9, "recall": .8, "each_observed_type_recall": .5}, .02)
        self.assertIsNone(result["selected"]); self.assertIsNone(result["precision_constrained_diagnostic"])
        self.assertIsNone(result["f1_diagnostic"])
        with self.assertRaisesRegex(ValueError, "score"):
            threshold_grid(np.array([np.nan]), [.02])

    def test_streaming_array_hash_matches_declared_concatenated_bytes(self):
        a = np.array([[1, 2]], dtype=np.float32); b = np.array([[3, 4]], dtype=np.float32)
        self.assertEqual(array_digest(a, b), hashlib.sha256(a.tobytes() + b.tobytes()).hexdigest())


if __name__ == "__main__":
    unittest.main()
