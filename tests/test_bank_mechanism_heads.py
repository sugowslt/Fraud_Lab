import json
import sqlite3
import sys
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from experiment_bank_mechanism_heads import apply_categories, fit_categories, precision_policy, verify_resume, verify_source_order


class MechanismTrainingTests(unittest.TestCase):
    def test_future_category_is_missing_and_cannot_extend_fit_vocabulary(self):
        fit = np.zeros((3, 86), dtype=np.float32); fit[:, 2] = [0, 3, 0]; fit[:, 3] = [2, 2, 6]
        development = np.zeros((2, 86), dtype=np.float32); development[:, 2] = [3, 1]; development[:, 3] = [6, 5]
        vocabulary = fit_categories(fit, [2, 3]); original = json.loads(json.dumps(vocabulary))
        transformed, unknown = apply_categories(development, vocabulary)
        self.assertEqual(vocabulary, original)
        self.assertEqual(transformed[0, 2], 1)
        self.assertTrue(np.isnan(transformed[1, 2]))
        self.assertTrue(np.isnan(transformed[1, 3]))
        self.assertEqual(unknown, {"fund_code": 1, "channel_code": 1})
        np.testing.assert_array_equal(development[:, 2], [3, 1])

    def test_infeasible_precision_policy_does_not_fallback(self):
        policy = precision_policy(np.array([1, 0, 0]), np.array([.1, .9, .8]), .9, 1.0)
        self.assertFalse(policy["feasible"]); self.assertIsNone(policy["threshold"])
        policy = precision_policy(np.array([1, 0, 0]), np.array([.9, .8, .1]), .9, .2)
        self.assertFalse(policy["feasible"])

    def test_resume_rejects_changed_protocol_or_preprocessing(self):
        signature = {"protocol_sha256": "abc", "population": {"raw_category_mappings": {"0": 0}}}
        stored = {"signature": json.loads(json.dumps(signature))}; verify_resume(signature, stored)
        stored["signature"]["population"]["raw_category_mappings"]["1"] = 1
        with self.assertRaisesRegex(ValueError, "fingerprint"):
            verify_resume(signature, stored)

    def test_same_class_counts_cannot_hide_reordered_source_features(self):
        con = sqlite3.connect(":memory:"); con.row_factory = sqlite3.Row
        con.execute("CREATE TABLE events(event_date TEXT,sender_bank TEXT,sender TEXT,recipient_bank TEXT,amount REAL,hour INTEGER,fund TEXT,channel TEXT,label INTEGER,anomaly_type TEXT)")
        rows = [("20211230", "A", "sender", "A", 100, 0, "0", "4", 0, ""),
                ("20211230", "A", "sender", "B", 500, 1, "0", "4", 0, "")]
        con.executemany("INSERT INTO events VALUES(?,?,?,?,?,?,?,?,?,?)", rows)
        x = np.zeros((2, 86), dtype=np.float32); x[:, 0] = np.log1p([100, 500]); x[:, 1] = [0, 1]; x[:, 4] = [1, 0]; x[:, 5] = 3
        y = np.array([0, 0], dtype=np.uint8); types = np.array([b"", b""], dtype="S16")
        mapping = {"자금구분": {"0": 0}, "매체구분": {"4": 0}}
        aligned, amounts = verify_source_order(con, x, y, types, "20211231", mapping)
        self.assertEqual(aligned["verified_rows"], 2); np.testing.assert_array_equal(amounts, [100, 500])
        with self.assertRaisesRegex(ValueError, "raw-feature order"):
            verify_source_order(con, x[::-1], y, types, "20211231", mapping)
        con.close()


if __name__ == "__main__":
    unittest.main()
