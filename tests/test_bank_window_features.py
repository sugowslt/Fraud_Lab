import math
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from bank_window_features import window_vectors


def event(sender, receiver, amount, bank="10", date="20240101", hour=9):
    return {
        "출금계좌일련번호": sender, "입금계좌일련번호": receiver,
        "출금금융회사일련번호": bank, "입금금융회사일련번호": "20",
        "거래일자": date, "거래시간대": hour, "거래금액": amount, "자금구분": "0", "매체구분": "2",
    }


class ClosedWindowFeaturesTest(unittest.TestCase):
    def test_peers_are_observed_only_in_the_declared_bucket_and_order_independent(self):
        rows = [event("A", "B", 100), event("A", "C", 200), event("X", "B", 300)]
        values = window_vectors(rows)
        self.assertEqual(values, list(reversed(window_vectors(list(reversed(rows))))))
        self.assertAlmostEqual(values[0][0], math.log(3))
        self.assertAlmostEqual(values[0][7], 1 / 3)
        self.assertAlmostEqual(values[0][14], math.log(3))
        self.assertAlmostEqual(values[0][18], math.log(3))
        for changed in (event("A", "B", 100, date="20240102"), event("A", "B", 100, hour=12)):
            with self.assertRaisesRegex(ValueError, "single date"):
                window_vectors([rows[0], changed])

    def test_account_namespace_and_repeated_events_are_preserved(self):
        rows = [event("A", "B", 100), event("A", "B", 100), event("A", "B", 900, bank="99")]
        values = window_vectors(rows)
        self.assertAlmostEqual(values[0][0], math.log(3))
        self.assertAlmostEqual(values[2][0], math.log(2))
        self.assertEqual(1.0, values[0][10])
        self.assertAlmostEqual(values[0][11], math.log(3))

    def test_labels_extra_fields_and_unbounded_batches_are_rejected(self):
        row = event("A", "B", 100)
        with self.assertRaises(ValueError):
            window_vectors([{**row, "이상거래여부": 1}])
        with self.assertRaises(ValueError):
            window_vectors([row] * 20001)


if __name__ == "__main__":
    unittest.main()
