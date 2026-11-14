import csv
import json
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from build_dashboard_replay import build
from bank_context_features import SOURCE_FIELDS


class DashboardReplayTest(unittest.TestCase):
    def source(self, directory, *, labeled=True):
        path = Path(directory) / "source.csv"
        with path.open("w", encoding="utf-8-sig", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=[*sorted(SOURCE_FIELDS), "이상거래여부"])
            writer.writeheader()
            for index in reversed(range(26)):
                writer.writerow({"출금계좌일련번호": "PRIVATE-SENDER", "입금계좌일련번호": "PRIVATE-RECEIVER",
                    "출금금융회사일련번호": "PRIVATE-BANK", "입금금융회사일련번호": "PRIVATE-BANK",
                    "거래금액": 1000 + index, "거래시간대": 9, "거래일자": f"202301{index + 1:02}",
                    "자금구분": "0", "매체구분": "2", "이상거래여부": int(labeled and index == 24)})
        return path

    def test_source_order_is_reconstructed_without_future_rows_or_label_inputs(self):
        with tempfile.TemporaryDirectory() as directory:
            payload = build(self.source(directory))
        self.assertEqual(len(payload["items"]), 25)
        self.assertEqual(payload["items"][-1]["referenceLabel"], 1)
        self.assertEqual([item["transaction"]["거래일자"] for item in payload["items"]], [f"202301{index:02}" for index in range(1, 26)])
        for item in payload["items"]:
            self.assertEqual(set(item["transaction"]), SOURCE_FIELDS)

    def test_stable_aliases_preserve_institution_identity_without_original_ids(self):
        with tempfile.TemporaryDirectory() as directory:
            path = self.source(directory)
            payload = build(path)
            self.assertEqual(json.dumps(payload), json.dumps(build(path)))
        self.assertNotIn("PRIVATE-", json.dumps(payload))
        for item in payload["items"]:
            transaction = item["transaction"]
            self.assertEqual(transaction["출금금융회사일련번호"], transaction["입금금융회사일련번호"])
        self.assertEqual(len({item["transaction"]["출금계좌일련번호"] for item in payload["items"]}), 1)

    def test_no_eligible_source_fails_instead_of_fabricating_a_sample(self):
        with tempfile.TemporaryDirectory() as directory:
            with self.assertRaisesRegex(ValueError, "No labeled example"):
                build(self.source(directory, labeled=False))
