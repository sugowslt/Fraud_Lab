import sys
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from bank_context_v2 import FEATURE_NAMES as PRIOR_FIELDS
from bank_window_features import EXTRA_FEATURE_NAMES, FEATURE_NAMES, window_vectors
from serve_model import WINDOW_ARTIFACT, WINDOW_MODEL_VERSION, WINDOW_SPECIALIST, WINDOW_HYBRID_REPORT, score_bank_window


def event(amount):
    return {"출금계좌일련번호": "A", "입금계좌일련번호": "B", "출금금융회사일련번호": "10",
            "입금금융회사일련번호": "20", "자금구분": "0", "거래금액": amount,
            "거래시간대": 9, "매체구분": "2", "거래일자": "20240502"}


class BankWindowRuntimeTest(unittest.TestCase):
    def request(self):
        return {"events": [event(100), event(200)], "priorSnapshots": [dict.fromkeys(PRIOR_FIELDS, 0.0) for _ in range(2)]}

    def test_live_artifact_matches_direct_inference_and_keeps_every_observation(self):
        self.assertIsNotNone(WINDOW_ARTIFACT)
        request = self.request()
        result = score_bank_window(request)
        vectors = window_vectors(request["events"])
        direct = WINDOW_ARTIFACT["model"].predict_proba(np.asarray([[0.0] * 66 + list(row) for row in vectors], dtype=np.float32))[:, 1]
        self.assertEqual(WINDOW_HYBRID_REPORT["model_version"] if WINDOW_HYBRID_REPORT else WINDOW_MODEL_VERSION, result["modelVersion"])
        concurrent = None
        if WINDOW_SPECIALIST:
            matrix = np.asarray([[0.0] * 66 + list(row) for row in vectors], dtype=np.float32)
            indices = [FEATURE_NAMES.index(name) for name in WINDOW_SPECIALIST["feature_names"]]
            concurrent = WINDOW_SPECIALIST["model"].predict_proba(matrix[:, indices])[:, 1]
        for index, (item, score, values) in enumerate(zip(result["items"], direct, vectors)):
            self.assertEqual(index, item["index"])
            self.assertEqual(float(score), item["riskScore"])
            general_alert = bool(score >= result["threshold"])
            if concurrent is not None:
                self.assertEqual(float(concurrent[index]), item["concurrentScore"])
                self.assertEqual(general_alert, item["generalAlert"])
                self.assertEqual(bool(concurrent[index] >= result["specialistThreshold"]), item["concurrentAlert"])
                self.assertEqual(general_alert or item["concurrentAlert"], item["alert"])
            else:
                self.assertEqual(general_alert, item["alert"])
            self.assertEqual(dict(zip(EXTRA_FEATURE_NAMES, values)), item["windowSnapshot"])

    def test_specialist_can_alert_when_general_head_does_not(self):
        class Model:
            def predict_proba(self, matrix):
                return np.tile([0.1, 0.9], (len(matrix), 1))
        with patch("serve_model.WINDOW_SPECIALIST", {"model": Model()}):
            result = score_bank_window(self.request())
        self.assertTrue(all(item["concurrentAlert"] and item["alert"] for item in result["items"]))
        self.assertEqual(WINDOW_HYBRID_REPORT["model_version"], result["modelVersion"])

    def test_forged_missing_nonfinite_prior_and_extra_client_fields_are_rejected(self):
        for prior in ({}, {**dict.fromkeys(PRIOR_FIELDS, 0.0), "label": 1},
                      {**dict.fromkeys(PRIOR_FIELDS, 0.0), PRIOR_FIELDS[0]: float("nan")},
                      {**dict.fromkeys(PRIOR_FIELDS, 0.0), PRIOR_FIELDS[0]: True}):
            request = self.request(); request["priorSnapshots"][0] = prior
            with self.subTest(prior=prior), self.assertRaises(ValueError):
                score_bank_window(request)
        request = self.request(); request["priorSnapshots"].pop()
        with self.assertRaises(ValueError): score_bank_window(request)
        with self.assertRaises(ValueError): score_bank_window({**self.request(), "labels": [0, 1]})
        with patch("serve_model.WINDOW_ARTIFACT", None), self.assertRaises(RuntimeError):
            score_bank_window(self.request())


if __name__ == "__main__":
    unittest.main()
