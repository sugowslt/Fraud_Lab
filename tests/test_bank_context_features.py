import math
import sys
import unittest
from datetime import timedelta
from pathlib import Path
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

from bank_context_features import (
    FEATURE_NAMES, LifetimeState, feature_snapshot, history_base, normalize_transaction,
    summarize_history, summary_from_base, validate_prior_summary, vector, window_start,
)
from serve_model import contextual_snapshot, score_bank_contextual


def event(date="20240131", amount=500_000, sender="sender-1", recipient="recipient-1",
          channel="2", fund="0", hour=9, sender_bank="bank-1", recipient_bank="bank-2"):
    return {
        "출금계좌일련번호": sender, "입금계좌일련번호": recipient,
        "출금금융회사일련번호": sender_bank, "입금금융회사일련번호": recipient_bank,
        "거래금액": amount, "거래시간대": hour, "자금구분": fund,
        "매체구분": channel, "거래일자": date,
    }


class BankContextFeatureTests(unittest.TestCase):
    def setUp(self):
        self.maps = {"자금구분": {"0": 0}, "매체구분": {"2": 0}}

    def test_as_of_windows_and_same_day_rejection(self):
        transaction = normalize_transaction(event())
        history = [normalize_transaction(event(date=d, amount=a, recipient=r)) for d, a, r in (
            ("20240130", 100_000, "recipient-1"),
            ("20240124", 300_000, "recipient-2"),
            ("20240101", 400_000, "recipient-1"),
            ("20231102", 600_000, "recipient-3"),
        )]
        summary = summarize_history(transaction, history)
        self.assertEqual((2, 3, 4), (summary["count_7"], summary["count_30"], summary["count_90"]))
        self.assertEqual(2, summary["pair_count_90"])
        self.assertEqual(3, summary["distinct_recipients_90"])
        self.assertEqual(1, summary["last_sender_age"])
        self.assertEqual("20231102", window_start(transaction))
        with self.assertRaisesRegex(ValueError, "prior 90 days"):
            summarize_history(transaction, history + [normalize_transaction(event(date="20240131"))])
        with self.assertRaisesRegex(ValueError, "same-sender"):
            summarize_history(transaction, history + [normalize_transaction(event(date="20240129", sender="other"))])

    def test_offline_cached_base_matches_runtime_history_path(self):
        transaction = normalize_transaction(event(amount=1_200_000, recipient="new-recipient"))
        history = [normalize_transaction(event(date="20240105", amount=50_000)),
                   normalize_transaction(event(date="20240120", amount=100_000))]
        cached = feature_snapshot(transaction, summary_from_base(transaction, history_base(transaction, history)),
                                  self.maps, fit=False)
        runtime = feature_snapshot(transaction, summarize_history(transaction, history), self.maps, fit=False)
        self.assertEqual(cached, runtime)
        self.assertEqual(list(cached), list(FEATURE_NAMES))
        self.assertTrue(all(math.isfinite(value) for value in vector(runtime)))
        self.assertEqual(0.0, runtime["recipient_90d_count_log"])

    def test_cold_start_is_explicit_zero_history_not_fabricated_history(self):
        transaction = normalize_transaction(event())
        snapshot = feature_snapshot(transaction, summarize_history(transaction, []), self.maps, fit=False)
        self.assertEqual(0.0, snapshot["sender_90d_count_log"])
        self.assertEqual(91.0, snapshot["days_since_sender"])
        self.assertEqual(0.0, snapshot["amount_to_90d_mean"])

    def test_lifetime_context_retains_older_history_and_matches_raw_90d(self):
        transaction = normalize_transaction(event(date="20240131", amount=1_200_000))
        older = normalize_transaction(event(date="20220110", amount=60_000, recipient="recipient-1"))
        recent = normalize_transaction(event(date="20240120", amount=80_000, recipient="recipient-2"))
        lifetime = LifetimeState()
        lifetime.add(older)
        lifetime.add(recent)
        prior = lifetime.for_transaction(transaction)
        validate_prior_summary(transaction, prior, [recent])
        snapshot = feature_snapshot(transaction, summarize_history(transaction, [recent]),
                                    self.maps, fit=False, prior_summary=prior)
        self.assertAlmostEqual(math.log1p(2), snapshot["sender_all_count_log"])
        self.assertAlmostEqual(math.log1p(1), snapshot["sender_90d_count_log"])
        self.assertAlmostEqual(math.log1p(1), snapshot["recipient_all_count_log"])
        self.assertEqual(0.0, snapshot["recipient_90d_count_log"])
        bad_prior = {**prior, "senderCount": 0}
        with self.assertRaises(ValueError):
            validate_prior_summary(transaction, bad_prior, [recent])

    def test_training_and_service_snapshots_match_for_exact_prior_history(self):
        current = event(date="20240301", amount=250_000, recipient="recipient-1")
        old = event(date="20220101", amount=40_000, recipient="recipient-2")
        recent = event(date="20240228", amount=100_000, recipient="recipient-1")
        normalized_current = normalize_transaction(current)
        normalized_recent = normalize_transaction(recent)
        state = LifetimeState()
        state.add(normalize_transaction(old))
        state.add(normalized_recent)
        prior = state.for_transaction(normalized_current)
        offline = feature_snapshot(normalized_current,
                                   summarize_history(normalized_current, [normalized_recent]),
                                   self.maps, fit=False, prior_summary=prior)
        with patch("serve_model.CONTEXT_ARTIFACT", {"mappings": self.maps}):
            online, observed, echoed_prior, count, start = contextual_snapshot({
                "transaction": current, "history": [recent], "priorSummary": prior,
            })
        self.assertEqual(offline, online)
        self.assertEqual(1, count)
        self.assertEqual("20231202", start)
        self.assertEqual(prior, echoed_prior)
        self.assertEqual(1, observed["pair_count_90"])

    def test_source_labels_cannot_enter_runtime_contract(self):
        with self.assertRaisesRegex(ValueError, "nine source fields"):
            normalize_transaction({**event(), "이상거래여부": "1"})
        with self.assertRaisesRegex(ValueError, "real date"):
            normalize_transaction(event(date="20240230"))
        with self.assertRaisesRegex(ValueError, "Invalid 거래시간대"):
            normalize_transaction(event(hour=10))
        with self.assertRaisesRegex(ValueError, "non-negative number"):
            normalize_transaction(event(amount=10 ** 500))
        with self.assertRaisesRegex(ValueError, "Invalid 거래시간대"):
            normalize_transaction(event(hour=float("inf")))

    def test_lifetime_summary_cannot_hide_history_or_fabricate_impossible_totals(self):
        transaction = normalize_transaction(event())
        recent = normalize_transaction(event(date="20240120", amount=100_000))
        lifetime = LifetimeState()
        lifetime.add(recent)
        prior = lifetime.for_transaction(transaction)
        for corrupted in (
            {**prior, "distinctRecipients": 0},
            {**prior, "senderAmountMax": 200_000},
            {**prior, "recipientBankCount": 0},
            {**prior, "senderAmountSum": 300_000},
        ):
            with self.subTest(corrupted=corrupted), self.assertRaises(ValueError):
                validate_prior_summary(transaction, corrupted, [recent])

    def test_v1_api_isolates_institutions_without_changing_feature_schema(self):
        import numpy as np
        class Model:
            def predict_proba(self, values):
                return np.tile([0.8, 0.2], (len(values), 1))
        current = event()
        recent = event(date="20240130", recipient_bank="different-bank")
        state = LifetimeState(scoped_institutions=True)
        state.add(normalize_transaction(recent))
        prior = state.for_transaction(normalize_transaction(current))
        request = {"transaction": current, "history": [recent], "priorSummary": prior}
        with patch("serve_model.CONTEXT_ARTIFACT", {"mappings": self.maps, "model": Model(), "threshold": 0.5}):
            response = score_bank_contextual(request)
            self.assertEqual("bank-context-v1", response["featureSchemaVersion"])
            self.assertEqual(0, response["observedContext"]["recipientLifetimeCount"])
            self.assertEqual(0, response["featureSnapshot"]["recipient_90d_count_log"])
            recent["출금금융회사일련번호"] = "different-sender-bank"
            with self.assertRaisesRegex(ValueError, "same-sender"):
                score_bank_contextual(request)


if __name__ == "__main__":
    unittest.main()
