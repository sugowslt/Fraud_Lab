import json
import math
import sys
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

from bank_context_features import FEATURE_NAMES as V1_NAMES, LifetimeState, normalize_transaction, empty_prior_summary
from bank_context_v2 import FEATURE_NAMES, GraphState, extra_snapshot, feature_snapshot, validate_context
from serve_model import score_bank_graph, contextual_snapshot


def event(date="20240131", hour=9, sender="S", recipient="R", amount=500,
          sender_bank="B1", recipient_bank="B1"):
    return normalize_transaction({
        "거래일자": date, "거래시간대": hour, "출금계좌일련번호": sender,
        "입금계좌일련번호": recipient, "출금금융회사일련번호": sender_bank,
        "입금금융회사일련번호": recipient_bank, "거래금액": amount, "매체구분": "2", "자금구분": "0",
    })


class BankContextV2Tests(unittest.TestCase):
    def test_current_bucket_and_future_cannot_enter_graph_context(self):
        state = GraphState()
        state.add(event(hour=9))
        with self.assertRaisesRegex(ValueError, "Current and future"):
            state.context(event(hour=9))
        with self.assertRaisesRegex(ValueError, "Current and future"):
            state.context(event(hour=6))
        self.assertEqual(1, state.context(event(hour=12))["senderDayCount"])

    def test_inflow_and_recipient_global_activity_uses_other_accounts(self):
        state = GraphState()
        state.add(event(hour=0, sender="A", recipient="S", amount=1000))
        state.add(event(hour=3, amount=200))
        state.add(event(hour=6, sender="R", recipient="T", amount=50))
        current = event()
        context = state.context(current)
        self.assertEqual(1, context["senderInflow90dCount"])
        self.assertEqual(1000, context["senderDayInflowAmount"])
        self.assertEqual(1, context["senderPairDayCount"])
        self.assertEqual(200, context["recipientInflow90dAmount"])
        self.assertEqual(50, context["recipientDayOutflowAmount"])
        snapshot = extra_snapshot(current, context)
        self.assertAlmostEqual(math.log1p(150), snapshot["graph_recipient_net_90d_signed_log"])
        self.assertAlmostEqual(math.log1p(800), snapshot["graph_sender_net_day_signed_log"])

    def test_24h_boundary_is_inclusive_and_calendar_day_is_distinct(self):
        state = GraphState()
        state.add(event(date="20240130", hour=6, amount=10))
        state.add(event(date="20240130", hour=9, amount=20))
        context = state.context(event())
        self.assertEqual(1, context["sender24hCount"])
        self.assertEqual(20, context["sender24hAmount"])
        self.assertEqual(0, context["senderDayCount"])

    def test_windows_and_distinct_sources_expire_without_discarding_all_context(self):
        state = GraphState()
        state.add(event(date="20231001", hour=0, sender="A", recipient="S", amount=10))
        state.add(event(date="20240101", hour=9, sender="B", recipient="S", amount=20))
        state.add(event(date="20240130", hour=0, sender="C", recipient="S", amount=30))
        context = state.context(event())
        self.assertEqual((1, 2, 2), tuple(context[f"senderInflow{days}dCount"] for days in (7, 30, 90)))
        self.assertEqual(2, context["senderInflow90dDistinctSources"])
        self.assertEqual(50, context["senderInflow90dAmount"])

    def test_aggregate_runtime_path_matches_graph_state_features_and_v1_prefix(self):
        state = GraphState()
        state.add(event(hour=0))
        current = event()
        context = state.context(current)
        runtime_context = json.loads(json.dumps(context))
        v1 = dict.fromkeys(V1_NAMES, 0.0)
        offline = feature_snapshot(v1, current, context)
        runtime = feature_snapshot(v1, current, runtime_context)
        self.assertEqual(offline, runtime)
        self.assertEqual(tuple(offline), FEATURE_NAMES)
        self.assertEqual(66, len(offline))
        self.assertEqual(v1, {name: offline[name] for name in V1_NAMES})
        self.assertTrue(all(math.isfinite(value) for value in offline.values()))

    def test_forged_label_markers_and_impossible_counts_are_rejected(self):
        current = event()
        context = GraphState().context(current)
        for corrupt in (
            {**context, "이상거래여부": 1}, {**context, "asOfHour": 6},
            {**context, "senderDayCount": 2}, {**context, "sender24hAmount": 100},
            {**context, "recipientInflow90dDistinctSources": 1},
            {**context, "senderInflow90dAmount": 10 ** 500},
        ):
            with self.subTest(corrupt=corrupt), self.assertRaises(ValueError):
                validate_context(current, corrupt)

    def test_out_of_order_history_is_rejected(self):
        state = GraphState()
        state.add(event(hour=6))
        with self.assertRaisesRegex(ValueError, "nondecreasing"):
            state.add(event(hour=3))

    def test_same_account_text_in_different_institutions_is_isolated(self):
        state = GraphState()
        state.add(event(hour=0, sender_bank="B1", recipient_bank="B1"))
        context = state.context(event(sender_bank="B2", recipient_bank="B1"))
        self.assertEqual(0, context["senderDayCount"])
        self.assertEqual(1, context["recipientInflow90dCount"])

    def test_api_graph_history_prevents_a_false_cold_status_without_masking_model_score(self):
        class Model:
            def predict_proba(self, values):
                self.first_shape = getattr(self, "first_shape", values.shape)
                return np.tile([0.4, 0.6], (len(values), 1))

        current = event()
        state = GraphState()
        state.add(event(hour=0))
        transaction = {key: value for key, value in current.items() if key != "date"}
        request = {"transaction": transaction, "history": [], "priorSummary": empty_prior_summary(),
                   "graphContext": state.context(current)}
        model = Model()
        reference = {"feature_names": FEATURE_NAMES, "values": [0.0] * 66, "normal_fit_rows": 1}
        with patch("serve_model.GRAPH_ARTIFACT", {"model": model, "threshold": 0.4,
                                                 "explanation_reference": reference,
                                                 "input_support": {"fit_amount_min": 1, "fit_amount_max": 500_000_000}}):
            result = score_bank_graph(request)
            self.assertEqual("history_provided", result["contextStatus"])
            self.assertEqual(0.6, result["riskScore"])
            self.assertEqual((1, 66), model.first_shape)
            self.assertEqual(0.6, result["modelExplanation"]["explainedScore"])
            self.assertAlmostEqual(0, result["modelExplanation"]["reconstructionError"])
            self.assertEqual("within_observed_support", result["supportAssessment"]["status"])
            request["graphContext"] = GraphState().context(current)
            cold = score_bank_graph(request)
            self.assertEqual("cold_start", cold["contextStatus"])
            self.assertEqual(0.6, cold["riskScore"])
            self.assertIn("cold_context", cold["supportAssessment"]["reasons"])
            request["transaction"]["거래금액"] = 500_000_001
            outside = score_bank_graph(request)
            self.assertEqual("outside_fit_support", outside["supportAssessment"]["status"])
            self.assertEqual(0.6, outside["riskScore"])
            request["transaction"]["거래일자"] = "20250131"
            request["graphContext"] = GraphState().context(event(date="20250131"))
            request["graphContext"] = {**request["graphContext"], "recipientInflow7dCount": 1,
                                       "recipientInflow30dCount": 1, "recipientInflow90dCount": 1,
                                       "recipientInflow90dAmount": 1, "recipientInflow90dDistinctSources": 1}
            request["transaction"]["거래금액"] = 500
            self.assertEqual("outside_temporal_validation", score_bank_graph(request)["supportAssessment"]["status"])

    def test_v2_prefix_scopes_recipient_and_sender_institution(self):
        current = event()
        previous = event(date="20240130", recipient_bank="B2")
        state = LifetimeState(scoped_institutions=True)
        state.add(previous)
        prior = state.for_transaction(current)
        self.assertEqual(0, prior["recipientCount"])
        request = {"transaction": {k: v for k, v in current.items() if k != "date"},
                   "history": [{k: v for k, v in previous.items() if k != "date"}], "priorSummary": prior}
        snapshot, _, _, _, _ = contextual_snapshot(request, scoped_institutions=True)
        self.assertEqual(0.0, snapshot["recipient_90d_count_log"])
        request["history"][0]["출금금융회사일련번호"] = "B3"
        with self.assertRaisesRegex(ValueError, "same-sender"):
            contextual_snapshot(request, scoped_institutions=True)


if __name__ == "__main__":
    unittest.main()
