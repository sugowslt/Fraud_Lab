"""Validate the candidate Kotlin -> Python -> H2 graph path with raw fixtures.

Use disposable, empty H2 storage and explicitly enable the candidate route.
The fixtures have no fraud labels: parity checks do not establish model quality.
Only loopback HTTP addresses are accepted; no external service is contacted.
"""

from __future__ import annotations

import argparse
from datetime import datetime, timedelta
import json
import math
import sys
from urllib.error import URLError
from urllib.parse import urlencode
from uuid import uuid4

from bank_context_v2 import FEATURE_NAMES, GRAPH_FIELDS
from smoke_contextual_api import consistent_decision, http_json, local_url, no_identifiers


def bucket(row: dict) -> datetime:
    return datetime.strptime(row["거래일자"], "%Y%m%d") + timedelta(hours=row["거래시간대"])


def source(row: dict) -> tuple[str, str]:
    return row["출금금융회사일련번호"], row["출금계좌일련번호"]


def recipient(row: dict) -> tuple[str, str]:
    return row["입금금융회사일련번호"], row["입금계좌일련번호"]


def raw_graph(target: dict, rows: list[dict]) -> dict:
    """Independent definition over raw events, without GraphState or SQL reuse."""
    now = bucket(target)
    prior = [row for row in rows if now - timedelta(days=90) <= bucket(row) < now]
    sender_out = [row for row in prior if source(row) == source(target)]
    sender_in = [row for row in prior if recipient(row) == source(target)]
    recipient_in = [row for row in prior if recipient(row) == recipient(target)]
    recipient_out = [row for row in prior if source(row) == recipient(target)]

    def day(events):
        return [row for row in events if row["거래일자"] == target["거래일자"]]

    def within(events, days):
        return [row for row in events if bucket(row) >= now - timedelta(days=days)]

    def amount(events):
        return float(sum(row["거래금액"] for row in events))

    sender_day = day(sender_out)
    sender_24h = within(sender_out, 1)
    result = {
        "asOfDate": target["거래일자"], "asOfHour": target["거래시간대"],
        "senderDayCount": len(sender_day), "senderDayAmount": amount(sender_day),
        "senderDayDistinctRecipients": len({recipient(row) for row in sender_day}),
        "senderPairDayCount": sum(recipient(row) == recipient(target) for row in sender_day),
        "sender24hCount": len(sender_24h), "sender24hAmount": amount(sender_24h),
    }
    for prefix, incoming in (("sender", sender_in), ("recipient", recipient_in)):
        for days in (7, 30, 90):
            result[f"{prefix}Inflow{days}dCount"] = len(within(incoming, days))
        result[f"{prefix}Inflow90dAmount"] = amount(incoming)
        result[f"{prefix}Inflow90dDistinctSources"] = len({source(row) for row in incoming})
        result[f"{prefix}DayInflowCount"] = len(day(incoming))
        result[f"{prefix}DayInflowAmount"] = amount(day(incoming))
    result.update({
        "recipientOutflow90dCount": len(recipient_out), "recipientOutflow90dAmount": amount(recipient_out),
        "recipientDayOutflowCount": len(day(recipient_out)), "recipientDayOutflowAmount": amount(day(recipient_out)),
    })
    return result


def raw_prefix(target: dict, rows: list[dict]) -> tuple[list[dict], dict, dict]:
    """Prior-day inputs remain separate from the graph's prior-bucket inputs."""
    day = bucket(target).replace(hour=0)
    all_past = [row for row in rows if source(row) == source(target) and bucket(row) < day]
    history = [row for row in all_past if bucket(row) >= day - timedelta(days=90)]
    same_recipient = [row for row in all_past if recipient(row) == recipient(target)]
    prior = {
        "senderCount": len(all_past), "senderAmountSum": float(sum(row["거래금액"] for row in all_past)),
        "senderAmountMax": float(max((row["거래금액"] for row in all_past), default=0)),
        "distinctRecipients": len({recipient(row) for row in all_past}), "recipientCount": len(same_recipient),
        "recipientBankCount": sum(row["입금금융회사일련번호"] == target["입금금융회사일련번호"] for row in all_past),
        "sameChannelCount": sum(row["매체구분"] == target["매체구분"] for row in all_past),
        "sameFundCount": sum(row["자금구분"] == target["자금구분"] for row in all_past),
        "firstDate": min((row["거래일자"] for row in all_past), default=None),
        "lastDate": max((row["거래일자"] for row in all_past), default=None),
        "lastRecipientDate": max((row["거래일자"] for row in same_recipient), default=None),
    }
    count = len(history)
    recent7 = [row for row in history if bucket(row) >= day - timedelta(days=7)]
    recent30 = [row for row in history if bucket(row) >= day - timedelta(days=30)]
    recipient90 = [row for row in history if recipient(row) == recipient(target)]

    def mean(events):
        return float(sum(row["거래금액"] for row in events)) / len(events) if events else 0.0

    def age(events):
        return min(((day.date() - bucket(row).date()).days for row in events), default=91)

    observations = {
        "sender7dCount": len(recent7), "sender30dCount": len(recent30), "sender90dCount": count,
        "sender30dMeanAmount": mean(recent30), "sender90dMeanAmount": mean(history),
        "sender90dMaxAmount": float(max((row["거래금액"] for row in history), default=0)),
        "distinctRecipients90d": len({recipient(row) for row in history}), "recipient90dCount": len(recipient90),
        "recipientBank90dCount": sum(row["입금금융회사일련번호"] == target["입금금융회사일련번호"] for row in history),
        "senderLifetimeCount": len(all_past), "senderLifetimeMeanAmount": mean(all_past),
        "senderLifetimeMaxAmount": prior["senderAmountMax"], "distinctRecipientsLifetime": prior["distinctRecipients"],
        "recipientLifetimeCount": prior["recipientCount"], "daysSinceLastSender": age(history), "daysSinceLastRecipient": age(recipient90),
    }
    return history, prior, observations


def normalized_prior(prior: dict) -> dict:
    return {name: value.replace("-", "") if name in {"firstDate", "lastDate", "lastRecipientDate"} and value else value
            for name, value in prior.items()}


def valid_explanation(evidence: dict) -> bool:
    explanation = evidence.get("modelExplanation")
    if not isinstance(explanation, dict) or set(explanation) != {
        "method", "outputUnit", "baselineScore", "explainedScore", "reconstructionError", "coalitionsEvaluated", "normalReferenceRows", "groups", "interpretation",
    }:
        return False
    groups = explanation["groups"]
    if (explanation["method"] != "exact-group-shapley-score-v1" or explanation["outputUnit"] != "model_score_0_to_1" or
            explanation["coalitionsEvaluated"] != 128 or type(explanation["normalReferenceRows"]) is not int or explanation["normalReferenceRows"] <= 0 or
            not isinstance(groups, list) or len(groups) != 7):
        return False
    expected_groups = {"amount", "transaction_conditions", "sender_patterns", "elapsed_history", "intraday_outflow", "sender_inflow", "recipient_flow"}
    if {group.get("group") for group in groups} != expected_groups:
        return False
    if any(set(group) != {"group", "label", "contribution", "features"} or not isinstance(group["features"], list) or not group["features"] for group in groups):
        return False
    names = [name for group in groups for name in group["features"]]
    if len(names) != 66 or len(set(names)) != 66 or set(names) != set(FEATURE_NAMES):
        return False
    values = [explanation[name] for name in ("baselineScore", "explainedScore", "reconstructionError")] + [group["contribution"] for group in groups]
    if any(type(value) not in {float, int} or not math.isfinite(value) for value in values):
        return False
    baseline, explained, error = values[:3]
    score = evidence["decision"]["riskScore"]
    reconstructed = baseline + math.fsum(group["contribution"] for group in groups)
    return (0 <= baseline <= 1 and 0 <= explained <= 1 and 0 <= error <= 1e-8 and
            abs(explained - score) <= 1e-8 and abs(reconstructed - score) <= 1e-8 and
            abs(abs(reconstructed - explained) - error) <= 1e-8 and
            explanation["interpretation"] == "Relative to normal-fit mean/mode reference; depends on grouping and correlated features; not causal or proof of fraud")


def raw_support(target: dict, context_status: str) -> dict:
    outside_amount = not 1 <= target["거래금액"] <= 500000000
    cold = context_status == "cold_start"
    outside_date = target["거래일자"][:4] != "2024"
    status = ("outside_fit_support" if outside_amount else "insufficient_context" if cold else
              "outside_temporal_validation" if outside_date else "within_observed_support")
    reasons = ["synthetic_labels_only", "local_history_completeness_unverified", "research_candidate"]
    if outside_amount:
        reasons.append("amount_outside_fit_range")
    if cold:
        reasons.append("cold_context")
    if outside_date:
        reasons.append("date_outside_retrospective_evaluation")
    return {"status": status, "reasons": reasons, "fitAmountMin": 1, "fitAmountMax": 500000000, "validationYear": 2024}


def fixtures(run_id: str) -> tuple[list[dict], dict, dict, tuple[str, ...]]:
    banks = {"A": "10", "B": "20", "C": "30", "X": "40", "Y": "50", "Q": "60", "P": "70", "R": "80", "W": "90", "Z": "91", "K": "40", "L": "20"}
    names = {name: run_id + "-" + name for name in banks}

    def event(sender: str, receiver: str, time: str, amount: int, sender_bank: str | None = None) -> dict:
        stamp = datetime.fromisoformat(time)
        return {
            "출금계좌일련번호": names[sender], "입금계좌일련번호": names[receiver],
            "출금금융회사일련번호": sender_bank or banks[sender], "입금금융회사일련번호": banks[receiver],
            "자금구분": "0", "거래금액": amount, "거래시간대": stamp.hour, "매체구분": "2", "거래일자": stamp.strftime("%Y%m%d"),
        }

    history = [
        event("P", "A", "2024-02-01T06:00", 9999),
        event("X", "A", "2024-02-01T09:00", 100),
        event("B", "Q", "2024-02-01T09:00", 900),
        event("Y", "A", "2024-04-01T09:00", 200),
        event("X", "A", "2024-04-24T09:00", 300),
        event("C", "B", "2024-04-24T09:00", 800),
        event("A", "B", "2024-04-30T09:00", 500),
        event("K", "L", "2024-04-30T09:00", 100),
        event("K", "L", "2024-04-30T09:00", 200, sender_bank="99"),
        event("X", "A", "2024-05-01T00:00", 400),
        event("A", "C", "2024-05-01T00:00", 700),
        event("B", "Q", "2024-05-01T00:00", 1000),
        event("W", "Z", "2024-05-01T00:00", 20),
        event("W", "Z", "2024-05-01T03:00", 30),
        event("K", "L", "2024-05-01T03:00", 300, sender_bank="99"),
        event("A", "B", "2024-05-01T06:00", 600),
        event("A", "B", "2024-05-01T09:00", 9999),
    ]
    target = event("A", "B", "2024-05-01T09:00", 1234)
    future = event("R", "B", "2024-05-02T00:00", 9999)
    return sorted(history, key=bucket), target, future, tuple(names.values())


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base-url", type=local_url, default="http://127.0.0.1:8080")
    parser.add_argument("--model-url", type=local_url, default="http://127.0.0.1:8001")
    args = parser.parse_args()
    checks: list[str] = []

    def check(name: str, condition: bool):
        if not condition:
            raise AssertionError(name)
        checks.append(name)

    run_id = "graph-smoke-" + uuid4().hex
    histories, target, future, account_values = fixtures(run_id)
    unsupported = [
        {**target, "거래일자": "20240502", "거래시간대": 3, "거래금액": 0},
        {**target, "거래일자": "20240502", "거래시간대": 6, "거래금액": 500000001},
        {**target, "거래일자": "20250101", "거래시간대": 9},
    ]
    rows: list[dict] = []
    saved: list[dict] = []
    target_result: dict | None = None
    target_raw: bytes | None = None
    target_key: str | None = None
    try:
        status, health, _ = http_json(args.model_url, "/health")
        check("candidate-model-available", status == 200 and bool(health.get("models", {}).get("bank_contextual_v2")))
        status, initial, _ = http_json(args.base_url, "/api/bank/contextual-v2-decisions?limit=100")
        check("empty-disposable-graph-ledger", status == 200 and initial.get("totalCount") == 0 and initial.get("totalAlerts") == 0)
        status, v1_before, _ = http_json(args.base_url, "/api/bank/contextual-decisions?limit=100")
        check("v1-ledger-readable", status == 200)
        status, capabilities, _ = http_json(args.base_url, "/api/bank/contextual-v2-capabilities")
        check("candidate-explicitly-enabled-without-release-approval", status == 200 and capabilities == {"enabled": True, "releaseReady": False})
        for index, transaction in enumerate([*histories, target, future, *unsupported]):
            graph = raw_graph(transaction, rows)
            history, prior, observations = raw_prefix(transaction, rows)
            expected_context = "history_provided" if prior["senderCount"] > 0 or any(graph[name] > 0 for name in GRAPH_FIELDS if name.endswith("Count")) else "cold_start"
            expected_provenance = "local_history_unverified" if prior["senderCount"] else "prior_day_cold_start"
            key = f"{run_id}-{index}"
            status, evidence, raw = http_json(args.base_url, "/api/bank/contextual-v2-events", transaction, key)
            check(f"create-{index}", status == 201)
            check(f"independent-graph-{index}", evidence["graphContext"] == graph)
            check(f"independent-prior-day-{index}", evidence["historyCount"] == len(history) and normalized_prior(evidence["priorSummary"]) == prior and evidence["observedContext"] == observations)
            check(f"context-status-{index}", evidence["contextStatus"] == expected_context and evidence["historyStatus"] == expected_provenance)
            check(f"score-and-feature-contract-{index}", consistent_decision(evidence) and evidence["featureSchemaVersion"] == "bank-context-v2-candidate" and
                  set(evidence["featureSnapshot"]) == set(FEATURE_NAMES) and len(evidence["featureSnapshot"]) == 66 and
                  all(type(value) in {float, int} and math.isfinite(value) for value in evidence["featureSnapshot"].values()))
            check(f"model-explanation-reconstructs-score-{index}", valid_explanation(evidence))
            check(f"support-assessment-{index}", evidence["supportAssessment"] == raw_support(transaction, expected_context))
            status, model, _ = http_json(args.model_url, "/score/bank/contextual-v2", {"transaction": transaction, "history": history, "priorSummary": prior, "graphContext": graph})
            check(f"python-score-feature-parity-{index}", status == 200 and all(evidence["decision"][name] == model[name] for name in ("riskScore", "alert", "threshold", "modelVersion")) and
                  all(evidence[name] == model[name] for name in ("featureSchemaVersion", "observedContext", "graphContext", "featureSnapshot", "historyCount", "contextStatus", "evidenceType", "modelExplanation", "supportAssessment")))
            status, stored, raw_stored = http_json(args.base_url, f"/api/bank/contextual-v2-decisions/{evidence['decision']['id']}")
            check(f"stored-response-parity-{index}", status == 200 and stored == evidence and raw_stored == raw)
            check(f"identifier-redaction-{index}", no_identifiers(evidence, account_values))
            rows.append(transaction)
            saved.append(evidence)
            if transaction is target:
                target_result, target_raw, target_key = evidence, raw, key

        check("target-record-present", target_result is not None and target_raw is not None and target_key is not None)
        target_graph = target_result["graphContext"]
        check("all-twenty-four-graph-fields-nonzero", set(target_graph) == {*GRAPH_FIELDS, "asOfDate", "asOfHour"} and all(target_graph[name] > 0 for name in GRAPH_FIELDS))
        explicit = {
            "senderDayCount": 2, "senderDayAmount": 1300.0, "senderDayDistinctRecipients": 2, "senderPairDayCount": 1,
            "sender24hCount": 3, "sender24hAmount": 1800.0, "senderInflow7dCount": 2, "senderInflow30dCount": 3,
            "senderInflow90dCount": 4, "senderInflow90dAmount": 1000.0, "senderInflow90dDistinctSources": 2,
            "senderDayInflowCount": 1, "senderDayInflowAmount": 400.0, "recipientInflow7dCount": 3,
            "recipientInflow30dCount": 3, "recipientInflow90dCount": 3, "recipientInflow90dAmount": 1900.0,
            "recipientInflow90dDistinctSources": 2, "recipientDayInflowCount": 1, "recipientDayInflowAmount": 600.0,
            "recipientOutflow90dCount": 2, "recipientOutflow90dAmount": 1900.0, "recipientDayOutflowCount": 1, "recipientDayOutflowAmount": 1000.0,
        }
        check("explicit-twenty-four-expected-values", all(target_graph[name] == value for name, value in explicit.items()))
        same_day_warm = saved[next(index for index, row in enumerate(histories) if row["출금계좌일련번호"].endswith("-W") and row["거래시간대"] == 3)]
        check("prior-day-cold-but-graph-warm", same_day_warm["historyCount"] == 0 and same_day_warm["priorSummary"]["senderCount"] == 0 and same_day_warm["historyStatus"] == "prior_day_cold_start" and same_day_warm["contextStatus"] == "history_provided")
        scoped = saved[next(index for index, row in enumerate(histories) if row["출금계좌일련번호"].endswith("-K") and row["거래일자"] == "20240501")]
        check("institution-scoped-history-and-partners", scoped["priorSummary"]["senderCount"] == 1 and scoped["priorSummary"]["senderAmountSum"] == 200 and scoped["graphContext"]["recipientInflow90dDistinctSources"] == 2)
        check("unsupported-observations-still-return-model-evidence", [row["supportAssessment"]["status"] for row in saved[-3:]] == ["outside_fit_support", "outside_fit_support", "outside_temporal_validation"] and all(valid_explanation(row) for row in saved[-3:]))
        status, immutable, raw_immutable = http_json(args.base_url, f"/api/bank/contextual-v2-decisions/{target_result['decision']['id']}")
        check("future-events-cannot-rewrite-evidence", status == 200 and immutable == target_result and raw_immutable == target_raw)
        status, replay, raw_replay = http_json(args.base_url, "/api/bank/contextual-v2-events", target, target_key)
        check("replay-before-chronology-check", status == 200 and replay == target_result and raw_replay == target_raw)
        status, _, _ = http_json(args.base_url, "/api/bank/contextual-v2-events", {**target, "거래금액": 1235}, target_key)
        check("idempotency-conflict", status == 409)
        status, _, _ = http_json(args.base_url, "/api/bank/contextual-v2-events", target, run_id + "-late")
        check("global-late-bucket-rejected", status == 409)
        status, _, _ = http_json(args.base_url, "/api/bank/contextual-v2-events", {**future, "graphContext": {}}, run_id + "-injection")
        check("client-graph-state-rejected", status == 400)
        status, final_page, _ = http_json(args.base_url, "/api/bank/contextual-v2-decisions?limit=100")
        check("totals-and-rejections-do-not-duplicate", status == 200 and final_page["totalCount"] == len(saved) and final_page["totalAlerts"] == sum(row["decision"]["alert"] for row in saved))
        check("list-complete-and-redacted", {row["decision"]["id"] for row in final_page["items"]} == {row["decision"]["id"] for row in saved} and no_identifiers(final_page, account_values) and all(valid_explanation(row) for row in final_page["items"]))
        page_ids: list[str] = []
        cursor = None
        seen_cursors: set[str] = set()
        while True:
            query = {"limit": 3}
            if cursor:
                query["cursor"] = cursor
            status, page, _ = http_json(args.base_url, "/api/bank/contextual-v2-decisions?" + urlencode(query))
            ids = [row["decision"]["id"] for row in page["items"]]
            check("cursor-page", status == 200 and page["totalCount"] == len(saved) and 1 <= len(ids) <= 3)
            check("cursor-progress", not set(ids).intersection(page_ids) and set(ids) <= {row["decision"]["id"] for row in saved})
            page_ids.extend(ids)
            cursor = page["nextCursor"]
            if not cursor:
                break
            check("cursor-does-not-repeat", cursor not in seen_cursors)
            seen_cursors.add(cursor)
        check("cursor-no-loss-or-duplicates", len(page_ids) == len(saved) and len(set(page_ids)) == len(saved))
        status, v1_after, _ = http_json(args.base_url, "/api/bank/contextual-decisions?limit=100")
        check("v1-ledger-unchanged", status == 200 and v1_after == v1_before)
        print(json.dumps({"status": "passed", "checks": len(checks), "created_synthetic_events": len(saved), "nonzero_graph_fields": 24,
                          "ground_truth_validation": False, "model_version": target_result["decision"]["modelVersion"]}))
        return 0
    except (AssertionError, KeyError, TypeError, ValueError, URLError, TimeoutError) as error:
        print(json.dumps({"status": "failed", "checks_passed": len(checks), "error": str(error), "synthetic_events_may_remain": True}), file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
