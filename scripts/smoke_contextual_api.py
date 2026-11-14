"""Exercise the real Kotlin -> Python -> H2 path against an isolated local DB.

The script writes three synthetic events. Use a disposable database, not a
shared transaction ledger. Scores are checked for parity and consistency;
these synthetic fixtures have no ground-truth fraud labels.
"""

from __future__ import annotations

import argparse
from datetime import datetime, timedelta
import json
import math
import sys
from urllib.error import HTTPError, URLError
from urllib.parse import urlencode, urlparse
from urllib.request import Request, urlopen
from uuid import uuid4


FEATURE_FIELDS = {
    "amount_log", "time_bucket", "fund_code", "channel_code", "same_institution", "day_of_week",
    "sender_7d_count_log", "sender_30d_count_log", "sender_90d_count_log",
    "sender_30d_mean_amount_log", "sender_90d_mean_amount_log", "sender_90d_max_amount_log",
    "amount_to_30d_mean", "amount_to_90d_mean", "amount_to_90d_max", "sender_90d_distinct_recipients_log",
    "recipient_90d_count_log", "recipient_bank_90d_count_log", "same_channel_90d_share", "same_fund_90d_share",
    "same_time_90d_share", "days_since_sender", "days_since_recipient", "sender_all_count_log",
    "sender_all_mean_amount_log", "sender_all_max_amount_log", "amount_to_all_mean", "amount_to_all_max",
    "sender_all_distinct_recipients_log", "recipient_all_count_log", "recipient_bank_all_count_log",
    "same_channel_all_share", "same_fund_all_share", "days_since_first_sender",
    "days_since_last_sender_all", "days_since_last_recipient_all",
}
OBSERVED_FIELDS = {
    "sender7dCount", "sender30dCount", "sender90dCount", "sender30dMeanAmount", "sender90dMeanAmount",
    "sender90dMaxAmount", "distinctRecipients90d", "recipient90dCount", "recipientBank90dCount",
    "senderLifetimeCount", "senderLifetimeMeanAmount", "senderLifetimeMaxAmount",
    "distinctRecipientsLifetime", "recipientLifetimeCount", "daysSinceLastSender", "daysSinceLastRecipient",
}
IDENTIFIER_FIELDS = {"출금계좌일련번호", "입금계좌일련번호", "출금금융회사일련번호", "입금금융회사일련번호"}


def local_url(value: str) -> str:
    parsed = urlparse(value)
    if parsed.scheme != "http" or parsed.hostname not in {"127.0.0.1", "localhost", "::1"} or parsed.username or parsed.password:
        raise argparse.ArgumentTypeError("Use a local HTTP URL without credentials")
    if parsed.query or parsed.fragment or parsed.path not in {"", "/"}:
        raise argparse.ArgumentTypeError("Use the service root URL")
    return value.rstrip("/")


def http_json(base: str, path: str, payload: dict | None = None, key: str | None = None) -> tuple[int, dict, bytes]:
    body = None if payload is None else json.dumps(payload, ensure_ascii=False, separators=(",", ":")).encode("utf-8")
    headers = {"Accept": "application/json"}
    if body is not None:
        headers["Content-Type"] = "application/json"
    if key is not None:
        headers["Idempotency-Key"] = key
    request = Request(base + path, data=body, headers=headers)
    try:
        with urlopen(request, timeout=25) as response:
            status, raw = response.status, response.read()
    except HTTPError as error:
        status, raw = error.code, error.read()
    parsed = json.loads(raw.decode("utf-8"))
    if not isinstance(parsed, dict):
        raise AssertionError("HTTP response must be a JSON object")
    return status, parsed, raw


def no_identifiers(payload: dict, account_values: tuple[str, ...]) -> bool:
    def contains_identifier(value) -> bool:
        if isinstance(value, dict):
            return bool(IDENTIFIER_FIELDS.intersection(value)) or any(contains_identifier(item) for item in value.values())
        if isinstance(value, list):
            return any(contains_identifier(item) for item in value)
        return False

    text = json.dumps(payload, ensure_ascii=False)
    return not contains_identifier(payload) and all(account not in text for account in account_values)


def consistent_decision(evidence: dict) -> bool:
    decision = evidence["decision"]
    score, threshold = decision["riskScore"], decision["threshold"]
    return (type(score) in {float, int} and type(threshold) in {float, int} and
            math.isfinite(score) and math.isfinite(threshold) and 0 <= score <= 1 and 0 <= threshold <= 1 and
            type(decision["alert"]) is bool and decision["alert"] == (score >= threshold) and
            bool(decision["modelVersion"]))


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

    run_id = "smoke-" + uuid4().hex
    sender, recipient_one, recipient_two = run_id + "-sender", run_id + "-r1", run_id + "-r2"
    account_values = (sender, recipient_one, recipient_two)

    def event(day: str, amount: int, recipient: str) -> dict:
        return {
            "출금계좌일련번호": sender, "입금계좌일련번호": recipient,
            "출금금융회사일련번호": "10", "입금금융회사일련번호": "20",
            "자금구분": "0", "거래금액": amount, "거래시간대": 9, "매체구분": "2", "거래일자": day,
        }

    try:
        status, initial_page, _ = http_json(args.base_url, "/api/bank/contextual-decisions?limit=100")
        check("initial-list", status == 200 and isinstance(initial_page.get("items"), list) and
              type(initial_page.get("totalCount")) is int and type(initial_page.get("totalAlerts")) is int)
        cases = [event("20240101", 100000, recipient_one), event("20240401", 150000, recipient_two), event("20240402", 220000, recipient_two)]
        saved: list[dict] = []
        raw_saved: list[bytes] = []
        for index, transaction in enumerate(cases):
            status, evidence, raw = http_json(args.base_url, "/api/bank/contextual-events", transaction, f"{run_id}-{index}")
            check(f"create-{index}", status == 201)
            saved.append(evidence)
            raw_saved.append(raw)
            decision = evidence["decision"]
            check(f"score-consistency-{index}", consistent_decision(evidence) and decision["amount"] == transaction["거래금액"])
            check(f"identifier-redaction-{index}", no_identifiers(evidence, account_values))
            check(f"feature-schema-{index}", evidence["featureSchemaVersion"] == "bank-context-v1" and
                  set(evidence["featureSnapshot"]) == FEATURE_FIELDS and set(evidence["observedContext"]) == OBSERVED_FIELDS and
                  all(type(value) in {float, int} and math.isfinite(value) for value in evidence["featureSnapshot"].values()))
            day = datetime.strptime(transaction["거래일자"], "%Y%m%d").date()
            check(f"window-{index}", evidence["historyWindowStart"] == (day - timedelta(days=90)).isoformat())
            history = [row for row in cases[:index]
                       if (day - datetime.strptime(row["거래일자"], "%Y%m%d").date()).days <= 90]
            status, model, _ = http_json(args.model_url, "/score/bank/contextual", {
                "transaction": transaction, "history": history, "priorSummary": {
                    **evidence["priorSummary"],
                    **{name: (evidence["priorSummary"][name].replace("-", "") if evidence["priorSummary"][name] else None)
                       for name in ("firstDate", "lastDate", "lastRecipientDate")},
                },
            })
            check(f"python-parity-{index}", status == 200 and
                  all(decision[name] == model[name] for name in ("riskScore", "alert", "threshold", "modelVersion")) and
                  all(evidence[name] == model[name] for name in ("featureSchemaVersion", "observedContext", "featureSnapshot", "historyCount", "contextStatus", "evidenceType")) and
                  evidence["historyWindowStart"].replace("-", "") == model["historyWindowStart"])
            status, retrieved, raw_retrieved = http_json(args.base_url, f"/api/bank/contextual-decisions/{decision['id']}")
            check(f"stored-evidence-{index}", status == 200 and retrieved == evidence and raw_retrieved == raw)

        first, later, next_day = saved
        check("cold-start", first["historyStatus"] == "cold_start" and first["contextStatus"] == "cold_start" and
              first["historyCount"] == 0 and first["priorSummary"]["senderCount"] == 0)
        check("all-time-outside-window", later["historyCount"] == 0 and later["priorSummary"]["senderCount"] == 1 and
              later["priorSummary"]["senderAmountSum"] == 100000 and later["observedContext"]["senderLifetimeCount"] == 1 and
              later["observedContext"]["sender90dCount"] == 0)
        check("next-day-history", next_day["historyCount"] == 1 and next_day["priorSummary"]["senderCount"] == 2 and
              next_day["priorSummary"]["senderAmountSum"] == 250000 and next_day["observedContext"]["sender90dMeanAmount"] == 150000 and
              next_day["observedContext"]["senderLifetimeMeanAmount"] == 125000 and next_day["observedContext"]["distinctRecipientsLifetime"] == 2 and
              next_day["observedContext"]["recipientLifetimeCount"] == 1)
        check("unverified-local-history", all(row["historyStatus"] == "local_history_unverified" for row in saved[1:]))
        status, replay, replay_raw = http_json(args.base_url, "/api/bank/contextual-events", cases[-1], f"{run_id}-2")
        check("idempotent-replay", status == 200 and replay == next_day and replay_raw == raw_saved[-1])
        status, _, _ = http_json(args.base_url, "/api/bank/contextual-events", {**cases[-1], "거래금액": 220001}, f"{run_id}-2")
        check("idempotency-conflict", status == 409)
        status, _, _ = http_json(args.base_url, "/api/bank/contextual-events", event("20240401", 300000, recipient_two), run_id + "-late")
        check("backdated-event", status == 409)
        status, _, _ = http_json(args.base_url, "/api/bank/contextual-events", {**cases[-1], "history": cases[:2]}, run_id + "-fake-history")
        check("client-history-rejected", status == 400)
        status, final_page, _ = http_json(args.base_url, "/api/bank/contextual-decisions?limit=100")
        expected_alerts = sum(row["decision"]["alert"] for row in saved)
        check("totals-without-duplicates", status == 200 and final_page["totalCount"] == initial_page["totalCount"] + 3 and
              final_page["totalAlerts"] == initial_page["totalAlerts"] + expected_alerts)
        expected_ids = {row["decision"]["id"] for row in saved}
        check("list-evidence-redaction", expected_ids <= {row["decision"]["id"] for row in final_page["items"]} and no_identifiers(final_page, account_values))
        status, first_page, _ = http_json(args.base_url, "/api/bank/contextual-decisions?limit=2")
        check("cursor-first-page", status == 200 and len(first_page["items"]) == 2 and bool(first_page["nextCursor"]))
        status, second_page, _ = http_json(args.base_url, "/api/bank/contextual-decisions?" + urlencode({"limit": 2, "cursor": first_page["nextCursor"]}))
        combined = first_page["items"] + second_page["items"]
        combined_ids = [row["decision"]["id"] for row in combined]
        check("cursor-no-loss-or-overlap", status == 200 and len(combined_ids) == len(set(combined_ids)) and expected_ids <= set(combined_ids))
        print(json.dumps({"status": "passed", "checks": len(checks), "created_synthetic_events": 3,
                          "ground_truth_validation": False, "model_version": saved[-1]["decision"]["modelVersion"]}))
        return 0
    except (AssertionError, KeyError, TypeError, ValueError, URLError, TimeoutError) as error:
        print(json.dumps({"status": "failed", "checks_passed": len(checks), "error": str(error),
                          "synthetic_events_may_remain": True}), file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
