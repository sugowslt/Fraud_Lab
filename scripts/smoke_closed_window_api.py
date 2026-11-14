"""Real closed-window inference parity; use disposable H2 and unlabeled fixtures."""
from __future__ import annotations

import argparse
import json
import math
from uuid import uuid4
from urllib.parse import urlencode

from bank_window_features import EXTRA_FEATURE_NAMES, window_vectors
from smoke_contextual_api import http_json, local_url


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--base-url", type=local_url, default="http://127.0.0.1:8080")
    parser.add_argument("--model-url", type=local_url, default="http://127.0.0.1:8001")
    args = parser.parse_args()
    prefix = f"WINDOW-{uuid4().hex[:12]}"
    rows, evidence, keys = [], [], []
    checks = []
    def check(name, passed):
        if not passed: raise AssertionError(name)
        checks.append(name)
    for index, (source, recipient, source_bank, amount) in enumerate((
        ("A", "B", "10", 100), ("A", "B", "10", 100), ("A", "C", "10", 400),
        ("B", "A", "10", 50), ("A", "B", "20", 700),
    )):
        row = {"출금계좌일련번호": f"{prefix}-{source}", "입금계좌일련번호": f"{prefix}-{recipient}",
               "출금금융회사일련번호": source_bank, "입금금융회사일련번호": "10", "자금구분": "0",
               "거래금액": amount, "거래시간대": 9, "매체구분": "2", "거래일자": "20250102"}
        key = f"{prefix}-{index}"
        status, body, _ = http_json(args.base_url, "/api/bank/contextual-v2-events", row, key)
        check(f"created-{index}", status == 201)
        rows.append(row); evidence.append(body); keys.append(key)
    query = {"date": "20250102", "timeBucket": 9}
    status, review, raw = http_json(args.base_url, "/api/bank/closed-window-reviews", query)
    check("review-created", status == 201)
    check("complete-local-window", review["observedRows"] == 5 and len(review["items"]) == 5)
    by_id = {item["decisionId"]: item for item in review["items"]}
    expected = window_vectors(rows)
    for index, saved in enumerate(evidence):
        item = by_id[saved["decision"]["id"]]
        check(f"all-twenty-observations-{index}", all(math.isclose(item["windowSnapshot"][name], value, rel_tol=1e-8, abs_tol=1e-8) for name, value in zip(EXTRA_FEATURE_NAMES, expected[index])))
        check(f"honest-temporal-support-{index}", item["supportAssessment"]["status"] != "within_observed_support" and
              "date_outside_retrospective_evaluation" in item["supportAssessment"]["reasons"])
    # Reproduce the server's decision-id ordering, preserving each row's stored prior snapshot.
    order = sorted(range(len(evidence)), key=lambda i: evidence[i]["decision"]["id"])
    status, model, _ = http_json(args.model_url, "/score/bank/window", {"events": [rows[i] for i in order],
                                                                    "priorSnapshots": [evidence[i]["featureSnapshot"] for i in order]})
    check("live-window-model", status == 200 and review["modelVersion"] == model["modelVersion"] and review["threshold"] == model["threshold"])
    for saved, output in zip(review["items"], model["items"]):
        check(f"score-storage-parity-{saved['decisionId']}", saved["riskScore"] == output["riskScore"] and saved["alert"] == output["alert"])
        if "decisionPolicy" in model:
            check(f"specialist-storage-parity-{saved['decisionId']}", all(saved[name] == output[name] for name in ("generalAlert", "concurrentScore", "concurrentAlert")))
            check(f"independent-alert-policy-{saved['decisionId']}", saved["alert"] == (saved["generalAlert"] or saved["concurrentAlert"]))
    if "decisionPolicy" in model:
        check("hybrid-metadata-parity", all(review[name] == model[name] for name in ("decisionPolicy", "generalModelVersion", "specialistModelVersion", "specialistThreshold")))
    status, lookup, raw_lookup = http_json(args.base_url, "/api/bank/closed-window-reviews?" + urlencode(query))
    check("saved-lookup-exact", status == 200 and lookup == review and raw_lookup == raw)
    status, replay, raw_replay = http_json(args.base_url, "/api/bank/closed-window-reviews", query)
    check("immutable-review-replay", status == 200 and replay == review and raw_replay == raw)
    status, repeated, _ = http_json(args.base_url, "/api/bank/contextual-v2-events", rows[0], keys[0])
    check("original-event-replay", status == 200 and repeated == evidence[0])
    status, _, _ = http_json(args.base_url, "/api/bank/contextual-v2-events", rows[0], prefix + "-late")
    check("no-new-events-after-close", status == 409)
    status, _, _ = http_json(args.base_url, "/api/bank/closed-window-reviews", {**query, "events": rows})
    check("client-history-rejected", status == 400)
    status, _, _ = http_json(args.base_url, "/api/bank/closed-window-reviews", {"date": "20990101", "timeBucket": 9})
    check("future-window-rejected", status == 409)
    check("no-account-identifiers-in-review", prefix not in raw.decode() if isinstance(raw, bytes) else prefix not in raw)
    print(json.dumps({"checks_passed": len(checks), "synthetic_events": 5, "model_version": review["modelVersion"],
                      "scope": "API inference, observations and storage correctness; no fraud ground-truth labels"}))


if __name__ == "__main__":
    main()
