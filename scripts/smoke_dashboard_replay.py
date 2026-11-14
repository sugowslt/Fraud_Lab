"""Verify real preview inference and persistence without fitting any model."""

import argparse
import json
import math
from pathlib import Path
from urllib.parse import urlencode

import numpy as np

from bank_context_features import SOURCE_FIELDS
from serve_model import BANK_GRAPH_FEATURE_NAMES, GRAPH_ARTIFACT, GRAPH_MODEL_VERSION
from smoke_contextual_api import http_json, local_url


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--base-url", type=local_url, default="http://127.0.0.1:8080")
    parser.add_argument("--output", type=Path, default=Path("data/work-state/stage30-1-runtime-validation.json"))
    args = parser.parse_args()
    checks = []

    def check(name, valid):
        if not valid:
            raise AssertionError(name)
        checks.append(name)

    status, session, _ = http_json(args.base_url, "/api/dashboard/session")
    check("isolated-preview-gate", status == 200 and session["replayEnabled"] and session["ledgerScope"] == "isolated_preview" and not session["releaseReady"])
    status, dataset, _ = http_json(args.base_url, "/bank-replay.json")
    check("source-input-count", status == 200 and len(dataset["items"]) == 25)
    prefix = "/api/bank/contextual-v2"
    status, before, _ = http_json(args.base_url, prefix + "-decisions?limit=1")
    check("initial-history-readable", status == 200)
    evidence = []
    for index, item in enumerate(dataset["items"]):
        transaction = dict(item["transaction"])
        amount = transaction["거래금액"]
        if float(amount).is_integer():
            transaction["거래금액"] = int(amount)
        check(f"input-{index}-excludes-labels", set(transaction) == SOURCE_FIELDS)
        key = f"replay-{dataset['id']}-{index}"
        status, saved, raw = http_json(args.base_url, prefix + "-events", transaction, key)
        check(f"input-{index}-actual-save", status in (200, 201))
        status, repeated, repeated_raw = http_json(args.base_url, prefix + "-events", transaction, key)
        check(f"input-{index}-immutable-idempotency", status == 200 and raw == repeated_raw)
        status, detail, _ = http_json(args.base_url, prefix + "-decisions/" + saved["decision"]["id"])
        check(f"input-{index}-saved-detail", status == 200 and detail == saved)
        check(f"input-{index}-model-identity", saved["decision"]["modelVersion"] == GRAPH_MODEL_VERSION)
        evidence.append(saved)
    matrix = np.asarray([[row["featureSnapshot"][name] for name in BANK_GRAPH_FEATURE_NAMES] for row in evidence], dtype=np.float32)
    predicted = GRAPH_ARTIFACT["model"].predict_proba(matrix)[:, 1]
    check("independent-25-score-parity", all(math.isclose(float(score), row["decision"]["riskScore"], abs_tol=1e-12, rel_tol=0) for score, row in zip(predicted, evidence)))
    check("all-25-threshold-decisions", all(row["decision"]["alert"] == (row["decision"]["riskScore"] >= row["decision"]["threshold"]) for row in evidence))
    check("history-actually-increased", evidence[-1]["observedContext"]["senderLifetimeCount"] > evidence[0]["observedContext"]["senderLifetimeCount"])
    collected = []
    cursor = None
    while True:
        query = {"limit": 7}
        if cursor:
            query["cursor"] = cursor
        status, page, _ = http_json(args.base_url, prefix + "-decisions?" + urlencode(query))
        check(f"history-page-{len(collected)}", status == 200)
        collected.extend(page["items"])
        cursor = page.get("nextCursor")
        if not cursor:
            break
    check("cursor-includes-every-saved-result", len(collected) == page["totalCount"] and len({row["decision"]["id"] for row in collected}) == len(collected))
    check("repeat-created-no-new-transactions", page["totalCount"] == before["totalCount"])
    result = {"checksPassed": len(checks), "checks": checks, "sourceReplayRows": len(evidence), "storedRows": page["totalCount"],
              "modelVersion": GRAPH_MODEL_VERSION, "algorithm": "HistGradientBoostingClassifier", "newFits": 0,
              "firstHistoryCount": evidence[0]["observedContext"]["senderLifetimeCount"], "lastHistoryCount": evidence[-1]["observedContext"]["senderLifetimeCount"],
              "referenceAnomalyDetected": evidence[-1]["decision"]["alert"], "referenceAnomalyScore": evidence[-1]["decision"]["riskScore"],
              "releaseReady": False, "notPerformanceEvaluation": True}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({key: value for key, value in result.items() if key != "checks"}))


if __name__ == "__main__":
    main()
