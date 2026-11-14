"""Aggregate-only source audit of observable patterns and contradictory raw labels."""
from __future__ import annotations

import itertools
import json
import sqlite3
from collections import Counter, defaultdict
from datetime import datetime, timezone

import train_bank_contextual as base


def main():
    connection = sqlite3.connect(f"file:{(base.CACHE / 'stage.sqlite').as_posix()}?mode=ro", uri=True)
    cursor = connection.execute("SELECT event_date,sender,recipient,sender_bank,recipient_bank,fund,amount,hour,channel,label,anomaly_type FROM events ORDER BY event_date,rowid")
    cohorts = defaultdict(lambda: {"rows": 0, "below_2m_rows": 0, "same_sender_bucket_at_least_two": 0,
                                   "same_sender_bucket_at_least_three": 0, "same_sender_bucket_distinct_amounts": 0,
                                   "amount_min": float("inf"), "amount_max": 0.0})
    contradictions = defaultdict(lambda: {"raw_groups_with_conflicting_binary_labels": 0, "affected_rows": 0,
                                         "minimum_errors_for_identical_raw_inputs": 0})
    for day, iterator in itertools.groupby(cursor, lambda row: row[0]):
        rows = list(iterator)
        sender_counts = Counter((row[3], row[1], row[7]) for row in rows)
        amounts = defaultdict(set)
        labels = defaultdict(Counter)
        scope = "all_pre2024" if day < "2024" else "all_2024"
        for row in rows:
            amounts[(row[3], row[1], row[7])].add(row[6])
            labels[row[:9]][row[9]] += 1
        for group in labels.values():
            if len(group) > 1:
                summary = contradictions[scope]
                summary["raw_groups_with_conflicting_binary_labels"] += 1
                summary["affected_rows"] += sum(group.values())
                summary["minimum_errors_for_identical_raw_inputs"] += min(group.values())
        for row in rows:
            key = f"{scope}/{'normal' if row[9] == 0 else row[10]}"
            value = cohorts[key]
            count = sender_counts[(row[3], row[1], row[7])]
            value["rows"] += 1
            value["below_2m_rows"] += row[6] < 2_000_000
            value["same_sender_bucket_at_least_two"] += count >= 2
            value["same_sender_bucket_at_least_three"] += count >= 3
            value["same_sender_bucket_distinct_amounts"] += len(amounts[(row[3], row[1], row[7])]) > 1
            value["amount_min"] = min(value["amount_min"], row[6])
            value["amount_max"] = max(value["amount_max"], row[6])
    connection.close()
    report = {"source_manifest": base.source_fingerprint(base.files()), "cohorts": dict(cohorts),
              "contradictory_labels": dict(contradictions),
              "interpretation": "Same sender includes institution and account; same bucket includes all source partitions. Co-occurrence is an observation, not sufficient evidence of fraud. Binary label conflicts audit identical nine raw inputs without deleting source rows.",
              "minimum_error_scope": "Any deterministic raw-input-only classifier; prior- and closed-window features defined here are identical for exact same-bucket raw repeats. Not an estimate of all irreducible errors or attainable operational performance.",
              "recorded_at": datetime.now(timezone.utc).isoformat(timespec="seconds")}
    (base.ROOT / "reports" / "bank_pattern_evidence_audit.json").write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps({"cohorts": report["cohorts"], "contradictory_labels": report["contradictory_labels"]}), flush=True)


if __name__ == "__main__":
    main()
