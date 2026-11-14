"""Verify the v1 runtime institution fix against source namespace and scores."""

import json
import sqlite3
from collections import defaultdict
from datetime import timedelta

import numpy as np
import skops.io as sio

import train_bank_contextual as v1
from bank_context_features import LifetimeState, feature_snapshot, summarize_history, vector
from model_artifact import TRUSTED_TYPES


def main():
    rows = v1.validation_source_rows(v1.CACHE / "stage.sqlite")
    indices = np.unique(np.linspace(0, len(rows) - 1, 128, dtype=int))
    chosen = [rows[index] for index in indices]
    senders = sorted({row["sender"] for row in chosen})
    connection = sqlite3.connect(v1.CACHE / "stage.sqlite")
    collisions = {}
    for role in ("sender", "recipient"):
        collisions[role] = connection.execute(
            f"SELECT COUNT(*) FROM (SELECT {role} FROM events GROUP BY {role} HAVING COUNT(DISTINCT {role}_bank)>1)"
        ).fetchone()[0]
    connection.row_factory = sqlite3.Row
    histories = defaultdict(list)
    for raw in connection.execute(
            f"SELECT * FROM events WHERE sender IN ({','.join('?' for _ in senders)}) ORDER BY event_date,rowid", senders):
        histories[raw["sender"]].append(v1.row_event(raw))
    connection.close()
    artifact = sio.load(v1.ARTIFACT_PATH, trusted=TRUSTED_TYPES)
    before = np.load(v1.CACHE / "x_validation.npy", mmap_mode="r")[indices]
    after = []
    for row in chosen:
        current = v1.row_event(row)
        prior_rows = [event for event in histories[row["sender"]] if event["date"] < current["date"] and
                      event["출금금융회사일련번호"] == current["출금금융회사일련번호"]]
        lifetime = LifetimeState(scoped_institutions=True)
        for previous in prior_rows:
            lifetime.add(previous)
        recent = [event for event in prior_rows if event["date"] >= current["date"] - timedelta(days=90)]
        snapshot = feature_snapshot(current, summarize_history(current, recent, scoped_institutions=True),
                                    artifact["mappings"], fit=False, prior_summary=lifetime.for_transaction(current))
        after.append(vector(snapshot))
    after = np.asarray(after, dtype=np.float32)
    old_scores = artifact["model"].predict_proba(before)[:, 1]
    new_scores = artifact["model"].predict_proba(after)[:, 1]
    report = {"source_account_ids_in_multiple_institutions": collisions, "sample_rows": len(indices),
              "sample_feature_max_absolute_change": float(np.max(np.abs(before - after))),
              "sample_score_max_absolute_change": float(np.max(np.abs(old_scores - new_scores))),
              "sample_alert_changes": int(np.count_nonzero((old_scores >= artifact["threshold"]) !=
                                                            (new_scores >= artifact["threshold"]))),
              "all_source_namespace_basis": "When each sender-only and recipient-only account ID has one institution, institution scoping leaves all corresponding source-history groups unchanged. Cross-role bank differences are excluded from this v1 same-sender model.",
              "runtime_change": "Same account text in another institution is now isolated; field names and v1 artifact are unchanged."}
    (v1.ROOT / "reports" / "bank_contextual_v1_institution_scope_audit.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(report), flush=True)
    if any(collisions.values()) or not np.array_equal(before, after) or not np.array_equal(old_scores, new_scores):
        raise RuntimeError("v1 source parity was not proven; do not report unchanged source scores")


if __name__ == "__main__":
    main()
