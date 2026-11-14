"""Inference-only adapter for the frozen 142-feature XGBoost candidate."""
import hashlib
import itertools
import json
import math
from pathlib import Path

import numpy as np

from bank_context_features import normalize_transaction
from bank_context_v2 import FEATURE_NAMES as BASE_NAMES, bucket_key
from bank_window_features import EXTRA_FEATURE_NAMES, window_vectors
from bank_context_v3_features import FEATURE_NAMES as V3_NAMES, PastContextState, window_vectors as v3_window
from bank_window_history_features import FEATURE_NAMES as V4_NAMES, WindowHistoryState

ROOT = Path(__file__).resolve().parents[1]
NAMES = BASE_NAMES + EXTRA_FEATURE_NAMES + V3_NAMES + V4_NAMES
SCHEMA = "bank-closed-window-xgb-preview-v1"


def build_matrix(events, snapshots, history, report):
    if not isinstance(events, list) or not 0 < len(events) <= 20000 or len(snapshots) != len(events):
        raise ValueError("Complete current window and aligned snapshots required")
    normalized = [normalize_transaction(row) for row in events]
    keys = {bucket_key(row) for row in normalized}
    if len(keys) != 1:
        raise ValueError("One complete three-hour bucket required")
    key = next(iter(keys))
    if not isinstance(history, list) or len(history) + len(events) > 20000:
        raise ValueError("Complete local ledger exceeds preview limit; no truncation")
    prior = [normalize_transaction(row) for row in history]
    if any(bucket_key(row) >= key for row in prior):
        raise ValueError("History must be strictly earlier than the current bucket")
    past = PastContextState()
    for row in sorted(prior, key=lambda row: (row["date"], row["거래시간대"])):
        if row["date"] < normalized[0]["date"]:
            past.add(row)
    windows = WindowHistoryState()
    for _, group in itertools.groupby(sorted(prior, key=bucket_key), key=bucket_key):
        windows.add(list(group))
    extra, v3, v4 = window_vectors(events), v3_window(events), windows.snapshot(events)
    output = []
    for index, row in enumerate(normalized):
        snapshot = snapshots[index]
        if set(snapshot) != set(BASE_NAMES) or not all(isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(v) for v in snapshot.values()):
            raise ValueError("Server-owned finite 66-feature snapshot required")
        base = [snapshot[name] for name in BASE_NAMES]
        for position, field in ((2, "자금구분"), (3, "매체구분")):
            original = report["source_mappings"][field].get(row[field])
            vocabulary = report["category_vocabulary"][str(position)]
            base[position] = float(vocabulary.index(original)) if original in vocabulary else math.nan
        output.append(base + list(extra[index]) + list(past.snapshot(row)) + list(v3[index]) + list(v4[index]))
    return np.asarray(output, dtype=np.float32), extra


class PreviewModel:
    def __init__(self):
        import xgboost as xgb
        self.report = json.loads((ROOT / "reports/bank_closed_window_xgb_preview.json").read_text(encoding="utf-8"))
        path = ROOT / "models/bank_closed_window_xgb_preview.ubj"
        digest = hashlib.sha256(path.read_bytes()).hexdigest()
        if digest != self.report["artifact_sha256"] or list(NAMES) != self.report["feature_names"] or self.report["release_ready"]:
            raise ValueError("XGBoost preview model/report contract mismatch")
        self.model = xgb.Booster()
        self.model.load_model(path)
        self.model.set_param({"nthread": 2})
        if self.model.num_features() != 142 or self.model.num_boosted_rounds() != 800:
            raise ValueError("Expected frozen 142-feature, 800-round candidate")

    def score(self, request):
        if not isinstance(request, dict) or set(request) != {"events", "priorSnapshots", "history"}:
            raise ValueError("Only server events, prior snapshots and history accepted")
        matrix, extra = build_matrix(request["events"], request["priorSnapshots"], request["history"], self.report)
        scores = self.model.inplace_predict(matrix)
        threshold = self.report["threshold_policy"]["threshold"]
        return {"modelVersion": self.report["model_version"], "featureSchemaVersion": SCHEMA, "threshold": threshold,
                "observationMode": "closed_three_hour_bucket_including_self_and_peers", "algorithm": "XGBoost",
                "inputFeatureCount": 142, "priorLedgerRows": len(request["history"]), "releaseReady": False,
                "items": [{"index": index, "riskScore": float(score), "alert": bool(score >= threshold),
                           "windowSnapshot": dict(zip(EXTRA_FEATURE_NAMES, extra[index]))} for index, score in enumerate(scores)]}
