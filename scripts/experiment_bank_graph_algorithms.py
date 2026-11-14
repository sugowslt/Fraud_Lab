"""Full pooled fits with more expressive trees; selection uses 2023Q4 only."""

from __future__ import annotations

import argparse
import hashlib
import json
import time
from datetime import datetime, timezone

import numpy as np
import skops.io as sio
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import average_precision_score
from xgboost import XGBClassifier

import train_bank_graph as graph
import train_bank_contextual as v1
from bank_context_v2 import FEATURE_NAMES
from model_artifact import TRUSTED_TYPES


REPORT = v1.ROOT / "reports" / "bank_graph_algorithm_experiment.json"
CANDIDATE_DIR = graph.CACHE / "algorithm-candidates"
CONFIGS = [
    ("hgb", {"max_leaf_nodes": 127, "min_samples_leaf": 20, "l2_regularization": 1.0,
             "max_iter": 600, "learning_rate": 0.05}),
    ("hgb", {"max_leaf_nodes": 255, "min_samples_leaf": 10, "l2_regularization": 0.1,
             "max_iter": 800, "learning_rate": 0.04}),
    ("hgb", {"max_leaf_nodes": 63, "min_samples_leaf": 10, "l2_regularization": 1.0,
             "max_iter": 600, "learning_rate": 0.05}),
    ("xgboost", {"max_depth": 6, "min_child_weight": 1, "reg_lambda": 1.0,
                 "n_estimators": 700, "learning_rate": 0.05}),
    ("xgboost", {"max_depth": 10, "min_child_weight": 1, "reg_lambda": 2.0,
                 "n_estimators": 800, "learning_rate": 0.04}),
]


def type_recall(y, types, scores, threshold):
    answer = {}
    for kind in np.unique(types[y == 1]):
        mask = (y == 1) & (types == kind)
        detected = int(np.count_nonzero(scores[mask] >= threshold))
        total = int(mask.sum())
        answer[kind.decode("ascii")] = {"positives": total, "detected": detected,
                                        "recall": detected / total,
                                        "recall_wilson_95": v1.wilson_interval(detected, total)}
    return answer


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--candidate", type=int, choices=range(len(CONFIGS)))
    args = parser.parse_args()
    meta = json.loads((graph.CACHE / "complete.json").read_text(encoding="utf-8"))
    if (meta["source_manifest"] != v1.source_fingerprint(v1.files()) or
            meta["feature_code_fingerprint"] != graph.feature_code_fingerprint() or
            tuple(meta["feature_names"]) != FEATURE_NAMES or meta["fit_policy"] != graph.FIT_POLICY):
        raise ValueError("Pooled graph cache no longer matches source/feature implementation")
    x = {name: np.load(graph.CACHE / f"x_{name}.npy", mmap_mode="r") for name in meta["counts"]}
    y = {name: np.load(graph.CACHE / f"y_{name}.npy", mmap_mode="r") for name in meta["counts"]}
    types = {name: np.load(graph.CACHE / f"type_{name}.npy", mmap_mode="r") for name in meta["counts"]}
    CANDIDATE_DIR.mkdir(exist_ok=True)
    previous = json.loads(REPORT.read_text(encoding="utf-8")) if REPORT.exists() else {"experiments": []}
    experiments = {item["candidate"]: item for item in previous["experiments"]}
    for index, (algorithm, params) in enumerate(CONFIGS):
        if args.candidate is not None and index != args.candidate:
            continue
        signature = hashlib.sha256(json.dumps({"algorithm": algorithm, "params": params, "meta": meta},
                                             sort_keys=True).encode()).hexdigest()
        checkpoint = CANDIDATE_DIR / f"{signature}.{'json' if algorithm == 'xgboost' else 'skops'}"
        started = time.monotonic()
        reused = checkpoint.exists()
        if reused:
            if algorithm == "xgboost":
                model = XGBClassifier(n_jobs=8)
                model.load_model(checkpoint)
                model.set_params(n_jobs=8)
            else:
                unknown = set(sio.get_untrusted_types(file=checkpoint)) - set(TRUSTED_TYPES)
                if unknown:
                    raise ValueError(f"Unexpected experiment model types: {sorted(unknown)}")
                model = sio.load(checkpoint, trusted=TRUSTED_TYPES)
        else:
            if algorithm == "hgb":
                model = HistGradientBoostingClassifier(categorical_features=list(v1.CATEGORICAL_INDICES),
                                                       early_stopping=False, random_state=42, **params)
            else:
                feature_types = ["c" if i in v1.CATEGORICAL_INDICES else "q" for i in range(len(FEATURE_NAMES))]
                model = XGBClassifier(tree_method="hist", device="cpu", n_jobs=8, max_bin=256,
                                      enable_categorical=True, feature_types=feature_types, random_state=42,
                                      objective="binary:logistic", eval_metric="aucpr", **params)
            model.fit(x["fit"], y["fit"])
            if algorithm == "xgboost":
                model.save_model(checkpoint)
            else:
                sio.dump(model, checkpoint)
        dev = model.predict_proba(x["tune"])[:, 1]
        policy = v1.f1_threshold(y["tune"], dev)
        threshold = policy["threshold"]
        item = {"candidate": index, "algorithm": algorithm, "params": params, "checkpoint": checkpoint.name,
                "fit_rows": len(y["fit"]), "fit_sampling_rate": 1.0, "fit_positives": int(y["fit"].sum()),
                "checkpoint_reused": reused, "fit_seconds": None if reused else round(time.monotonic() - started, 2),
                "development_ap": float(average_precision_score(y["tune"], dev)),
                "development": v1.add_intervals(v1.metrics(y["tune"], dev, threshold)),
                "development_type_recall": type_recall(y["tune"], types["tune"], dev, threshold),
                "threshold_policy": policy}
        experiments[index] = item
        ordered = [experiments[key] for key in sorted(experiments)]
        winner = max(ordered, key=lambda candidate: candidate["development_ap"])
        report = {"feature_schema_version": graph.SCHEMA_VERSION, "fit_policy": graph.FIT_POLICY,
                  "matrix_counts": meta["counts"], "source_manifest": meta["source_manifest"],
                  "selection_data": "2023Q4 both partitions only; no 2024 labels or scores used",
                  "selection_objective": "maximum development average precision",
                  "selected_experiment": winner["candidate"], "experiments": ordered,
                  "recorded_at": datetime.now(timezone.utc).isoformat(timespec="seconds")}
        REPORT.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
        print(json.dumps(item), flush=True)


if __name__ == "__main__":
    main()
