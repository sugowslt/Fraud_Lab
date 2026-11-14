"""Rare concurrent-transfer head with pre-2024-only selection and thresholding."""
from __future__ import annotations

import hashlib
import argparse
import json
import sqlite3
from datetime import datetime, timezone

import numpy as np
import skops.io as sio
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import precision_recall_curve

import train_bank_contextual as base
import train_bank_graph as graph
import train_bank_closed_window as window
from bank_window_features import FEATURE_NAMES
from evaluate_bank_graph_all_2024 import CACHE as ALL_CACHE
from experiment_bank_window_balanced import evaluate
from model_artifact import TRUSTED_TYPES
from release_assets import verify_window_report


STRUCTURE_FIELDS = ("time_bucket", "fund_code", "channel_code", "same_institution", "day_of_week",
    "window_sender_count_log", "window_sender_amount_cv", "window_amount_sender_total_share",
    "window_sender_distinct_recipients_log", "window_sender_distinct_amounts_log", "window_sender_same_amount_share",
    "window_pair_count_log", "window_sender_pair_share", "window_recipient_count_log",
    "window_recipient_distinct_senders_log", "window_reciprocal_count_log")
RAW_WINDOW_FIELDS = FEATURE_NAMES[:6] + FEATURE_NAMES[66:]


def policy(y, scores, min_precision=0.85, minimum_score=0.0):
    precision, recall, thresholds = precision_recall_curve(y, scores)
    feasible = np.flatnonzero((precision[:-1] >= min_precision) & (recall[:-1] > 0) & (thresholds >= minimum_score))
    if len(feasible):
        index = feasible[np.argmax(recall[feasible])]
        return {"threshold": float(thresholds[index]), "precision_target_feasible": True,
                "minimum_target_precision": min_precision, "minimum_model_score": minimum_score, "development_recall": float(recall[index])}
    # This fallback measures the failed candidate, not an eligible alert policy.
    # Tied scores can make a two-percent budget mathematically impossible.
    chosen = base.f1_threshold(y, scores, max_alert_rate=1.0)
    chosen["threshold"] = max(chosen["threshold"], minimum_score)
    return {**chosen, "precision_target_feasible": False, "minimum_target_precision": min_precision, "minimum_model_score": minimum_score}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--strict", action="store_true", help="Predeclare development precision>=95% and a head-score floor of0.5; no2024 threshold search")
    args = parser.parse_args()
    meta = window.prepare(True)
    x = np.load(window.CACHE / "x_fit.npy", mmap_mode="r")
    labels = np.load(graph.CACHE / "y_fit.npy", mmap_mode="r")
    types = np.load(graph.CACHE / "type_fit.npy", mmap_mode="r")
    target = (labels == 1) & (types == b"4.0")
    con = sqlite3.connect(f"file:{(base.CACHE / 'stage.sqlite').as_posix()}?mode=ro", uri=True)
    fit_end = con.execute("SELECT COUNT(*) FROM events WHERE event_date<='20220930'").fetchone()[0]
    dev_end = con.execute("SELECT COUNT(*) FROM events WHERE event_date<='20221231'").fetchone()[0]
    expected = con.execute("SELECT COUNT(*) FROM events WHERE label=1 AND anomaly_type='4.0' AND event_date>'20220930' AND event_date<='20221231'").fetchone()[0]
    con.close()
    if int(target[fit_end:dev_end].sum()) != expected or expected == 0:
        raise ValueError("Concurrent-head temporal validation order mismatch")
    params = {"max_iter": 300, "learning_rate": 0.05, "max_leaf_nodes": 31, "min_samples_leaf": 10, "l2_regularization": 1.0}
    choices = []
    for name, fields in (("structure_without_absolute_amount", STRUCTURE_FIELDS), ("raw_and_closed_window", RAW_WINDOW_FIELDS)):
        indices = [FEATURE_NAMES.index(field) for field in fields]
        categorical = [fields.index(field) for field in ("fund_code", "channel_code")]
        model = HistGradientBoostingClassifier(**params, early_stopping=False, random_state=42, categorical_features=categorical)
        model.fit(np.asarray(x[:fit_end, indices]), target[:fit_end])
        scores = model.predict_proba(np.asarray(x[fit_end:dev_end, indices]))[:, 1]
        threshold_policy = policy(target[fit_end:dev_end], scores, 0.95 if args.strict else 0.85, 0.5 if args.strict else 0.0)
        metric = base.add_intervals(base.metrics(target[fit_end:dev_end], scores, threshold_policy["threshold"]))
        choices.append({"name": name, "feature_names": fields, "categorical_indices": categorical,
                        "development": metric, "threshold_policy": threshold_policy})
        print(json.dumps({"stage": "concurrent_head_development", **choices[-1]}), flush=True)
    chosen = max(choices, key=lambda item: item["development"]["average_precision"])
    # Full-past refit includes every raw row, including other anomaly types as not-type4.
    tune_labels = np.load(graph.CACHE / "y_tune.npy", mmap_mode="r")
    tune_types = np.load(graph.CACHE / "type_tune.npy", mmap_mode="r")
    full_target = np.concatenate((target, (tune_labels == 1) & (tune_types == b"4.0")))
    full_x = np.load(window.CACHE / "x_full_past.npy", mmap_mode="r")
    indices = [FEATURE_NAMES.index(field) for field in chosen["feature_names"]]
    model = HistGradientBoostingClassifier(**params, early_stopping=False, random_state=42, categorical_features=chosen["categorical_indices"])
    model.fit(np.asarray(full_x[:, indices]), full_target)
    directory = base.ROOT / "models" / "bank_window_candidates"
    directory.mkdir(exist_ok=True)
    path = directory / ("concurrent_specialist_strict.skops" if args.strict else "concurrent_specialist.skops")
    threshold = chosen["threshold_policy"]["threshold"]
    sio.dump({"model": model, "threshold": threshold, "feature_names": chosen["feature_names"],
              "target": "synthetic anomaly type4, closed-window only"}, path)
    future_x = np.load(window.CACHE / "x_validation.npy", mmap_mode="r")
    future_y = np.load(ALL_CACHE / "y_validation.npy", mmap_mode="r")
    future_types = np.load(ALL_CACHE / "type_validation.npy", mmap_mode="r")
    scores = model.predict_proba(np.asarray(future_x[:, indices]))[:, 1]
    specialist = base.add_intervals(base.metrics((future_y == 1) & (future_types == b"4.0"), scores, threshold))
    general_report = verify_window_report()
    artifact = sio.load(window.MODEL, trusted=TRUSTED_TYPES)
    general_scores = artifact["model"].predict_proba(future_x)[:, 1]
    general_alerts = general_scores >= artifact["threshold"]
    head_alerts = scores >= threshold
    # Combining alert heads does not define a calibrated or interchangeable risk score.
    combined_alerts = general_alerts | head_alerts
    combined = evaluate(future_y, future_types, combined_alerts.astype(float), 0.5)
    combined.pop("average_precision"); combined.pop("roc_auc"); combined.pop("threshold")
    additional = head_alerts & ~general_alerts
    report = {"target": "Synthetic type4 concurrent transactions; delayed observed window, not real-fraud identification.",
              "selection": "Max type4 AP on2022Q4; threshold maximizes recall under the declared development precision and score constraints when feasible. All pre2024 rows refit;2024 excluded from selection and tuning.",
              "strict": args.strict,
              "early_fit_rows": fit_end, "early_development_rows": dev_end-fit_end, "early_development_type4": expected,
              "candidates": choices, "selected": chosen["name"], "fit_rows": len(full_target), "fit_type4": int(full_target.sum()),
              "params": params, "threshold_policy": chosen["threshold_policy"], "artifact_path": path.relative_to(base.ROOT).as_posix(),
              "artifact_sha256": hashlib.sha256(path.read_bytes()).hexdigest(), "general_model_version": general_report["model_version"],
              "evaluation": {"type4_head_all_2024": specialist, "union_all_2024": combined,
                             "added_true_alerts": int(np.count_nonzero(additional & (future_y == 1))),
                             "added_false_alerts": int(np.count_nonzero(additional & (future_y == 0)))},
              "source_manifest": meta["provenance"]["source_manifest"], "release_ready": False,
              "evaluation_limit": "Previously examined retrospective synthetic labels; specialist outputs and union alert are not real-fraud probabilities or a new independent test.",
              "recorded_at": datetime.now(timezone.utc).isoformat(timespec="seconds")}
    filename = "bank_concurrent_specialist_strict_experiment.json" if args.strict else "bank_concurrent_specialist_experiment.json"
    (base.ROOT / "reports" / filename).write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps({"stage": "concurrent_specialist_final", "selected": chosen["name"], "evaluation": report["evaluation"]}), flush=True)


if __name__ == "__main__":
    main()
