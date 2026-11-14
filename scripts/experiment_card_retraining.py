"""Reproducible, full-fit card-model experiment; never replaces released assets.

The 2021 Q1–2023 Q3 fit period is read at 100%, while 2023 Q4 remains a
chronological development/threshold set and 2024 is evaluation only. Reports
contain aggregate counts, never licensed source rows or identifiers.
"""

import argparse
import csv
import json
import os
import time
from collections import defaultdict
from pathlib import Path

import numpy as np
import sklearn
import skops.io as sio
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import average_precision_score, brier_score_loss, roc_auc_score

from model_artifact import TRUSTED_TYPES, load_artifact
from release_assets import model_version
from train_card_baseline import (
    CATEGORICAL,
    DATA,
    FEATURE_NAMES,
    ROOT,
    SOURCE_FEATURE_FIELDS,
    features,
    period,
)


EVALUATION_YEAR = 2024
FIT_END = (2023, 3)
TUNE_PERIOD = (2023, 4)
ALERT_RATES = (0.01, 0.02, 0.03, 0.05)
# Keeping the released input contract makes every variant independently
# comparable and prevents evaluation-only fields from slipping into training.
FEATURE_SETS = {
    "amount_only": ("통합승인금액_log",),
    "all_21": FEATURE_NAMES,
    "without_merchant_cumulative": tuple(
        name for name in FEATURE_NAMES if name != "가맹점누적매출금액_구간화"
    ),
    "without_precomputed_history": tuple(
        name for name in FEATURE_NAMES
        if name not in {
            "경과일수_최종이용일자_log",
            "전월_매출건수_log",
            "전월_매출금액_log",
            "가맹점누적매출금액_구간화",
        }
    ),
}
MODEL_CONFIGS = {
    "standard": {"max_iter": 200, "max_leaf_nodes": 31, "min_samples_leaf": 40, "l2_regularization": 1.0},
    "conservative": {"max_iter": 160, "max_leaf_nodes": 15, "min_samples_leaf": 80, "l2_regularization": 3.0},
    "expressive": {"max_iter": 240, "max_leaf_nodes": 63, "min_samples_leaf": 20, "l2_regularization": 0.5},
}


def paths(split: str, predicate) -> list[Path]:
    selected = [
        path for path in sorted((DATA / split / "카드거래").glob("*.csv"))
        if predicate(period(path))
    ]
    if not selected:
        raise FileNotFoundError(f"No card CSV files found for {split}")
    return selected


def load_dataset(files: list[Path], mappings: dict, *, fit: bool,
                 include_metadata: bool = False, chunk_size: int = 50_000):
    """Convert bounded CSV chunks immediately instead of holding 1.2M Python rows."""
    x_chunks, y_chunks, types, quarters = [], [], [], []
    x_pending, y_pending = [], []
    required = SOURCE_FEATURE_FIELDS | {"이상거래여부", "이상거래유형"}
    for path in files:
        quarter = "%04d-Q%d" % period(path)
        with path.open("r", encoding="utf-8-sig", newline="") as source:
            reader = csv.DictReader(source)
            if not required.issubset(reader.fieldnames or []):
                raise ValueError(f"Missing required columns in {path}")
            for row in reader:
                label = row["이상거래여부"]
                if label not in ("0", "1"):
                    raise ValueError(f"Unexpected label {label!r} in {path}")
                x_pending.append(features(row, mappings, fit=fit))
                y_pending.append(int(label))
                if include_metadata:
                    types.append(row["이상거래유형"] or "(none)")
                    quarters.append(quarter)
                if len(x_pending) >= chunk_size:
                    x_chunks.append(np.asarray(x_pending, dtype=np.float32))
                    y_chunks.append(np.asarray(y_pending, dtype=np.uint8))
                    x_pending, y_pending = [], []
    if x_pending:
        x_chunks.append(np.asarray(x_pending, dtype=np.float32))
        y_chunks.append(np.asarray(y_pending, dtype=np.uint8))
    if not x_chunks:
        raise ValueError("Selected CSV files contain no transactions")
    return np.concatenate(x_chunks), np.concatenate(y_chunks), types, quarters


def subset(x: np.ndarray, names: tuple[str, ...]) -> np.ndarray:
    positions = [FEATURE_NAMES.index(name) for name in names]
    return np.ascontiguousarray(x[:, positions])


def threshold_for_rate(scores: np.ndarray, target_rate: float) -> float:
    if not 0 < target_rate < 1:
        raise ValueError("Target alert rate must be between zero and one")
    return float(np.quantile(scores, 1 - target_rate))


def operating_metrics(labels: np.ndarray, scores: np.ndarray, threshold: float) -> dict:
    alert = scores >= threshold
    positive = labels == 1
    tp = int(np.count_nonzero(alert & positive))
    fp = int(np.count_nonzero(alert & ~positive))
    fn = int(np.count_nonzero(~alert & positive))
    tn = int(np.count_nonzero(~alert & ~positive))
    return {
        "rows": len(labels),
        "positives": int(np.count_nonzero(positive)),
        "alerts": tp + fp,
        "alert_rate": (tp + fp) / len(labels),
        "precision": tp / (tp + fp) if tp + fp else 0.0,
        "recall": tp / (tp + fn) if tp + fn else 0.0,
        "confusion": {"tn": tn, "fp": fp, "fn": fn, "tp": tp},
    }


def slices(labels: np.ndarray, scores: np.ndarray, threshold: float,
           anomaly_types: list[str], quarters: list[str], amount_logs: np.ndarray) -> dict:
    """Aggregate false alarms and misses; no source values enter the report."""
    result = {}
    amount_edges = (100_000, 500_000, 1_000_000, 2_000_000)
    amounts = np.expm1(amount_logs)
    amount_groups = []
    for amount in amounts:
        if not np.isfinite(amount):
            amount_groups.append("missing")
        elif amount < amount_edges[0]:
            amount_groups.append("<100k")
        elif amount < amount_edges[1]:
            amount_groups.append("100k-<500k")
        elif amount < amount_edges[2]:
            amount_groups.append("500k-<1m")
        elif amount < amount_edges[3]:
            amount_groups.append("1m-<2m")
        else:
            amount_groups.append("2m+")
    for name, groups in (
        ("quarter", quarters),
        ("amount_band", amount_groups),
        ("anomaly_type", anomaly_types),
    ):
        indices = defaultdict(list)
        for index, group in enumerate(groups):
            indices[group].append(index)
        result[name] = {}
        for group, selected in sorted(indices.items()):
            if name == "anomaly_type":
                # Anomaly type is for evaluation only. Report positive-class
                # detection within the type, not an inflated binary precision.
                mask = [i for i in selected if labels[i] == 1]
                if not mask:
                    continue
                result[name][group] = {
                    "positives": len(mask),
                    "detected": int(np.count_nonzero(scores[mask] >= threshold)),
                    "missed": int(np.count_nonzero(scores[mask] < threshold)),
                }
            else:
                result[name][group] = operating_metrics(
                    labels[selected], scores[selected], threshold
                )
    return result


def scores_report(labels: np.ndarray, scores: np.ndarray) -> dict:
    # Reliability is measured on held-out transactions, never inferred from AP.
    # Fixed bins expose high-score behavior around operational thresholds.
    boundaries = (0.0, 0.01, 0.10, 0.50, 0.80, 0.90, 0.95, 0.99, 1.0)
    calibration_bins = []
    for lower, upper in zip(boundaries[:-1], boundaries[1:]):
        selected = (scores >= lower) & ((scores <= upper) if upper == 1.0 else (scores < upper))
        count = int(np.count_nonzero(selected))
        calibration_bins.append({
            "score_from": lower,
            "score_to": upper,
            "rows": count,
            "mean_model_score": float(np.mean(scores[selected])) if count else None,
            "observed_positive_rate": float(np.mean(labels[selected])) if count else None,
        })
    return {
        "average_precision": float(average_precision_score(labels, scores)),
        "roc_auc": float(roc_auc_score(labels, scores)),
        "brier_score": float(brier_score_loss(labels, scores)),
        "calibration_bins": calibration_bins,
    }


def same_alert_count(labels: np.ndarray, scores: np.ndarray, count: int) -> dict:
    """Retrospective ranking check only; not a deployable threshold estimate."""
    if count <= 0 or count > len(scores):
        raise ValueError("Invalid alert count")
    selected = np.argpartition(scores, -count)[-count:]
    tp = int(np.count_nonzero(labels[selected] == 1))
    positives = int(np.count_nonzero(labels == 1))
    return {
        "alerts": count,
        "true_positives": tp,
        "false_positives": count - tp,
        "precision": tp / count,
        "recall": tp / positives if positives else 0.0,
        "interpretation": "ranking diagnostic; 2024 labels never select deployment threshold",
    }


def evaluate(model, names: tuple[str, ...], x_tune, y_tune, x_test, y_test,
             test_types, test_quarters, comparison_alerts: int) -> dict:
    tune_scores = model.predict_proba(subset(x_tune, names))[:, 1]
    test_scores = model.predict_proba(subset(x_test, names))[:, 1]
    report = {
        "feature_names": names,
        "tuning": scores_report(y_tune, tune_scores),
        "evaluation": scores_report(y_test, test_scores),
        "same_2024_alert_count": same_alert_count(y_test, test_scores, comparison_alerts),
        "operating_points": {},
    }
    for rate in ALERT_RATES:
        threshold = threshold_for_rate(tune_scores, rate)
        report["operating_points"][str(rate)] = {
            "threshold": threshold,
            "tuning": operating_metrics(y_tune, tune_scores, threshold),
            "evaluation": operating_metrics(y_test, test_scores, threshold),
            "evaluation_slices": slices(
                y_test, test_scores, threshold, test_types, test_quarters,
                x_test[:, FEATURE_NAMES.index("통합승인금액_log")],
            ),
        }
    report["development_selected_alert_rate"] = select_development_operating_point(report)
    return report


def select_development_operating_point(candidate_report: dict) -> str | None:
    """Choose by 2023 Q4 labels only; prefer recall subject to 90% precision."""
    eligible = [
        (rate, item["tuning"])
        for rate, item in candidate_report["operating_points"].items()
        if item["tuning"]["precision"] >= 0.90
    ]
    if not eligible:
        return None
    return max(
        eligible,
        key=lambda pair: (pair[1]["recall"], pair[1]["precision"], -float(pair[0])),
    )[0]


def main() -> None:
    started = time.perf_counter()
    parser = argparse.ArgumentParser(description=__doc__)
    training_mode = parser.add_mutually_exclusive_group()
    training_mode.add_argument("--train", action="store_true", help="Fit full-data candidates (heavy)")
    training_mode.add_argument("--reuse-candidates", action="store_true", help="Re-evaluate saved candidate models")
    parser.add_argument(
        "--variants", nargs="+", choices=tuple(FEATURE_SETS),
        default=["all_21", "without_merchant_cumulative", "without_precomputed_history"],
    )
    parser.add_argument(
        "--configs", nargs="+", choices=tuple(MODEL_CONFIGS), default=["standard"],
        help="Named hyperparameter settings, selected only on 2023 Q4 development results",
    )
    parser.add_argument("--report", type=Path, default=ROOT / "reports" / "card_retraining_experiment.json")
    parser.add_argument("--candidate-dir", type=Path, default=ROOT / "models" / "card_candidates")
    args = parser.parse_args()
    print(json.dumps({"pid": os.getpid(), "train": args.train,
                      "reuse_candidates": args.reuse_candidates}), flush=True)

    artifact = load_artifact("card")
    baseline_mappings = artifact["mappings"]
    tune_files = paths("training", lambda p: p == TUNE_PERIOD)
    evaluation_files = paths("validation", lambda p: p[0] == EVALUATION_YEAR)
    x_tune, y_tune, _, _ = load_dataset(tune_files, baseline_mappings, fit=False)
    x_eval, y_eval, eval_types, eval_quarters = load_dataset(
        evaluation_files, baseline_mappings, fit=False, include_metadata=True
    )
    baseline_scores = artifact["model"].predict_proba(x_eval)[:, 1]
    baseline_alerts = int(np.count_nonzero(baseline_scores >= artifact["threshold"]))
    report = {
        "scope": "synthetic AI Hub card labels; no claim of real-world fraud detection",
        "sklearn_version": sklearn.__version__,
        "split": {
            "fit": "2021 Q1–2023 Q3 training, all rows when --train",
            "development_threshold": "2023 Q4 training, excluded from fit",
            "evaluation": "2024 validation, excluded from model/threshold selection",
        },
        "tuning_files": [p.name for p in tune_files],
        "evaluation_files": [p.name for p in evaluation_files],
        "rows": {"tuning": len(y_tune), "evaluation": len(y_eval)},
        "same_alert_comparison_count": baseline_alerts,
        "development_operating_policy": (
            "Among 1%, 2%, 3%, 5% target alert rates selected from 2023 Q4 "
            "scores, maximize 2023 Q4 recall subject to precision >= 0.90; "
            "2024 results do not select model, threshold, or precision floor. "
            "This is exploratory because 2024 performance was already inspected."
        ),
        "feature_availability_warning": [
            "Precomputed previous-month and cumulative merchant fields require point-in-time provenance before operational use.",
            "Candidate artifacts have threshold options but no selected deployment threshold.",
            "No deployment candidate is selected by this experiment.",
        ],
        "baseline": {
            "model_version": model_version("card"),
            "released_threshold": float(artifact["threshold"]),
            **evaluate(
                artifact["model"], FEATURE_NAMES, x_tune, y_tune, x_eval, y_eval,
                eval_types, eval_quarters, baseline_alerts,
            ),
        },
        "candidates": {},
    }
    if args.train or args.reuse_candidates:
        fit_files = paths("training", lambda p: p <= FIT_END)
        if args.train:
            mappings = {name: {} for name in CATEGORICAL}
            x_fit, y_fit, _, _ = load_dataset(fit_files, mappings, fit=True)
            print(json.dumps({"fit_rows_loaded": len(y_fit), "elapsed_seconds": time.perf_counter() - started}), flush=True)
        else:
            first_name = f"{args.variants[0]}__{args.configs[0]}"
            first_path = args.candidate_dir / f"{first_name}.skops"
            unexpected = set(sio.get_untrusted_types(file=first_path)) - set(TRUSTED_TYPES)
            if unexpected:
                raise ValueError(f"Unexpected candidate types: {sorted(unexpected)}")
            mappings = sio.load(first_path, trusted=TRUSTED_TYPES)["mappings"]
            previous = json.loads(args.report.read_text(encoding="utf-8"))
            report["rows"]["fit"] = previous["rows"]["fit"]
            report["fit_positives"] = previous["fit_positives"]
        # Re-encode with fit-only mappings; the original artifact's mapping can
        # differ when it was learned from a sampled subset.
        x_tune, y_tune, _, _ = load_dataset(tune_files, mappings, fit=False)
        x_eval, y_eval, eval_types, eval_quarters = load_dataset(
            evaluation_files, mappings, fit=False, include_metadata=True
        )
        report["fit_files"] = [p.name for p in fit_files]
        if args.train:
            report["rows"]["fit"] = len(y_fit)
            report["fit_positives"] = int(np.count_nonzero(y_fit))
        args.candidate_dir.mkdir(parents=True, exist_ok=True)
        for variant in args.variants:
            for config in args.configs:
                names = FEATURE_SETS[variant]
                categorical_positions = [
                    index for index, name in enumerate(names) if name in CATEGORICAL
                ]
                experiment_name = f"{variant}__{config}"
                candidate_path = args.candidate_dir / f"{experiment_name}.skops"
                if args.train:
                    model = HistGradientBoostingClassifier(
                        categorical_features=categorical_positions,
                        **MODEL_CONFIGS[config],
                        early_stopping=False,
                        random_state=42,
                    )
                    model.fit(subset(x_fit, names), y_fit)
                else:
                    unexpected = set(sio.get_untrusted_types(file=candidate_path)) - set(TRUSTED_TYPES)
                    if unexpected:
                        raise ValueError(f"Unexpected candidate types: {sorted(unexpected)}")
                    saved = sio.load(candidate_path, trusted=TRUSTED_TYPES)
                    if tuple(saved["feature_names"]) != names or saved["mappings"] != mappings:
                        raise ValueError(f"Candidate schema does not match {experiment_name}")
                    model = saved["model"]
                candidate_report = evaluate(
                    model, names, x_tune, y_tune, x_eval, y_eval,
                    eval_types, eval_quarters, baseline_alerts,
                )
                candidate_report["model_iterations"] = int(model.n_iter_)
                candidate_report["configuration"] = MODEL_CONFIGS[config]
                sio.dump({
                    "model": model, "mappings": mappings,
                    "feature_names": names,
                    "threshold_options": {
                        rate: item["threshold"]
                        for rate, item in candidate_report["operating_points"].items()
                    },
                    "release_ready": False,
                }, candidate_path)
                report["candidates"][experiment_name] = {
                    "artifact_path": str(candidate_path.relative_to(ROOT)),
                    **candidate_report,
                }
                # Save after each expensive fit so an interrupted run retains evidence.
                args.report.parent.mkdir(parents=True, exist_ok=True)
                args.report.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
                print(json.dumps({
                    "variant": variant,
                    "config": config,
                    "tuning_ap": candidate_report["tuning"]["average_precision"],
                    "evaluation_ap": candidate_report["evaluation"]["average_precision"],
                    "elapsed_seconds": time.perf_counter() - started,
                }), flush=True)
        # Development-only ranking, never using evaluation metrics. The
        # reduced-dependency set still needs field-by-field runtime checks.
        ranked = sorted(
            report["candidates"],
            key=lambda name: report["candidates"][name]["tuning"]["average_precision"],
            reverse=True,
        )
        reduced = [name for name in ranked if name.startswith("without_precomputed_history__")]
        report["development_recommendations"] = {
            "best_offline_by_tuning_ap": ranked[0],
            "best_without_unverified_aggregates_by_tuning_ap": reduced[0] if reduced else None,
            "warning": "No candidate is approved for service; provenance and runtime field availability remain unverified.",
        }
    args.report.parent.mkdir(parents=True, exist_ok=True)
    args.report.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    report["total_elapsed_seconds"] = time.perf_counter() - started
    args.report.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps({"baseline_only": not (args.train or args.reuse_candidates),
                      "report": str(args.report),
                      "elapsed_seconds": report["total_elapsed_seconds"]}))


if __name__ == "__main__":
    main()
