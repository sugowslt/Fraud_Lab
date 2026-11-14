"""Test card-history features with strict prior-day state and full fit data.

This offline experiment is intentionally not a service model: the current
card scoring API has no card/merchant identity or durable history state.
"""

import argparse
import csv
import itertools
import json
import os
import time
import hashlib
from collections import Counter
from pathlib import Path
from datetime import date

import numpy as np
import skops.io as sio
from sklearn.ensemble import ExtraTreesClassifier, HistGradientBoostingClassifier

from card_context_features import CONTEXT_FEATURE_NAMES, HOUR_CONTEXT_FEATURE_NAMES, CardHistoryState, CardHourHistoryState, approval_hour, ordinal_day
from card_experiment_diagnostics import matched_amount_diagnostic, metrics_with_intervals, observed_vector_conflicts, subtype_cohorts
from experiment_card_retraining import (
    FEATURE_SETS,
    MODEL_CONFIGS,
    paths,
)
from train_card_baseline import CATEGORICAL, FEATURE_NAMES, ROOT, SOURCE_FEATURE_FIELDS, features, period


BASE_NAMES = FEATURE_SETS["without_precomputed_history"]
CONTEXT_NAMES = BASE_NAMES + CONTEXT_FEATURE_NAMES
BASE_POSITIONS = [FEATURE_NAMES.index(name) for name in BASE_NAMES]
MERCHANT_ADDITIONS = frozenset(CONTEXT_FEATURE_NAMES[10:])
AMOUNT_DEPENDENT = {
    "통합승인금액_log", "카드이용한도금액_log", "한도대비승인금액",
    "카드_과거평균금액_log", "현재금액_카드과거평균대비", "카드_최근30일금액_log",
    "가맹점_과거승인누적금액_log", "가맹점_과거평균금액_log", "현재금액_가맹점과거평균대비",
}
HISTORY_FEATURE_SETS = {
    "prior_day_history": CONTEXT_NAMES,
    "prior_day_history_without_amount": tuple(name for name in CONTEXT_NAMES if name not in AMOUNT_DEPENDENT),
    "raw_only": BASE_NAMES,
}
REQUIRED = SOURCE_FEATURE_FIELDS | {
    "카드KEY", "가맹점KEY", "승인일자", "이상거래여부", "이상거래유형",
}


def stream_split(files: list[Path], mappings: dict, state: CardHistoryState, *, fit: bool,
                 keep_metadata: bool = False, chunk_size: int = 50_000,
                 amount_keys: list[str] | None = None, duplicate_audit: dict | None = None,
                 target_files: set[Path] | None = None, target_flags: list[bool] | None = None):
    x_chunks, y_chunks, x_pending, y_pending = [], [], [], []
    anomaly_types, quarters = [], []
    hour_order = isinstance(state, CardHourHistoryState)
    last_position = state.latest_recorded_tick if hour_order else state.latest_recorded_day
    def order_key(row):
        day = ordinal_day(row["승인일자"])
        return day * 24 + approval_hour(row["승인시간대"]) if hour_order else day
    for file_period, grouped_files in itertools.groupby(sorted(files, key=period), key=period):
        quarter = "%04d-Q%d" % file_period
        rows = []
        exact_hashes, input_labels = {}, {}
        for path in grouped_files:
            with path.open("r", encoding="utf-8-sig", newline="") as source:
                reader = csv.DictReader(source)
                if not REQUIRED.issubset(reader.fieldnames or []):
                    raise ValueError(f"Missing required columns in {path}")
                for row in reader:
                    is_target = target_files is None or path.resolve() in target_files
                    if duplicate_audit is not None:
                        duplicate_audit["source_rows"] = duplicate_audit.get("source_rows", 0) + 1
                        canonical = json.dumps(row, sort_keys=True, ensure_ascii=False).encode("utf-8")
                        fingerprint = hashlib.sha256(canonical).digest()
                        if fingerprint in exact_hashes:
                            duplicate_audit["exact_duplicate_rows_removed"] = duplicate_audit.get("exact_duplicate_rows_removed", 0) + 1
                            existing = rows[exact_hashes[fingerprint]]
                            existing["__is_target"] = existing["__is_target"] or is_target
                            continue
                        exact_hashes[fingerprint] = len(rows)
                        observable = {key: value for key, value in row.items() if key not in {"이상거래여부", "이상거래유형", "이상거래설명"}}
                        signature = hashlib.sha256(json.dumps(observable, sort_keys=True, ensure_ascii=False).encode("utf-8")).digest()
                        label = row["이상거래여부"]
                        if signature in input_labels and input_labels[signature] != label:
                            duplicate_audit["identical_source_input_label_disagreements"] = duplicate_audit.get("identical_source_input_label_disagreements", 0) + 1
                        input_labels[signature] = label
                        row["__observable_fingerprint"] = signature
                    row["__is_target"] = is_target
                    rows.append(row)
        # CSV source order is not chronological. Sorting by date is essential;
        # no same-day sequence is assumed even when 승인SEQ is present.
        rows.sort(key=order_key)
        for position, grouped in itertools.groupby(rows, key=order_key):
            day, hour = divmod(position, 24) if hour_order else (position, None)
            if last_position is not None and position <= last_position:
                raise ValueError(f"Date overlap or reversal in {path.name}")
            approval_date = date.fromordinal(day)
            if (approval_date.year, (approval_date.month - 1) // 3 + 1) != file_period:
                raise ValueError(f"Approval date is outside the quarter declared by {path.name}")
            day_rows = list(grouped)
            for row in day_rows:
                label = row["이상거래여부"]
                if label not in ("0", "1"):
                    raise ValueError(f"Unexpected label {label!r} in {path}")
                ordinary = features(row, mappings, fit=fit)
                historical = state.features_before_bucket(row, day, hour) if hour_order else state.features_before_day(row, day)
                x_pending.append([ordinary[i] for i in BASE_POSITIONS] + list(historical))
                y_pending.append(int(label))
                if keep_metadata:
                    anomaly_types.append(row["이상거래유형"] or "(none)")
                    quarters.append(quarter)
                if amount_keys is not None:
                    amount_keys.append(row["통합승인금액"])
                if target_flags is not None:
                    target_flags.append(row["__is_target"])
                if len(x_pending) >= chunk_size:
                    x_chunks.append(np.asarray(x_pending, dtype=np.float32))
                    y_chunks.append(np.asarray(y_pending, dtype=np.uint8))
                    x_pending, y_pending = [], []
            if duplicate_audit is not None:
                # State must not depend on labels: different label versions of
                # the same observable event count once in prior history.
                distinct_history = {}
                for row in day_rows:
                    distinct_history.setdefault(row["__observable_fingerprint"], row)
                history_rows = list(distinct_history.values())
                duplicate_audit["unique_history_events"] = duplicate_audit.get("unique_history_events", 0) + len(history_rows)
            else:
                history_rows = day_rows
            if hour_order:
                state.record_bucket(history_rows, day, hour)
            else:
                state.record_day(history_rows, day)
            last_position = position
        if duplicate_audit is not None:
            duplicate_audit["retained_rows"] = duplicate_audit.get("retained_rows", 0) + len(rows)
        print(json.dumps({"processed_quarter": quarter, "rows": len(rows)}), flush=True)
    if x_pending:
        x_chunks.append(np.asarray(x_pending, dtype=np.float32))
        y_chunks.append(np.asarray(y_pending, dtype=np.uint8))
    if not x_chunks:
        raise ValueError("Selected card CSV files contain no transactions")
    return np.concatenate(x_chunks), np.concatenate(y_chunks), anomaly_types, quarters


def positive_type_weights(labels, anomaly_types: list[str]) -> np.ndarray:
    """Training labels may weight loss; anomaly types never enter input vectors."""
    labels = np.asarray(labels)
    if len(labels) != len(anomaly_types):
        raise ValueError("Training type metadata length differs from labels")
    counts = Counter(kind for label, kind in zip(labels, anomaly_types) if label == 1)
    if not counts or any(kind in ("", "(none)") for kind in counts):
        raise ValueError("Positive-type balancing requires nonempty anomaly types")
    positive_count = sum(counts.values())
    weights = np.ones(len(labels), dtype=np.float64)
    for index, (label, kind) in enumerate(zip(labels, anomaly_types)):
        if label == 1:
            weights[index] = positive_count / (len(counts) * counts[kind])
    return weights


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--configs", nargs="+", choices=tuple(MODEL_CONFIGS), default=list(MODEL_CONFIGS))
    parser.add_argument("--variants", nargs="+", choices=tuple(HISTORY_FEATURE_SETS), default=["prior_day_history", "prior_day_history_without_amount"])
    parser.add_argument("--algorithm", choices=("hist_gradient_boosting", "extra_trees"), default="hist_gradient_boosting")
    parser.add_argument("--history-schema", choices=("original", "merchant"), default="merchant")
    parser.add_argument("--history-order", choices=("day", "hour"), default="day")
    parser.add_argument("--positive-type-balancing", action="store_true")
    parser.add_argument("--pool-past-partitions", action="store_true", help="Combine training and validation rows before 2024; retain 2024 validation for retrospective evaluation")
    parser.add_argument("--evaluation-partitions", choices=("all", "validation-only"), default="all", help="All 2024 arrivals by default; validation-only reproduces the older partial-history experiment")
    parser.add_argument("--report", type=Path, default=ROOT / "reports" / "card_history_merchant_experiment.json")
    parser.add_argument("--candidate-dir", type=Path, default=ROOT / "models" / "card_history_merchant_candidates")
    args = parser.parse_args()
    args.report = args.report.resolve()
    args.candidate_dir = args.candidate_dir.resolve()
    if not args.candidate_dir.is_relative_to(ROOT):
        parser.error("Candidate directory must remain inside the project for portable artifact references")
    if args.algorithm == "extra_trees" and args.configs != ["standard"]:
        parser.error("ExtraTrees has one independent configuration; use --configs standard")
    start = time.perf_counter()
    print(json.dumps({"pid": os.getpid(), "experiment": "card_history"}), flush=True)

    state = CardHourHistoryState() if args.history_order == "hour" else CardHistoryState()
    vector_names = CONTEXT_NAMES + (HOUR_CONTEXT_FEATURE_NAMES if args.history_order == "hour" else ())
    mappings = {name: {} for name in CATEGORICAL}
    fit_files = paths("training", lambda p: p <= (2023, 3))
    tune_files = paths("training", lambda p: p == (2023, 4))
    evaluation_files = paths("validation", lambda p: p[0] == 2024)
    official_evaluation_files = set(evaluation_files)
    if args.pool_past_partitions:
        fit_files += paths("validation", lambda p: p <= (2023, 3))
        tune_files += paths("validation", lambda p: p == (2023, 4))
    if args.evaluation_partitions == "all":
        evaluation_files += paths("training", lambda p: p[0] == 2024)
    audits = {name: {"source_rows": 0, "retained_rows": 0, "exact_duplicate_rows_removed": 0, "identical_source_input_label_disagreements": 0} for name in ("fit", "development", "evaluation")} if args.pool_past_partitions else None
    x_fit, y_fit, fit_types, _ = stream_split(fit_files, mappings, state, fit=True, keep_metadata=args.positive_type_balancing, duplicate_audit=audits["fit"] if audits else None)
    sample_weights = positive_type_weights(y_fit, fit_types) if args.positive_type_balancing else None
    x_tune, y_tune, _, _ = stream_split(tune_files, mappings, state, fit=False, duplicate_audit=audits["development"] if audits else None)
    amount_keys = []
    official_flags = []
    x_all_eval, y_all_eval, all_types, all_quarters = stream_split(
        evaluation_files, mappings, state, fit=False, keep_metadata=True, amount_keys=amount_keys,
        duplicate_audit=audits["evaluation"] if audits else None,
        target_files=official_evaluation_files, target_flags=official_flags,
    )
    official_mask = np.asarray(official_flags, dtype=bool)
    x_eval, y_eval = x_all_eval[official_mask], y_all_eval[official_mask]
    types = [value for value, include in zip(all_types, official_flags) if include]
    quarters = [value for value, include in zip(all_quarters, official_flags) if include]
    official_amount_keys = [value for value, include in zip(amount_keys, official_flags) if include]
    print(json.dumps({"fit_loaded": len(y_fit), "elapsed_seconds": time.perf_counter() - start}), flush=True)
    previous = json.loads((ROOT / "reports" / "card_retraining_experiment.json").read_text(encoding="utf-8"))
    baseline_alerts = previous["same_alert_comparison_count"]
    # History is appended to a reduced base vector, so evaluate the complete
    # vector without changing the released card model's input contract.
    from experiment_card_retraining import (
        ALERT_RATES, same_alert_count, scores_report, select_development_operating_point, slices,
    )
    amount_logs = x_eval[:, vector_names.index("통합승인금액_log")]
    report = {
        "scope": "synthetic AI Hub card labels; offline prior-day history experiment only",
        "history_policy": (
            "Sort each quarter by approval date and official 00-23 approval hour. Calculate all features "
            "from strictly earlier date/hour buckets, updating state only after the complete hour batch. "
            "Same-hour event order is unknown and excluded. Identifiers are state keys, never model inputs."
        ) if args.history_order == "hour" else (
            "Sort each quarter by approval date. For a given date, calculate all features "
            "from transactions on strictly earlier dates; update state only after the full date batch. "
            "Identifiers are state keys, never model features or report rows."
        ),
        "split": ({
            "fit": "2021Q1-2023Q3 combined training and validation partitions, all distinct rows after exact-duplicate audit",
            "development_threshold": "2023Q4 combined training and validation partitions, excluded from fit",
            "evaluation": "2024 all partitions in chronological raw state; validation targets and complete 2024 reported separately; excluded from model and threshold selection",
        } if args.pool_past_partitions else previous["split"]),
        "source_partition_pooling": args.pool_past_partitions,
        "evaluation_partition_pooling": args.evaluation_partitions,
        "duplicate_audit": audits,
        "duplicate_policy": "When pooling, remove exact canonical source-row copies for supervised examples. Label-disagreeing copies remain as examples but identical observable events update history only once, independent of labels. Dates enforce disjoint temporal periods.",
        "fit_files": [str(p.relative_to(ROOT)) for p in fit_files],
        "tuning_files": [str(p.relative_to(ROOT)) for p in tune_files],
        "evaluation_files": [str(p.relative_to(ROOT)) for p in evaluation_files],
        "rows": {"fit": len(y_fit), "tuning": len(y_tune), "evaluation": len(y_eval), "evaluation_all_2024": len(y_all_eval)},
        "fit_positives": int(np.count_nonzero(y_fit)),
        "training_sample_rate": 1.0,
        "history_schema": args.history_schema,
        "history_order": args.history_order,
        "algorithm": args.algorithm,
        "positive_type_balancing": args.positive_type_balancing,
        "training_weight_policy": (
            "Normalize each positive training type to equal total loss weight; normal rows retain weight 1. Anomaly type is training supervision only, never an input feature."
            if args.positive_type_balancing else "Every fit row has unit weight."
        ),
        "categorical_handling": (
            "HistGradientBoosting uses native categorical feature positions."
            if args.algorithm == "hist_gradient_boosting" else
            "ExtraTrees uses fit-only integer category encoding as a research comparison; no ordinal meaning is claimed."
        ),
        "evaluation_history_policy": (
            "Prequential features use all available 2024 arrivals from strictly earlier "
            "ordering buckets, but never their labels. Same-bucket events never see each other. The fitted model "
            "and 2023Q4-selected threshold stay fixed throughout 2024."
        ),
        "comparison_without_history": {
            config: previous["candidates"][f"without_precomputed_history__{config}"]
            for config in args.configs
        },
        "candidates": {},
        "development_operating_policy": previous["development_operating_policy"],
        "uncertainty_policy": "Wilson intervals describe row-level sampling uncertainty; serial correlation and synthetic-data domain shift are not covered.",
        "runtime_warning": "The released card API cannot compute this vector; no service promotion without durable state and parity tests.",
    }
    args.candidate_dir.mkdir(parents=True, exist_ok=True)
    args.report.parent.mkdir(parents=True, exist_ok=True)
    history_count = x_eval[:, CONTEXT_NAMES.index("카드_과거거래건수_log")]
    coverage_groups = {"cold_start": history_count == 0, "prior_history_present": history_count > 0}
    for variant in args.variants:
        names = HISTORY_FEATURE_SETS[variant]
        if args.history_schema == "original":
            names = tuple(name for name in names if name not in MERCHANT_ADDITIONS)
        if args.history_order == "hour" and variant != "raw_only":
            names += HOUR_CONTEXT_FEATURE_NAMES
        positions = [vector_names.index(name) for name in names]
        for config in args.configs:
            if args.algorithm == "hist_gradient_boosting":
                model = HistGradientBoostingClassifier(
                    categorical_features=[index for index, name in enumerate(names) if name in CATEGORICAL],
                    **MODEL_CONFIGS[config], early_stopping=False, random_state=42,
                )
                configuration = MODEL_CONFIGS[config]
            else:
                configuration = {
                    "n_estimators": 64, "max_depth": 16, "min_samples_leaf": 40,
                    "max_features": 0.7, "n_jobs": 2,
                }
                model = ExtraTreesClassifier(**configuration, random_state=42)
            fit_started = time.perf_counter()
            model.fit(np.ascontiguousarray(x_fit[:, positions]), y_fit, sample_weight=sample_weights)
            tune_scores = model.predict_proba(np.ascontiguousarray(x_tune[:, positions]))[:, 1]
            all_eval_scores = model.predict_proba(np.ascontiguousarray(x_all_eval[:, positions]))[:, 1]
            eval_scores = all_eval_scores[official_mask]
            candidate_result = {
                "feature_names": names,
                "tuning": scores_report(y_tune, tune_scores),
                "evaluation": scores_report(y_eval, eval_scores),
                "evaluation_all_2024": scores_report(y_all_eval, all_eval_scores),
                "same_2024_alert_count": same_alert_count(y_eval, eval_scores, baseline_alerts),
                "operating_points": {},
                "model_iterations": int(model.n_iter_) if hasattr(model, "n_iter_") else model.n_estimators,
                "algorithm": args.algorithm,
                "configuration": configuration,
                "fit_elapsed_seconds": time.perf_counter() - fit_started,
                "evaluation_observed_input_conflicts": observed_vector_conflicts(x_eval[:, positions], y_eval, types),
                "evaluation_all_2024_observed_input_conflicts": observed_vector_conflicts(x_all_eval[:, positions], y_all_eval, all_types),
            }
            for rate in ALERT_RATES:
                from experiment_card_retraining import threshold_for_rate
                threshold = threshold_for_rate(tune_scores, rate)
                candidate_result["operating_points"][str(rate)] = {
                    "threshold": threshold,
                    "tuning": metrics_with_intervals(y_tune, tune_scores, threshold),
                    "evaluation": metrics_with_intervals(y_eval, eval_scores, threshold),
                    "evaluation_all_2024": metrics_with_intervals(y_all_eval, all_eval_scores, threshold),
                    "evaluation_slices": slices(y_eval, eval_scores, threshold, types, quarters, amount_logs),
                    "history_coverage": {
                        name: metrics_with_intervals(y_eval[mask], eval_scores[mask], threshold)
                        for name, mask in coverage_groups.items() if np.any(mask)
                    },
                    "matched_amount": matched_amount_diagnostic(y_eval, eval_scores, official_amount_keys, threshold),
                    "evaluation_all_2024_slices": slices(y_all_eval, all_eval_scores, threshold, all_types, all_quarters, x_all_eval[:, CONTEXT_NAMES.index("통합승인금액_log")]),
                }
            candidate_result["development_selected_alert_rate"] = select_development_operating_point(candidate_result)
            selected_rate = candidate_result["development_selected_alert_rate"]
            if selected_rate is not None:
                selected_threshold = candidate_result["operating_points"][selected_rate]["threshold"]
                candidate_result["evaluation_subtype_cohorts"] = subtype_cohorts(
                    x_eval[:, positions], y_eval, eval_scores, selected_threshold, types, names, mappings
                )
                candidate_result["evaluation_all_2024_subtype_cohorts"] = subtype_cohorts(
                    x_all_eval[:, positions], y_all_eval, all_eval_scores, selected_threshold, all_types, names, mappings
                )
            experiment_name = f"{variant}__{config}"
            if args.history_order == "hour" and variant != "raw_only":
                experiment_name = experiment_name.replace("prior_day_history", "prior_hour_history")
            if args.algorithm == "extra_trees":
                experiment_name += "__extra_trees"
            if args.positive_type_balancing:
                experiment_name += "__type_balanced"
            candidate_path = args.candidate_dir / f"{experiment_name}.skops"
            sio.dump({
                "model": model, "mappings": mappings, "feature_names": names,
                "threshold_options": {
                    rate: point["threshold"] for rate, point in candidate_result["operating_points"].items()
                }, "release_ready": False,
            }, candidate_path)
            report["candidates"][experiment_name] = {
                "artifact_path": str(candidate_path.relative_to(ROOT)), **candidate_result,
            }
            report["elapsed_seconds"] = time.perf_counter() - start
            report["development_recommendation"] = max(
                report["candidates"], key=lambda name: report["candidates"][name]["tuning"]["average_precision"]
            )
            args.report.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
            print(json.dumps({
                "candidate": experiment_name,
                "tuning_ap": candidate_result["tuning"]["average_precision"],
                "evaluation_ap": candidate_result["evaluation"]["average_precision"],
                "development_selected_alert_rate": candidate_result["development_selected_alert_rate"],
                "elapsed_seconds": report["elapsed_seconds"],
            }), flush=True)


if __name__ == "__main__":
    main()
