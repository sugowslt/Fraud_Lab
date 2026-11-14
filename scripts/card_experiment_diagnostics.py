"""Aggregate-only card diagnostics; identifiers and source amounts stay local."""

import math
from collections import defaultdict
from decimal import Decimal, InvalidOperation

import numpy as np
from sklearn.metrics import average_precision_score, roc_auc_score

from experiment_card_retraining import operating_metrics


def wilson_interval(successes: int, trials: int) -> list[float] | None:
    if not 0 <= successes <= trials:
        raise ValueError("Invalid binomial counts")
    if trials == 0:
        return None
    z = 1.959963984540054
    rate = successes / trials
    scale = 1 + z * z / trials
    center = (rate + z * z / (2 * trials)) / scale
    margin = z * math.sqrt(rate * (1 - rate) / trials + z * z / (4 * trials * trials)) / scale
    return [max(0.0, center - margin), min(1.0, center + margin)]


def metrics_with_intervals(labels, scores, threshold: float) -> dict:
    labels, scores = np.asarray(labels), np.asarray(scores)
    metrics = operating_metrics(labels, scores, threshold)
    counts = metrics["confusion"]
    metrics["precision_wilson_95"] = wilson_interval(counts["tp"], metrics["alerts"])
    metrics["recall_wilson_95"] = wilson_interval(counts["tp"], metrics["positives"])
    metrics["false_alert_rate_among_normal"] = (
        counts["fp"] / (counts["fp"] + counts["tn"])
        if counts["fp"] + counts["tn"] else None
    )
    return metrics


def matched_amount_diagnostic(labels, scores, amounts: list[str], threshold: float) -> dict:
    """Evaluate ranking across opposite labels sharing an exact source amount.

    Pair concordance is a ranking diagnostic, not a causal intervention. Source
    amounts are grouping keys only and are never written to the report.
    """
    if len(labels) != len(scores) or len(labels) != len(amounts):
        raise ValueError("Matched-amount arrays have different lengths")
    groups = defaultdict(list)
    for index, value in enumerate(amounts):
        try:
            amount = Decimal(str(value))
        except InvalidOperation:
            continue
        if amount.is_finite() and amount >= 0:
            groups[amount].append(index)
    mixed_indices, pairs, concordant = [], 0, 0.0
    mixed_groups = 0
    for indices in groups.values():
        group_labels = np.asarray(labels)[indices]
        positives = int(np.count_nonzero(group_labels == 1))
        negatives = len(indices) - positives
        if positives and negatives:
            pair_count = positives * negatives
            concordant += float(roc_auc_score(group_labels, np.asarray(scores)[indices])) * pair_count
            pairs += pair_count
            mixed_groups += 1
            mixed_indices.extend(indices)
    return {
        "mixed_amount_groups": mixed_groups,
        "opposite_label_pairs": pairs,
        "pair_concordance_with_ties_half": concordant / pairs if pairs else None,
        "metrics": metrics_with_intervals(
            np.asarray(labels)[mixed_indices], np.asarray(scores)[mixed_indices], threshold
        ) if mixed_indices else None,
        "interpretation": "Opposite labels at identical amounts; ranking evidence, not an explanation of a particular transaction.",
    }


def observed_vector_conflicts(features: np.ndarray, labels, anomaly_types: list[str]) -> dict:
    """Count opposite labels at identical model inputs, without publishing inputs.

    The empirical minimum error counts the smaller class at each mixed vector.
    It is not a bound on future data, and it does not identify fraud causes.
    """
    x = np.asarray(features, dtype=np.float32)
    labels = np.asarray(labels)
    if x.ndim != 2 or len(x) != len(labels) or len(x) != len(anomaly_types):
        raise ValueError("Input conflict arrays have incompatible shapes")
    if not np.all((labels == 0) | (labels == 1)):
        raise ValueError("Input conflicts require binary labels")
    normalized = np.ascontiguousarray(np.nan_to_num(x, nan=-np.finfo(np.float32).max))
    row_codes = normalized.view(np.dtype((np.void, normalized.dtype.itemsize * normalized.shape[1]))).reshape(-1)
    _, inverse = np.unique(row_codes, return_inverse=True)
    group_count = int(inverse.max()) + 1 if len(inverse) else 0
    normal_counts = np.bincount(inverse[labels == 0], minlength=group_count)
    positive_counts = np.bincount(inverse[labels == 1], minlength=group_count)
    mixed = (normal_counts > 0) & (positive_counts > 0)
    type_counts = defaultdict(int)
    for index in np.flatnonzero(labels == 1):
        if mixed[inverse[index]]:
            type_counts[anomaly_types[index]] += 1
    return {
        "rows": len(labels), "distinct_vectors": group_count,
        "mixed_label_vectors": int(np.count_nonzero(mixed)),
        "normal_rows_at_mixed_vectors": int(normal_counts[mixed].sum()),
        "positive_rows_at_mixed_vectors": int(positive_counts[mixed].sum()),
        "positive_types_at_mixed_vectors": dict(sorted(type_counts.items())),
        "empirical_minimum_binary_errors_for_this_input_set": int(np.minimum(normal_counts, positive_counts).sum()),
        "interpretation": "Identical observed vectors carry opposite labels in this evaluated sample; extra context is required to distinguish those rows. No population or causal claim.",
    }


def subtype_cohorts(features, labels, scores, threshold: float, anomaly_types, feature_names, mappings) -> dict:
    """Describe subtype scores and observable cohorts; never infer fraud causes."""
    x, labels, scores = np.asarray(features), np.asarray(labels), np.asarray(scores)
    types = np.asarray(anomaly_types)
    normal = labels == 0
    result = {}
    numeric_fields = ("통합승인금액_log", "카드이용한도금액_log", "한도대비승인금액", "승인시간대", "카드_과거거래건수_log", "가맹점_과거승인누적금액_log")
    category_fields = ("국내해외여부", "승인발생경로코드", "인터넷판매여부", "가맹점상태코드", "일시불할부구분코드")
    for kind in sorted(set(types[labels == 1])):
        positive = (labels == 1) & (types == kind)
        selected = normal | positive
        group = {
            "positives": int(np.count_nonzero(positive)),
            "detected_at_global_development_threshold": int(np.count_nonzero(scores[positive] >= threshold)),
            "score_quantiles_p10_p50_p90_p99": np.quantile(scores[positive], [0.1, 0.5, 0.9, 0.99]).tolist(),
            "type_vs_normal_average_precision": float(average_precision_score(labels[selected], scores[selected])),
            "type_vs_normal_roc_auc": float(roc_auc_score(labels[selected], scores[selected])),
            "type_vs_normal_prevalence": float(np.mean(labels[selected])),
            "numeric_cohorts": {}, "category_cohorts": {},
        }
        for field in numeric_fields:
            if field not in feature_names:
                continue
            position = feature_names.index(field)
            group["numeric_cohorts"][field] = {}
            for name, mask in (("normal", normal), ("subtype", positive)):
                values = x[mask, position]
                available = values[np.isfinite(values)]
                group["numeric_cohorts"][field][name] = {
                    "missing": int(len(values) - len(available)),
                    "q10_q50_q90_in_model_units": np.quantile(available, [0.1, 0.5, 0.9]).tolist() if len(available) else None,
                }
        for field in category_fields:
            if field not in feature_names:
                continue
            inverse_map = {float(value): key for key, value in mappings[field].items()}
            position = feature_names.index(field)
            group["category_cohorts"][field] = {}
            for name, mask in (("normal", normal), ("subtype", positive)):
                counts = defaultdict(int)
                for value in x[mask, position]:
                    counts[inverse_map.get(float(value), "(missing_or_unseen)")] += 1
                group["category_cohorts"][field][name] = dict(sorted(counts.items()))
        result[kind] = group
    return {
        "subtypes": result,
        "interpretation": "Retrospective subtype-vs-normal ranking and input distribution diagnostics. Other anomalous types are excluded from each ranking comparison. These associations do not explain a particular fraud event.",
    }
