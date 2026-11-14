"""Lock development choices, then fit every labeled past row through 2023Q4."""

from __future__ import annotations

import hashlib
import json
import time
from datetime import datetime, timezone

import numpy as np
import skops.io as sio
from sklearn.ensemble import HistGradientBoostingClassifier
from xgboost import XGBClassifier

import train_bank_contextual as v1
import train_bank_graph as graph
from bank_context_v2 import FEATURE_NAMES
from experiment_bank_graph_algorithms import CONFIGS, REPORT as EXPERIMENT_REPORT
from model_artifact import TRUSTED_TYPES
from model_score_explanation import make_normal_reference


REPORT = v1.ROOT / "reports" / "bank_contextual_v2_full_past.json"


def main():
    meta = json.loads((graph.CACHE / "complete.json").read_text(encoding="utf-8"))
    if (meta["source_manifest"] != v1.source_fingerprint(v1.files()) or
            meta["feature_code_fingerprint"] != graph.feature_code_fingerprint()):
        raise ValueError("Full-past refit cache provenance mismatch")
    original = json.loads(graph.REPORT_PATH.read_text(encoding="utf-8"))
    experiments = json.loads(EXPERIMENT_REPORT.read_text(encoding="utf-8"))["experiments"]
    if {item["candidate"] for item in experiments} != set(range(len(CONFIGS))):
        raise ValueError("Complete every development comparison before final refit")
    old = original["candidate_experiments"][original["selected_candidate"]]
    choices = [{"origin": "initial_pooled_candidate", "algorithm": "hgb", "params": old["params"],
                "development_ap": old["development_ap"], "threshold_policy": original["threshold_policy"]}]
    choices.extend({**item, "origin": "expanded_algorithm_comparison"} for item in experiments)
    selected = max(choices, key=lambda item: item["development_ap"])
    policy = selected["threshold_policy"]
    x_fit = np.load(graph.CACHE / "x_fit.npy", mmap_mode="r")
    x_dev = np.load(graph.CACHE / "x_tune.npy", mmap_mode="r")
    y_fit = np.load(graph.CACHE / "y_fit.npy", mmap_mode="r")
    y_dev = np.load(graph.CACHE / "y_tune.npy", mmap_mode="r")
    rows = len(y_fit) + len(y_dev)
    combined_x = np.lib.format.open_memmap(graph.CACHE / "x_full_past.npy", mode="w+", dtype=np.float32,
                                           shape=(rows, len(FEATURE_NAMES)))
    combined_y = np.lib.format.open_memmap(graph.CACHE / "y_full_past.npy", mode="w+", dtype=np.uint8, shape=(rows,))
    for destination, before, after in ((combined_x, x_fit, x_dev), (combined_y, y_fit, y_dev)):
        destination[:len(before)] = before
        destination[len(before):] = after
        destination.flush()
    started = time.monotonic()
    if selected["algorithm"] == "hgb":
        model = HistGradientBoostingClassifier(categorical_features=list(v1.CATEGORICAL_INDICES),
                                               early_stopping=False, random_state=42, **selected["params"])
    else:
        kinds = ["c" if i in v1.CATEGORICAL_INDICES else "q" for i in range(len(FEATURE_NAMES))]
        model = XGBClassifier(tree_method="hist", device="cpu", n_jobs=8, max_bin=256,
                              enable_categorical=True, feature_types=kinds, random_state=42,
                              objective="binary:logistic", eval_metric="aucpr", **selected["params"])
    model.fit(combined_x, combined_y)
    reference = make_normal_reference(combined_x, combined_y, FEATURE_NAMES,
                                      categorical_indices=v1.CATEGORICAL_INDICES)
    threshold = policy["threshold"]
    artifact = {"model": model, "mappings": json.loads((v1.CACHE / "mappings.json").read_text(encoding="utf-8")),
                "threshold": threshold, "feature_names": FEATURE_NAMES,
                "feature_schema_version": graph.SCHEMA_VERSION, "history_days": 90,
                "explanation_reference": reference}
    extension = "json" if selected["algorithm"] == "xgboost" else "skops"
    path = v1.ROOT / "models" / f"bank_contextual_v2_full_past.{extension}"
    if extension == "json":
        model.save_model(path)
    else:
        sio.dump(artifact, path)
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    x_val = np.load(graph.CACHE / "x_validation.npy", mmap_mode="r")
    y_val = np.load(graph.CACHE / "y_validation.npy", mmap_mode="r")
    types = np.load(graph.CACHE / "type_validation.npy", mmap_mode="r")
    quarters = np.load(v1.CACHE / "quarter_validation.npy", mmap_mode="r")
    amounts = v1.raw_validation_amounts(v1.CACHE / "stage.sqlite", y_val)
    baseline, baseline_threshold = v1.legacy_bank_scores(x_val)
    evaluation = v1.evaluate(model, x_dev, y_dev, x_val, y_val, types, quarters,
                             baseline, baseline_threshold, threshold, amounts)
    evaluation["former_development_after_refit"] = evaluation.pop("tuning")
    # This is now fit data, never independent evidence of the final model's quality.
    evaluation["calibration"]["former_development_after_refit"] = evaluation["calibration"].pop("tuning")
    report = {"model": type(model).__name__, "algorithm": selected["algorithm"],
              "model_version": f"bank-context-v2-full-past-{digest[:12]}", "artifact_sha256": digest,
              "artifact_filename": path.name, "artifact_format": "xgboost-json" if extension == "json" else "skops",
              "feature_schema_version": graph.SCHEMA_VERSION, "feature_names": FEATURE_NAMES,
              "mappings": artifact["mappings"], "history_days": 90, "explanation_reference": reference,
              "threshold_policy": {**policy, "selection_data": "2023Q4 before final refit; threshold frozen"},
              "model_selection": selected, "fit_rows": rows, "fit_positives": int(combined_y.sum()),
              "fit_sampling_rate": 1.0, "fit_policy": "Both partitions, every labeled row through 2023Q4; no 2024 labels fitted.",
              "source_manifest": meta["source_manifest"], "fit_seconds": round(time.monotonic() - started, 2),
              "input_support": graph.fit_source_support(v1.TUNE_END), "evaluation": evaluation,
              "threshold_transfer_warning": "Refitting changes score distribution; 2023Q4 metrics after refit are in-sample. The frozen development threshold is not retuned on 2024.",
              "deployment_enabled_by_default": False,
              "recorded_at": datetime.now(timezone.utc).isoformat(timespec="seconds")}
    REPORT.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps({"stage": "full_past_refit", "fit_rows": rows, "selected": selected,
                      "validation": evaluation["validation"], "version": report["model_version"]}), flush=True)


if __name__ == "__main__":
    main()
