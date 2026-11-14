"""Fit declared feature removals on one past fold; no runtime promotion."""
from __future__ import annotations

import argparse
import json
import time

import numpy as np
import skops.io as sio
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import average_precision_score
from threadpoolctl import threadpool_limits

import experiment_bank_mechanism_heads as experiment
from select_bank_mechanism_policy import REPORT as SELECTION, array_digest, verify_report

PLAN = experiment.base.ROOT / "reports" / "bank_mechanism_ablation_protocol.json"


def ablation_indices(plan, names):
    variants = {}
    for variant, removal in plan["variants"].items():
        if variant == "past_context_removed":
            removed = set(names[6:66])
        else:
            if not isinstance(removal, list) or len(set(removal)) != len(removal) or not set(removal) <= set(names):
                raise ValueError("Invalid ablation feature list")
            removed = set(removal)
        indices = [index for index, name in enumerate(names) if name not in removed]
        if not indices or not set(experiment.base.CATEGORICAL_INDICES) <= set(indices):
            raise ValueError("Ablation must retain reviewed category fields")
        variants[variant] = indices
    return variants


def diagnostic_policy(y, scores, budget):
    try:
        return {"feasible": True, **experiment.base.f1_threshold(y, scores, budget)}
    except ValueError as error:
        if str(error) != "No threshold meets the alert-rate cap":
            raise
        return {"feasible": False, "threshold": None, "max_alert_rate": budget,
                "reason": "No observed score threshold satisfies budget; disabled diagnostic only"}


def run(fold_id):
    started = time.monotonic()
    protocol = json.loads(experiment.PROTOCOL.read_text(encoding="utf-8"))
    plan = json.loads(PLAN.read_text(encoding="utf-8"))
    selection = json.loads(SELECTION.read_text(encoding="utf-8"))
    if plan["parent_protocol_sha256"] != experiment.digest(experiment.PROTOCOL) or selection.get("stage") != "pooled_selection_completed":
        raise ValueError("Ablation requires completed verified past OOF selection")
    if selection["protocol_sha256"] != plan["parent_protocol_sha256"]:
        raise ValueError("Ablation selection protocol mismatch")
    configuration = max((1, 2), key=lambda value: (selection["configurations"][str(value)]["head_average_precision"]["general"], -value))
    fold = next((item for item in protocol["selection_folds"] if item["id"] == fold_id), None)
    if fold is None or fold_id not in plan["folds"]:
        raise ValueError("Undeclared ablation fold")
    meta = experiment.window.prepare(True)
    xf, yf, tf, xd, yd, td, _, population = experiment.prepare_fold(fold, meta)
    baseline_path = experiment.base.ROOT / "reports" / f"bank_mechanism_{fold_id}_config{configuration}.json"
    baseline = json.loads(baseline_path.read_text(encoding="utf-8"))
    verify_report(baseline, fold, configuration, protocol, meta["provenance"])
    if baseline["signature"]["population"] != population or baseline["signature"]["fold_feature_sha256"] != array_digest(xf, xd):
        raise ValueError("Ablation and baseline populations differ")
    baseline_entry = baseline["models"]["general"]
    baseline_score_path = experiment.base.ROOT / baseline_entry["score_path"]
    if experiment.digest(baseline_score_path) != baseline_entry["score_sha256"]:
        raise ValueError("Ablation baseline score fingerprint mismatch")
    baseline_scores = np.load(baseline_score_path)
    baseline_metrics = experiment.evaluate(yd, td, baseline_scores >= baseline_entry["f1_diagnostic_policy"]["threshold"])
    baseline_ap = float(average_precision_score(yd, baseline_scores))
    if baseline_metrics != baseline["development_diagnostics"]["general"] or baseline_ap != baseline_entry["development_average_precision"]:
        raise ValueError("Ablation baseline metrics differ from saved predictions")
    variants = ablation_indices(plan, experiment.FEATURE_NAMES)
    params = baseline["signature"]["parameters"]
    signature = {"protocol_sha256": experiment.digest(experiment.PROTOCOL), "ablation_plan_sha256": experiment.digest(PLAN),
                 "selection_report_sha256": experiment.digest(SELECTION), "code_sha256": experiment.digest(__file__),
                 "baseline_signature": baseline["signature"], "baseline_artifact_sha256": baseline["models"]["general"]["artifact_sha256"],
                 "variants": variants}
    report_path = experiment.base.ROOT / "reports" / f"bank_mechanism_ablation_{fold_id}.json"
    output = experiment.base.ROOT / "models" / "bank_window_candidates" / "mechanism_ablations" / fold_id
    scores_dir = experiment.base.DATA / ".bank-mechanism-ablation-cache" / fold_id
    output.mkdir(parents=True, exist_ok=True); scores_dir.mkdir(parents=True, exist_ok=True)
    if report_path.exists():
        report = json.loads(report_path.read_text(encoding="utf-8")); experiment.verify_resume(signature, report)
    else:
        report = {"stage": "prepared", "signature": signature, "configuration": configuration, "fold": fold,
                  "fit_rows": len(yf), "development_rows": len(yd), "sample_rate": 1.0, "variants": {},
                  "baseline_average_precision": baseline_ap,
                  "baseline_f1_diagnostic": baseline_metrics,
                  "operational_release_ready": False, "runtime_model_changed": False, "limits": plan["limits"]}
        experiment.write_json(report_path, report)
    budget = protocol["selection_rule"]["maximum_pooled_alert_rate"]
    for name, indices in variants.items():
        entry = report["variants"].get(name, {})
        fields = [experiment.FEATURE_NAMES[index] for index in indices]
        path = output / f"{name}.skops"; score_path = scores_dir / f"{name}.npy"
        if "artifact_sha256" not in entry:
            print(json.dumps({"stage": "ablation_fit_started", "fold": fold_id, "variant": name, "features": len(indices), "rows": len(yf)}), flush=True)
            fit_started = time.monotonic()
            model = HistGradientBoostingClassifier(**params, categorical_features=[indices.index(index) for index in experiment.base.CATEGORICAL_INDICES])
            model.fit(xf[:, indices], yf)
            artifact = {"model": model, "feature_names": fields, "threshold": None, "fold": fold,
                        "mappings": population["raw_category_mappings"], "variant": name}
            temporary = path.with_suffix(".tmp.skops"); sio.dump(artifact, temporary); temporary.replace(path)
            entry = {"artifact_path": path.relative_to(experiment.base.ROOT).as_posix(), "artifact_sha256": experiment.digest(path),
                     "fit_seconds": round(time.monotonic() - fit_started, 3), "features": fields, "iterations": int(model.n_iter_)}
            report["variants"][name] = entry; report["stage"] = "fitting_or_scoring"; experiment.write_json(report_path, report)
        artifact = experiment.load_verified(path, entry["artifact_sha256"], fields, None)
        if artifact["mappings"] != population["raw_category_mappings"] or artifact["fold"] != fold or artifact["variant"] != name:
            raise ValueError("Ablation artifact preprocessing mismatch")
        if "score_sha256" in entry:
            if experiment.digest(score_path) != entry["score_sha256"]:
                raise ValueError("Ablation score fingerprint mismatch")
            scores = np.load(score_path)
        else:
            scores = artifact["model"].predict_proba(xd[:, indices])[:, 1]
            experiment.save_scores(score_path, scores)
            entry.update(score_path=score_path.relative_to(experiment.base.ROOT).as_posix(), score_sha256=experiment.digest(score_path))
        if scores.shape != (len(yd),) or not np.isfinite(scores).all() or not ((scores >= 0) & (scores <= 1)).all():
            raise ValueError("Invalid ablation predictions")
        policy = diagnostic_policy(yd, scores, budget)
        alerts = np.zeros(len(yd), dtype=bool) if policy["threshold"] is None else scores >= policy["threshold"]
        entry.update(development_average_precision=float(average_precision_score(yd, scores)),
                     f1_diagnostic_policy=policy, f1_diagnostic=experiment.evaluate(yd, td, alerts))
        experiment.write_json(report_path, report)
        print(json.dumps({"stage": "ablation_completed", "fold": fold_id, "variant": name,
                          "ap": entry["development_average_precision"], "precision": entry["f1_diagnostic"]["precision"],
                          "recall": entry["f1_diagnostic"]["recall"]}), flush=True)
    report["stage"] = "completed_one_ablation_fold"; report["last_run_seconds"] = round(time.monotonic() - started, 3)
    experiment.write_json(report_path, report)
    print(json.dumps({"stage": report["stage"], "fold": fold_id, "report": str(report_path), "seconds": report["last_run_seconds"]}), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(); parser.add_argument("--fold", required=True)
    args = parser.parse_args()
    with threadpool_limits(limits=8):
        run(args.fold)
