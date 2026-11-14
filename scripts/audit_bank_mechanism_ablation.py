"""Replay four past-fold feature removals and report dependency diagnostics."""
from __future__ import annotations

import gc
import json
import time
from datetime import datetime, timezone

import numpy as np
from sklearn.metrics import average_precision_score
from threadpoolctl import threadpool_limits

import experiment_bank_mechanism_ablation as ablation
import experiment_bank_mechanism_heads as experiment
from audit_model_readiness import assess
from select_bank_mechanism_policy import array_digest, verify_report

REPORT = experiment.base.ROOT / "reports" / "bank_mechanism_ablation_audit.json"


def main():
    started = time.monotonic()
    plan = json.loads(ablation.PLAN.read_text(encoding="utf-8"))
    protocol = json.loads(experiment.PROTOCOL.read_text(encoding="utf-8"))
    selection = json.loads(ablation.SELECTION.read_text(encoding="utf-8"))
    configuration = max((1, 2), key=lambda value: (selection["configurations"][str(value)]["head_average_precision"]["general"], -value))
    variants = ablation.ablation_indices(plan, experiment.FEATURE_NAMES)
    records = {}
    for fold in protocol["selection_folds"]:
        path = experiment.base.ROOT / "reports" / f"bank_mechanism_ablation_{fold['id']}.json"
        record = json.loads(path.read_text(encoding="utf-8"))
        if record.get("stage") != "completed_one_ablation_fold" or set(record["variants"]) != set(variants):
            raise ValueError("All four ablation folds must complete before pooled diagnosis")
        records[fold["id"]] = record
    meta = experiment.window.prepare(True)
    labels, types, amounts, sender_history, recipient_history, offsets = [], [], [], [], [], {}
    scores = {name: [] for name in ("baseline", *variants)}
    evidence = []; fold_results = {}; offset = 0
    for fold in protocol["selection_folds"]:
        xf, yf, tf, xd, yd, td, money, population = experiment.prepare_fold(fold, meta)
        record = records[fold["id"]]; signature = record["signature"]
        baseline_path = experiment.base.ROOT / "reports" / f"bank_mechanism_{fold['id']}_config{configuration}.json"
        baseline = json.loads(baseline_path.read_text(encoding="utf-8"))
        verify_report(baseline, fold, configuration, protocol, meta["provenance"])
        if (signature["baseline_signature"] != baseline["signature"] or baseline["signature"]["population"] != population
                or baseline["signature"]["fold_feature_sha256"] != array_digest(xf, xd)
                or baseline["signature"]["fold_target_sha256"] != array_digest(yf, yd, tf, td)
                or signature["ablation_plan_sha256"] != experiment.digest(ablation.PLAN)
                or signature["selection_report_sha256"] != experiment.digest(ablation.SELECTION)
                or signature["code_sha256"] != experiment.digest(ablation.__file__)
                or signature["variants"] != variants or record["configuration"] != configuration
                or record.get("operational_release_ready") is not False or record.get("runtime_model_changed") is not False):
            raise ValueError("Ablation source, code or policy provenance mismatch")
        baseline_entry = baseline["models"]["general"]
        path = experiment.base.ROOT / baseline_entry["score_path"]
        if experiment.digest(path) != baseline_entry["score_sha256"]:
            raise ValueError("Ablation baseline score hash mismatch")
        scores["baseline"].append(np.load(path))
        fold_results[fold["id"]] = {"baseline_ap": record["baseline_average_precision"], "variants": {}}
        for name, indices in variants.items():
            entry = record["variants"][name]
            fields = [experiment.FEATURE_NAMES[index] for index in indices]
            artifact_path = experiment.base.ROOT / "models" / "bank_window_candidates" / "mechanism_ablations" / fold["id"] / f"{name}.skops"
            score_path = experiment.base.DATA / ".bank-mechanism-ablation-cache" / fold["id"] / f"{name}.npy"
            if entry["artifact_path"] != artifact_path.relative_to(experiment.base.ROOT).as_posix() or entry["score_path"] != score_path.relative_to(experiment.base.ROOT).as_posix():
                raise ValueError("Unexpected ablation artifact path")
            artifact = experiment.load_verified(artifact_path, entry["artifact_sha256"], fields, None)
            if artifact["mappings"] != population["raw_category_mappings"] or artifact["fold"] != fold or artifact["variant"] != name:
                raise ValueError("Ablation estimator input contract mismatch")
            params = artifact["model"].get_params()
            if (any(params[key] != value for key, value in baseline["signature"]["parameters"].items())
                    or list(params["categorical_features"]) != [indices.index(index) for index in experiment.base.CATEGORICAL_INDICES]
                    or artifact["model"].n_iter_ != params["max_iter"]):
                raise ValueError("Ablation estimator settings mismatch")
            if experiment.digest(score_path) != entry["score_sha256"]:
                raise ValueError("Ablation score fingerprint mismatch")
            saved = np.load(score_path); actual = artifact["model"].predict_proba(xd[:, indices])[:, 1]
            if saved.shape != (len(yd),) or not np.array_equal(saved, actual):
                raise ValueError("Ablation serialized prediction mismatch")
            threshold = entry["f1_diagnostic_policy"]["threshold"]
            flag = np.zeros(len(yd), dtype=bool) if threshold is None else saved >= threshold
            metrics = experiment.evaluate(yd, td, flag)
            ap = float(average_precision_score(yd, saved))
            if metrics != entry["f1_diagnostic"] or ap != entry["development_average_precision"]:
                raise ValueError("Ablation reported metrics differ from predictions")
            scores[name].append(saved)
            fold_results[fold["id"]]["variants"][name] = {"average_precision": ap, "average_precision_delta": ap - record["baseline_average_precision"],
                                                         "f1_diagnostic": metrics}
            evidence.append({"fold": fold["id"], "variant": name, "artifact_sha256": entry["artifact_sha256"],
                             "score_sha256": entry["score_sha256"], "rows": len(saved), "exact_predictions_match": True})
        offsets[fold["id"]] = (offset, offset + len(yd)); offset += len(yd)
        labels.append(yd.copy()); types.append(td.copy()); amounts.append(money.copy())
        sender_history.append(xd[:, experiment.FEATURE_NAMES.index("sender_all_count_log")] > 0)
        recipient_history.append(xd[:, experiment.FEATURE_NAMES.index("recipient_all_count_log")] > 0)
        print(json.dumps({"stage": "verified_ablation_fold", "fold": fold["id"], "models": 3, "rows": len(yd)}), flush=True)
        del xf, yf, tf, xd, yd, td, artifact
        gc.collect()
    y, kind, money = np.concatenate(labels), np.concatenate(types), np.concatenate(amounts)
    history, pairs = np.concatenate(sender_history), np.concatenate(recipient_history)
    masks = {"amount_below_2m": money < 2_000_000, "amount_2m_to_10m": (money >= 2_000_000) & (money < 10_000_000),
             "amount_at_least_10m": money >= 10_000_000, "sender_history": history, "no_sender_history": ~history,
             "existing_sender_recipient_pair": pairs, "new_sender_recipient_pair": ~pairs}
    pooled = {}
    for name, parts in scores.items():
        values = np.concatenate(parts)
        policy = experiment.precision_policy(y, values, protocol["selection_rule"]["research_targets"]["precision"],
                                             protocol["selection_rule"]["maximum_pooled_alert_rate"])
        flag = np.zeros(len(y), dtype=bool) if policy["threshold"] is None else values >= policy["threshold"]
        metrics = experiment.evaluate(y, kind, flag)
        pooled[name] = {"average_precision": float(average_precision_score(y, values)), "precision_constrained_diagnostic_policy": policy,
                        "precision_constrained_diagnostic": metrics, "target_check": assess(metrics, metrics["subtypes"]),
                        "cohorts": {group: experiment.evaluate(y[mask], kind[mask], flag[mask]) for group, mask in masks.items() if mask.any()},
                        "folds": {fold: experiment.evaluate(y[start:end], kind[start:end], flag[start:end]) for fold, (start, end) in offsets.items()}}
    report = {"stage": "ablation_replay_completed", "protocol_sha256": experiment.digest(experiment.PROTOCOL),
              "ablation_plan_sha256": experiment.digest(ablation.PLAN), "selection_report_sha256": experiment.digest(ablation.SELECTION),
              "audit_code_sha256": experiment.digest(__file__), "configuration": configuration, "models_verified": len(evidence),
              "artifact_evidence": evidence, "pooled_rows": len(y), "pooled_positives": int(y.sum()),
              "constant_no_alert_accuracy": float(np.mean(y == 0)), "fold_results": fold_results, "pooled_diagnostics": pooled,
              "operational_release_ready": False, "runtime_model_changed": False, "limits": plan["limits"],
              "seconds": round(time.monotonic() - started, 3), "recorded_at": datetime.now(timezone.utc).isoformat(timespec="seconds")}
    experiment.write_json(REPORT, report)
    print(json.dumps({"stage": report["stage"], "configuration": configuration, "rows": len(y),
                      "pooled_ap": {name: value["average_precision"] for name, value in pooled.items()},
                      "report": str(REPORT), "seconds": report["seconds"]}), flush=True)


if __name__ == "__main__":
    with threadpool_limits(limits=8):
        main()
