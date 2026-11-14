"""Package the measured strict specialist without refitting or threshold tuning."""
from __future__ import annotations

import hashlib
import json
import shutil
from datetime import datetime, timezone

from release_assets import ROOT, verify_window_report


def hybrid_version(general_sha, specialist_sha):
    return "bank-window-hybrid-" + hashlib.sha256(f"{general_sha}:{specialist_sha}".encode("ascii")).hexdigest()[:12]


def main():
    general = verify_window_report()
    specialist = json.loads((ROOT / "reports" / "bank_concurrent_specialist_strict_experiment.json").read_text(encoding="utf-8"))
    source = ROOT / specialist["artifact_path"]
    digest = hashlib.sha256(source.read_bytes()).hexdigest()
    if digest != specialist["artifact_sha256"] or specialist["general_model_version"] != general["model_version"] or not specialist["strict"]:
        raise ValueError("Measured hybrid component provenance mismatch")
    destination = ROOT / "models" / "bank_concurrent_specialist.skops"
    shutil.copyfile(source, destination)
    selected = next(item for item in specialist["candidates"] if item["name"] == specialist["selected"])
    report = {"model_version": hybrid_version(general["artifact_sha256"], digest), "general_model_version": general["model_version"],
              "general_artifact_sha256": general["artifact_sha256"], "specialist_artifact_sha256": digest,
              "specialist_model_version": f"bank-concurrent-{digest[:12]}", "feature_schema_version": "bank-closed-window-v1",
              "specialist_feature_names": selected["feature_names"], "general_threshold": general["threshold_policy"]["threshold"],
              "specialist_threshold": specialist["threshold_policy"]["threshold"], "decision_policy": "general_or_concurrent_specialist_v1",
              "fit_rows_each_component": specialist["fit_rows"], "evaluation": {"all_2024": specialist["evaluation"]["union_all_2024"],
                  "anomaly_type": specialist["evaluation"]["union_all_2024"]["subtypes"], "concurrent_specialist": specialist["evaluation"]["type4_head_all_2024"],
                  "added_true_alerts": specialist["evaluation"]["added_true_alerts"], "added_false_alerts": specialist["evaluation"]["added_false_alerts"]},
              "observation_policy": general["observation_policy"], "selection": specialist["selection"], "source_manifest": specialist["source_manifest"],
              "score_interpretation": "Two independent uncalibrated scores and thresholds; the OR alert is not a combined fraud probability.",
              "release_ready": False, "deployment_enabled_by_default": False, "evaluation_limit": specialist["evaluation_limit"],
              "recorded_at": datetime.now(timezone.utc).isoformat(timespec="seconds")}
    (ROOT / "reports" / "bank_closed_window_hybrid.json").write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps({"model_version": report["model_version"], "copied_without_refit": True, "evaluation": report["evaluation"]["all_2024"]}), flush=True)


if __name__ == "__main__": main()
