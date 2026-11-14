"""Copy the verified existing candidate and its inference contract; never fit."""
import hashlib
import json
import shutil
from xgb_window_preview import ROOT, NAMES

def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()

if __name__ == "__main__":
    read = lambda name: json.loads((ROOT / name).read_text(encoding="utf-8"))
    fit = read("reports/bank_recent_inflow_142-full_past_fit_fit.json")
    protocol = read("reports/bank_recent_inflow_protocol.json")
    selection = read("reports/bank_recent_inflow_selection.json")
    evaluation = read("reports/bank_recent_inflow_evaluation.json")
    source = ROOT / fit["artifact_path"]
    if digest(source) != fit["artifact_sha256"] or selection["selected_model"] != "142" or list(NAMES) != protocol["feature_names"][:142]:
        raise ValueError("Frozen candidate identity mismatch")
    target = ROOT / "models/bank_closed_window_xgb_preview.ubj"
    shutil.copy2(source, target)
    report = {"model_version": "bank-window-xgb-preview-" + fit["artifact_sha256"][:12], "algorithm": "XGBoost", "release_ready": False,
              "artifact_sha256": digest(target), "feature_names": list(NAMES), "source_mappings": read("data/.bank-context-cache/mappings.json"),
              "category_vocabulary": protocol["preprocessors"]["full_past_fit"], "threshold_policy": {"threshold": selection["candidates"]["142"]["search"]["threshold"]},
              "fit_rows": fit["fit_rows"], "fit_positives": fit["fit_positives"], "rounds": fit["completed_rounds"],
              "evaluation": {"development": evaluation["results"]["142"]["frozen"]},
              "scope": "Frozen 2022 development synthetic-label candidate; local incomplete-history preview, not production validation",
              "source_artifact_path": fit["artifact_path"], "source_selection_sha256": digest(ROOT / "reports/bank_recent_inflow_selection.json")}
    (ROOT / "reports/bank_closed_window_xgb_preview.json").write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"copied_existing_model": True, "new_fits": 0, "evaluation_keys": list(report["evaluation"]["development"])}))
