import hashlib
import json
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from release_assets import verify_contextual_report, verify_graph_report, verify_window_report


class ContextualReleaseTest(unittest.TestCase):
    def test_closed_window_contract_rejects_stale_models_false_readiness_and_fabricated_metrics(self):
        from bank_window_features import FEATURE_NAMES
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            old = self.fixture(root)
            artifact = root / "models" / "bank_closed_window.skops"
            artifact.write_bytes(b"closed window fixture")
            digest = hashlib.sha256(artifact.read_bytes()).hexdigest()
            report = {"artifact_sha256": digest, "model_version": f"bank-window-{digest[:12]}",
                      "feature_schema_version": "bank-closed-window-v1", "feature_names": FEATURE_NAMES,
                      "release_ready": False, "threshold_policy": {"threshold": 0.5},
                      "evaluation": {"all_2024": old["evaluation"]["validation"], "official_validation": old["evaluation"]["validation"]}}
            target = root / "reports" / "bank_closed_window.json"
            target.write_text(json.dumps(report), encoding="utf-8")
            self.assertEqual(report["model_version"], verify_window_report(root)["model_version"])
            for change in ({"model_version": "stale"}, {"release_ready": True},
                           {"evaluation": {**report["evaluation"], "all_2024": {**report["evaluation"]["all_2024"], "recall": 1.0}}}):
                with self.subTest(change=change):
                    target.write_text(json.dumps({**report, **change}), encoding="utf-8")
                    with self.assertRaises(ValueError): verify_window_report(root)

    def fixture(self, root):
        (root / "models").mkdir()
        (root / "reports").mkdir()
        model = b"reviewed fixture"
        (root / "models" / "bank_contextual_v1.skops").write_bytes(model)
        digest = hashlib.sha256(model).hexdigest()
        report = {
            "artifact_sha256": digest, "model_version": f"bank-context-v1-{digest[:12]}",
            "feature_schema_version": "bank-context-v1", "threshold_policy": {"threshold": 0.5},
            "evaluation": {"validation": {
                "rows": 100, "positives": 10, "threshold": 0.5,
                "confusion": {"tn": 88, "fp": 2, "fn": 2, "tp": 8},
                "precision": 0.8, "recall": 0.8, "alert_rate": 0.1,
            }},
        }
        self.write(root, report)
        return report

    def write(self, root, report):
        (root / "reports" / "bank_contextual_v1.json").write_text(json.dumps(report), encoding="utf-8")

    def test_matched_model_and_arithmetic_pass(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            report = self.fixture(root)
            self.assertEqual(report, verify_contextual_report(root))

    def test_changed_artifact_is_rejected(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            self.fixture(root)
            (root / "models" / "bank_contextual_v1.skops").write_bytes(b"changed")
            with self.assertRaisesRegex(ValueError, "identity mismatch"):
                verify_contextual_report(root)

    def test_inconsistent_metrics_and_invalid_threshold_are_rejected(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            report = self.fixture(root)
            report["evaluation"]["validation"]["precision"] = 0.99
            self.write(root, report)
            with self.assertRaisesRegex(ValueError, "precision"):
                verify_contextual_report(root)
            report["threshold_policy"]["threshold"] = float("nan")
            self.write(root, report)
            with self.assertRaisesRegex(ValueError, "threshold"):
                verify_contextual_report(root)

    def test_graph_candidate_preserves_research_boundary_and_finite_reference(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            report = self.fixture(root)
            artifact = root / "models" / "bank_contextual_v2_candidate.skops"
            artifact.write_bytes(b"reviewed graph fixture")
            digest = hashlib.sha256(artifact.read_bytes()).hexdigest()
            report.update(artifact_sha256=digest, model_version=f"bank-context-v2-candidate-{digest[:12]}",
                          feature_schema_version="bank-context-v2-candidate", deployment_enabled_by_default=False,
                          feature_names=[f"feature_{i}" for i in range(66)])
            report["explanation_reference"] = {"feature_names": report["feature_names"], "values": [0.0] * 66, "normal_fit_rows": 90}
            target = root / "reports" / "bank_contextual_v2_candidate.json"
            target.write_text(json.dumps(report), encoding="utf-8")
            self.assertEqual(report, verify_graph_report(root))
            for field, replacement in [("deployment_enabled_by_default", True), ("explanation_reference", {**report["explanation_reference"], "values": [float("nan")] * 66})]:
                with self.subTest(field=field):
                    changed = {**report, field: replacement}
                    target.write_text(json.dumps(changed), encoding="utf-8")
                    with self.assertRaisesRegex(ValueError, "deployment contract"):
                        verify_graph_report(root)


if __name__ == "__main__":
    unittest.main()
