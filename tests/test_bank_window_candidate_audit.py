import hashlib
import json
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from audit_bank_window_candidates import decision_metrics, load_verified, verify_replay
from audit_model_readiness import multiclass_readiness
from validate_bank_training_protocol import validate_boundaries


class FrozenCandidateAuditTests(unittest.TestCase):
    def test_temporal_protocol_rejects_future_selection_and_fold_overlap(self):
        protocol = {"selection_data_end": "20231231", "final_refit": {"sample_rate": 1.0},
                    "selection_folds": [{"id": "fold", "fit_end": "20220930", "development_start": "20221001", "development_end": "20221231"}]}
        validate_boundaries(protocol)
        protocol["selection_folds"][0]["development_end"] = "20241231"
        with self.assertRaisesRegex(ValueError, "2024"):
            validate_boundaries(protocol)
        protocol["selection_folds"][0].update(development_end="20221231", development_start="20220930")
        with self.assertRaisesRegex(ValueError, "overlaps"):
            validate_boundaries(protocol)

    def test_replay_catches_changed_decisions_and_subtype_counts(self):
        metrics = decision_metrics(np.array([0, 0, 1, 1]), np.array([False, True, False, True]))
        types = {"1.0": {"positives": 2, "detected": 1}}
        verify_replay(metrics, metrics, types, types)
        changed = decision_metrics(np.array([0, 0, 1, 1]), np.array([False, False, True, True]))
        with self.assertRaisesRegex(ValueError, "confusion"):
            verify_replay(changed, metrics, types, types)
        with self.assertRaisesRegex(ValueError, "subtype"):
            verify_replay(metrics, metrics, {"1.0": {"positives": 2, "detected": 2}}, types)
        with self.assertRaises(ValueError):
            decision_metrics(np.array([0, 2]), np.array([False, True]))

    def test_artifact_digest_failure_precedes_deserialization(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "untrusted.skops"
            path.write_bytes(b"not a model")
            with self.assertRaisesRegex(ValueError, "digest"):
                load_verified(path, "0" * 64, [], .5)

    def test_incomplete_candidate_and_tampered_report_cannot_claim_readiness(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory); (root / "reports").mkdir()
            path = root / "reports" / "bank_window_multiclass_experiment.json"
            path.write_text(json.dumps({"stage": "development_completed"}), encoding="utf-8")
            self.assertFalse(multiclass_readiness(root)["operational_release_ready"])
            artifact = root / "models" / "bank_window_candidates" / "closed_window_multiclass.skops"
            artifact.parent.mkdir(parents=True); artifact.write_bytes(b"test artifact")
            report = {"stage": "completed", "artifact_path": artifact.relative_to(root).as_posix(),
                      "artifact_sha256": hashlib.sha256(artifact.read_bytes()).hexdigest(), "release_ready": False,
                      "threshold_policy": {"threshold": .5}, "evaluation": {"threshold": .4}}
            path.write_text(json.dumps(report), encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "threshold"):
                multiclass_readiness(root)
            report["artifact_sha256"] = "0" * 64
            path.write_text(json.dumps(report), encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "mismatch"):
                multiclass_readiness(root)


if __name__ == "__main__":
    unittest.main()
