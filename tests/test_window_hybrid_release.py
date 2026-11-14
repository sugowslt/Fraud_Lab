import copy
import json
import shutil
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from release_assets import ROOT, verify_window_hybrid_report


class WindowHybridReleaseTest(unittest.TestCase):
    def test_packaged_heads_and_counts_are_verified_and_tampering_fails(self):
        original = verify_window_hybrid_report()
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            for folder, names in (("models", ("bank_closed_window.skops", "bank_concurrent_specialist.skops")),
                                  ("reports", ("bank_closed_window.json", "bank_closed_window_hybrid.json"))):
                (root / folder).mkdir()
                for name in names:
                    shutil.copyfile(ROOT / folder / name, root / folder / name)
            report_path = root / "reports" / "bank_closed_window_hybrid.json"
            for field, value in (("model_version", "forged"), ("specialist_threshold", True),
                                 ("specialist_feature_names", []), ("release_ready", True),
                                 ("deployment_enabled_by_default", True), ("general_threshold", 0.01)):
                changed = {**original, field: value}
                report_path.write_text(json.dumps(changed), encoding="utf-8")
                with self.subTest(field=field), self.assertRaises(ValueError): verify_window_hybrid_report(root)
            changed = copy.deepcopy(original)
            changed["evaluation"]["all_2024"]["confusion"]["fp"] += 1
            report_path.write_text(json.dumps(changed), encoding="utf-8")
            with self.assertRaises(ValueError): verify_window_hybrid_report(root)
            report_path.write_text(json.dumps(original), encoding="utf-8")
            artifact = root / "models" / "bank_concurrent_specialist.skops"
            artifact.write_bytes(artifact.read_bytes() + b"tampered")
            with self.assertRaises(ValueError): verify_window_hybrid_report(root)


if __name__ == "__main__": unittest.main()
