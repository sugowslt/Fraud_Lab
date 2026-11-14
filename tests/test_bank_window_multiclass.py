import sys
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from experiment_bank_window_multiclass import targets, anomaly_scores


class MulticlassTargetTest(unittest.TestCase):
    def test_subtype_changes_cannot_change_normal_target_and_unknown_positive_fails(self):
        np.testing.assert_array_equal(targets(np.array([0, 0, 1, 1]), np.array([b"4.0", b"7.0", b"3.0", b"4.0"])), [0, 0, 3, 4])
        with self.assertRaises(ValueError): targets(np.array([1]), np.array([b"99.0"]))
        with self.assertRaises(ValueError): targets(np.array([2]), np.array([b"4.0"]))
        class Model:
            classes_ = np.array([3, 0, 4])
            def predict_proba(self, values): return np.array([[0.2, 0.7, 0.1]])
        np.testing.assert_allclose(anomaly_scores(Model(), [[1]]), [0.3])


if __name__ == "__main__": unittest.main()
