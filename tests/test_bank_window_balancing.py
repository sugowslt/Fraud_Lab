import sys
import unittest
from pathlib import Path
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from experiment_bank_window_balanced import weights


class WindowBalancingTest(unittest.TestCase):
    def test_subtype_weighting_preserves_class_mass_and_does_not_resample_or_use_future_types(self):
        labels = np.array([0] * 20 + [1] * 12)
        types = np.array([b"normal"] * 20 + [b"common"] * 10 + [b"rare"] * 2)
        result = weights(labels, types, True)
        self.assertEqual(len(labels), len(result))
        np.testing.assert_array_equal(np.ones(20), result[:20])
        self.assertAlmostEqual(12, result[20:].sum())
        self.assertGreater(result[-1], result[20])
        np.testing.assert_array_equal(np.ones(32), weights(labels, types, False))


if __name__ == "__main__":
    unittest.main()
