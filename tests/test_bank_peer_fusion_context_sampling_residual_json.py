from pathlib import Path
import sys
import unittest
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))
import verify_bank_peer_fusion_context_sampling_residual_json as repair


class VerificationJsonTests(unittest.TestCase):
    def test_only_numpy_type_changes_and_every_output_value_is_preserved(self):
        value = {'stage': 'sampling_residual_native_prefix_raw_bound_verified',
            'maximum_manual_native_context_gap': np.float32(3.9e-7), 'raw_cases_verified': 1517,
            'new_models_fit': 0, 'all51_prefix_sums_verified': 232101}
        normalized = repair.normalize(value)
        self.assertEqual(normalized, value)
        self.assertIs(type(normalized['maximum_manual_native_context_gap']), float)
        self.assertIs(type(value['maximum_manual_native_context_gap']), np.float32)
        self.assertEqual(repair.json.loads(repair.json.dumps(normalized)), normalized)

    def test_output_normalization_does_not_relax_numeric_or_stage_bounds(self):
        for stage, number in (('other', 0.), ('sampling_residual_native_prefix_raw_bound_verified', np.nan),
                ('sampling_residual_native_prefix_raw_bound_verified', -1.),
                ('sampling_residual_native_prefix_raw_bound_verified', 1e-4)):
            with self.subTest(), self.assertRaises(ValueError):
                repair.normalize({'stage': stage, 'maximum_manual_native_context_gap': number})


if __name__ == '__main__':
    unittest.main()
