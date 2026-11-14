"""Reject temporal leakage and missing past rows before final reference fitting."""
from pathlib import Path
import copy
import sys
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))
import prepare_bank_peer_fusion_final as prepared


class FinalFusionTests(unittest.TestCase):
    def fixture(self):
        fold = {'id': '2023Q4', 'fit_end': '20230930', 'development_start': '20231001',
                'development_end': '20231231'}
        coverage = {'prediction_blocks': ['20211001', '20220101', '20221001', '20230401'],
                    'meta_rows': 2587461, 'meta_positives': 8624,
                    'warmup_rows_kept_in_base_and_history': 92369, 'warmup_positives_kept_in_base': 91}
        outer = {'fold': fold, 'coverage': coverage, 'target_sha256': 'ordered-targets'}
        plan = {'development_folds': [outer], 'temporal_prediction_blocks':
                [{'prediction_start': start} for start in coverage['prediction_blocks']]}
        normal = {'folds': [{'fold': copy.deepcopy(fold), 'fit_rows': 2679830,
                  'normal_fit_rows': 2671115, 'positive_rows_not_used_to_fit_normal_reference': 8715,
                  'target_sha256': 'ordered-targets'}]}
        return plan, normal

    def test_final_boundary_rejects_future_training_and_unverified_label_identity(self):
        plan, normal = self.fixture()
        prepared.final_specification(plan, normal)
        for field, value in (('fit_end', '20231001'), ('development_start', '20240101'),
                             ('development_end', '20241231')):
            bad = copy.deepcopy(plan); bad['development_folds'][0]['fold'][field] = value
            with self.assertRaises(ValueError): prepared.final_specification(bad, normal)
        bad = copy.deepcopy(normal); bad['folds'][0]['target_sha256'] = 'different-order'
        with self.assertRaises(ValueError): prepared.final_specification(plan, bad)

    def test_all_prior_rows_including_warmup_and_positive_exclusion_are_accounted_for(self):
        plan, normal = self.fixture()
        for field in ('meta_rows', 'meta_positives', 'warmup_rows_kept_in_base_and_history',
                      'warmup_positives_kept_in_base'):
            bad = copy.deepcopy(plan); bad['development_folds'][0]['coverage'][field] -= 1
            with self.assertRaises(ValueError): prepared.final_specification(bad, normal)
        bad = copy.deepcopy(plan); bad['development_folds'][0]['coverage']['prediction_blocks'].reverse()
        with self.assertRaises(ValueError): prepared.final_specification(bad, normal)
        bad = copy.deepcopy(normal); bad['folds'][0]['normal_fit_rows'] += 1
        with self.assertRaises(ValueError): prepared.final_specification(plan, bad)

    def test_stop_never_opens_data_or_starts_a_final_fit(self):
        with patch.object(prepared.experiment, 'stopped', return_value=True), \
                patch.object(prepared, 'load_block', side_effect=AssertionError('must not load after stop')):
            prepared.run()


if __name__ == '__main__':
    unittest.main()
