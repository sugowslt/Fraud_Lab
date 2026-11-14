from contextlib import redirect_stdout
import io
from pathlib import Path
import sys
import unittest
from unittest.mock import patch
import numpy as np
from scipy.special import expit
import xgboost as xgb

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))
import audit_bank_peer_fusion_context_sampling_residual as audit
import verify_bank_peer_fusion_context_sampling_residual as direct
import test_bank_peer_fusion_relative_amount as fixture

TARGETS = {'precision': .9, 'recall': .8, 'each_observed_type_recall': .5, 'maximum_alert_rate': 1.}


class SamplingResidualTests(unittest.TestCase):
    def test_explicit_zero_prefix_and_all_native_prefixes_use_saved_trees_only(self):
        _, _, y, _, raw, _, b, _, _, _, matrix, _ = fixture.RelativeAmountTests().fixture()
        params = dict(audit.candidate.protocol.learning()['parameters'])
        model = xgb.train(params, matrix, num_boost_round=50)
        kinds = np.where(y == 1, b'1.0', b'').astype('S3')
        indices = np.arange(16)
        with patch.object(audit.candidate.xgb, 'train', side_effect=AssertionError('No training in audit')), \
             patch.object(xgb.Booster, 'update', side_effect=AssertionError('No tree mutation')):
            prefixes, metrics = audit.prefix_outputs(model, matrix, raw, b, y, kinds, indices, TARGETS)
        self.assertEqual(prefixes.shape, (16, 51))
        self.assertTrue(np.array_equal(prefixes[:, 0], np.zeros(16, dtype=np.float32)))
        self.assertEqual([m['rounds'] for m in metrics], list(audit.protocol.PREFIXES))
        zero = xgb.DMatrix(matrix.get_data(), base_margin=np.zeros_like(raw),
            feature_names=matrix.feature_names, feature_types=matrix.feature_types, nthread=8)
        for k in (1, 7, 31, 50):
            expected = model.predict(zero, output_margin=True, iteration_range=(0, k))
            self.assertTrue(np.array_equal(expected[indices], prefixes[:, k]))

    def test_optimistic_label_bound_never_claims_trained_model_or_selected_policy(self):
        y = np.asarray([1, 1, 0, 0], dtype=np.int32)
        kinds = np.asarray([b'4.0', b'7.0', b'', b''], dtype='S3')
        raw = np.asarray([3., 4., -3., -4.], dtype=np.float32)
        bound, oracle = audit.envelope(y, kinds, raw, 0., TARGETS)
        self.assertTrue(np.array_equal(oracle, expit(raw.astype(np.float64) + np.where(y == 1, 1., -1.))))
        self.assertFalse(bound['all_goals_mathematically_excluded_under_this_bound'])
        self.assertTrue(bound['label_informed_mathematical_optimistic_bound_not_model'])
        self.assertFalse(bound['operational_policy_selected'])
        checked, eligible, maximum = direct.direct_curve(y, kinds, oracle, TARGETS)
        self.assertEqual(checked, bound['distinct_thresholds_checked'])
        self.assertEqual(eligible, bound['optimistic_thresholds_meeting_all_four_goals'])
        self.assertEqual(maximum, 1.)

    def test_envelope_exact_ties_cannot_hide_normal_rows(self):
        y = np.asarray([1, 1, 0, 0], dtype=np.int32)
        kinds = np.asarray([b'4.0', b'7.0', b'', b''], dtype='S3')
        bound, oracle = audit.envelope(y, kinds, np.asarray([-1., -1., 1., 1.], dtype=np.float32), 0., TARGETS)
        self.assertTrue(np.array_equal(oracle, np.full(4, .5)))
        self.assertTrue(bound['all_goals_mathematically_excluded_under_this_bound'])
        self.assertEqual(bound['maximum_precision_while_recall_type_and_alert_goals_met'], .5)
        for item in bound['per_type_necessary_fp'].values():
            self.assertEqual(item['minimum_normal_fp_in_optimistic_envelope_for_type_target'], 2)
        self.assertEqual(direct.direct_curve(y, kinds, oracle, TARGETS), (1, 0, .5))

    def test_score_only_and_threshold_only_transitions_are_disjoint_all_type_counts(self):
        y = np.asarray([1, 1, 1, 0, 0], dtype=np.int32)
        kinds = np.asarray([b'3.0', b'3.0', b'7.0', b'', b''], dtype='S3')
        old = np.asarray([.8, .4, .4, .7, .1])
        new = np.asarray([.65, .75, .2, .65, .7])
        scores = {'context128': old, 'node_half128': new, 'context122': old, 'history142': old}
        metrics = {name: {'policy': {'feasible': True, 'threshold': .7 if name == 'node_half128' else .6}} for name in scores}
        indices, masks, _, code = audit.transitions_and_cases(y, kinds, scores, metrics, .5)
        self.assertEqual(code.tolist(), [6, 3, 0, 6, 3])
        self.assertEqual(int(masks['score_only_lost_positive'].sum()), 0)
        self.assertEqual(int(masks['threshold_only_lost_positive'].sum()), 1)
        transitions = audit.paired.transitions(y, kinds, code)
        self.assertEqual(sum(transitions['positive'].values()), 3)
        self.assertEqual(transitions['3.0']['110'], 1)
        self.assertEqual(transitions['3.0']['011'], 1)
        self.assertTrue(np.array_equal(indices, np.arange(5)))

    def test_stop_and_completed_guard_do_not_reload_source_or_fit(self):
        with patch.object(audit.candidate.baseline.experiment, 'stopped', return_value=True), \
             patch.object(audit.protocol, 'specification', side_effect=AssertionError('No work after STOP')):
            audit.run()
        with patch.object(audit.candidate.baseline.experiment, 'stopped', return_value=False), \
             patch.object(audit.protocol, 'specification', return_value={}), \
             patch.object(audit.REPORT.__class__, 'exists', return_value=True), \
             patch.object(audit.v3, 'read', return_value={}), \
             patch.object(audit, 'verify_completed') as verified, \
             patch.object(audit, 'load', side_effect=AssertionError('No repeat data load')), redirect_stdout(io.StringIO()):
            audit.run()
            verified.assert_called_once_with({})

    def test_bound_rejects_unaligned_labels_and_nonfinite_real_margins(self):
        y = np.asarray([1, 0], dtype=np.int32)
        kinds = np.asarray([b'1.0', b''], dtype='S3')
        for labels, raw in ((y[:-1], np.zeros(2)), (np.asarray([2, 0]), np.zeros(2)), (y, np.asarray([np.nan, 0.]))):
            with self.subTest(), self.assertRaises(ValueError):
                audit.envelope(labels, kinds, raw, 0., TARGETS)


if __name__ == '__main__':
    unittest.main()
