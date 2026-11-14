from contextlib import redirect_stdout
import io
from pathlib import Path
import sys
import unittest
from unittest.mock import patch
import numpy as np
import xgboost as xgb

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))
import audit_bank_peer_fusion_relative_amount_residual as audit
import verify_bank_peer_fusion_relative_amount_residual as direct


class RelativeResidualTests(unittest.TestCase):
    def test_derivatives_use_native_float32_labels_and_weights_from_matrix(self):
        matrix = xgb.DMatrix(np.zeros((2, 1), dtype=np.float32), label=np.asarray([1, 0], dtype=np.int8),
            weight=np.ones(2), base_margin=np.zeros(2), nthread=8)
        g, h = audit.initial_derivatives(matrix)
        self.assertEqual(g.dtype, np.float32)
        self.assertEqual(h.dtype, np.float32)
        self.assertTrue(np.array_equal(g, [-.5, .5]))
        self.assertTrue(np.array_equal(h, [.25, .25]))

    def test_all_eight_disjoint_transitions_and_direct_boolean_reference(self):
        codes = np.tile(np.arange(8, dtype=np.uint8), 2)
        y = np.repeat([0, 1], 8)
        types = np.asarray([''] * 8 + ['3.0'] * 8, dtype='S3')
        expected = direct.direct_transitions(y, types, (codes & 4) != 0, (codes & 2) != 0, (codes & 1) != 0)
        self.assertEqual(audit.transitions(y, types, codes), expected)
        self.assertEqual(sum(expected['positive'].values()), 8)
        self.assertTrue(all(value == 1 for value in expected['3.0'].values()))
        with self.assertRaises(ValueError): audit.transitions(y, types, np.full(16, 8))

    def test_complete_case_union_all_types_ties_and_score_threshold_separation(self):
        y = np.asarray([1, 1, 0, 0, 0, 1, 0])
        types = np.asarray(['3.0', '7.0', '', '', '', '4.0', ''], dtype='S3')
        scores = {'context122': np.asarray([.9, .1, .1, .9, .2, .1, .1]),
            'context128': np.asarray([.75, .1, .8, .1, .6, .9, .1]), 'history142': np.asarray([.9, .1, .1, .1, .2, .1, .1])}
        metrics = {name: {'policy': {'feasible': True, 'threshold': .7 if name == 'context122' else .85}} for name in scores}
        indices, masks, flags, code = audit.stages_and_cases(y, types, scores, metrics, .6)
        self.assertTrue(np.array_equal(indices, [0, 1, 2, 3, 4, 5]))
        self.assertEqual(code[0], 6)
        self.assertTrue(masks['threshold_only_lost_positive'][0])
        self.assertTrue(masks['score_only_removed_false_positive'][3])
        self.assertTrue(masks['night_cut_normal'][4])
        self.assertTrue(masks['all_positive'][5])

    def test_extended_identity_preserves_relative_information_and_margin_distinction(self):
        y = np.asarray([1, 0, 0, 0])
        n, c, amount = np.ones((4, 95)), np.tile(np.asarray(['0', '1', '2', '0', '5']), (4, 1)), np.ones((4, 6), dtype=np.float32)
        e, margin, leaves = np.ones((4, 128), dtype=np.float32), np.asarray([1., 1., 2., 1.], dtype=np.float32), np.ones((4, 50), dtype=np.int64)
        e[3, 127] = 2.; amount[3, 5] = .5
        for kind in audit.protocol.IDENTITIES:
            actual = audit.overlaps(y, np.arange(4), kind, n, c, amount, e, margin, leaves)
            reference = direct.direct_overlaps(y, np.arange(4), kind, n, c, amount, e, margin, leaves)
            self.assertTrue(all(np.array_equal(a, b) for a, b in zip(actual, reference)))
        self.assertEqual(audit.overlaps(y, np.asarray([0]), 'old122_tree_only', n, c, amount, e, margin, leaves)[0][0], 3)
        self.assertEqual(audit.overlaps(y, np.asarray([0]), 'tree128_plus_raw_margin', n, c, amount, e, margin, leaves)[0][0], 1)
        self.assertNotEqual(audit.identity_key('derived101_numeric_plus5_categories', 0, n, c, amount, e, margin, leaves),
                            audit.identity_key('derived101_numeric_plus5_categories', 3, n, c, amount, e, margin, leaves))

    def test_new_features_decode_without_relaxing_original_numeric_schema(self):
        name = audit.candidate.protocol.support.NAMES[5]
        result = audit.feature_info(name, {'numeric_names': [], 'category_names': [], 'vocabularies': []})
        self.assertEqual(result['kind'], 'relative_amount_numeric')
        self.assertTrue(result['requires_closed_three_hour_bucket'])
        with self.assertRaises(ValueError): audit.feature_info('invented_amount', {'numeric_names': [], 'category_names': [], 'vocabularies': []})

    def test_path_support_excludes_normal_self_and_counts_actual_saturated_visits(self):
        y = np.asarray([1, 0, 0, 1]); types = np.asarray(['3.0', '', '', '7.0'], dtype='S3')
        leaves = np.asarray([[1, 2], [1, 2], [1, 2], [3, 4]])
        stats, normal, positive, saturated = audit.path_support(y, types, leaves, np.arange(4), [[1], [2, 4]])
        self.assertEqual(stats['mixed_groups'], 1)
        self.assertEqual(stats['positive_only_groups'], 1)
        self.assertTrue(np.array_equal(normal, [2, 1, 1, 0]))
        self.assertTrue(np.array_equal(positive, [1, 1, 1, 1]))
        self.assertTrue(np.array_equal(saturated, [2, 2, 2, 1]))

    def test_past_path_support_preserves_unseen_type_and_missing_signature(self):
        yf, tf = np.asarray([1, 0]), np.asarray(['3.0', ''], dtype='S3')
        fit = np.asarray([[1, 2], [3, 4]])
        yd, td = np.asarray([1, 1, 0]), np.asarray(['3.0', '7.0', ''], dtype='S3')
        dev = np.asarray([[1, 2], [9, 9], [3, 4]])
        stats, counts = audit.past_signature_support(yf, tf, fit, yd, td, dev, np.arange(3))
        self.assertTrue(np.array_equal(counts, [1, 0, 0]))
        self.assertEqual(stats['7.0']['no_past_positive_same_complete_path'], 1)

    def test_root_cut_decodes_scaled_relative_value_and_retains_both_support_sides(self):
        name = audit.candidate.protocol.support.NAMES[5]
        tree = {'nodeid': 0, 'split': name, 'split_condition': .1}
        data = np.asarray([[0.], [.1], [.2]], dtype=np.float32)
        result = audit.root_support([tree], data, [name], np.asarray([0, 1, 0]), np.asarray(['', '3.0', ''], dtype='S3'),
            np.ones(3), np.ones(3), {'mean': np.arange(6), 'scale': np.full(6, 2.)})
        self.assertEqual(result[0]['left']['rows'], 1)
        self.assertEqual(result[0]['right']['positive_types']['3.0'], 1)
        self.assertAlmostEqual(result[0]['original_relative_feature_cut'], 5.2)

    def test_empty_past_types_and_cold_flags_are_explicit(self):
        values = np.zeros((3, 6), dtype=np.float32); y = np.asarray([0, 1, 0]); types = np.asarray(['', '3.0', ''], dtype='S3')
        cold = np.asarray([[1, 1, 0, 0], [0, 1, 0, 0], [0, 0, 0, 0]], dtype=bool)
        out = audit.relative_statistics(values, y, types, cold)
        self.assertEqual(out['3.0']['cold_reference_rows']['recipient_hour'], 1)
        self.assertEqual(out['normal']['rows'], 2)

    def test_stop_and_completed_guard_do_not_load_or_repeat_audit(self):
        with patch.object(audit.candidate.baseline.experiment, 'stopped', return_value=True), \
             patch.object(audit.protocol, 'specification', side_effect=AssertionError('No work after STOP')):
            audit.run()
        with patch.object(audit.candidate.baseline.experiment, 'stopped', return_value=False), \
             patch.object(audit.protocol, 'specification', return_value={}), \
             patch.object(audit.REPORT.__class__, 'exists', return_value=True), \
             patch.object(audit.v3, 'read', return_value={}), patch.object(audit, 'verify_completed') as check, \
             patch.object(audit, 'load', side_effect=AssertionError('No completed repeat')), redirect_stdout(io.StringIO()):
            audit.run(); check.assert_called_once_with({})


if __name__ == '__main__': unittest.main()
