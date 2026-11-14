from contextlib import redirect_stdout
import io
from pathlib import Path
import sys
import unittest
from unittest.mock import patch

import numpy as np
import xgboost as xgb

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))
import audit_bank_peer_fusion_residual as audit
import verify_bank_peer_fusion_residual as direct


class ResidualTests(unittest.TestCase):
    def fixture(self):
        numeric = np.ones((5, 95), dtype=np.float64)
        categories = np.tile(np.asarray(['0', '1', '2', '0', '5']), (5, 1))
        encoded = np.ones((5, 122), dtype=np.float32)
        margin = np.array([1., 1., 2., 1., 1.], dtype=np.float32)
        leaves = np.ones((5, 50), dtype=np.int64)
        numeric[4, 1] = 2.
        encoded[4, 1] = 2.
        labels = np.array([1, 0, 0, 0, 0])
        return labels, numeric, categories, encoded, margin, leaves

    def test_complete_residual_union_and_inclusive_night_cut(self):
        y = np.array([1, 1, 0, 0, 0, 1])
        kinds = np.array(['7.0', '3.0', '', '', '', '4.0'], dtype='S3')
        scores = {'history142': np.array([.2, .9, .1, .8, .7, .1]),
                  'calibrated123': np.array([.2, .8, .9, .2, .7, .1]),
                  'context122': np.array([.2, .1, .9, .2, .7, .1])}
        metrics = {name: {'policy': {'feasible': True, 'threshold': .8}} for name in scores}
        indices, masks, _ = audit.cases(y, kinds, scores, metrics, .7)
        self.assertTrue(np.array_equal(indices, [0, 1, 2, 3, 4, 5]))
        self.assertEqual(int(masks['false_negative'].sum()), 3)
        self.assertTrue(masks['night_cut_normal'][4])
        self.assertTrue(masks['history142_removed_false_positive'][3])

    def test_tree_identity_and_complete_margin_identity_are_distinct(self):
        _, n, c, e, m, l = self.fixture()
        self.assertEqual(audit.identity_key('selected122_tree_only', 0, n, c, e, m, l),
                         audit.identity_key('selected122_tree_only', 2, n, c, e, m, l))
        self.assertNotEqual(audit.identity_key('selected122_plus_raw_margin', 0, n, c, e, m, l),
                            audit.identity_key('selected122_plus_raw_margin', 2, n, c, e, m, l))
        self.assertEqual(audit.identity_key('native50_leaves_only', 0, n, c, e, m, l),
                         audit.identity_key('native50_leaves_only', 4, n, c, e, m, l))
        self.assertNotEqual(audit.identity_key('raw95_numeric_plus5_categories', 0, n, c, e, m, l),
                            audit.identity_key('raw95_numeric_plus5_categories', 4, n, c, e, m, l))

    def test_sha_screen_matches_independent_bytes_and_excludes_normal_self(self):
        y, n, c, e, m, l = self.fixture()
        indices = np.array([0, 1, 4])
        for kind in ('raw95_numeric_plus5_categories', 'selected122_plus_raw_margin',
                     'selected122_tree_only', 'native50_leaves_only', 'native50_leaves_plus_raw_margin'):
            a, examples = audit.overlaps(y, indices, kind, n, c, e, m, l)
            b, other = direct.direct_overlaps(y, indices, kind, n, c, e, m, l)
            self.assertTrue(np.array_equal(a, b))
            self.assertTrue(np.array_equal(examples, other))
            self.assertNotIn(1, examples[1])
        count, _ = audit.overlaps(y, indices, 'selected122_plus_raw_margin', n, c, e, m, l)
        self.assertTrue(np.array_equal(count, [2, 1, 0]))

    def test_manual_float32_cut_paths_and_padding_are_verified(self):
        trees = [{'nodeid': 0, 'split': 'x', 'split_condition': .1, 'yes': 1, 'no': 2,
                  'children': [{'nodeid': 1, 'leaf': -.02}, {'nodeid': 2, 'leaf': .02}]}]
        values = np.array([[np.nextafter(np.float32(.1), np.float32(0.))], [np.float32(.1)]], dtype=np.float32)
        packed = audit.packed_paths(trees, values, ['x'])
        packed['native_leaf_ids'] = packed['manual_leaf_ids'].copy()
        packed['context'] = packed['manual_leaf_values'].sum(axis=1, dtype=np.float64)
        checked, error = direct.verify_paths(trees, values, ['x'], packed)
        self.assertEqual(checked, 2)
        self.assertEqual(error, 0.)
        self.assertTrue(np.array_equal(packed['manual_leaf_ids'].ravel(), [1, 2]))
        packed['path_children'][0, 0, 0] = 2
        with self.assertRaises(ValueError):
            direct.verify_paths(trees, values, ['x'], packed)

    def test_compact_paths_match_actual_native_leaves_and_sum(self):
        rng = np.random.default_rng(42)
        values = rng.normal(size=(128, 2)).astype(np.float32)
        labels = (values[:, 0] > 0).astype(np.int8)
        matrix = xgb.DMatrix(values, label=labels, base_margin=np.zeros(128), feature_names=['a', 'b'], nthread=8)
        model = xgb.train(dict(audit.candidate.source.protocol.PARAMETERS), matrix, num_boost_round=3)
        trees = [audit.json.loads(t) for t in model.get_dump(dump_format='json')]
        packed = audit.packed_paths(trees, values, matrix.feature_names)
        packed['native_leaf_ids'] = model.predict(matrix, pred_leaf=True).astype(np.int64)
        packed['context'] = model.predict(matrix, output_margin=True).astype(np.float64)
        checked, error = direct.verify_paths(trees, values, matrix.feature_names, packed)
        self.assertEqual(checked, 384)
        self.assertLess(error, 1e-5)

    def test_original_core_fields_include_all_categories_and_amount(self):
        row = {'hour': 0, 'fund': '1', 'channel': '2', 'sender_bank': 'a', 'recipient_bank': 'b',
               'event_date': '20220101', 'amount': 10000.}
        categories = np.asarray(['0', '1', '2', '0', '5'])
        n = np.asarray([np.log1p(10000.)])
        audit.core_fields(row, n, categories, {'numeric_names': ['amount_log']})
        for changed in ({**row, 'fund': '0'}, {**row, 'hour': 3}, {**row, 'amount': 999.}):
            with self.subTest(), self.assertRaises(ValueError):
                audit.core_fields(changed, n, categories, {'numeric_names': ['amount_log']})

    def test_full_category_groups_keep_empty_positive_groups_and_native_weights(self):
        c = np.tile(np.asarray(['0', '1', '2', '0', '5']), (4, 1))
        c[3, 1] = '0'
        y = np.array([0, 1, 0, 1])
        kinds = np.array(['', '3.0', '', '5.0'], dtype='S3')
        w = np.array([1., 3., 1., 5.])
        out = audit.categorical_statistics(c, y, kinds, w, np.array([0., .2, -.1, -.2]), np.ones(4), np.ones(4))
        self.assertEqual(out['fund_code']['1']['positive']['rows'], 1)
        self.assertEqual(out['fund_code']['1']['positive']['weight_sum'], 3.)
        self.assertEqual(out['fund_code']['0']['normal']['rows'], 0)
        self.assertIsNone(out['fund_code']['0']['normal']['context'])

    def test_actual_context95_does_not_invent_a_direct_amount_feature(self):
        names = audit.v3.read(audit.candidate.adapter.declared.OUTPUT)['all_original_numeric_names']
        self.assertEqual(len(names), 95)
        self.assertEqual([name for name in names if 'amount' in name], [])
        row = {'hour': 0, 'fund': '1', 'channel': '2', 'sender_bank': 'a', 'recipient_bank': 'b',
               'event_date': '20220101', 'amount': 10000.}
        result = audit.core_fields(row, np.zeros(95), np.asarray(['0', '1', '2', '0', '5']), {'numeric_names': names})
        self.assertTrue(result['source_amount_validated'])
        self.assertFalse(result['source_amount_compared_to_context'])
        for amount in (-1., np.nan, np.inf):
            with self.subTest(), self.assertRaises(ValueError):
                audit.core_fields({**row, 'amount': amount}, np.zeros(95), np.asarray(['0', '1', '2', '0', '5']),
                                  {'numeric_names': names})

    def test_stop_and_completed_guards_do_not_load_or_repeat_analysis(self):
        with patch.object(audit.candidate.baseline.experiment, 'stopped', return_value=True), \
             patch.object(audit.protocol, 'specification', side_effect=AssertionError('No work after STOP')):
            audit.run()
        with patch.object(audit.candidate.baseline.experiment, 'stopped', return_value=False), \
             patch.object(audit.protocol, 'specification', return_value={}), \
             patch.object(audit.REPORT.__class__, 'exists', return_value=True), \
             patch.object(audit.v3, 'read', return_value={'fixture': True}), \
             patch.object(audit, 'verify_completed') as checked, \
             patch.object(audit, 'load', side_effect=AssertionError('Completed audit must not repeat')), redirect_stdout(io.StringIO()):
            audit.run()
            checked.assert_called_once_with({'fixture': True})


if __name__ == '__main__':
    unittest.main()
