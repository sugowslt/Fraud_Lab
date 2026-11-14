from contextlib import redirect_stdout
import io
import json
from pathlib import Path
import sys
import unittest
from unittest.mock import patch, Mock
import numpy as np
import xgboost as xgb
from sklearn.metrics import average_precision_score

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))
import audit_bank_peer_fusion_standalone_residual as audit
import verify_bank_peer_fusion_standalone_residual as direct
import test_bank_peer_fusion_standalone as fixture


class StandaloneResidualTests(unittest.TestCase):
    def test_zero_prefix_is_constant_not_full_model_default(self):
        *_, matrix, _, _ = fixture.StandaloneTests().fixture()
        model = Mock()
        scores = audit.prefix_scores(model, matrix, 0)
        model.predict.assert_not_called()
        self.assertTrue(np.array_equal(scores, np.full(matrix.num_row(), .5, np.float32)))
        with self.assertRaises(ValueError):
            audit.prefix_scores(model, matrix, 799)

    def test_saved_native_800_prefixes_and_manual_paths_match(self):
        _, _, y, _, _, _, _, _, _, matrix, _, _ = fixture.StandaloneTests().fixture()
        model = xgb.train(audit.candidate.protocol.learning()['parameters'], matrix, num_boost_round=800)
        kinds = np.where(y == 1, b'1.0', b'').astype('S3')
        indices = np.flatnonzero(y == 1)
        results, selected = audit.prefix_metrics(model, matrix, y, kinds, indices, audit.candidate.protocol.learning()['targets'])
        self.assertEqual([r['rounds'] for r in results], list(audit.protocol.PREFIXES))
        self.assertTrue(np.array_equal(selected[:, -1], model.predict(matrix)[indices]))
        leaves, margins = audit.native_case_outputs(model, matrix, indices)
        values = matrix.get_data().toarray()[indices]
        checked = direct.manual_paths(model, values, leaves, margins)
        self.assertEqual(checked['paths_checked'], len(indices) * 800)
        bad = leaves.copy(); bad[0, 0] += 1
        with self.assertRaises(ValueError):
            direct.manual_paths(model, values, bad, margins)

    def test_type_cut_includes_all_exact_ties_and_all_positives(self):
        y = np.array([1, 1, 1, 1, 0, 0, 0], np.uint8)
        kinds = np.array([b'4.0', b'4.0', b'4.0', b'4.0', b'', b'', b''], dtype='S3')
        scores = np.array([.9, .8, .8, .2, .8, .8, .1], np.float32)
        record = {'policy': {'threshold': .9}, 'controls': {}}
        indices, masks, required, _ = audit.cases(y, kinds, scores, record, {})
        self.assertEqual(required['4.0']['required'], 2)
        self.assertEqual(required['4.0']['inclusive_type_detected'], 3)
        self.assertEqual(required['4.0']['minimum_normal_fp'], 2)
        self.assertEqual(indices.tolist(), [0, 1, 2, 3, 4, 5])
        self.assertEqual(int(masks['all_positive'].sum()), 4)

    def test_direct_ap_handles_ties_and_constant_scores(self):
        y = np.array([0, 1, 0, 1, 1, 0], np.uint8)
        for scores in (np.array([.8, .8, .8, .4, .1, .1]), np.full(len(y), .5)):
            self.assertAlmostEqual(direct.direct_ap(y, scores), average_precision_score(y, scores), places=14)

    def test_distribution_outside_bounds_and_finite_validation(self):
        yf, yd = np.array([0, 1]), np.array([0, 1, 1])
        tf, td = np.array([b'', b'1.0']), np.array([b'', b'1.0', b'1.0'])
        values = audit.distributions(np.array([[1.], [2.]]), np.array([[0.], [1.], [3.]]),
            yf, tf, yd, td, ['test'], ['test'])['test']
        self.assertEqual(values['development_outside_past_range']['all'], 2)
        self.assertEqual(values['development_outside_past_range']['positive'], 1)
        self.assertEqual(values['development']['positive']['quantiles'][3], 2.)
        self.assertEqual(audit.statistics([])['rows'], 0)
        with self.assertRaises(ValueError):
            audit.statistics([np.nan])

    def test_duplicate_root_cuts_and_decoded_raw_units(self):
        node = {'nodeid': 0, 'split': 'history142_logit', 'split_condition': 1.}
        model = Mock(feature_names=['history142_logit'])
        model.get_dump.return_value = [json.dumps(node)] * 2
        p = {'numeric_names': ['history142_logit'], 'mean': np.array([3.]), 'scale': np.array([2.])}
        result = audit.roots(model, np.array([[0.], [2.]]), np.array([[1.], [0.]]),
            np.array([0, 1]), np.array([b'', b'1.0']), np.array([0, 1]), np.array([b'', b'1.0']), p, {})
        self.assertEqual(len(result), 1)
        root = next(iter(result.values()))
        self.assertEqual(root['trees'], 2); self.assertEqual(root['original_unit_cut'], 5.)
        self.assertEqual(root['past_left']['positive'], 0); self.assertEqual(root['development_left']['positive'], 1)

    def test_stop_and_completed_guard_do_not_load_or_fit(self):
        with patch.object(audit.candidate.baseline.experiment, 'stopped', return_value=True), \
             patch.object(audit.protocol, 'specification', side_effect=AssertionError('No work after STOP')):
            audit.run()
        record = {'stage': 'done'}
        with patch.object(audit.candidate.baseline.experiment, 'stopped', return_value=False), \
             patch.object(audit.protocol, 'specification', return_value={}), \
             patch.object(audit.REPORT.__class__, 'exists', return_value=True), \
             patch.object(audit.v3, 'read', return_value=record), patch.object(audit, 'verify_completed') as checked, \
             patch.object(audit, 'load', side_effect=AssertionError('No duplicate audit load')), redirect_stdout(io.StringIO()):
            audit.run(); checked.assert_called_once_with(record)


if __name__ == '__main__':
    unittest.main()
