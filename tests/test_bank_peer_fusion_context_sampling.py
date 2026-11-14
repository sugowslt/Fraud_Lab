from contextlib import redirect_stdout
from copy import deepcopy
import io
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch
import numpy as np
import xgboost as xgb

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))
import experiment_bank_peer_fusion_context_sampling as candidate
import verify_bank_peer_fusion_context_sampling as direct
import test_bank_peer_fusion_relative_amount as fixture


class ContextSamplingTests(unittest.TestCase):
    def test_only_node_sampling_changes_and_all_rows_and_features_remain(self):
        plan = candidate.protocol.learning()
        old = candidate.v3.read(candidate.previous.REPORT)
        self.assertEqual({k: v for k, v in plan['parameters'].items() if old['parameters'][k] != v},
            {'colsample_bynode': .5})
        self.assertEqual(set(plan['parameters']), set(old['parameters']))
        self.assertEqual(plan['past_oof_rows'], 307971)
        self.assertEqual(plan['tree_feature_names'], candidate.v3.read(candidate.previous.SELECTION)['tree_feature_names'])

    def test_restored_native_params_and_rng_match_uninterrupted_training(self):
        _, _, y, p, raw, _, b, _, scales, selection, matrix, _ = fixture.RelativeAmountTests().fixture()
        params = dict(candidate.protocol.learning()['parameters'])
        whole = xgb.train(params, matrix, num_boost_round=6)
        sig = {'base_heads': {'fixture': True}, 'parameters': params}
        model = xgb.Booster(params, cache=[matrix])
        with tempfile.TemporaryDirectory(dir=candidate.v3.ROOT / 'data/work-state') as folder:
            path = Path(folder) / 'checkpoint.ubj'
            for completed in range(1, 7):
                model.update(matrix, iteration=completed - 1)
                candidate.adapter.validate_model(model, selection, completed)
                model.set_attr(**candidate.adapter.attrs(sig, 'scalar', 'fixture', 'selection', 'fixture'))
                candidate.adapter.save_training_state(model)
                candidate.source.save_model(model, path)
                model = candidate.adapter.restore(path, candidate.v3.old.digest(path), sig,
                    'scalar', p, 'fixture', selection, 'selection', scales, 'fixture', completed)
                self.assertEqual(candidate.adapter.validate_parameters(model)['colsample_bynode'], .5)
            self.assertEqual(whole.get_dump(dump_format='json'), model.get_dump(dump_format='json'))
            self.assertTrue(np.array_equal(candidate.adapter.compose(whole, matrix, raw_margin=raw, b=b)[0],
                candidate.adapter.compose(model, matrix, raw_margin=raw, b=b)[0]))
            for field in ('sampling_signature_sha256', 'sampling_parameters_json', 'sampling_scale_sha256',
                    'sampling_training_config_json', 'sampling_training_config_sha256', 'sampling_completed_rounds'):
                damaged = xgb.Booster(model_file=path)
                damaged.set_attr(**{field: 'other'})
                altered = Path(folder) / (field + '.ubj')
                candidate.source.save_model(damaged, altered)
                with self.subTest(), self.assertRaises(ValueError):
                    candidate.adapter.restore(altered, candidate.v3.old.digest(altered), sig,
                        'scalar', p, 'fixture', selection, 'selection', scales, 'fixture', 6)

    def test_wrong_native_parameters_fail_without_resetting_them(self):
        *_, selection, matrix, _ = fixture.RelativeAmountTests().fixture()
        params = dict(candidate.protocol.learning()['parameters'])
        model = xgb.train(params, matrix, num_boost_round=2)
        for key, value in (('colsample_bynode', 1.), ('subsample', .5), ('seed', 43), ('eta', .03)):
            changed = model.copy()
            changed.set_param({key: value})
            with self.subTest(), self.assertRaises(ValueError):
                candidate.adapter.validate_model(changed, selection, 2)

    def test_original_restore_cannot_accept_sampling_model(self):
        _, _, _, p, _, _, _, _, scales, selection, matrix, _ = fixture.RelativeAmountTests().fixture()
        sig = {'base_heads': {'fixture': True}}
        model = xgb.train(candidate.protocol.learning()['parameters'], matrix, num_boost_round=2)
        model.set_attr(**candidate.adapter.attrs(sig, 'scalar', 'fixture', 'selection', 'fixture'))
        with tempfile.TemporaryDirectory(dir=candidate.v3.ROOT / 'data/work-state') as folder:
            path = Path(folder) / 'model.ubj'
            candidate.source.save_model(model, path)
            with self.assertRaises(ValueError):
                candidate.previous.adapter.restore(path, candidate.v3.old.digest(path), sig,
                    'scalar', p, 'fixture', selection, 'selection', scales, 'fixture', 2)

    def test_complete_native_path_statistics_have_independent_population_counts(self):
        _, _, y, _, _, _, _, _, _, _, matrix, _ = fixture.RelativeAmountTests().fixture()
        model = xgb.train(candidate.protocol.learning()['parameters'], matrix, num_boost_round=50)
        types = np.where(y == 1, b'1.0', b'').astype('S3')
        actual = candidate.path_statistics(model, matrix, matrix, y, types, y, types)
        verified, checked, gap = direct.independent_paths(model, matrix, matrix, y, types, y, types)
        self.assertEqual(actual, verified)
        self.assertEqual(checked, int(y.sum()) * 100)
        self.assertLessEqual(gap, 1e-5)

    def test_stop_and_completed_guard_prevent_source_load_and_fit(self):
        with patch.object(candidate.baseline.experiment, 'stopped', return_value=True), \
             patch.object(candidate.protocol, 'specification', side_effect=AssertionError('No work after STOP')):
            candidate.run()
        record = {'stage': candidate.TERMINAL}
        with patch.object(candidate.baseline.experiment, 'stopped', return_value=False), \
             patch.object(candidate.protocol, 'specification', return_value={}), \
             patch.object(candidate.REPORT.__class__, 'exists', return_value=True), \
             patch.object(candidate.v3, 'read', return_value=record), \
             patch.object(candidate, 'verify_completed') as verified, \
             patch.object(candidate.source, 'load_data', side_effect=AssertionError('No completed source load')), \
             patch.object(candidate.xgb, 'train', side_effect=AssertionError('No duplicate fit')), redirect_stdout(io.StringIO()):
            candidate.run()
            verified.assert_called_once_with(record)

    def test_original_full_column_round_protocol_matches_native_continuous(self):
        *_, matrix, _ = fixture.RelativeAmountTests().fixture()
        params = dict(candidate.previous.protocol.learning()['parameters'])
        whole = xgb.train(params, matrix, num_boost_round=6)
        segmented = None
        for _ in range(6):
            segmented = xgb.train(params, matrix, num_boost_round=1, xgb_model=segmented)
        self.assertEqual(whole.get_dump(dump_format='json'), segmented.get_dump(dump_format='json'))


if __name__ == '__main__':
    unittest.main()
