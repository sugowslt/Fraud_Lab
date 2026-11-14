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
import experiment_bank_peer_fusion_standalone as candidate
import verify_bank_peer_fusion_standalone as direct
import test_bank_peer_fusion_relative_amount as fixture


class StandaloneTests(unittest.TestCase):
    def fixture(self):
        n, c, y, p, raw, w, b, amounts, scales, _, _, _ = fixture.RelativeAmountTests().fixture()
        selection = candidate.adapter.manifest(p, 'fixture', 'fixture')
        matrix, unknown, proof = candidate.adapter.prepare(n, c, amounts, p, selection, scales,
            processor_sha='fixture', scale_sha='fixture', labels=y, weights=w)
        return n, c, y, p, raw, w, amounts, scales, selection, matrix, unknown, proof

    def test_all129_values_independent_encoding_empty_offset_and_initial_zero(self):
        n, c, y, p, raw, w, amounts, scales, selection, matrix, unknown, proof = self.fixture()
        other, ou, op = direct.matrix(n, c, amounts, p, selection['tree_feature_names'], scales, y, w)
        self.assertEqual(unknown, ou); self.assertEqual(proof, op)
        self.assertTrue(np.array_equal(matrix.get_data().toarray(), other.get_data().toarray()))
        full, _, _ = candidate.source.prepare(n, c, p, margin=raw, labels=y, weights=w)
        self.assertTrue(np.array_equal(matrix.get_data().toarray()[:, :123], full.get_data().toarray()))
        self.assertEqual(matrix.feature_names[0], 'history142_logit')
        self.assertEqual(matrix.get_base_margin().size, 0)
        model = xgb.Booster(candidate.protocol.learning()['parameters'], cache=[matrix])
        self.assertTrue(np.array_equal(model.predict(matrix, output_margin=True), np.zeros(len(y), np.float32)))
        self.assertTrue(np.array_equal(model.predict(matrix), np.full(len(y), .5, np.float32)))

    def test_resume_native_config_global_rounds_and_scores_exact(self):
        _, _, _, p, _, _, _, scales, selection, matrix, _, _ = self.fixture()
        params = candidate.protocol.learning()['parameters']
        whole = xgb.train(params, matrix, num_boost_round=6)
        model = xgb.Booster(params, cache=[matrix])
        sig = {'base_heads': {'fixture': True}}
        with tempfile.TemporaryDirectory(dir=candidate.v3.ROOT / 'data/work-state') as folder:
            path = Path(folder) / 'model.ubj'
            for completed in range(1, 7):
                model.update(matrix, iteration=completed - 1)
                model.set_attr(**candidate.adapter.attrs(sig, 'fixture', 'selection', 'fixture'))
                candidate.adapter.save_training_state(model)
                candidate.source.save_model(model, path)
                model = candidate.adapter.restore(path, candidate.v3.old.digest(path), sig, p, 'fixture',
                    selection, 'selection', scales, 'fixture', completed)
            self.assertEqual(whole.get_dump(dump_format='json'), model.get_dump(dump_format='json'))
            self.assertTrue(np.array_equal(whole.predict(matrix), model.predict(matrix)))
            for field in ('standalone_signature_sha256', 'standalone_parameters_json', 'standalone_scale_sha256',
                    'standalone_training_config_sha256', 'standalone_completed_rounds', 'standalone_scalar_b_added'):
                damaged = xgb.Booster(model_file=path); damaged.set_attr(**{field: 'other'})
                bad = Path(folder) / (field + '.ubj'); candidate.source.save_model(damaged, bad)
                with self.subTest(), self.assertRaises(ValueError):
                    candidate.adapter.restore(bad, candidate.v3.old.digest(bad), sig, p, 'fixture',
                        selection, 'selection', scales, 'fixture', 6)

    def test_800_rounds_manual_native_paths_and_forward_error_bound(self):
        _, _, y, _, _, _, _, _, selection, matrix, _, _ = self.fixture()
        model = xgb.train(candidate.protocol.learning()['parameters'], matrix, num_boost_round=800)
        proof = candidate.adapter.validate_model(model, selection, 800)
        self.assertEqual(proof['trees'], 800)
        result = direct.manual_paths(model, matrix, y)
        self.assertEqual(result['paths_checked'], int(y.sum()) * 800)
        self.assertTrue(result['all_per_row_bounds_passed'])
        candidate.adapter.scores(model, matrix)
        for rounds in (True, 0, 801):
            with self.subTest(), self.assertRaises(ValueError):
                candidate.adapter.validate_model(model, selection, rounds)

    def test_offset_schema_and_parameters_rejected_old_contract_preserved(self):
        *_, selection, matrix, _, _ = self.fixture()
        model = xgb.train(candidate.protocol.learning()['parameters'], matrix, num_boost_round=3)
        for key, value in (('base_score', .6), ('eta', .03), ('seed', 43), ('colsample_bynode', .5)):
            changed = model.copy(); changed.set_param({key: value})
            with self.subTest(), self.assertRaises(ValueError):
                candidate.adapter.validate_model(changed, selection, 3)
        with self.assertRaises(ValueError):
            candidate.previous.adapter.validate_model(model, selection, 3)
        matrix.set_base_margin(np.zeros(matrix.num_row(), np.float32))
        with self.assertRaises(ValueError):
            candidate.adapter.scores(model, matrix)

    def test_selection_scaler_and_input_changes_rejected(self):
        n, c, y, p, _, w, amounts, scales, selection, _, _, _ = self.fixture()
        for key, value in (('tree_feature_count', 128), ('tree_feature_names', selection['tree_feature_names'][::-1]),
                ('scalar_b_added', True), ('processor_sha256', 'other')):
            bad = deepcopy(selection); bad[key] = value
            with self.subTest(), self.assertRaises(ValueError):
                candidate.adapter.validate_selection(bad, p, 'fixture', 'fixture')
        for changed in (amounts[:, :5], amounts[:-1], np.full_like(amounts, np.nan)):
            with self.subTest(), self.assertRaises(ValueError):
                candidate.adapter.prepare(n, c, changed, p, selection, scales,
                    processor_sha='fixture', scale_sha='fixture', labels=y, weights=w)

    def test_stop_saves_partial_rounds_without_another_fit(self):
        _, _, _, _, _, _, _, _, selection, matrix, _, _ = self.fixture()
        model = xgb.Booster(candidate.protocol.learning()['parameters'], cache=[matrix])
        record = {'completed_rounds': 0, 'fit_rows': matrix.num_row(), 'round_training_seconds': [],
            'checkpoints': [], 'tree_component_started': False, 'actual_research_candidate_fits': 0,
            'signature': {'base_heads': {'fixture': True}}, 'processor_sha256': 'fixture',
            'selection_sha256': 'selection', 'amount_scale_sha256': 'fixture'}
        with tempfile.TemporaryDirectory(dir=candidate.v3.ROOT / 'data/work-state') as folder:
            folder = Path(folder); selected = folder / 'selection.json'
            candidate.v3.old.write_json(selected, selection)
            with patch.object(candidate, 'REPORT', folder / 'report.json'), \
                 patch.object(candidate, 'SELECTION', selected), patch.object(candidate, 'CHECKPOINT', folder / 'checkpoint.ubj'), \
                 patch.object(candidate.baseline.experiment, 'stopped', side_effect=[False, False, False, True]), \
                 redirect_stdout(io.StringIO()):
                self.assertFalse(candidate.fit(model, matrix, record))
            self.assertEqual(record['completed_rounds'], 3)
            self.assertEqual(record['actual_research_candidate_fits'], 1)
            self.assertEqual(len(record['round_training_seconds']), 3)
            self.assertEqual(xgb.Booster(model_file=folder / 'checkpoint.ubj').num_boosted_rounds(), 3)

    def test_stop_and_completed_guard_prevent_loading_or_training(self):
        with patch.object(candidate.baseline.experiment, 'stopped', return_value=True), \
             patch.object(candidate.protocol, 'specification', side_effect=AssertionError('No work after STOP')):
            candidate.run()
        record = {'stage': candidate.TERMINAL}
        with patch.object(candidate.baseline.experiment, 'stopped', return_value=False), \
             patch.object(candidate.protocol, 'specification', return_value={}), \
             patch.object(candidate.REPORT.__class__, 'exists', return_value=True), \
             patch.object(candidate.v3, 'read', return_value=record), patch.object(candidate, 'verify_completed') as verified, \
             patch.object(candidate.source, 'load_data', side_effect=AssertionError('No duplicate source load')), \
             patch.object(candidate, 'fit', side_effect=AssertionError('No duplicate fit')), redirect_stdout(io.StringIO()):
            candidate.run(); verified.assert_called_once_with(record)


if __name__ == '__main__':
    unittest.main()
