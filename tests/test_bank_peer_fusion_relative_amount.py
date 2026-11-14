from contextlib import redirect_stdout
from copy import deepcopy
import io
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch
import numpy as np
import xgboost as xgb

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))
import experiment_bank_peer_fusion_relative_amount as candidate
import verify_bank_peer_fusion_relative_amount as direct
import test_bank_peer_fusion_context_only as context_fixture

adapter = candidate.adapter


class RelativeAmountTests(unittest.TestCase):
    def fixture(self):
        n, c, y, p, raw, w, b, original, old_matrix = context_fixture.ContextOnlyTests().fixture()
        amounts = np.random.default_rng(7).normal(size=(256, 6)).astype(np.float32)
        amounts[:, 4:] = np.random.default_rng(8).uniform(size=(256, 2)).astype(np.float32)
        scales = adapter.scale_arrays(amounts)
        selection = adapter.manifest(p, 'fixture', 'fixture')
        matrix, _, _ = adapter.prepare(n, c, amounts, p, selection, scales,
            processor_sha='fixture', scale_sha='fixture', raw_margin=raw, b=b, labels=y, weights=w)
        return n, c, y, p, raw, w, b, amounts, scales, selection, matrix, old_matrix

    def test_original122_and_six_scaled_values_and_offsets_are_exact(self):
        n, c, y, p, raw, w, b, amounts, scales, selection, m, old = self.fixture()
        values = m.get_data().toarray()
        self.assertEqual(m.num_col(), 128)
        self.assertTrue(np.array_equal(values[:, :122], old.get_data().toarray()))
        self.assertTrue(np.array_equal(m.get_base_margin(), old.get_base_margin()))
        self.assertTrue(np.array_equal(m.get_weight(), w))
        self.assertTrue(np.array_equal(m.get_label(), y))
        independent, _, _ = direct.matrix(n, c, amounts, p, selection, scales, raw, b, y, w)
        self.assertTrue(np.array_equal(values, independent.get_data().toarray()))

    def test_scaler_is_past_only_float64_nonpickle_and_constant_safe(self):
        amounts = np.arange(600, dtype=np.float32).reshape(100, 6)
        amounts[:, 4:] = np.linspace(0., 1., 100, dtype=np.float32)[:, None]
        amounts[:, 2] = 1.
        scales = adapter.scale_arrays(amounts)
        mean, scale = adapter.validate_scale(scales)
        self.assertTrue(np.array_equal(mean, amounts.mean(axis=0, dtype=np.float64)))
        self.assertEqual(scale[2], 1.)
        self.assertEqual(scales['fit_values_sha256'].item(), candidate.v3.array_digest(amounts))
        for key, value in (('format_version', np.asarray(2, dtype=np.int32)), ('mean', mean.astype(np.float32)),
                           ('scale', np.zeros(6)), ('names', scales['names'][::-1]),
                           ('source_arrays_sha256', np.asarray('0' * 64))):
            bad = deepcopy(scales); bad[key] = value
            with self.subTest(), self.assertRaises(ValueError):
                adapter.validate_scale(bad)

    def test_selection_binding_rejects_schema_scaler_processor_and_version(self):
        _, _, _, p, _, _, _, _, _, selection, _, _ = self.fixture()
        for key, value in (('format_version', 2), ('processor_sha256', 'other'),
                           ('amount_scale_sha256', 'other'), ('tree_feature_count', 129),
                           ('tree_feature_names', selection['tree_feature_names'][::-1])):
            bad = deepcopy(selection); bad[key] = value
            with self.subTest(), self.assertRaises(ValueError):
                adapter.validate_selection(bad, p, 'fixture', 'fixture')

    def test_prepare_rejects_removed_context_invalid_amounts_and_margin(self):
        n, c, _, p, raw, _, b, amounts, scales, s, _, _ = self.fixture()
        for numeric, amount, margin in ((n[:, 1:], amounts, raw), (n, amounts[:, :5], raw),
                (n, amounts[:-1], raw), (n, np.full_like(amounts, np.nan), raw),
                (n, amounts, raw + 1.), (n, amounts, None)):
            with self.subTest(), self.assertRaises(ValueError):
                adapter.prepare(numeric, c, amount, p, s, scales,
                    processor_sha='fixture', scale_sha='fixture', raw_margin=margin, b=b)

    def test_model128_and_original122_remain_separate_strict_contracts(self):
        *_, scales, s, m, old_matrix = self.fixture()
        params = dict(candidate.protocol.learning()['parameters'])
        model = xgb.train(params, m, num_boost_round=3)
        proof = adapter.validate_model(model, s, 3)
        self.assertEqual(proof['trees'], 3)
        self.assertEqual(proof['excluded_base_score_splits'], 0)
        with self.assertRaises(ValueError):
            candidate.original.adapter.validate_model(model, s['original_selection'], 3)
        old_model = xgb.train(params, old_matrix, num_boost_round=3)
        with self.assertRaises(ValueError):
            adapter.validate_model(old_model, s, 3)
        for rounds in (True, 0, 4, 51):
            with self.subTest(), self.assertRaises(ValueError):
                adapter.validate_model(model, s, rounds)

    def test_independent_full_scores_and_context_bound(self):
        _, _, _, _, raw, _, b, _, _, _, m, _ = self.fixture()
        model = xgb.train(dict(candidate.protocol.learning()['parameters']), m, num_boost_round=3)
        actual, proof = adapter.compose(model, m, raw_margin=raw, b=b)
        independent, _, reference = direct.direct.scores(model, m, raw, b)
        self.assertTrue(np.array_equal(actual, independent))
        self.assertEqual(proof, reference)
        self.assertLessEqual(proof['maximum_absolute_context'], .06001)
        with self.assertRaises(ValueError):
            adapter.compose(model, m, raw_margin=raw, b=b + .1)

    def test_checkpoint_binding_and_resume_match_uninterrupted(self):
        _, _, _, p, raw, _, b, _, scales, s, m, _ = self.fixture()
        params = dict(candidate.protocol.learning()['parameters'])
        whole = xgb.train(params, m, num_boost_round=4)
        sig = {'base_heads': {'fixture': True}, 'protocol': 'fixture'}
        model = None
        with tempfile.TemporaryDirectory(dir=candidate.v3.ROOT / 'data/work-state') as folder:
            path = Path(folder) / 'checkpoint.ubj'
            for completed in range(1, 5):
                model = xgb.train(params, m, num_boost_round=1, xgb_model=model)
                model.set_attr(**adapter.attrs(sig, 'scalar', 'fixture', 'selection', 'fixture'))
                candidate.source.save_model(model, path)
                sha = candidate.v3.old.digest(path)
                model = adapter.restore(path, sha, sig, 'scalar', p, 'fixture', s, 'selection', scales, 'fixture', completed)
            self.assertTrue(np.array_equal(adapter.compose(whole, m, raw_margin=raw, b=b)[0],
                adapter.compose(model, m, raw_margin=raw, b=b)[0]))
            for scalar, processor, selection, scale in (('other', 'fixture', 'selection', 'fixture'),
                    ('scalar', 'other', 'selection', 'fixture'), ('scalar', 'fixture', 'other', 'fixture'),
                    ('scalar', 'fixture', 'selection', 'other')):
                with self.subTest(), self.assertRaises(ValueError):
                    adapter.restore(path, sha, sig, scalar, p, processor, s, selection, scales, scale, 4)
            with self.assertRaises(ValueError):
                adapter.restore(path, sha, {**sig, 'base_heads': {}}, 'scalar', p, 'fixture', s, 'selection', scales, 'fixture', 4)
            saved_scale = Path(folder) / 'scale.npz'
            candidate.support.residual.previous.save_npz(saved_scale, scales)
            loaded = adapter.load_scale(saved_scale, candidate.v3.old.digest(saved_scale))
            self.assertTrue(all(np.array_equal(value, loaded[key]) for key, value in scales.items()))

    def test_stop_and_completed_guard_run_before_source_load_or_fit(self):
        with patch.object(candidate.baseline.experiment, 'stopped', return_value=True), \
             patch.object(candidate.protocol, 'specification', side_effect=AssertionError('No work after STOP')):
            candidate.run()
        record = {'stage': 'completed_relative_amount_first_fold'}
        with patch.object(candidate.baseline.experiment, 'stopped', return_value=False), \
             patch.object(candidate.protocol, 'specification', return_value={}), \
             patch.object(candidate.REPORT.__class__, 'exists', return_value=True), \
             patch.object(candidate.v3, 'read', return_value=record), \
             patch.object(candidate, 'verify_completed') as verified, \
             patch.object(candidate.source, 'load_data', side_effect=AssertionError('No completed source load')), \
             patch.object(candidate.xgb, 'train', side_effect=AssertionError('No completed refit')), redirect_stdout(io.StringIO()):
            candidate.run()
            verified.assert_called_once_with(record)


if __name__ == '__main__':
    unittest.main()
