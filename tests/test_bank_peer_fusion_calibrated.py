from contextlib import redirect_stdout
import io
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
from scipy.special import expit
import xgboost as xgb

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))
import experiment_bank_peer_fusion_calibrated as candidate


class CalibratedContextTests(unittest.TestCase):
    def fixture(self):
        names, categories, _ = candidate.source.schema()
        rng = np.random.default_rng(42)
        numeric = rng.normal(size=(256, 95))
        labels = np.tile([0, 1], 128)
        numeric[:, 0] = -6.
        numeric[:, 2] = labels
        vocab = [np.asarray([str(i) for i in range(n)]) for n in (6, 6, 6, 5, 5)]
        codes = np.column_stack([v[np.arange(256) % len(v)] for v in vocab])
        processor = candidate.baseline.context.fit_preprocessor(numeric, codes, names, categories)
        raw, weights = numeric[:, 0].astype(np.float32), np.ones(256, dtype=np.float32)
        b = candidate.scalar_fit(raw, labels, weights)['b']
        matrix, _, _ = candidate.prepare(numeric, codes, processor, raw_margin=raw,
                                         b=b, labels=labels, weights=weights)
        return numeric, codes, labels, processor, raw, weights, b, matrix

    def test_scalar_recovers_known_intercept_and_reduces_weighted_loss(self):
        _, _, y, _, raw, w, b, _ = self.fixture()
        self.assertAlmostEqual(b, 6., places=9)
        result = candidate.scalar_fit(raw, y, w)
        self.assertLess(result['weighted_logloss_after'], result['weighted_logloss_before'])
        self.assertLess(abs(result['normalized_gradient']), 1e-10)
        self.assertGreater(result['normalized_hessian'], 0.)
        w[y == 1] = 3.
        shifted = candidate.scalar_fit(raw, y, w)
        self.assertAlmostEqual(shifted['b'], 6. + np.log(3.), places=9)

    def test_scalar_refuses_missing_class_nonfinite_weight_and_outside_fixed_bracket(self):
        _, _, y, _, raw, w, _, _ = self.fixture()
        for bad_y, bad_w in ((np.zeros_like(y), w), (y, np.zeros_like(w)),
                             (y, np.full_like(w, np.nan)), (y[:-1], w)):
            with self.subTest(), self.assertRaises(ValueError):
                candidate.scalar_fit(raw, bad_y, bad_w)
        with self.assertRaisesRegex(ValueError, 'never expand'):
            candidate.scalar_fit(np.full_like(raw, -100.), y, w)

    def test_new_adapter_keeps_raw_contract_and_refuses_wrong_row_margin(self):
        n, c, y, p, raw, w, b, matrix = self.fixture()
        self.assertTrue(np.array_equal(matrix.get_base_margin(), candidate.training_margin(raw, b)))
        old, _, old_sha = candidate.source.prepare(n, c, p, margin=raw, labels=y, weights=w)
        _, _, new_sha = candidate.prepare(n, c, p, raw_margin=raw, b=b, labels=y, weights=w)
        self.assertEqual(old_sha, new_sha)
        self.assertTrue(np.array_equal(old.get_base_margin(), raw))
        with self.assertRaises(ValueError):
            candidate.source.prepare(n, c, p, margin=candidate.training_margin(raw, b))
        for bad in (None, raw.astype(np.float64), raw + 1., np.full_like(raw, np.nan)):
            with self.subTest(), self.assertRaises(ValueError):
                candidate.prepare(n, c, p, raw_margin=bad, b=b)

    def test_past_support_finds_context_and_constant_inputs_do_not_force_fit(self):
        *_, matrix = self.fixture()
        support = candidate.past_support(matrix)
        self.assertTrue(support['tree_fit_supported'])
        self.assertGreater(support['positive_gain_splits'], 0)
        constant = xgb.DMatrix(np.zeros((256, 123), dtype=np.float32), label=matrix.get_label(),
            weight=matrix.get_weight(), base_margin=matrix.get_base_margin(),
            feature_names=matrix.feature_names, feature_types=matrix.feature_types, nthread=8)
        unsupported = candidate.past_support(constant)
        self.assertFalse(unsupported['tree_fit_supported'])
        self.assertEqual(unsupported['eligible_splits'], 0)

    def test_scalar_separate_from_context_and_fresh_zero_matrix_prediction(self):
        _, _, _, p, raw, _, b, matrix = self.fixture()
        model = xgb.train(dict(candidate.source.protocol.PARAMETERS), matrix, num_boost_round=3)
        scores, proof = candidate.compose(model, matrix, raw_margin=raw, b=b)
        self.assertLessEqual(proof['maximum_absolute_context'], .06001)
        zero = xgb.DMatrix(matrix.get_data(), base_margin=np.zeros_like(raw),
            feature_names=matrix.feature_names, feature_types=matrix.feature_types, nthread=8)
        tree = model.predict(zero, output_margin=True).astype(np.float64)
        self.assertTrue(np.array_equal(scores, expit(raw.astype(np.float64) + b + tree)))
        self.assertGreater(np.max(np.abs((raw.astype(np.float64) + b + tree) - raw)), 1.)
        with self.assertRaises(ValueError):
            candidate.compose(model, matrix, raw_margin=raw, b=b + .1)
        self.assertTrue(np.array_equal(matrix.get_base_margin(), candidate.training_margin(raw, b)))
        candidate.source.validate_model(model, p, 3)

    def test_checkpoint_binding_refuses_scalar_protocol_processor_and_heads_tampering(self):
        _, _, _, p, _, _, _, matrix = self.fixture()
        model = xgb.train(dict(candidate.source.protocol.PARAMETERS), matrix, num_boost_round=2)
        sig = {'base_heads': {'fixture': True}, 'protocol_sha256': 'fixture'}
        model.set_attr(**candidate.attrs(sig, 'scalar', 'processor'))
        with tempfile.TemporaryDirectory(dir=candidate.v3.ROOT / 'data/work-state') as folder:
            path = Path(folder) / 'checkpoint.ubj'
            candidate.source.save_model(model, path)
            sha = candidate.v3.old.digest(path)
            restored = candidate.restore(path, sha, sig, 'scalar', p, 'processor', 2)
            self.assertTrue(np.array_equal(model.predict(matrix), restored.predict(matrix)))
            for changed, scalar, proc in ((sig, 'other', 'processor'), (sig, 'scalar', 'other'),
                ({**sig, 'protocol_sha256': 'other'}, 'scalar', 'processor'),
                ({**sig, 'base_heads': {'other': True}}, 'scalar', 'processor')):
                with self.subTest(), self.assertRaises(ValueError):
                    candidate.restore(path, sha, changed, scalar, p, proc, 2)

    def test_every_round_ubj_resume_matches_uninterrupted_context(self):
        _, _, _, p, raw, _, b, matrix = self.fixture()
        params = dict(candidate.source.protocol.PARAMETERS)
        whole = xgb.train(params, matrix, num_boost_round=5)
        sig = {'base_heads': {'fixture': True}}
        model = None
        with tempfile.TemporaryDirectory(dir=candidate.v3.ROOT / 'data/work-state') as folder:
            path = Path(folder) / 'checkpoint.ubj'
            for completed in range(1, 6):
                model = xgb.train(params, matrix, num_boost_round=1, xgb_model=model)
                model.set_attr(**candidate.attrs(sig, 'scalar', 'processor'))
                candidate.source.save_model(model, path)
                model = candidate.restore(path, candidate.v3.old.digest(path), sig, 'scalar', p, 'processor', completed)
            self.assertTrue(np.array_equal(candidate.compose(whole, matrix, raw_margin=raw, b=b)[0],
                                           candidate.compose(model, matrix, raw_margin=raw, b=b)[0]))

    def test_completed_and_stop_guards_never_start_new_fit(self):
        n, c, y, p, raw, w, b, matrix = self.fixture()
        original = {'base_heads': {'fixture': True}}
        data = (None, n, c, y, y.astype('S3'), n, c, y, y.astype('S3'), {}, original, p)
        sig = {'protocol_sha256': 'fixture', 'source_signature': original, 'base_heads': original['base_heads'],
               'code_sha256': 'fixture', 'xgboost_version': xgb.__version__, 'scipy_version': candidate.scipy.__version__}
        record = {'stage': 'completed_calibrated_first_fold', 'signature': sig}
        with patch.object(candidate.baseline.experiment, 'stopped', return_value=True), \
             patch.object(candidate.protocol, 'specification', side_effect=AssertionError('No work after STOP')):
            candidate.run()
        with patch.object(candidate.baseline.experiment, 'stopped', return_value=False), \
             patch.object(candidate.protocol, 'specification', return_value={}), \
             patch.object(candidate.source, 'load_data', return_value=data), \
             patch.object(candidate.REPORT.__class__, 'exists', return_value=True), \
             patch.object(candidate.v3, 'read', return_value=record), \
             patch.object(candidate.v3.old, 'digest', return_value='fixture'), \
             patch.object(candidate, 'verify_parts') as verified, \
             patch.object(candidate, 'scalar_fit', side_effect=AssertionError('No scalar refit')), \
             patch.object(candidate.xgb, 'train', side_effect=AssertionError('No tree refit')), redirect_stdout(io.StringIO()):
            candidate.run()
            verified.assert_called_once_with(record)


if __name__ == '__main__':
    unittest.main()
