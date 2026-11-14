from contextlib import redirect_stdout
from copy import deepcopy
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
import experiment_bank_peer_fusion_context_only as candidate
import verify_bank_peer_fusion_context_only as direct

adapter, old = candidate.adapter, candidate.old


class ContextOnlyTests(unittest.TestCase):
    def fixture(self):
        names, cats, _ = candidate.source.schema()
        rng = np.random.default_rng(42)
        numeric = rng.normal(size=(256, 95))
        labels = np.tile([0, 1], 128)
        numeric[:, 0] = -6.
        numeric[:, 2] = labels
        vocab = [np.asarray([str(i) for i in range(n)]) for n in (8, 4, 7, 2, 7)]
        categories = np.column_stack([v[np.arange(256) % len(v)] for v in vocab])
        processor = candidate.baseline.context.fit_preprocessor(numeric, categories, names, cats)
        raw, weights, b = numeric[:, 0].astype(np.float32), np.ones(256, dtype=np.float32), 6.
        selected = adapter.manifest(processor, 'fixture')
        matrix, _, _ = adapter.prepare(numeric, categories, processor, selected,
            processor_sha='fixture', raw_margin=raw, b=b, labels=labels, weights=weights)
        return numeric, categories, labels, processor, raw, weights, b, selected, matrix

    def test_selected_columns_preserve_every_original_context_and_offset(self):
        n, c, y, p, raw, w, b, s, m = self.fixture()
        full, _, _ = old.prepare(n, c, p, raw_margin=raw, b=b, labels=y, weights=w)
        self.assertEqual(m.num_col(), 122)
        self.assertEqual(m.feature_names, full.feature_names[1:])
        self.assertEqual(m.feature_names[0], 'peer_normal18_novelty')
        self.assertNotIn('history142_logit', m.feature_names)
        self.assertTrue(np.array_equal(m.get_data().toarray(), full.get_data().toarray()[:, 1:]))
        self.assertTrue(np.array_equal(m.get_base_margin(), full.get_base_margin()))
        self.assertTrue(np.array_equal(m.get_weight(), full.get_weight()))
        independent, _, _ = direct.matrix(n, c, p, s, raw, b, y, w)
        self.assertTrue(np.array_equal(independent.get_data().toarray(), m.get_data().toarray()))

    def test_original_raw_schema_and_row_specific_margin_remain_required(self):
        n, c, _, p, raw, _, b, s, _ = self.fixture()
        for bad_n, bad_raw in ((n[:, 1:], raw), (n, raw + 1.), (n, None),
                               (n, raw.astype(np.float64)), (n, np.full_like(raw, np.nan))):
            with self.subTest(), self.assertRaises(ValueError):
                adapter.prepare(bad_n, c, p, s, processor_sha='fixture', raw_margin=bad_raw, b=b)

    def test_selection_rejects_version_reordering_processor_and_extra_column(self):
        _, _, _, p, _, _, _, s, _ = self.fixture()
        for key, value in (('format_version', 2), ('processor_sha256', 'other'),
                           ('tree_column_indices', list(range(122))),
                           ('mandatory_base_margin_preserved', False),
                           ('tree_feature_names', list(reversed(s['tree_feature_names'])))):
            bad = deepcopy(s)
            bad[key] = value
            with self.subTest(), self.assertRaises(ValueError):
                adapter.validate_selection(bad, p, 'fixture')

    def test_actual_split_support_excludes_base_feature_and_constants_do_not_force_fit(self):
        *_, m = self.fixture()
        support = old.past_support(m)
        self.assertTrue(support['tree_fit_supported'])
        self.assertNotIn('history142_logit', support['fields'])
        constant = xgb.DMatrix(np.zeros((256, 122), dtype=np.float32), label=m.get_label(),
            weight=m.get_weight(), base_margin=m.get_base_margin(),
            feature_names=m.feature_names, feature_types=m.feature_types, nthread=8)
        self.assertFalse(old.past_support(constant)['tree_fit_supported'])

    def test_model122_is_strict_and_original_model123_validator_stays_strict(self):
        n, c, y, p, raw, w, b, s, m = self.fixture()
        params = dict(candidate.source.protocol.PARAMETERS)
        model = xgb.train(params, m, num_boost_round=3)
        proof = adapter.validate_model(model, s, 3)
        self.assertEqual(proof['excluded_supervised_split_count'], 0)
        with self.assertRaises(ValueError):
            candidate.source.validate_model(model, p, 3)
        full, _, _ = old.prepare(n, c, p, raw_margin=raw, b=b, labels=y, weights=w)
        full_model = xgb.train(params, full, num_boost_round=3)
        candidate.source.validate_model(full_model, p, 3)
        with self.assertRaises(ValueError):
            adapter.validate_model(full_model, s, 3)
        for rounds in (True, 0, 4, 51):
            with self.subTest(), self.assertRaises(ValueError):
                adapter.validate_model(model, s, rounds)

    def test_fresh_zero_margin_context_and_independent_full_composition(self):
        _, _, _, _, raw, _, b, _, m = self.fixture()
        model = xgb.train(dict(candidate.source.protocol.PARAMETERS), m, num_boost_round=3)
        scores, proof = adapter.compose(model, m, raw_margin=raw, b=b)
        independent, delta, checked = direct.scores(model, m, raw, b)
        self.assertTrue(np.array_equal(scores, independent))
        self.assertTrue(np.array_equal(scores, expit(raw.astype(np.float64) + b + delta)))
        self.assertEqual(proof, checked)
        self.assertLessEqual(proof['maximum_absolute_context'], .06001)
        with self.assertRaises(ValueError):
            adapter.compose(model, m, raw_margin=raw, b=b + .1)

    def test_checkpoint_rejects_selection_scalar_heads_processor_and_signature_changes(self):
        _, _, _, p, _, _, _, s, m = self.fixture()
        model = xgb.train(dict(candidate.source.protocol.PARAMETERS), m, num_boost_round=2)
        sig = {'base_heads': {'fixture': True}, 'protocol': 'fixture'}
        model.set_attr(**adapter.attrs(sig, 'scalar', 'fixture', 'selection'))
        with tempfile.TemporaryDirectory(dir=candidate.v3.ROOT / 'data/work-state') as folder:
            path = Path(folder) / 'checkpoint.ubj'
            candidate.source.save_model(model, path)
            sha = candidate.v3.old.digest(path)
            restored = adapter.restore(path, sha, sig, 'scalar', p, 'fixture', s, 'selection', 2)
            self.assertTrue(np.array_equal(model.predict(m), restored.predict(m)))
            for changed_sig, scalar, proc, select in (
                    (sig, 'other', 'fixture', 'selection'), (sig, 'scalar', 'other', 'selection'),
                    (sig, 'scalar', 'fixture', 'other'),
                    ({**sig, 'base_heads': {'other': True}}, 'scalar', 'fixture', 'selection'),
                    ({**sig, 'protocol': 'other'}, 'scalar', 'fixture', 'selection')):
                with self.subTest(), self.assertRaises(ValueError):
                    adapter.restore(path, sha, changed_sig, scalar, p, proc, s, select, 2)

    def test_every_round_reload_matches_uninterrupted_context(self):
        _, _, _, p, raw, _, b, s, m = self.fixture()
        params = dict(candidate.source.protocol.PARAMETERS)
        whole = xgb.train(params, m, num_boost_round=5)
        sig = {'base_heads': {'fixture': True}}
        model = None
        with tempfile.TemporaryDirectory(dir=candidate.v3.ROOT / 'data/work-state') as folder:
            path = Path(folder) / 'checkpoint.ubj'
            for completed in range(1, 6):
                model = xgb.train(params, m, num_boost_round=1, xgb_model=model)
                model.set_attr(**adapter.attrs(sig, 'scalar', 'fixture', 'selection'))
                candidate.source.save_model(model, path)
                model = adapter.restore(path, candidate.v3.old.digest(path), sig, 'scalar', p,
                    'fixture', s, 'selection', completed)
            self.assertTrue(np.array_equal(adapter.compose(whole, m, raw_margin=raw, b=b)[0],
                                           adapter.compose(model, m, raw_margin=raw, b=b)[0]))

    def test_stop_and_completed_guards_never_start_fit_or_scalar_optimization(self):
        n, c, y, p, _, _, _, _, _ = self.fixture()
        original = {'base_heads': {'fixture': True}}
        data = (None, n, c, y, y.astype('S3'), n, c, y, y.astype('S3'), {}, original, p)
        sig = {'fixture': True}
        record = {'stage': 'completed_context_only_first_fold', 'signature': sig}
        with patch.object(candidate.baseline.experiment, 'stopped', return_value=True), \
             patch.object(candidate.protocol, 'specification', side_effect=AssertionError('No work after STOP')):
            candidate.run()
        with patch.object(candidate.baseline.experiment, 'stopped', return_value=False), \
             patch.object(candidate.protocol, 'specification', return_value={}), \
             patch.object(candidate.source, 'load_data', return_value=data), \
             patch.object(candidate, 'signature', return_value=sig), \
             patch.object(candidate.REPORT.__class__, 'exists', return_value=True), \
             patch.object(candidate.v3, 'read', return_value=record), \
             patch.object(candidate, 'verify_parts') as verified, \
             patch.object(candidate.old, 'scalar_fit', side_effect=AssertionError('Never refit b')), \
             patch.object(candidate.xgb, 'train', side_effect=AssertionError('No completed refit')), redirect_stdout(io.StringIO()):
            candidate.run()
            verified.assert_called_once_with(record)


if __name__ == '__main__':
    unittest.main()
