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
import audit_bank_peer_fusion_calibrated as audit
import bank_peer_fusion_context_only_protocol as next_plan


class CalibratedAuditTests(unittest.TestCase):
    def fixture(self):
        names, categories, _ = audit.candidate.source.schema()
        rng = np.random.default_rng(42)
        numeric = rng.normal(size=(192, 95))
        labels = np.tile([0, 1], 96)
        numeric[:, 0] = -6.
        numeric[:, 2] = labels
        vocab = [np.asarray([str(i) for i in range(n)]) for n in (6, 6, 6, 5, 5)]
        codes = np.column_stack([v[np.arange(192) % len(v)] for v in vocab])
        processor = audit.candidate.baseline.context.fit_preprocessor(numeric, codes, names, categories)
        raw = numeric[:, 0].astype(np.float32)
        matrix, _, _ = audit.candidate.prepare(numeric, codes, processor, raw_margin=raw,
                                               b=6., labels=labels, weights=np.ones(192))
        return numeric, codes, labels, processor, raw, matrix

    def test_source_order_groups_first_seen_institution_sender_within_each_day(self):
        rows = [dict(event_date='20220101', sender_bank='A', sender='1', rowid=1),
                dict(event_date='20220101', sender_bank='B', sender='1', rowid=2),
                dict(event_date='20220101', sender_bank='A', sender='1', rowid=3),
                dict(event_date='20220101', sender_bank='A', sender='2', rowid=4),
                dict(event_date='20220102', sender_bank='B', sender='1', rowid=5),
                dict(event_date='20220102', sender_bank='A', sender='1', rowid=6)]
        self.assertEqual([r['rowid'] for r in audit.ordered_daily(rows)], [1, 3, 2, 4, 5, 6])

    def test_inclusive_normal_ranks_keep_ties_whole_and_reject_misalignment(self):
        y = np.array([0, 0, 0, 1, 1])
        s = np.array([.9, .5, .5, .5, .8])
        self.assertEqual(audit.negative_ranks(y, s).tolist(), [1, 3, 3, 3, 1])
        with self.assertRaises(ValueError):
            audit.negative_ranks(y[:-1], s)

    def test_manual_tree_path_uses_float32_strict_cut_and_requires_complete_row(self):
        tree = {'nodeid': 0, 'split': 'x', 'split_condition': .3, 'yes': 1, 'no': 2,
                'children': [{'nodeid': 1, 'leaf': -.02}, {'nodeid': 2, 'leaf': .02}]}
        ids, values, paths = audit.traverse([tree], np.array([.3], dtype=np.float32), ['x'])
        self.assertEqual(ids.tolist(), [2])
        self.assertEqual(paths[0]['decisions'][0]['child'], 2)
        self.assertEqual(values[0], float(np.float32(.02)))
        for row in (np.array([.3]), np.array([np.nan], dtype=np.float32), np.array([], dtype=np.float32)):
            with self.subTest(), self.assertRaises(ValueError):
                audit.traverse([tree], row, ['x'])

    def test_native_all50_leaf_paths_and_contributions_reconstruct_separate_context(self):
        _, _, _, processor, raw, matrix = self.fixture()
        model = xgb.train(dict(audit.candidate.source.protocol.PARAMETERS), matrix, num_boost_round=50)
        zero, delta, leaves = audit.tree_outputs(model, matrix)
        trees, structure = audit.tree_structure(model, processor)
        self.assertEqual(structure['trees'], 50)
        self.assertGreater(structure['split_nodes'], 0)
        selected = np.array([0, 1, 2, 3], dtype=np.int32)
        subset = zero.slice(selected)
        encoded = subset.get_data().toarray().astype(np.float32)
        for j, i in enumerate(selected):
            ids, values, _ = audit.traverse(trees, encoded[j], matrix.feature_names)
            self.assertTrue(np.array_equal(ids, leaves[i]))
            self.assertLess(abs(values.sum() - delta[i]), 1e-5)
        contributions = model.predict(subset, pred_contribs=True, approx_contribs=False)
        self.assertEqual(contributions.shape, (4, 124))
        self.assertLess(np.max(np.abs(contributions.sum(axis=1, dtype=np.float64) - delta[selected])), 1e-5)
        self.assertTrue(np.array_equal(matrix.get_base_margin(), audit.candidate.training_margin(raw, 6.)))

    def test_population_separates_scalar_order_and_weighted_group_loss(self):
        y = np.array([0, 0, 1, 1], dtype=np.uint8)
        kinds = np.array([b'0.0', b'0.0', b'1.0', b'1.0'])
        raw = np.array([-4., -2., 1., 2.], dtype=np.float32)
        correction = np.array([-.2, -.1, -.3, .2])
        weights = np.array([1., 1., 3., 3.], dtype=np.float32)
        targets = {'precision': .9, 'recall': .8, 'each_observed_type_recall': .5, 'maximum_alert_rate': .9}
        scores, _, report = audit.population(y, kinds, raw, 2., correction, expit(raw.astype(np.float64)), targets, weights)
        self.assertEqual(report['scalar_adjacent_order_inversions'], 0)
        self.assertTrue(report['margin_scalar_diagnostic_flags_equal'])
        self.assertEqual(report['groups']['normal']['weight_sum'], 2.)
        self.assertEqual(report['groups']['positive']['weight_sum'], 6.)
        manual = np.logaddexp(0., raw.astype(np.float64) + 2. + correction) - y * (raw.astype(np.float64) + 2. + correction)
        self.assertAlmostEqual(report['groups']['positive']['weighted_loss_full'], float(manual[y == 1].mean()))
        self.assertTrue(np.array_equal(scores['full_context'], expit(raw.astype(np.float64) + 2. + correction)))

    def test_all_four_exchange_masks_include_positive_and_normal_changes(self):
        labels = np.array([1, 1, 0, 0])
        result = audit.exchange_masks(labels, np.array([True, False, False, True]),
                                      np.array([False, True, True, False]))
        self.assertEqual([int(mask.sum()) for mask in result.values()], [1, 1, 1, 1])
        with self.assertRaises(ValueError):
            audit.exchange_masks(labels, np.ones(4), np.ones(4, dtype=bool))

    def test_categorical_encoded_feature_recovers_original_vocabulary_value(self):
        _, _, _, processor, _, _ = self.fixture()
        name = processor['category_names'][0] + '__onehot_2'
        decoded = audit.feature_info(name, processor)
        self.assertEqual(decoded['value'], str(processor['vocabularies'][0][2]))
        self.assertEqual(decoded['kind'], 'category_onehot')
        with self.assertRaises(ValueError):
            audit.feature_info('missing', processor)

    def test_stop_and_completed_audit_guards_never_load_or_fit(self):
        with patch.object(audit.candidate.baseline.experiment, 'stopped', return_value=True), \
             patch.object(audit, 'load', side_effect=AssertionError('No work after STOP')):
            audit.run()
        with patch.object(audit.candidate.baseline.experiment, 'stopped', return_value=False), \
             patch.object(audit.REPORT.__class__, 'exists', return_value=True), \
             patch.object(audit, 'load', side_effect=AssertionError('No repeated audit')):
            with self.assertRaisesRegex(ValueError, 'use verifier'):
                audit.run()

    def test_next_ablation_retains_novelty_and_context_but_only_removes_duplicate_score_split(self):
        _, _, _, processor, _, _ = self.fixture()
        full = audit.candidate.source.feature_names(processor)
        selected = next_plan.allowed_features(full)
        self.assertEqual(len(selected), 122)
        self.assertEqual(selected, full[1:])
        self.assertEqual(selected[0], 'peer_normal18_novelty')
        self.assertNotIn('history142_logit', selected)
        self.assertEqual(full[0], 'history142_logit')
        for wrong in (full[:-1], [full[1], full[0]] + full[2:], [full[0]] * 123):
            with self.subTest(), self.assertRaises(ValueError):
                next_plan.allowed_features(wrong)


if __name__ == '__main__':
    unittest.main()
