"""Reusing a fitted head must retain its past boundary, inputs and exact scores."""
from pathlib import Path
import copy
import sys
import unittest

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))
import bank_peer_fusion_reuse as reuse


class FusionReuseTests(unittest.TestCase):
    def fixture(self):
        xf = np.arange(4 * 194, dtype=np.float32).reshape(4, 194)
        xd = np.arange(3 * 194, dtype=np.float32).reshape(3, 194) + 2
        yf, yd = np.array([0, 1, 0, 1]), np.array([1, 0, 1])
        tf, td = np.array([b'0.0', b'1.0', b'0.0', b'1.0']), np.array([b'1.0', b'0.0', b'2.0'])
        population = {'fit_positive_types': {'1.0': 2}, 'development_positive_types': {'1.0': 1},
                      'category_vocabulary_from_fit_only': {'2': [0., 1.]},
                      'raw_category_mappings': {'fund': {'0': 0, '1': 1}},
                      'fit_unknown_categories': {'fund_code': 0}}
        data = (xf, yf, tf, xd, yd, td, {}, copy.deepcopy(population))
        target = reuse.v3.array_digest(yf, yd[:2], tf, td[:2])
        fold = {'id': '2022Q1', 'fit_end': '20211231',
                'development_start': '20220101', 'development_end': '20220331'}
        plan = {'base_supervised': {'rounds': 8, 'parameters': {'seed': 42},
                                   'parameters_source_sha256': 'past-training'},
                'normal_protocol_sha256': 'normal-training'}
        block = {'reused_supervised_fold': '2022Q1', 'prediction_start': '20220101',
                 'prediction_end': '20220930', 'base_fit_end': '20211231',
                 'base_fit_rows': 4, 'base_fit_positives': 2, 'prediction_rows': 3,
                 'supervised_record_sha256': 'original-supervised'}
        unit = {'fold': fold, 'fit_rows': 4, 'normal_fit_rows': 2, 'target_sha256': target}
        normal_plan = {'folds': [unit]}
        base = {'fold': fold, 'configuration': {'rounds': 8, 'parameters': {'seed': 42}},
                'population': copy.deepcopy(population), 'target_sha256': target,
                'feature_sha256': reuse.v3.array_digest(xf[:, :142], xd[:2, :142])}
        history = {'stage': 'completed_window_history_unit', 'fit_rows': 4, 'development_rows': 2,
                   'fit_sample_rate': 1., 'completed_rounds': 8, 'serialized_predictions_verified': True,
                   'signature': {'base': base, 'training_protocol_sha256': 'past-training',
                                 'feature_names': list(reuse.experiment.peer.history.FEATURE_NAMES)}}
        peer_base = copy.deepcopy(base)
        peer_base['feature_sha256'] = reuse.v3.array_digest(xf, xd[:2])
        f, cf, af = reuse.experiment.extract(xf, 'peer-normal18')
        d, cd, ad = reuse.experiment.extract(xd[:2], 'peer-normal18')
        normal = {'stage': 'completed_peer_normal_unit', 'fit_rows': 4, 'normal_fit_rows': 2,
                  'development_rows': 2, 'development_positives': 1, 'normal_sample_rate': 1.,
                  'serialized_predictions_verified': True, 'initial_scores_from_fitted_memory': True,
                  'independent_reload_full_predictions_verified': True,
                  'signature': {'protocol_sha256': 'normal-training', 'configuration': 'peer-normal18',
                      'peer_source': {'base': peer_base, 'control_record_sha256': 'original-supervised',
                                      'feature_names': list(reuse.experiment.peer.FEATURE_NAMES)},
                      'extracted_features_sha256': reuse.v3.array_digest(f, d, cf, cd, af, ad)}}
        return plan, normal_plan, block, data, history, normal

    def test_reuse_requires_same_full_past_population_cutoff_and_completed_models(self):
        plan, normal_plan, block, _, history, normal = self.fixture()
        self.assertEqual(reuse.validate_records(plan, normal_plan, block, history, normal), normal_plan['folds'][0])
        for name, key, value in (('history', 'fit_rows', 3), ('history', 'fit_sample_rate', .5),
                                  ('history', 'completed_rounds', 7), ('history', 'stage', 'fitted'),
                                  ('normal', 'normal_fit_rows', 1), ('normal', 'normal_sample_rate', .5),
                                  ('normal', 'independent_reload_full_predictions_verified', False),
                                  ('normal', 'development_rows', 1)):
            h, n = copy.deepcopy(history), copy.deepcopy(normal)
            (h if name == 'history' else n)[key] = value
            with self.assertRaises(ValueError): reuse.validate_records(plan, normal_plan, block, h, n)
        bad = copy.deepcopy(block); bad['base_fit_end'] = '20220101'
        with self.assertRaises(ValueError): reuse.validate_records(plan, normal_plan, bad, history, normal)
        bad = copy.deepcopy(history); bad['signature']['base']['configuration']['parameters']['seed'] = 43
        with self.assertRaises(ValueError): reuse.validate_records(plan, normal_plan, block, bad, normal)
        bad = copy.deepcopy(normal); bad['signature']['peer_source']['base']['target_sha256'] = ''
        with self.assertRaises(ValueError): reuse.validate_records(plan, normal_plan, block, history, bad)

    def test_overlap_checks_both_feature_sets_and_every_original_label_in_order(self):
        _, _, _, data, history, normal = self.fixture()
        self.assertEqual(reuse.validate_overlap(data, history, normal)['rows'], 2)
        for index, column in ((0, 0), (3, 0), (3, 193)):
            bad = copy.deepcopy(data); bad[index][0, column] += .5
            with self.assertRaises(ValueError): reuse.validate_overlap(bad, history, normal)
        for index in (1, 2, 4, 5):
            bad = list(copy.deepcopy(data)); bad[index][[0, 1]] = bad[index][[1, 0]]
            with self.assertRaises(ValueError): reuse.validate_overlap(bad, history, normal)

    def test_extended_future_cannot_redefine_fit_only_categories_or_training_labels(self):
        _, _, _, data, history, normal = self.fixture()
        for key, value in (('category_vocabulary_from_fit_only', {'2': [0., 1., 99.]}),
                            ('raw_category_mappings', {'fund': {'0': 1, '1': 0}}),
                            ('fit_unknown_categories', {'fund_code': 1}),
                            ('fit_positive_types', {'1.0': 1})):
            bad = copy.deepcopy(data); bad[7][key] = value
            with self.assertRaises(ValueError): reuse.validate_overlap(bad, history, normal)

    def test_overlap_scores_must_be_exact_and_full_scores_must_be_valid(self):
        original = np.array([.1, .2], dtype=np.float32)
        full = np.array([.1, .2, .9], dtype=np.float32)
        reuse.validate_original_scores('history142', full, original)
        changed = full.copy(); changed[0] = np.nextafter(changed[0], np.float32(1))
        for name, actual, past in (('history142', changed, original), ('history142', full[:1], original),
                                  ('history142', full, original[::-1]), ('history142', full, original[:0]),
                                  ('history142', np.array([.1, .2, np.nan]), original),
                                  ('history142', np.array([.1, .2, 1.1]), original),
                                  ('peer-normal18', np.array([.1, .2, -.1]), original),
                                  ('unknown', full, original)):
            with self.assertRaises(ValueError): reuse.validate_original_scores(name, actual, past)
        reuse.validate_original_scores('peer-normal18', np.array([.1, .2, 8.], dtype=np.float32), original)


if __name__ == '__main__':
    unittest.main()
