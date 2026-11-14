"""Guard full-past supervised reuse, normal-only populations and safe pausing."""
from pathlib import Path
import copy
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))
import prepare_bank_peer_fusion_normal_block as prepared


class NormalFusionBlockTests(unittest.TestCase):
    def fixture(self):
        xf = np.arange(3 * 194, dtype=np.float32).reshape(3, 194)
        xd = np.arange(4 * 194, dtype=np.float32).reshape(4, 194) + 2
        yf, yd = np.array([0, 1, 0]), np.array([1, 0, 1, 0])
        tf, td = np.array([b'0.0', b'1.0', b'0.0']), np.array([b'1.0', b'0.0', b'2.0', b'0.0'])
        population = {'fit_positive_types': {'1.0': 1}, 'category_vocabulary_from_fit_only': {'2': [0.]},
                      'raw_category_mappings': {'fund': {'0': 0}}, 'fit_unknown_categories': {'fund_code': 0}}
        data = (xf, yf, tf, xd, yd, td, {}, copy.deepcopy(population))
        plan = {'base_supervised': {'rounds': 8, 'parameters': {'seed': 42}, 'parameters_source_sha256': 'past'}}
        block = {'base_fit_rows': 3, 'base_fit_positives': 1, 'base_fit_end': '20220930',
                 'reused_supervised_fold': '2022Q4', 'prediction_start': '20221001', 'prediction_end': '20230331'}
        record = {'stage': 'completed_window_history_unit', 'fit_sample_rate': 1., 'fit_rows': 3,
                  'serialized_predictions_verified': True, 'development_rows': 2, 'completed_rounds': 8,
                  'signature': {'training_protocol_sha256': 'past',
                    'feature_names': list(prepared.experiment.peer.history.FEATURE_NAMES),
                    'base': {'fold': {'id': '2022Q4', 'fit_end': '20220930',
                        'development_start': '20221001', 'development_end': '20221231'},
                      'configuration': {'rounds': 8, 'parameters': {'seed': 42}}, 'population': population,
                      'target_sha256': prepared.v3.array_digest(yf, yd[:2], tf, td[:2]),
                      'feature_sha256': prepared.v3.array_digest(xf[:, :142], xd[:2, :142])}}}
        return plan, block, data, record

    def test_reused_supervisor_requires_original_past_features_labels_and_boundary(self):
        plan, block, data, record = self.fixture()
        self.assertEqual(prepared.validate_supervised(plan, block, data, record)['rows'], 2)
        for key, value in (('fit_sample_rate', .5), ('fit_rows', 2), ('completed_rounds', 7),
                            ('development_rows', 5), ('development_rows', True), ('stage', 'fitted')):
            bad = copy.deepcopy(record); bad[key] = value
            with self.assertRaises(ValueError): prepared.validate_supervised(plan, block, data, bad)
        for index in (1, 2, 4, 5):
            bad = list(copy.deepcopy(data)); bad[index][[0, 1]] = bad[index][[1, 0]]
            with self.assertRaises(ValueError): prepared.validate_supervised(plan, block, bad, record)
        bad = copy.deepcopy(data); bad[3][0, 141] += .5
        with self.assertRaises(ValueError): prepared.validate_supervised(plan, block, bad, record)
        bad = copy.deepcopy(record); bad['signature']['base']['fold']['fit_end'] = '20221001'
        with self.assertRaises(ValueError): prepared.validate_supervised(plan, block, data, bad)

    def test_normal_reference_must_account_for_every_and_only_past_normal_row(self):
        _, _, data, _ = self.fixture()
        model = SimpleNamespace(configuration='peer-normal18', fit_rows=3, normal_rows=2,
            shrinkage=500, ridge=.001, partition_counts={0: 2}, context_counts={(0, 1, 1, 0): 2},
            fallback=SimpleNamespace(reference=np.zeros(2)))
        head = {'normal_fit_rows': 2, 'partition_normal_counts': {'0': 2}}
        normal_plan = {'method': {'shrinkage_normal_rows': 500, 'covariance_diagonal_ridge': .001}}
        prepared.verify_normal_population(model, data, head, normal_plan)
        for key, value in (('fit_rows', 2), ('normal_rows', 3), ('shrinkage', 100), ('ridge', .01),
                            ('partition_counts', {0: 1}), ('context_counts', {(0, 1, 1, 0): 1}),
                            ('fallback', SimpleNamespace(reference=np.zeros(1)))):
            bad = copy.deepcopy(model); setattr(bad, key, value)
            with self.assertRaises(ValueError): prepared.verify_normal_population(bad, data, head, normal_plan)
        bad = list(copy.deepcopy(data)); bad[1] = np.zeros(3, dtype=np.uint8)
        with self.assertRaises(ValueError): prepared.verify_normal_population(model, bad, head, normal_plan)

    def test_saved_prediction_reuse_rejects_orphans_and_changed_values_without_overwriting(self):
        with tempfile.TemporaryDirectory(dir=prepared.v3.ROOT / 'data/work-state') as directory:
            path = Path(directory) / 'scores.npy'
            head = {'configuration': 'peer-normal18'}
            values = np.array([0., 2., 8.])
            prepared.persist_scores(head, values, path)
            original = path.read_bytes()
            prepared.persist_scores(head, values.copy(), path)
            with self.assertRaises(ValueError):
                prepared.persist_scores({'configuration': 'peer-normal18'}, values, path)
            changed = values.copy(); changed[1] = np.nextafter(changed[1], 3.)
            with self.assertRaises(ValueError): prepared.persist_scores(head, changed, path)
            self.assertEqual(path.read_bytes(), original)

    def test_stop_before_unit_never_loads_training_data_or_starts_a_fit(self):
        with patch.object(prepared.experiment, 'stopped', return_value=True), \
                patch.object(prepared, 'load_block', side_effect=AssertionError('must not load after stop')):
            prepared.run('20221001')
        with self.assertRaises(ValueError): prepared.record_path('20240101')


if __name__ == '__main__':
    unittest.main()
