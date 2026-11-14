import sys
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))
import experiment_bank_history_ensemble as experiment


class HistoryEnsembleTest(unittest.TestCase):
    def test_complementary_scores_recover_both_types_without_learning_weights(self):
        y = np.array([1, 1, 0, 0])
        t = np.array([b'1.0', b'7.0', b'', b''])
        score = experiment.combine({'history': np.array([.9, .2, .1, .1]),
                                    'deep': np.array([.2, .9, .1, .1])}, ['history', 'deep'])
        targets = {'precision': 1., 'recall': 1., 'each_observed_type_recall': 1., 'maximum_alert_rate': .5}
        result = experiment.v3.eligible_policy(y, t, score, targets)
        self.assertEqual((result['selected']['tp'], result['selected']['fp']), (2, 0))
        experiment.joint.verify_counts(y, t, score >= result['selected']['threshold'],
                                       experiment.v3.old.evaluate(y, t, score >= result['selected']['threshold']), targets)

    def test_mean_promotes_float32_before_summing_and_preserves_ties(self):
        scores = {'a': np.array([.9, .2], dtype=np.float32), 'b': np.array([.2, .9], dtype=np.float32)}
        result = experiment.combine(scores, ['a', 'b'])
        self.assertEqual(result.dtype, np.dtype('float64'))
        self.assertEqual(result[0], result[1])
        self.assertEqual(result[0], (float(scores['a'][0]) + float(scores['b'][0])) / 2)

    def test_malformed_or_reweighted_duplicate_heads_are_rejected(self):
        for parts in ({'a': [0.2], 'b': [0.3, .4]}, {'a': [0.2], 'b': [np.nan]},
                      {'a': [0.2], 'b': [1.01]}, {'a': [[.2]], 'b': [[.3]]}):
            with self.assertRaises(ValueError):
                experiment.combine(parts, ['a', 'b'])
        with self.assertRaises(ValueError):
            experiment.combine({'a': [.2]}, ['a', 'a'])

    def test_overall_success_does_not_hide_a_missed_observed_type(self):
        y = np.array([1, 1, 1, 1, 0])
        t = np.array([b'1.0', b'1.0', b'1.0', b'7.0', b''])
        s = np.array([.9, .9, .9, .01, .8])
        targets = {'precision': 1., 'recall': .75, 'each_observed_type_recall': .5, 'maximum_alert_rate': .8}
        result = experiment.gated.search(y, t, s, np.zeros(5), [1.], [0., .1], targets)
        self.assertIsNone(result['selected'])
        self.assertEqual(result['diagnostic']['tp'], 3)

    def test_completed_unit_cannot_resume_after_source_or_code_change(self):
        signature = {'population_sha256': 'old', 'code_sha256': 'same'}
        unit = {'stage': 'history_ensemble_configuration_completed', 'signature': signature}
        experiment.validate_unit(unit, signature)
        for changed in ({**signature, 'population_sha256': 'new'}, {**signature, 'code_sha256': 'new'}):
            with self.assertRaises(ValueError):
                experiment.validate_unit(unit, changed)

    def test_saved_scores_are_rejected_if_model_or_score_checksum_changed(self):
        unit = {'stage': 'done', 'serialized_predictions_verified': True, 'development_rows': 2,
                'runtime_model_changed': False, 'operational_release_ready': False,
                'artifact_path': 'fake', 'score_path': 'fake-score',
                'artifact_sha256': 'approved', 'score_sha256': 'approved'}
        with patch.object(experiment.v3.old, 'digest', return_value='changed'):
            with self.assertRaises(ValueError):
                experiment.verified_scores(unit, 'done', 2)


if __name__ == '__main__':
    unittest.main()
