import sys
from pathlib import Path
import unittest

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))
import experiment_bank_peer_normal as experiment


class PeerNormalExperimentTests(unittest.TestCase):
    def test_extract_preserves_original_rows_and_exact_named_columns(self):
        source = np.arange(3 * 194).reshape(3, 194)
        values, contexts, flags = experiment.extract(source, 'peer-normal18')
        self.assertEqual(values.shape, (3, 18))
        for names, actual in ((experiment.normal.FEATURES, values),
                              (experiment.normal.CONTEXT, contexts),
                              (experiment.normal.AVAILABILITY, flags)):
            for j, name in enumerate(names):
                np.testing.assert_array_equal(actual[:, j], source[:, experiment.peer.FEATURE_NAMES.index(name)])
        with self.assertRaises(ValueError): experiment.extract(source[:, :142], 'peer-normal18')

    def test_frozen_protocol_matches_features_parameters_and_original_boundaries(self):
        plan, _, parent, _ = experiment.specification()
        self.assertEqual([f['fold'] for f in plan['folds']], parent['selection_folds'])
        self.assertEqual([c['feature_names'] for c in plan['configurations']],
                         [list(v) for v in experiment.normal.CONFIGURATIONS.values()])
        self.assertEqual(plan['method']['shrinkage_normal_rows'], 500)
        self.assertEqual(plan['method']['covariance_diagonal_ridge'], .001)
        self.assertTrue(all(f['fold']['development_end'] < '20240101' for f in plan['folds']))

    def test_target_validation_recounts_union_and_cannot_hide_failed_type(self):
        y = np.array([1, 1, 0, 0])
        kinds = np.array([b'1.0', b'7.0', b'0.0', b'0.0'])
        supervised, novelty = np.array([.9, .1, .2, .1]), np.array([0., 5., 0., 0.])
        targets = {'precision': .9, 'recall': .8, 'each_observed_type_recall': .5, 'maximum_alert_rate': .5}
        policy = {'supervised_threshold': .8, 'novelty_threshold': 4., 'tp': 2, 'fp': 0}
        search = {'selected': policy, 'diagnostic': policy}
        result = experiment.outcome(y, kinds, supervised, novelty, search, targets)
        self.assertEqual(result['selected']['evaluation']['confusion'], {'tp': 2, 'fp': 0, 'fn': 0, 'tn': 2})
        failed = dict(policy, novelty_threshold=None, tp=1)
        with self.assertRaises(ValueError): experiment.outcome(y, kinds, supervised, novelty,
                                                               {'selected': failed, 'diagnostic': None}, targets)


if __name__ == '__main__':
    unittest.main()
