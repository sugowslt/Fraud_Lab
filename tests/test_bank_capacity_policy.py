import sys
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))
from select_bank_capacity_policy import eligible_policy


class CapacityPolicyTest(unittest.TestCase):
    def test_score_ties_cannot_be_partially_alerted(self):
        y = np.array([1, 0, 0, 0])
        kind = np.array([b'1', b'0', b'0', b'0'])
        scores = np.array([.9, .9, .2, .1])
        targets = {'precision': .9, 'recall': .8, 'each_observed_type_recall': .5, 'maximum_alert_rate': 1.0}
        result = eligible_policy(y, kind, scores, targets)
        self.assertIsNone(result['selected'])
        self.assertEqual(result['distinct_thresholds_checked'], 3)

    def test_high_overall_recall_cannot_hide_missing_type(self):
        y = np.r_[np.ones(10), np.zeros(10)]
        kind = np.array([b'1'] * 9 + [b'2'] + [b'0'] * 10)
        scores = np.r_[np.repeat(.9, 9), .1, np.repeat(.2, 10)]
        targets = {'precision': .9, 'recall': .8, 'each_observed_type_recall': .5, 'maximum_alert_rate': 1.0}
        self.assertIsNone(eligible_policy(y, kind, scores, targets)['selected'])

    def test_eligible_common_threshold_keeps_full_counts(self):
        y = np.array([1, 1, 0, 0, 0])
        kind = np.array([b'1', b'2', b'0', b'0', b'0'])
        targets = {'precision': .9, 'recall': .8, 'each_observed_type_recall': .5, 'maximum_alert_rate': .4}
        result = eligible_policy(y, kind, np.array([.8, .7, .2, .1, .05]), targets)
        self.assertEqual(result['selected'], {'threshold': .7, 'tp': 2, 'fp': 0})
        targets['maximum_alert_rate'] = .2
        self.assertIsNone(eligible_policy(y, kind, np.array([.8, .7, .2, .1, .05]), targets)['selected'])


if __name__ == '__main__':
    unittest.main()
