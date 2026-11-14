import sys
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))
from audit_bank_peer_errors import ScoreCurve, check_contributions


class PeerErrorAuditTest(unittest.TestCase):
    def test_ties_are_included_whole_in_collision_counts(self):
        y = np.array([1, 0, 1, 0, 0])
        s = np.array([.8, .8, .9, .4, .1])
        point = ScoreCurve(y, s).at(.8)
        self.assertEqual((point['alerts'], point['tp'], point['fp']), (3, 2, 1))
        for threshold in np.unique(s):
            actual = ScoreCurve(y, s).at(threshold)
            flags = s >= threshold
            self.assertEqual(actual['alerts'], int(flags.sum()))
            self.assertEqual(actual['tp'], int(y[flags].sum()))

    def test_budget_cannot_split_ties_or_invent_zero_precision(self):
        curve = ScoreCurve(np.array([1, 0, 1]), np.array([.8, .8, .3]))
        point = curve.budget(1)
        self.assertEqual(point['alerts'], 0)
        self.assertIsNone(point['precision'])
        self.assertEqual(curve.budget(2)['alerts'], 2)

    def test_type_coverage_reports_normal_collision_and_budget_failure(self):
        curve = ScoreCurve(np.array([0, 0, 1, 1]), np.array([.9, .8, .7, .2]))
        mask = np.array([False, False, True, True])
        result = curve.coverage(mask, 1, .5)
        self.assertEqual(result['minimum_alert_point']['fp'], 2)
        self.assertIsNone(result['maximum_precision_with_coverage_and_alert_budget'])
        self.assertEqual(curve.coverage(mask, 2, 1.)['minimum_alert_point']['tp'], 2)

    def test_best_coverage_precision_checks_all_later_thresholds(self):
        curve = ScoreCurve(np.array([0, 1, 1]), np.array([.9, .8, .7]))
        result = curve.coverage(np.array([False, True, True]), 1, 1.)
        self.assertEqual(result['maximum_precision_with_coverage_and_alert_budget']['tp'], 2)

    def test_invalid_scores_and_negative_cohort_are_rejected(self):
        for scores in ([.3, np.nan], [-.1, .2], [.5, 1.1]):
            with self.assertRaises(ValueError): ScoreCurve(np.array([0, 1]), np.array(scores))
        curve = ScoreCurve(np.array([0, 1]), np.array([.3, .5]))
        with self.assertRaises(ValueError): curve.coverage(np.array([True, False]), 1, 1.)

    def test_contributions_reconstruct_margin_not_probability(self):
        margin = np.array([2., -1.])
        score = 1 / (1 + np.exp(-margin))
        values = np.array([[1., .5, .5], [-2., .5, .5]])
        self.assertEqual(check_contributions(values, margin, score, 2), 0.)
        with self.assertRaises(ValueError): check_contributions(values, score, score, 2)
        with self.assertRaises(ValueError): check_contributions(values, margin, score + .1, 2)


if __name__ == '__main__':
    unittest.main()
