from pathlib import Path
import sys
import unittest

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))
from audit_bank_peer_normal_pair import maximal_flags


class PeerNormalPairBoundTests(unittest.TestCase):
    def test_all_inclusive_thresholds_within_budget_are_subsets_even_with_ties(self):
        y = np.array([1, 0, 0, 1, 0, 1, 0])
        scores = np.array([10., 9., 9., 9., 5., 3., 2.])
        for budget in range(5):
            upper, _ = maximal_flags(y, scores, budget)
            self.assertLessEqual(int(((y == 0) & upper).sum()), budget)
            for threshold in np.unique(scores):
                candidate = scores >= threshold
                if int(((y == 0) & candidate).sum()) <= budget:
                    self.assertTrue(np.all(~candidate | upper))
        upper, boundary = maximal_flags(y, scores, 1)
        self.assertEqual(boundary, 9.)
        np.testing.assert_array_equal(upper, [True, False, False, False, False, False, False])

    def test_budget_covering_every_negative_or_no_negatives_preserves_all_rows(self):
        for y, budget in (([1, 1], 0), ([1, 0, 1], 1)):
            upper, boundary = maximal_flags(np.array(y), np.arange(len(y)), budget)
            self.assertTrue(upper.all())
            self.assertIsNone(boundary)

    def test_invalid_population_scores_and_budget_fail(self):
        for y, scores, budget in (([1, 0], [1., np.nan], 0), ([1, 2], [1., 0.], 0),
                                  ([1, 0], [1.], 0), ([1], [-1.], 0), ([1], [1.], True),
                                  ([1], [1.], -1), ([], [], 0)):
            with self.assertRaises(ValueError): maximal_flags(np.array(y), np.array(scores), budget)


if __name__ == '__main__':
    unittest.main()
