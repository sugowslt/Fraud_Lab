import unittest
import numpy as np
from audit_c5_failures import feature_collisions, reach_targets, tied_scores, load_split


class FailureAuditTests(unittest.TestCase):
    def test_recall_threshold_includes_entire_tie(self):
        y = np.array([1, 1, 0, 0]);p = np.array([.9, .8, .8, .1]);t = np.array([5, 5, 0, 0])
        r = reach_targets(y, p, t)['overall_80']
        self.assertEqual((r['tp'], r['fp'], r['fn']), (2, 1, 0))

    def test_type_goal_not_aggregate_goal(self):
        y = np.array([1, 1, 1, 0]);p = np.array([.9, .8, .1, .5]);t = np.array([1, 1, 3, 0])
        r = reach_targets(y, p, t)['type_3_50']
        self.assertEqual((r['tp'], r['fp']), (3, 1))

    def test_input_collision_requires_identical_categories(self):
        x = np.array([[0., 1.], [-0., 1.], [0., 1.]], np.float32)
        c = np.array([[2], [2], [3]], np.int64)
        r = feature_collisions(x, c, np.array([1, 0, 0]))
        self.assertEqual(r, {'unique_inputs': 2, 'mixed_label_groups': 1, 'positive_rows_in_mixed_groups': 1, 'negative_rows_in_mixed_groups': 1})

    def test_tied_counts_conserve_labels(self):
        r = tied_scores(np.array([1, 0, 1]), np.array([.8, .8, .1]))
        self.assertEqual(r['unique'], 2)
        self.assertEqual(r['largest_groups'][0], {'score': .8, 'rows': 2, 'positive': 1, 'negative': 1})

    def test_large_category_codes_do_not_collapse(self):
        r = feature_collisions(np.zeros((2, 1), np.float32), np.array([[16777216], [16777217]], np.int64), np.array([1, 0]))
        self.assertEqual(r['unique_inputs'], 2)
        self.assertEqual(r['mixed_label_groups'], 0)

    def test_evaluation_access_rejected_before_io(self):
        with self.assertRaisesRegex(ValueError, 'forbidden'):
            load_split(None, {}, 'evaluation', {})


if __name__ == '__main__':
    unittest.main()
