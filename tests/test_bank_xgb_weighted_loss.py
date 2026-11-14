import math
import sys
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/'scripts'))
import audit_bank_xgb_weighted_loss as audit
import verify_bank_xgb_weighted_loss as verify


class WeightedLossTests(unittest.TestCase):
    def test_all_positive_and_union_normal_without_duplicates(self):
        y = np.array([1, 1, 1, 1, 0, 0, 0, 0])
        old = np.array([1, 0, 1, 0, 1, 0, 1, 0], bool)
        new = np.array([0, 1, 1, 0, 0, 1, 1, 0], bool)
        index, masks = audit.cases(y, np.array(['3.0']*8), old, new)
        np.testing.assert_array_equal(index, np.arange(7))
        for key in ('tp_lost', 'tp_new', 'tp_retained', 'tp_missed_both', 'fp_removed', 'fp_new', 'fp_retained'):
            self.assertEqual(int(masks[key].sum()), 1)
        self.assertEqual(int(masks['type3_lost'].sum()), 1)

    def test_nonbinary_or_misaligned_labels_rejected(self):
        with self.assertRaisesRegex(ValueError, 'binary'):
            audit.cases([2], ['3.0'], [1], [0])
        with self.assertRaisesRegex(ValueError, 'align'):
            audit.cases([1, 0], ['3.0'], [1], [0])

    def test_decimal_type_and_normal_exclusion(self):
        _, masks = audit.cases([1, 1, 0], np.array([b'3.0', b'2.0', b'3.0']), [1, 1, 1], [0, 0, 0])
        self.assertEqual(masks['type3_lost'].tolist(), [True, False, False])

    def test_every_feature_has_exactly_one_provenance_group(self):
        flat = [i for group in audit.groups().values() for i in group]
        self.assertEqual(sorted(flat), list(range(142)))
        self.assertEqual(audit.groups()['current_amount'], [0])

    def test_finite_zero_empty_distribution(self):
        result = audit.stats([0, 2, np.nan])
        self.assertEqual((result['rows'], result['finite'], result['zero'], result['nonfinite']), (3, 2, 1, 1))
        self.assertEqual(result['mean'], 1)
        self.assertIsNone(audit.stats([])['mean'])
        verify.compare(result, verify.distribution([0, 2, np.nan]))

    def test_effect_undefined_on_zero_variance_or_empty(self):
        self.assertEqual(audit.effect([1, 1], [2, 2])['reason'], 'zero_variance')
        self.assertIsNone(audit.effect([], [1])['smd'])
        verify.compare(audit.effect([1, 3], [2, 6]), verify.standardized([1, 3], [2, 6]))

    def test_bias_included_once_and_probability_restored(self):
        contrib = np.zeros((2, 143)); contrib[:, 0] = [1, 2]; contrib[:, -1] = -1
        margin = np.array([0., 1.]); probability = 1/(1+np.exp(-margin))
        self.assertTrue(audit.numerical(contrib, margin, probability, probability)['probability_saved'])
        wrong = contrib.copy(); wrong[:, -1] += 1
        with self.assertRaisesRegex(ValueError, 'numerical'):
            audit.numerical(wrong, margin, probability, probability)

    def test_saved_probability_and_nonfinite_tamper_fail(self):
        contrib = np.zeros((1, 143)); margin = np.zeros(1); probability = np.array([.5])
        with self.assertRaisesRegex(ValueError, 'numerical'):
            audit.numerical(contrib, margin, probability, np.array([.9]))
        contrib[0, -1] = np.nan
        with self.assertRaisesRegex(ValueError, 'Nonfinite'):
            audit.numerical(contrib, margin, probability, probability)

    def test_own_cut_headroom_and_initial_bias_are_distinct(self):
        self.assertAlmostEqual(audit.logit(.5), 0)
        self.assertAlmostEqual(audit.logit(1/(1+math.exp(-2))), 2)
        self.assertLess(1-audit.logit(.9), 0)
        with self.assertRaises(ValueError):
            audit.logit(1)

    def test_leaf_paths_preserve_native_categorical_branch(self):
        tree = dict(nodeid=0, split='f2', split_condition=[1, 3], yes=2, no=1, missing=1,
                    children=[dict(nodeid=1, leaf=-.2), dict(nodeid=2, leaf=.4)])
        paths = audit.leaf_paths(tree)
        self.assertEqual(paths[2]['path'][0]['child'], 2)
        self.assertEqual(paths[1]['path'][0]['split_condition'], [1, 3])
        self.assertEqual(paths[1]['value'], -.2)

    def test_independent_comparison_rejects_missing_or_changed_stats(self):
        with self.assertRaises(ValueError):
            verify.compare({'rows': 1}, {'rows': 1, 'zero': 0})
        with self.assertRaises(ValueError):
            verify.compare({'mean': 1.01}, {'mean': 1.0})

    def test_pause_must_be_boolean(self):
        with patch.object(audit, 'PAUSE') as pause, patch.object(audit, 'read', return_value={'stop': 'false'}):
            pause.exists.return_value = True
            with self.assertRaisesRegex(ValueError, 'boolean'):
                audit.stopped()


if __name__ == '__main__':
    unittest.main()
