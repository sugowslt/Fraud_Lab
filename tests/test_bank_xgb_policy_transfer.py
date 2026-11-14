"""Boundary, cohort, nominal and independently reconstructed diagnostic contracts."""
import sys
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/'scripts'))
import audit_bank_xgb_policy_transfer as audit
import verify_bank_xgb_policy_transfer as verify


class PolicyTransferTests(unittest.TestCase):
    def test_inclusive_partition_covers_all_rows_and_ties(self):
        score = np.array([0, .4, .4, .6, .8, .8, 1.])
        np.testing.assert_array_equal(audit.partitions(score, .8, .4), [0, 1, 1, 1, 2, 2, 2])

    def test_equal_cuts_have_no_band(self):
        np.testing.assert_array_equal(audit.partitions(np.array([.2, .4, .9]), .4, .4), [0, 2, 2])

    def test_bad_probability_and_reversed_cut_rejected(self):
        for values, fixed, diagnostic in (([np.nan], .8, .4), ([1.2], .8, .4), ([.5], .4, .8)):
            with self.assertRaises(ValueError):
                audit.partitions(np.array(values), fixed, diagnostic)

    def test_nonbinary_or_misaligned_labels_rejected(self):
        for y, kinds, score in ((np.array([2]), np.array([b'1']), None), (np.array([1]), np.array([b'1', b'2']), None),
                                (np.array([1]), np.array([b'1']), np.array([.2, .3]))):
            with self.assertRaises(ValueError):
                audit.validate(y, kinds, score)

    def test_metrics_match_independent_contingency(self):
        y = np.array([1, 0, 1, 0, 1], np.uint8); kinds = np.array([b'1.0', b'0', b'5.0', b'0', b'1.0'])
        flag = np.array([True, True, False, False, True])
        verify.compare(audit.metrics(y, kinds, flag), verify.counts(y, kinds, flag))
        self.assertEqual(audit.metrics(y, kinds, flag)['fn'], 1)

    def test_nominal_codes_use_raw_frequencies_only(self):
        values = np.array([0., 1., 1., np.nan]); mapping = {'7': 0, '2': 1}
        expected = {'rows': 4, 'missing': 1, 'raw_code_counts': {'7': 1, '2': 2}}
        verify.compare(audit.nominal_stats(values, mapping), expected)
        verify.compare(verify.raw_nominal(values, mapping), expected)
        self.assertNotIn('mean', audit.nominal_stats(values, mapping))

    def test_unmapped_and_ambiguous_nominal_codes_rejected(self):
        for values, mapping in ((np.array([2.]), {'a': 0}), (np.array([0.]), {'a': 0, 'b': 0}), (np.array([np.inf]), {'a': 0})):
            with self.assertRaises(ValueError):
                audit.nominal_stats(values, mapping)

    def test_finite_zero_quantiles_match_independent(self):
        values = np.array([np.nan, -np.inf, np.inf, 0, -3, 2, 7.])
        verify.compare(audit.numeric_stats(values), verify.raw_stats(values))
        self.assertEqual(audit.numeric_stats(values)['zero'], 1)

    def test_empty_and_zero_variance_effects_undefined(self):
        empty, constant = audit.numeric_stats([]), audit.numeric_stats([3, 3])
        self.assertEqual(audit.effects({'0': empty}, {'0': constant})['0']['reason'], 'empty')
        self.assertEqual(audit.effects({'0': constant}, {'0': constant})['0']['reason'], 'zero_variance')

    def test_nominal_contrast_is_total_variation(self):
        a = {'2': audit.nominal_stats(np.array([0, 0]), {'a': 0, 'b': 1})}
        b = {'2': audit.nominal_stats(np.array([0, 1]), {'a': 0, 'b': 1})}
        result = audit.effects(a, b)
        verify.compare(result, verify.contrasts(a, b))
        self.assertEqual(result['2']['total_variation'], .5)
        self.assertNotIn('smd', result['2'])

    def test_tied_scores_bound_cannot_split_ties(self):
        y, score = np.array([1, 0, 1, 0], np.uint8), np.array([.9, .9, .8, .1])
        target = {'precision': .9, 'maximum_alert_rate': 1., 'recall': .8}
        result = audit.ranking_bound(y, score, .9, 1., .8)
        verify.compare(result, verify.upper_bound(y, score, target))
        self.assertEqual(result['maximum_tp'], 0); self.assertEqual(result['required_tp'], 2)

    def test_bound_respects_budget_and_ceiling(self):
        y, score = np.array([1, 1, 1, 0, 0], np.uint8), np.array([.9, .8, .7, .2, .1])
        target = {'precision': .9, 'maximum_alert_rate': .4, 'recall': .8}
        result = audit.ranking_bound(y, score, .9, .4, .8)
        verify.compare(result, verify.upper_bound(y, score, target))
        self.assertEqual((result['maximum_tp'], result['required_tp'], result['tp_shortfall']), (2, 3, 1))

    def test_all_positive_cohorts_exclude_normal_rows(self):
        x = np.ones((4, 142)); x[0, 23] = 0; x[1, 23] = 0; x[2, 29] = 0
        y, kinds = np.array([1, 0, 1, 1]), np.array([b'1.0', b'1.0', b'5.0', b'4.0'])
        actual = audit.cohort_masks(x, y, kinds)
        for key, value in verify.masks(x, y, kinds).items():
            np.testing.assert_array_equal(actual[key], value)
        self.assertEqual(actual['no_history_positive'].sum(), 1)

    def test_independent_verifier_rejects_tampered_count(self):
        with self.assertRaises(ValueError):
            verify.compare({'tp': 3}, {'tp': 4})

    def test_own_pause_must_be_boolean(self):
        with patch.object(audit, 'PAUSE') as pause, patch.object(audit, 'read', return_value={'stop': 'false'}):
            pause.exists.return_value = True
            with self.assertRaises(ValueError):
                audit.stopped()

    def test_shared_stop_is_preserved(self):
        with patch.object(audit, 'PAUSE') as pause, patch.object(audit.primary, 'stopped', return_value=True):
            pause.exists.return_value = False
            self.assertTrue(audit.stopped())


if __name__ == '__main__':
    unittest.main()
