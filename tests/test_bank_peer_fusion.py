from pathlib import Path
import sys
import unittest

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))
from audit_bank_peer_fusion import rectangle_bound
from bank_peer_fusion_protocol import CORE, context_names, meta_coverage


class PeerFusionSupportTests(unittest.TestCase):
    def test_cohort_coordinates_match_all_score_rectangles_with_ties(self):
        rng = np.random.default_rng(73)
        for _ in range(40):
            y = rng.integers(0, 2, 12)
            cohort = (y == 1) & (rng.random(12) < .6)
            s, n = rng.integers(0, 4, (2, 12)).astype(float)
            for budget in range(4):
                expected = 0
                for sc in np.unique(s):
                    for nc in np.unique(n):
                        flag = (s >= sc) & (n >= nc)
                        if int((flag & (y == 0)).sum()) <= budget:
                            expected = max(expected, int((flag & cohort).sum()))
                result = rectangle_bound(y, cohort, s, n, budget)
                self.assertEqual(result['maximum_cohort_detected'], expected)

    def test_scores_tied_with_normal_cannot_be_broken_by_label(self):
        result = rectangle_bound(np.array([1, 0]), np.array([True, False]),
                                 np.ones(2), np.ones(2), 0)
        self.assertEqual(result['maximum_cohort_detected'], 0)
        self.assertIsNone(result['diagnostic_rectangle'])

    def test_invalid_labels_cohort_scores_or_budget_fail(self):
        for y, c, s, n, budget in (([0], [True], [1.], [1.], 0),
                                  ([1], [1], [1.], [1.], 0),
                                  ([1], [True], [float('nan')], [1.], 0),
                                  ([1], [True], [1.], [-1.], 0),
                                  ([1], [True], [1.], [1.], True),
                                  ([1], [True], [1.], [], 0)):
            with self.assertRaises(ValueError):
                rectangle_bound(np.array(y), np.array(c), np.array(s), np.array(n), budget)


class PeerFusionTemporalTests(unittest.TestCase):
    def setUp(self):
        self.blocks = [
            {'prediction_start': '20211001', 'prediction_end': '20211231', 'base_fit_end': '20210930',
             'base_fit_rows': 10, 'base_fit_positives': 1, 'prediction_rows': 20, 'prediction_positives': 2},
            {'prediction_start': '20220101', 'prediction_end': '20220930', 'base_fit_end': '20211231',
             'base_fit_rows': 30, 'base_fit_positives': 3, 'prediction_rows': 30, 'prediction_positives': 4}]
        self.outer = {'fit_end': '20211231', 'development_start': '20220101'}

    def test_only_preceding_predictions_can_enter_meta_training(self):
        result = meta_coverage(self.blocks, self.outer, 10, 1)
        self.assertEqual(result['prediction_blocks'], ['20211001'])
        self.assertEqual((result['meta_rows'], result['meta_positives']), (20, 2))
        later = {'fit_end': '20220930', 'development_start': '20221001'}
        self.assertEqual(meta_coverage(self.blocks, later, 10, 1)['meta_rows'], 50)

    def test_future_fit_overlap_gap_missing_past_or_bad_counts_are_rejected(self):
        for index, key, value in ((0, 'base_fit_end', '20211001'),
                                   (0, 'prediction_end', '20220101'),
                                   (1, 'prediction_start', '20220102'),
                                   (1, 'base_fit_rows', 29),
                                   (1, 'base_fit_positives', 4),
                                   (0, 'prediction_start', '20211301')):
            blocks = [dict(b) for b in self.blocks]; blocks[index][key] = value
            with self.assertRaises(ValueError): meta_coverage(blocks, self.outer, 10, 1)
        with self.assertRaises(ValueError):
            meta_coverage(self.blocks, {'fit_end': '20210930', 'development_start': '20211001'}, 10, 1)

    def test_money_aliases_are_not_silently_kept_and_absence_flags_stay(self):
        extras = ('graph_senderDayAmount_log', 'window_sender_mean_log',
                  'v3_window_sender_net_flow_share', 'v5_peer_same_hour_windows_amount_log_zscore',
                  'v5_peer_same_hour_windows_cold', 'v5_peer_same_hour_windows_count_log_zscore')
        names = context_names(CORE + extras)
        self.assertTrue(set(extras[:4]).isdisjoint(names))
        self.assertTrue(set(extras[4:]).issubset(names))
        with self.assertRaises(ValueError): context_names(CORE + CORE)
        with self.assertRaises(ValueError): context_names(CORE[1:])

    def test_installed_library_supports_weighted_no_hidden_layer_logistic_control(self):
        from sklearn.neural_network import MLPClassifier
        x = np.array([[-1., 0.], [0., 1.], [1., 0.], [0., -1.]])
        model = MLPClassifier(hidden_layer_sizes=(), random_state=42, early_stopping=False)
        model.partial_fit(x, np.array([0, 1, 1, 0]), classes=np.array([0, 1]),
                          sample_weight=np.array([1., 2., 1., 2.]))
        self.assertEqual(len(model.coefs_), 1)
        margin = (x @ model.coefs_[0] + model.intercepts_[0]).ravel()
        expected = 1. / (1. + np.exp(-margin))
        np.testing.assert_allclose(model.predict_proba(x)[:, 1], expected, rtol=1e-14)


if __name__ == '__main__':
    unittest.main()
