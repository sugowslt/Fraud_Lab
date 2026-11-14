import sys
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))
from experiment_card_specialist import select_specialist_threshold, subtype_target, operating_report


class CardSpecialistTests(unittest.TestCase):
    def case(self):
        labels = np.zeros(1000, dtype=np.uint8)
        labels[:25] = 1
        types = ['03'] * 20 + ['05'] * 5 + ['(none)'] * 975
        general = np.full(1000, .01)
        general[:20] = .99
        return labels, types, general

    def test_training_target_requires_positive_label_and_subtype(self):
        self.assertEqual(subtype_target([0, 1, 1], ['05', '05', '17']).tolist(), [0, 1, 0])
        with self.assertRaises(ValueError):
            subtype_target([1, 0], ['05'])

    def test_development_combination_accepts_new_detections_without_extra_normal_alerts(self):
        labels, types, general = self.case()
        specialist = np.zeros(1000)
        specialist[20:25] = np.arange(5) * .01 + .8
        selected = select_specialist_threshold(labels, types, general, .5, specialist)['selected']
        self.assertIsNotNone(selected)
        self.assertGreater(selected['subtype_05_detected'], 0)
        self.assertEqual(selected['additional_normal_false_alerts'], 0)
        result = operating_report(labels, types, general, .5, specialist, selected['threshold'])
        self.assertEqual(result['subtypes']['05']['detected'], selected['subtype_05_detected'])

    def test_normal_false_alerts_do_not_pass_under_good_baseline_precision(self):
        labels, types, general = self.case()
        specialist = np.ones(1000)
        specialist[20:25] = .1
        selected = select_specialist_threshold(labels, types, general, .5, specialist)['selected']
        self.assertIsNone(selected)

    def test_unchanged_subtype_recall_keeps_baseline(self):
        labels, types, general = self.case()
        specialist = general.copy()
        result = select_specialist_threshold(labels, types, general, .5, specialist)
        self.assertIsNone(result['selected'])
        point = operating_report(labels, types, general, .5, specialist, None)
        self.assertEqual(point['additional_alerts_over_general'], 0)

    def test_nonfinite_scores_are_rejected(self):
        labels, types, general = self.case()
        general[0] = np.nan
        with self.assertRaises(ValueError):
            select_specialist_threshold(labels, types, general, .5, np.zeros(1000))


if __name__ == '__main__':
    unittest.main()
