import unittest
import numpy as np
from calibrate_c5_colab import select_threshold


class CalibrationPolicyTests(unittest.TestCase):
    def test_entire_score_tie_must_be_selected(self):
        r=select_threshold([1,0,0,0],[.9,.9,.9,.9],[1,0,0,0],'card')
        self.assertIsNone(r['strict'])
        self.assertIsNone(r['diagnostic_precision_constrained'])
        self.assertEqual(r['unique_thresholds_checked'],1)

    def test_maximum_recall_respects_precision(self):
        r=select_threshold([1,1,1,1,0,0],[.99,.9,.8,.7,.6,.5],[1,1,2,2,0,0],'card')
        self.assertTrue(r['strict_feasible'])
        self.assertEqual(r['strict']['tp'],4)
        self.assertEqual(r['strict']['fp'],0)
        self.assertEqual(r['strict']['threshold'],.7)

    def test_rare_type_failure_is_not_hidden_by_overall_recall(self):
        y=[1]*9+[0,0,1];p=[.9]*9+[.4,.3,.1];types=[1]*9+[0,0,2]
        r=select_threshold(y,p,types,'card')
        self.assertIsNone(r['strict'])
        self.assertEqual(r['diagnostic_precision_constrained']['recall'],.9)
        self.assertEqual(r['diagnostic_precision_constrained']['types']['2']['recall'],0.)

    def test_bank_budget_is_not_silently_applied_to_card(self):
        y=np.r_[np.ones(10,dtype=int),np.zeros(90,dtype=int)];p=np.r_[np.full(10,.9),np.full(90,.1)];types=y.copy()
        card=select_threshold(y,p,types,'card');bank=select_threshold(y,p,types,'bank')
        self.assertTrue(card['strict_feasible'])
        self.assertFalse(bank['strict_feasible'])
        self.assertIsNone(bank['diagnostic_precision_constrained'])

    def test_invalid_probabilities_and_row_shapes_are_rejected(self):
        for p in ([float('nan'),.1],[1.1,.1],[.9]):
            with self.subTest(p=p),self.assertRaises(ValueError):
                select_threshold([1,0],p,[1,0],'card')


if __name__=='__main__':
    unittest.main()
