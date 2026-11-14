import sys
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
import bank_xgb_type3_weighted as experiment
import verify_bank_xgb_type3_weighted as verify


def candidate(tp,positives,subtypes,ap,threshold=.5):
    return {'policy':{'threshold':threshold},'ap':ap,'diagnostic':{'recall':tp/positives,
            'positives':positives,'confusion':{'tp':tp},'subtypes':{key:{'detected':a,'positives':b,'recall':a/b} for key,(a,b) in subtypes.items()}}}


class Type3WeightedTests(unittest.TestCase):
    def test_only_positive_type3_changes(self):
        y=np.array([0,1,1,1,0],np.uint8);kinds=np.array(['3.0','3.0','2.0','1.0','0.0'],dtype='S16')
        for weight in (1,3,8):
            expected=np.array([1,weight,1,1,1],np.float32)
            np.testing.assert_array_equal(experiment.row_weights(y,kinds,weight),expected)
            np.testing.assert_array_equal(verify.independent_weights(y,kinds,weight),expected)

    def test_unknown_weight_nonbinary_and_misaligned_rejected(self):
        for y,kinds,weight in [([2],[b'3.0'],3),([1],[b'3.0'],4),([1,0],[b'3.0'],3)]:
            with self.assertRaises(ValueError):experiment.row_weights(y,kinds,weight)

    def test_no_type3_is_all_original_ones(self):
        np.testing.assert_array_equal(experiment.row_weights([1,0],[b'2.0',b'0.0'],8),[1,1])

    def test_row_weight_bias_is_mean_not_global_newton(self):
        bias=experiment.weighted_bias(np.array([0,0,1,1]),np.array([1,1,8,1]))
        self.assertAlmostEqual(bias,9/11)

    def test_nonpositive_or_nonfinite_weight_rejected(self):
        for weights in ([1,0],[1,np.nan]):
            with self.assertRaises(ValueError):experiment.weighted_bias(np.array([0,1]),np.array(weights))

    def test_future_fit_block_is_rejected_before_read(self):
        with patch.object(experiment,'inputs') as read:
            with self.assertRaisesRegex(ValueError,'past block'):experiment.fit({},'future','development',8)
            read.assert_not_called()

    def test_selection_minimum_type_before_overall_ap(self):
        grid={'1':candidate(80,100,{'2':(80,90),'3':(0,10)},.99),
              '3':candidate(60,100,{'2':(50,90),'3':(10,10)},.8),
              '8':candidate(70,100,{'2':(67,90),'3':(3,10)},.9)}
        self.assertEqual(experiment.choose(grid),'3');self.assertEqual(verify.independent_choice(grid),'3')

    def test_selection_same_result_prefers_smaller_weight(self):
        entry=candidate(8,10,{'3':(8,10)},.9)
        grid={str(w):entry for w in (1,3,8)}
        self.assertEqual(experiment.choose(grid),'1');self.assertEqual(verify.independent_choice(grid),'1')

    def test_selection_rejects_missing_grid_or_all_null(self):
        with self.assertRaises(ValueError):experiment.choose({'1':{}})
        grid={str(w):candidate(0,10,{'3':(0,10)},.5,threshold=None) for w in (1,3,8)}
        with self.assertRaises(ValueError):experiment.choose(grid)

    def test_selection_skips_null_without_lowering_target(self):
        a=candidate(9,10,{'3':(9,10)},.9,threshold=None);b=candidate(5,10,{'3':(5,10)},.5)
        self.assertEqual(experiment.choose({'1':a,'3':b,'8':a}),'3')

    def test_pause_must_be_boolean(self):
        with patch.object(experiment,'PAUSE') as path,patch.object(experiment,'read',return_value={'stop':'false'}):
            path.exists.return_value=True
            with self.assertRaisesRegex(ValueError,'boolean'):experiment.stopped()

    def test_selection_cannot_consume_future_rows(self):
        entry=candidate(8,10,{'3':(8,10)},.9);grid={str(w):entry for w in (1,3,8)}
        selection={'plan_sha256':'x','development_rows_used':1,'candidates':grid,'selected_key':'1',
                   'selected_weight':1,'frozen_threshold':.5,'fit_records_sha256':{}}
        with patch.object(experiment,'digest',return_value='x'):
            with self.assertRaisesRegex(ValueError,'Past-only'):experiment.selection_contract(selection)


if __name__=='__main__':unittest.main()
