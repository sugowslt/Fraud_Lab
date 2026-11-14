"""Weakest-type selection, weighted bias and safe resumption boundaries."""
import copy
import json
import sys
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import xgboost as xgb

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
import bank_xgb_primary_weighted as weighted
import verify_bank_xgb_primary_weighted as verifier


def grid():
    return {f'{w}-{r}':{'ap':.7,'policy':{'threshold':.5},'diagnostic':{'recall':.5,'positives':10,
            'confusion':{'tp':5},'subtypes':{'1':{'recall':.5,'detected':2,'positives':4},
                                          '5':{'recall':.5,'detected':3,'positives':6}}}}
            for w in weighted.WEIGHTS for r in weighted.PREFIXES}


class WeightedContractTests(unittest.TestCase):
    def test_worst_type_precedes_ap(self):
        rows=grid();rows['3-800']['ap']=.99
        rows['8-200']['diagnostic']['subtypes']['1'].update(recall=.75,detected=3)
        rows['8-200']['diagnostic']['subtypes']['5'].update(recall=2/3,detected=4)
        self.assertEqual(weighted.choose(rows),'8-200')
        self.assertEqual(verifier.independent_choice(rows),'8-200')

    def test_exact_tie_prefers_small_weight_then_small_rounds(self):
        self.assertEqual(weighted.choose(grid()),'1-50')
        self.assertEqual(verifier.independent_choice(grid()),'1-50')

    def test_overall_recall_then_ap_resolve_type_ties(self):
        rows=grid();rows['3-100']['diagnostic'].update(recall=.6,confusion={'tp':6})
        self.assertEqual(weighted.choose(rows),'3-100')
        rows['8-600']['diagnostic'].update(recall=.6,confusion={'tp':6});rows['8-600']['ap']=.8
        self.assertEqual(weighted.choose(rows),'8-600')
        self.assertEqual(verifier.independent_choice(rows),'8-600')

    def test_null_cut_is_ineligible_but_zero_cut_is_valid(self):
        rows=grid()
        for r in rows.values():r['policy']['threshold']=None
        with self.assertRaises(ValueError):weighted.choose(rows)
        with self.assertRaises(ValueError):verifier.independent_choice(rows)
        rows['8-400']['policy']['threshold']=0
        self.assertEqual(weighted.choose(rows),'8-400')

    def test_missing_candidate_cannot_be_silently_excluded(self):
        rows=grid();del rows['3-400']
        with self.assertRaises(ValueError):weighted.choose(rows)

    def test_native_weighted_auto_bias_matches_declared_formula(self):
        y=np.array([0]*16+[1]*4,dtype=np.float32);x=np.arange(20,dtype=np.float32).reshape(-1,1)
        for w in (1,3,8):
            model=xgb.train({'objective':'binary:logistic','tree_method':'hist','nthread':1,
                            'scale_pos_weight':w,'eta':0,'max_delta_step':1,'min_child_weight':1000},
                           xgb.QuantileDMatrix(x,label=y,nthread=1),num_boost_round=1)
            cfg=json.loads(model.save_config())['learner']
            bias=float(json.loads(cfg['learner_model_param']['base_score'])[0])
            self.assertAlmostEqual(bias,weighted.expected_bias(y,w),places=7)
            self.assertTrue(np.allclose(model.inplace_predict(x),bias))

    def test_weighted_bias_is_not_the_weighted_label_fraction(self):
        y=np.array([0]*16+[1]*4)
        self.assertNotAlmostEqual(weighted.expected_bias(y,8),32/48,places=4)
        with self.assertRaises(ValueError):weighted.expected_bias(np.array([1,1]),3)
        with self.assertRaises(ValueError):weighted.expected_bias(y,2)

    def test_parameters_change_only_class_weight(self):
        p={'scale_pos_weight':1,'eta':.04,'max_depth':6}
        self.assertEqual(weighted.parameters({'parameters':p},3),{**p,'scale_pos_weight':3})
        self.assertEqual(p['scale_pos_weight'],1)

    def test_selection_rejects_future_labels_changed_cut_or_weight(self):
        rows=grid()
        selected={'plan_sha256':'plan','development_rows_used':0,'selected_key':'1-50',
                  'selected_weight':1,'selected_rounds':50,'frozen_threshold':.5,'candidates':rows,'fit_records_sha256':{}}
        with patch.object(weighted,'digest',return_value='plan'):
            weighted.selection_contract(selected)
            for k,v in (('development_rows_used',1),('frozen_threshold',.6),('selected_weight',3)):
                with self.assertRaises(ValueError):weighted.selection_contract({**selected,k:v})

    def test_pause_requires_boolean(self):
        with patch.object(weighted.PAUSE.__class__,'exists',return_value=True),patch.object(weighted,'read',return_value={'stop':'false'}):
            with self.assertRaises(ValueError):weighted.stopped()

    def test_changed_fit_signature_never_trains(self):
        with patch.object(weighted.rolling,'inputs',return_value=(np.zeros((2,142)),np.array([0,1]),np.array([b'',b'1']))),\
                patch.object(weighted,'digest',return_value='plan'),patch.object(weighted,'read',return_value={'signature':{}}),\
                patch.object(weighted.PLAN.__class__,'exists',return_value=True),patch.object(weighted.xgb,'train') as train:
            with self.assertRaises(ValueError):weighted.fit({'populations':{'november-fit':{}}},'w3-november','november-fit',3)
            train.assert_not_called()

    def test_started_without_checkpoint_never_refits(self):
        sig={'plan_sha256':'plan','fit_id':'w3-november','block':'november-fit','weight':3,'rounds':800,
             'population':{},'selection_sha256':None}
        record={'signature':sig,'completed_rounds':0,'fit_started':True}
        with patch.object(weighted.rolling,'inputs',return_value=(np.zeros((2,142)),np.array([0,1]),np.array([b'',b'1']))),\
                patch.object(weighted,'digest',return_value='plan'),patch.object(weighted,'read',return_value=record),\
                patch.object(weighted.PLAN.__class__,'exists',return_value=True),patch.object(weighted,'stopped',return_value=False),\
                patch.object(weighted.xgb,'train') as train:
            with self.assertRaises(ValueError):weighted.fit({'populations':{'november-fit':{}}},'w3-november','november-fit',3)
            train.assert_not_called()


if __name__=='__main__':unittest.main()
