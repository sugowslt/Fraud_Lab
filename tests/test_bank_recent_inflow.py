import copy
import math
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
from bank_recent_inflow_features import RecentInflowState, FEATURE_NAMES
import bank_xgb_recent_inflow as m
from verify_bank_recent_inflow import independent_search


def event(sender='A',recipient='B',amount=100,hour=0,day='20220101',bank='001',recipient_bank='001'):
    return {'출금계좌일련번호':sender,'입금계좌일련번호':recipient,'거래금액':amount,'거래시간대':hour,
        '거래일자':day,'출금금융회사일련번호':bank,'입금금융회사일련번호':recipient_bank,'자금구분':'01','매체구분':'01'}


class RecentInflowTests(unittest.TestCase):
    def test_hand_computed_recent_inflow(self):
        state=RecentInflowState();state.consume_complete_bucket([event(recipient='C',amount=100),event(recipient='C',amount=300)],complete=True)
        result=state.consume_complete_bucket([event(sender='C',amount=200,hour=3),event(sender='C',amount=400,hour=3)],complete=True)
        expected=[1,1,math.log1p(2),math.log1p(400),math.log1p(300),1.5]
        np.testing.assert_array_equal(result,[expected,expected])
    def test_cold_start(self):
        self.assertEqual(RecentInflowState().consume_complete_bucket([event()],complete=True),[(0.,)*6])
    def test_same_bucket_incoming_excluded(self):
        result=RecentInflowState().consume_complete_bucket([event(recipient='C'),event(sender='C')],complete=True)
        self.assertEqual(result,[(0.,)*6,(0.,)*6])
    def test_bank_scope(self):
        state=RecentInflowState();state.consume_complete_bucket([event(recipient='C')],complete=True)
        result=state.consume_complete_bucket([event(sender='C',bank='002',hour=3)],complete=True)
        self.assertEqual(result,[(0.,)*6])
    def test_long_lifetime_retained(self):
        state=RecentInflowState();state.consume_complete_bucket([event(recipient='C')],complete=True)
        result=state.consume_complete_bucket([event(sender='C',day='20230101')],complete=True)[0]
        self.assertEqual(result[0],1);self.assertEqual(result[1],365*8)
    def test_last_incoming_bucket_replaces_previous(self):
        state=RecentInflowState();state.consume_complete_bucket([event(recipient='C',amount=100)],complete=True)
        state.consume_complete_bucket([event(recipient='C',amount=200,hour=3)],complete=True)
        result=state.consume_complete_bucket([event(sender='C',amount=400,hour=9)],complete=True)[0]
        self.assertEqual(result[1],2);self.assertEqual(result[3],math.log1p(200));self.assertEqual(result[5],2)
    def test_permutation_invariant(self):
        first=[event(recipient='C',amount=100),event(recipient='C',amount=300)]
        second=[event(sender='C',amount=200,hour=3),event(sender='C',amount=400,hour=3)]
        a,b=RecentInflowState(),RecentInflowState();a.consume_complete_bucket(first,complete=True);b.consume_complete_bucket(first[::-1],complete=True)
        self.assertEqual(a.consume_complete_bucket(second,complete=True),b.consume_complete_bucket(second[::-1],complete=True)[::-1])
    def test_zero_incoming_keeps_presence(self):
        state=RecentInflowState();state.consume_complete_bucket([event(recipient='C',amount=0)],complete=True)
        v=state.consume_complete_bucket([event(sender='C',hour=3)],complete=True)[0]
        self.assertEqual(v,[1,1,math.log1p(1),0,0,0]) if isinstance(v,list) else self.assertEqual(v,(1,1,math.log1p(1),0,0,0))
    def test_incomplete_mixed_or_empty_rejected(self):
        for rows,complete in (([event()],False),([],True),([event(),event(hour=3)],True)):
            with self.assertRaises(ValueError):RecentInflowState().consume_complete_bucket(rows,complete=complete)
    def test_unsorted_duplicate_bucket_rejected(self):
        state=RecentInflowState();state.consume_complete_bucket([event(hour=3)],complete=True)
        for hour in (0,3):
            with self.assertRaises(ValueError):state.consume_complete_bucket([event(hour=hour)],complete=True)
    def test_labels_and_extra_fields_rejected(self):
        for key,value in (('label',1),('anomaly_type','5.0'),('description','x'),('date','wrong')):
            row=event();row[key]=value
            with self.assertRaises(ValueError):RecentInflowState().consume_complete_bucket([row],complete=True)
    def test_nonfinite_invalid_identity_rejected(self):
        for row in (event(amount=float('nan')),event(amount=float('inf')),event(bank=''),event(hour=1)):
            with self.assertRaises(ValueError):RecentInflowState().consume_complete_bucket([row],complete=True)
    def test_failed_bucket_does_not_commit(self):
        state=RecentInflowState();state.consume_complete_bucket([event()],complete=True);previous=copy.deepcopy(state.__dict__)
        with self.assertRaises(ValueError):state.consume_complete_bucket([event(hour=3,amount=float('nan'))],complete=True)
        self.assertEqual(state.__dict__,previous)
    def test_future_cannot_change_previous_vectors(self):
        state=RecentInflowState();first=state.consume_complete_bucket([event()],complete=True)
        state.consume_complete_bucket([event(sender='B',amount=999999,hour=3)],complete=True)
        self.assertEqual(first,[(0.,)*6])
    def test_saved_float32_roundtrip(self):
        with tempfile.TemporaryDirectory() as folder:
            path=Path(folder)/'x.npy';x=np.asarray([[0]*6,[1,8,2,5,4,1.5]],np.float32);m.save(path,x)
            np.testing.assert_array_equal(x,np.load(path));self.assertEqual(len(FEATURE_NAMES),6)
    def test_fit_only_unknown_categories(self):
        x=np.zeros((2,148),np.float32);x[:,2]=[1,2]
        result=m.transformed(x,{'2':[1],'3':[0]})
        self.assertEqual(result[0,2],0);self.assertTrue(np.isnan(result[1,2]));np.testing.assert_array_equal(x[:,2],[1,2])
    def test_period_search_independent_ties_and_missing_types(self):
        y=np.array([1,1,0,0,1,1,0,0],np.uint8);k=np.array([b'1',b'5',b'0',b'0',b'1',b'7',b'0',b'0'])
        scores=np.array([.9,.8,.2,.1,.9,.8,.2,.1],np.float32);period=np.array([0]*4+[1]*4)
        targets={'precision':.9,'maximum_alert_rate':.6}
        a,ag=m.parent.period_search(y,k,scores,period,targets);b,bg=independent_search(y,k,scores,period,targets)
        self.assertEqual(a,b)
        for key in ag:np.testing.assert_array_equal(ag[key],bg[key])
        self.assertEqual(a['threshold'],float(np.float32(.8)));self.assertEqual(a['minimum_period_type_recall'],1)
    def test_empty_alerts_not_feasible(self):
        y=np.array([1,0,1,0]);k=np.array([b'1',b'0',b'1',b'0']);period=np.array([0,0,1,1]);scores=np.ones(4,np.float32)
        result,_=m.parent.period_search(y,k,scores,period,{'precision':.9,'maximum_alert_rate':.02})
        self.assertIsNone(result['threshold'])
    def test_model_tie_prefers142(self):
        value={'search':{'threshold':.5,'minimum_period_type_recall':.4,'minimum_period_recall':.7},'ap':.9}
        self.assertEqual(m.choose({'142':value,'148':copy.deepcopy(value)}),'142')
        value['search']['threshold']=None;self.assertIsNone(m.choose({'142':value,'148':value}))
    def test_two_slot_checkpoint_preserves_committed_artifact(self):
        class Model:
            def num_boosted_rounds(self):return 50
            def save_model(self,path):path.write_bytes(b'checkpoint')
        with tempfile.TemporaryDirectory() as folder:
            output=Path(folder);record={'fit_id':'148-initial_fit','training_segments':[{}]};path=output/'fit.json'
            with patch.object(m,'ROOT',output),patch.object(m,'OUTPUT',output),patch.object(m,'stopped',return_value=False),patch.object(m,'emit'):
                callback=m.Checkpoint(record,path);callback.after_iteration(Model(),49,{})
                old=output/record['checkpoint_path'];checksum=m.digest(old)
                callback.after_iteration(Model(),49,{})
                self.assertNotEqual(old,output/record['checkpoint_path']);self.assertEqual(checksum,m.digest(old))


if __name__=='__main__':unittest.main()
