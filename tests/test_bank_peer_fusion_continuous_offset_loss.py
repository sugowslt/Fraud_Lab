import sys
import unittest
from pathlib import Path
import numpy as np
from scipy.special import expit

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
import bank_peer_fusion_continuous_offset_loss as core
import verify_bank_peer_fusion_continuous_offset_loss as verify


class LossAccountingTest(unittest.TestCase):
    def example(self):
        y=np.array([1,1,1,0,0],dtype=np.uint8); kinds=np.array([b'1.0',b'3.0',b'7.0',b'0',b'0'])
        c50=np.array([3.,3.,0.,3.,0.]); c800=np.array([0.,3.,4.,0.,4.])
        scores={0:expit(np.zeros(5)),50:expit(c50),800:expit(c800)}
        return core.ledger(y,kinds,np.arange(5),np.zeros(5),0.,c50,c800,scores,{50:.9,800:.97})

    def test_score_and_threshold_losses_are_separate(self):
        arrays,r=self.example()
        self.assertEqual(r['cohorts']['positive']['score_change']['lost'],1)
        self.assertEqual(r['cohorts']['positive']['threshold_change']['lost'],1)
        self.assertEqual(r['cohorts']['positive']['total_change']['lost'],2)
        self.assertEqual(r['cohorts']['positive']['total_change']['gained'],1)
        self.assertEqual(r['cohorts']['normal']['total_change']['lost'],1)
        self.assertEqual(r['cohorts']['normal']['total_change']['gained'],1)
        self.assertEqual(int(arrays['normal_union'].sum()),2)

    def test_inclusive_ties_and_saturated_scores(self):
        r,t=core.ranks(np.array([1.,.5,1.,0.,.5]))
        np.testing.assert_array_equal(r,[1,3,1,5,3]); np.testing.assert_array_equal(t,[2,2,2,1,2])
        np.testing.assert_array_equal(core.flags(np.array([.5,.5,.6]),.5),[True,True,True])

    def test_score_improvement_can_be_lost_by_a_raised_cut(self):
        y=np.array([1,0]); kinds=np.array([b'4.0',b'0']); a=np.array([2.,0.]); b=np.array([2.1,0.])
        _,r=core.ledger(y,kinds,np.arange(2),np.zeros(2),0.,a,b,{0:expit(np.zeros(2)),50:expit(a),800:expit(b)}, {50:.8,800:.95})
        self.assertEqual(r['cohorts']['positive']['score_change']['lost'],0)
        self.assertEqual(r['cohorts']['positive']['threshold_change']['lost'],1)
        self.assertEqual(r['cohorts']['positive']['correction_decreased'],0)

    def test_lower_cut_can_reverse_a_score_loss(self):
        y=np.array([1,0]); kinds=np.array([b'1.0',b'0']); a=np.array([2.,0.]); b=np.array([1.,0.])
        _,r=core.ledger(y,kinds,np.arange(2),np.zeros(2),0.,a,b,{0:expit(np.zeros(2)),50:expit(a),800:expit(b)},{50:.8,800:.7})
        self.assertEqual(r['cohorts']['positive']['score_change']['lost'],1)
        self.assertEqual(r['cohorts']['positive']['threshold_change']['gained'],1)
        self.assertEqual(r['cohorts']['positive']['total_change']['lost'],0)

    def test_misaligned_or_duplicate_source_ids_are_rejected(self):
        y=np.array([1,0]); kinds=np.array([b'1.0',b'0']); z=np.zeros(2)
        with self.assertRaises(ValueError):
            core.ledger(y,kinds,np.array([7,7]),z,0.,z,z,{0:expit(z),50:expit(z),800:expit(z)},{50:.4,800:.6})
        with self.assertRaises(ValueError):
            core.ranks(np.array([.1,np.nan]))

    def test_branch_boundary_is_float32_and_missing_has_own_route(self):
        tree={'nodeid':0,'split':'x','split_condition':.1,'yes':1,'no':2,'missing':1,
              'children':[{'nodeid':1,'leaf':-.01},{'nodeid':2,'leaf':.02}]}
        x=np.array([[.099],[np.float32(.1)],[np.nan]],dtype=np.float32)
        np.testing.assert_array_equal(core.manual_paths([tree],x,['x'])[:,0],[1,2,1])
        table,paths,counts,_=core.tree_tables([tree],['x'])
        self.assertEqual(paths[0,1,0],1); self.assertEqual(paths[0,2,0],1)
        self.assertEqual(counts[0,0],1); self.assertLess(table[0,1],0)

    def test_leaf_support_counts_include_empty_type_and_every_tree(self):
        leaves=np.array([[1,2],[2,2],[1,1]],dtype=np.uint8)
        full=core.leaf_counts(leaves); pos=core.leaf_counts(leaves,np.array([True,False,True]))
        empty=core.leaf_counts(leaves,np.zeros(3,bool))
        self.assertEqual(int(full.sum()),6); self.assertEqual(int(pos.sum()),4)
        self.assertEqual(pos[0,1],2); self.assertEqual(pos[1,2],1)
        self.assertEqual(int(empty.sum()),0)

    def test_independent_branch_walk_matches_expected_800_routes(self):
        tree={'nodeid':0,'split':'x','split_condition':.1,'yes':1,'no':2,'missing':1,
              'children':[{'nodeid':1,'leaf':-.01},{'nodeid':2,'leaf':.02}]}
        import json
        x=np.zeros((3,128),dtype=np.float32); x[:,0]=[.09,.1,np.nan]
        leaf,use=verify.walk([json.dumps(tree)]*800,x,['x']+[f'z{i}' for i in range(127)],{'all':np.ones(3,bool)})
        np.testing.assert_array_equal(leaf[:,799],[1,2,1])
        self.assertEqual(use['50']['all']['x'],150); self.assertEqual(use['800']['all']['x'],2400)


if __name__=='__main__':
    unittest.main()
