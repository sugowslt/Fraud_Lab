import unittest
import numpy as np
from sklearn.metrics import average_precision_score
from compare_tabm_catboost_colab import fixed_grid,validate_predictions,function_ast


class DevelopmentComparisonTests(unittest.TestCase):
    def test_grid_includes_exact_independent_model_endpoints(self):
        y=np.array([0,1,0,1,0,1,0,1]);t=np.array([.1,.8,.3,.9,.2,.7,.4,.6]);c=1-t
        result=fixed_grid(y,t,c,np.repeat(np.arange(4),2))
        by_weight={r['tabm_weight']:r for r in result['candidates']}
        self.assertEqual(by_weight[1.]['ap'],average_precision_score(y,t))
        self.assertEqual(by_weight[0.]['ap'],average_precision_score(y,c))
        self.assertGreaterEqual(result['selected']['ap'],result['best_single_ap'])

    def test_exact_tie_keeps_single_tabm_and_reports_no_gain(self):
        y=np.tile([0,1],4);p=np.tile([.2,.8],4)
        result=fixed_grid(y,p,p,np.repeat(np.arange(4),2))
        self.assertEqual(result['selected']['tabm_weight'],1.)
        self.assertEqual(result['ap_gain_over_best_single'],0.)
        self.assertFalse(result['deployment_adopted'])

    def test_time_blocks_never_split_same_timestamp(self):
        y=np.tile([0,1],4);p=np.tile([.2,.8],4);ticks=np.array([1,1,1,1,1,2,2,3])
        result=fixed_grid(y,p,p,ticks)
        self.assertEqual(result['time_boundary_tick'],2)
        self.assertEqual([x['rows'] for x in result['selected']['time_blocks']],[5,3])
        self.assertFalse(result['time_blocks_are_independent_holdout'])

    def test_invalid_probabilities_and_misaligned_arrays_are_rejected(self):
        for t,c in (([.1],[.2,.8]),([float('nan'),.2],[.2,.8]),([-1,.2],[.2,.8]),([.1,2],[.2,.8])):
            with self.subTest(t=t),self.assertRaises(ValueError):
                validate_predictions([0,1],t,c)

    def test_reordered_time_rows_are_rejected(self):
        with self.assertRaises(ValueError):
            fixed_grid([0,1,0,1],[.1,.9,.2,.8],[.3,.6,.2,.9],[2,1,3,4])

    def test_source_matching_ignores_formatting_but_detects_logic_change(self):
        a='def pool(x):\n    return x + 1\n'
        b='def pool(x):\n return x+1 # same computation\n'
        c='def pool(x):\n return x+2\n'
        self.assertEqual(function_ast(a,'pool'),function_ast(b,'pool'))
        self.assertNotEqual(function_ast(a,'pool'),function_ast(c,'pool'))


if __name__=='__main__':
    unittest.main()
