"""Contract tests use small synthetic fixtures; measured results use real requests."""
from pathlib import Path
import sys,unittest
import numpy as np

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
from transaction_history_features import SOURCE_FIELDS,numerical_names,categorical_names
from card_calendar_features import FEATURE_NAMES
from card_calendar_candidate import build_inputs

class PreprocessorContract:
    numerical_names=list(numerical_names('card'))+list(FEATURE_NAMES)
    categorical_names=list(categorical_names('card'))
    state={'category_mappings':[{'A':2} for _ in categorical_names]}

def transaction(day='20240212',hour=12,amount='3000',card='C1',merchant='M1'):
    row={k:'A' for k in SOURCE_FIELDS['card']}
    row.update(승인일자=day,승인시간대=str(hour),통합승인금액=amount,카드KEY=card,가맹점KEY=merchant,
               카드이용한도금액='100000',할부가능개월수='12')
    return row

class CandidateContractTest(unittest.TestCase):
    def setUp(self):
        self.pre=PreprocessorContract()
        self.request={'transaction':transaction(),'history':[transaction('20240101',9,'1000'),transaction('20240102',10,'2000')],
                      'datasetMonths':['202401','202402']}

    def test_prior_calendar_statistics(self):
        features=build_inputs(self.request,self.pre)
        self.assertEqual(features.numerical.shape,(1,134));self.assertEqual(features.categorical.shape,(1,15))
        np.testing.assert_array_equal(features.numerical[0,121:125],[2,3000,1500,2])

    def test_history_order_does_not_change_features(self):
        a=build_inputs(self.request,self.pre);b=build_inputs({**self.request,'history':self.request['history'][::-1]},self.pre)
        np.testing.assert_array_equal(a.numerical,b.numerical)

    def test_unrelated_history_does_not_change_features(self):
        a=build_inputs(self.request,self.pre)
        b=build_inputs({**self.request,'history':self.request['history']+[transaction('20240103',1,'7','C9','M9')]},self.pre)
        np.testing.assert_array_equal(a.numerical,b.numerical);self.assertEqual(b.observed_context['relevant_history_rows_used'],2)

    def test_unavailable_previous_month_is_missing(self):
        a=build_inputs({**self.request,'history':[],'datasetMonths':['202402']},self.pre)
        self.assertTrue(np.isnan(a.numerical[0,121]));self.assertIsNone(a.observed_context['card_previous_calendar_month_observed_count'])
        self.assertFalse(a.input_support['previous_month_coverage_available'])

    def test_observed_empty_month_is_zero_count_but_missing_mean(self):
        a=build_inputs({**self.request,'history':[]},self.pre)
        self.assertEqual(a.numerical[0,121],0);self.assertTrue(np.isnan(a.numerical[0,123]))
        self.assertTrue(a.input_support['previous_month_coverage_available']);self.assertTrue(a.input_support['card_cold_start'])

    def test_target_labels_are_not_model_inputs(self):
        with self.assertRaises(ValueError):build_inputs({**self.request,'transaction':{**self.request['transaction'],'이상거래여부':'1'}},self.pre)

    def test_history_labels_are_not_model_inputs(self):
        with self.assertRaises(ValueError):build_inputs({**self.request,'history':[{**self.request['history'][0],'이상거래여부':'0'}]},self.pre)

    def test_same_hour_and_future_history_rejected(self):
        for row in [self.request['transaction'],transaction('20240213')]:
            with self.subTest(row=row['승인일자']),self.assertRaises(ValueError):build_inputs({**self.request,'history':[row]},self.pre)

    def test_overflow_nonfinite_negative_and_boolean_amount_rejected(self):
        for value in ['1e999','NaN','-1',True]:
            with self.subTest(value=value),self.assertRaises(ValueError):build_inputs({**self.request,'transaction':{**self.request['transaction'],'통합승인금액':value}},self.pre)

    def test_unknown_and_missing_categories_remain_distinct(self):
        row={**self.request['transaction'],'승인발생경로코드':'UNSEEN','국내해외여부':''}
        a=build_inputs({**self.request,'transaction':row},self.pre)
        self.assertIn('승인발생경로코드',a.input_support['unknown_categories']);self.assertIn('국내해외여부',a.input_support['missing_categories'])

    def test_history_limit_refuses_to_truncate(self):
        with self.assertRaises(ValueError):build_inputs(self.request,self.pre,max_history_rows=1)

    def test_missing_coverage_and_unknown_request_fields_rejected(self):
        for request in [{**self.request,'datasetMonths':[]},{**self.request,'extra':True}]:
            with self.assertRaises(ValueError):build_inputs(request,self.pre)

if __name__=='__main__':unittest.main()
