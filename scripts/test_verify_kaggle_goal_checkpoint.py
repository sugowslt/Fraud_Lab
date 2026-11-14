import copy
import unittest
from verify_kaggle_goal_checkpoint import validate_report, validate_continuation


class MeasuredCheckpointTests(unittest.TestCase):
    def setUp(self):
        self.plan={'controls':{'learning_rate':.002,'weight_decay':.0003,'precision':'fp16','batch_size':4,
            'seed':41,'max_epochs':50,'patience_epochs':12,'min_improvement':1e-5},
            'domains':{'bank':{'fit_rows':10,'fit_positives':3}}}
        c=self.plan['controls'];config={k:c[k] for k in ('learning_rate','weight_decay','precision','batch_size','seed','max_epochs','min_improvement')}
        config.update(patience=12,candidate='A')
        policy={'scope':'development_only_reused_not_independent_validation'}
        self.report={'status':'paused_chunk_budget','contract':{'domain':'bank','config':config,
            'weighting':{'candidate':'A','fit_rows':10,'fit_positives':3,'negative_weight':1.,'positive_mean_weight':1.,'types':{'3':{'weight':1.}}}},
            'calibration_or_evaluation_used':False,'cursor':{'rows':10,'batch_size':4,'seed':41,'epoch':1,'offset':4,'steps':4,'processed_rows':14},
            'progress':{'history':[{'epoch':1,'processed_fit_rows':10,'development':policy}],
                'resume_audit':{'passed':True,'next_update_loss_delta':0},'training_seconds':1.,'best_ap':.5,'best_ap_epoch':1,'best_goal_epoch':1}}

    def test_valid_partial_next_epoch_preserves_all_counters(self):
        result=validate_report(self.report,self.plan,'bank','A')
        self.assertEqual(result['cursor']['processed_rows'],14)
        self.assertFalse(result['neural_tensor_state_loaded_locally'])
        self.assertTrue(result['actual_real_checkpoint_GPU_resumption_pending'])

    def test_inconsistent_cursor_rejected(self):
        self.report['cursor']['processed_rows']=13
        with self.assertRaises(ValueError):validate_report(self.report,self.plan,'bank','A')

    def test_holdout_use_and_wrong_domain_rejected(self):
        for key,value in [('calibration_or_evaluation_used',True)]:
            bad=copy.deepcopy(self.report);bad[key]=value
            with self.assertRaises(ValueError):validate_report(bad,self.plan,'bank','A')
        with self.assertRaises(ValueError):validate_report(self.report,self.plan,'card','A')

    def test_loss_weight_and_actual_resume_audit_rejected(self):
        bad=copy.deepcopy(self.report);bad['contract']['weighting']['types']['3']['weight']=2.
        with self.assertRaises(ValueError):validate_report(bad,self.plan,'bank','A')
        self.report['progress']['resume_audit']['next_update_loss_delta']=.1
        with self.assertRaises(ValueError):validate_report(self.report,self.plan,'bank','A')

    def test_history_and_missing_best_reference_rejected(self):
        bad=copy.deepcopy(self.report);bad['progress']['history'][0]['processed_fit_rows']=9
        with self.assertRaises(ValueError):validate_report(bad,self.plan,'bank','A')
        self.report['progress']['best_ap_epoch']=2
        with self.assertRaises(ValueError):validate_report(self.report,self.plan,'bank','A')

    def test_continuation_preserves_prior_history_and_counts_only_new_updates(self):
        prior=copy.deepcopy(self.report)
        self.report['cursor'].update(offset=8,steps=5,processed_rows=18)
        self.report['progress']['training_seconds']=3.
        result=validate_continuation(self.report,prior)
        self.assertEqual(result['additional_fit_rows'],4)
        self.assertEqual(result['additional_optimizer_steps'],1)
        self.assertEqual(result['additional_training_seconds'],2.)

    def test_restarted_model_and_changed_history_cannot_claim_continuation(self):
        prior=copy.deepcopy(self.report)
        with self.assertRaises(ValueError):validate_continuation(self.report,prior)
        self.report['cursor'].update(offset=8,steps=5,processed_rows=18)
        self.report['progress']['training_seconds']=3.
        self.report['progress']['history'][0]['processed_fit_rows']=9
        with self.assertRaises(ValueError):validate_continuation(self.report,prior)

    def test_changed_training_contract_cannot_claim_continuation(self):
        prior=copy.deepcopy(self.report)
        self.report['contract']['config']['candidate']='B'
        with self.assertRaises(ValueError):validate_continuation(self.report,prior)


if __name__=='__main__':unittest.main()
