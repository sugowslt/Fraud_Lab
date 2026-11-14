"""Independent type3-only weights, native identity and past/future policy checks."""
from __future__ import annotations

import hashlib
import json
import math
import time

import numpy as np
import xgboost as xgb
from threadpoolctl import threadpool_limits

import bank_xgb_type3_weighted as experiment
import verify_bank_xgb_primary_weighted as source_audit
import verify_bank_xgb_primary_temporal as metrics
import verify_bank_xgb_primary_depth_control as policy
from select_bank_mechanism_policy import array_digest

ROOT = experiment.ROOT
REPORT = ROOT/'reports/bank_xgb_type3_weighted_verification.json'


def independent_weights(y, kinds, weight):
    if weight not in (1,3,8) or len(y)!=len(kinds) or not np.isin(y,[0,1]).all():
        raise ValueError('Independent weight contract differs')
    return np.where((np.asarray(y)==1)&(np.asarray(kinds)==b'3.0'),weight,1).astype(np.float32)


def independent_choice(candidates):
    if set(candidates)!={'1','3','8'}:
        raise ValueError('Independent fixed800 grid differs')
    rank=[]
    for key,entry in candidates.items():
        if entry['policy']['threshold'] is None:continue
        m=entry['diagnostic']
        rank.append(((min(t['detected']/t['positives'] for t in m['subtypes'].values()),
                      m['confusion']['tp']/m['positives'],entry['ap'],-int(key)),key))
    if not rank:raise ValueError('No independently feasible candidate')
    return max(rank)[1]


def config_check(cfg, params):
    learner=cfg['learner'];tree=learner['gradient_booster']['tree_train_param']
    fields={'eta':'learning_rate','lambda':'reg_lambda','max_depth':'max_depth','min_child_weight':'min_child_weight',
            'max_delta_step':'max_delta_step','max_bin':'max_bin','subsample':'subsample','colsample_bytree':'colsample_bytree'}
    if any(not math.isclose(float(tree[native]),params[key],rel_tol=1e-7,abs_tol=0) for key,native in fields.items()):
        raise ValueError('Independent actual native training parameter differs')
    if (learner['gradient_booster']['gbtree_train_param']['tree_method']!='hist'
            or learner['objective']['name']!='binary:logistic' or float(learner['objective']['reg_loss_param']['scale_pos_weight'])!=1
            or learner['generic_param']['device']!='cpu' or learner['generic_param']['nthread']!='8'
            or learner['generic_param']['seed']!='42'):
        raise ValueError('Independent native objective/CPU/seed differs')


def verify_fit(path, plan, data, weight, selection_sha256=None):
    r=experiment.read(path);x,y,kinds=data;sig=r['signature']
    if (sig['plan_sha256']!=experiment.digest(experiment.PLAN) or sig['type3_weight']!=weight or sig['rounds']!=800
            or sig['selection_sha256']!=selection_sha256 or r['completed_rounds']!=800
            or r['new_research_fits']!=1 or not r['fit_started'] or r['fit_sample_rate']!=1.0
            or not r['serialized_predictions_verified'] or sig['block']=='development'):
        raise ValueError('Independent new fit/selection/row count contract differs')
    population=plan['populations'][sig['block']]
    if (sig['population']!=population or len(y)!=population['rows'] or x.shape!=(len(y),142)
            or array_digest(x)!=population['feature_sha256'] or array_digest(y,kinds)!=population['target_sha256']):
        raise ValueError('Independent original fit input/label/type differs')
    weights=independent_weights(y,kinds,weight)
    cached=np.load(ROOT/r['weights_path'],allow_pickle=False)
    if (not np.array_equal(weights,cached) or experiment.digest(ROOT/r['weights_path'])!=sig['weights_sha256']
            or r['weighted_type3_rows']!=int(((y==1)&(kinds==b'3.0')).sum())):
        raise ValueError('Independent all-fit type3-only row weights differ')
    for kind in ('artifact','native_config'):
        if experiment.digest(ROOT/r[kind+'_path'])!=r[kind+'_sha256']:
            raise ValueError('Independent new native artifact/config hash differs')
    cfg=experiment.read(ROOT/r['native_config_path']);config_check(cfg,plan['parameters'])
    native_bias=float(json.loads(cfg['learner']['learner_model_param']['base_score'])[0])
    expected=float(np.sum(weights[y==1],dtype=np.float64)/np.sum(weights,dtype=np.float64))
    if not math.isclose(native_bias,expected,rel_tol=2e-6,abs_tol=1e-9):
        raise ValueError('Independent row-weight positive-mean intercept differs')
    model=xgb.Booster(params={'nthread':8});model.load_model(ROOT/r['artifact_path'])
    dump=model.get_dump(dump_format='json',with_stats=True)
    def depth(node):
        return 0 if 'leaf' in node else 1+max(depth(child) for child in node['children'])
    maximum=max(depth(json.loads(t)) for t in dump)
    sha=hashlib.sha256(json.dumps(dump,separators=(',',':')).encode()).hexdigest()
    identity={'rounds':800,'features':142,'actual_base_score':native_bias,'actual_max_depth':maximum,'tree_dump_sha256':sha}
    saved=json.loads(model.save_config())['learner']['learner_model_param']
    if (identity!=r['native_identity'] or model.num_boosted_rounds()!=800 or len(dump)!=800 or maximum>6
            or model.num_features()!=142 or model.feature_types!=plan['feature_types']
            or float(json.loads(saved['base_score'])[0])!=native_bias or saved['boost_from_average']!='1'):
        raise ValueError('Independent new native trees/features/bias differ')
    checkpoint=experiment.OUTPUT/f"{r['fit_id']}-checkpoint.ubj"
    if experiment.digest(checkpoint)!=r['checkpoint_sha256']:
        raise ValueError('Independent new fit checkpoint hash differs')
    restored=xgb.Booster(params={'nthread':8});restored.load_model(checkpoint)
    predicted=model.inplace_predict(x)
    if not np.array_equal(predicted,restored.inplace_predict(x)) or array_digest(predicted)!=r['fit_prediction_sha256']:
        raise ValueError('Independent all-fit checkpoint/serialization prediction differs')
    if sum(t['end_round']-t['start_round'] for t in r['training_segments'])!=800:
        raise ValueError('Training checkpoint segments do not cover800 rounds')
    return model,{'rows':len(y),'positives':int(y.sum()),'type3_positives':r['weighted_type3_rows'],
                  'type3_weight':weight,'sum_weights':float(weights.sum()),'actual_base_score':native_bias,
                  'actual_max_depth':maximum,'all_rows_used':True}


def verify():
    if experiment.stopped():raise RuntimeError('STOP before type3 independent verification')
    start=time.monotonic();p=experiment.specification();s=experiment.read(experiment.SELECTION);r=experiment.read(experiment.REPORT)
    experiment.selection_contract(s)
    blocks,source=source_audit.verified_inputs(p)
    if (r['plan_sha256']!=experiment.digest(experiment.PLAN) or r['selection_sha256']!=experiment.digest(experiment.SELECTION)
            or r['runtime_model_changed'] or r['operational_release_ready']):
        raise ValueError('Independent report binding/promotion boundary differs')
    fits={};past_scores={}
    for weight in (1,3,8):
        fragments=[]
        for fold in p['folds']:
            if experiment.stopped():raise RuntimeError('STOP between independent past verifications')
            name=fold['id'];x,y,kinds=blocks[name+'-validation']
            if weight==1:
                ref=p['reference_past_fits'][name]
                config_check(experiment.read(ROOT/ref['native_config_path']),p['parameters'])
                score=np.load(experiment.previous.CACHE/f'w1-{name}-800-scores.npy',allow_pickle=False)
                # This signed baseline's full fitting/prediction audit was already completed.
                original=experiment.read(ROOT/p['reference_past_selection'])['candidates']['1-800']
                if s['candidates']['1']!=original:raise ValueError('Reused past baseline changed')
            else:
                path=ROOT/f'reports/bank_xgb_type3_weighted_w{weight}-{name}_fit.json'
                model,fits[f'w{weight}-{name}']=verify_fit(path,p,blocks[name+'-fit'],weight)
                score=model.inplace_predict(x);cache=experiment.CACHE/f'w{weight}-{name}-scores.npy'
                if not np.array_equal(score,np.load(cache,allow_pickle=False)):
                    raise ValueError('Independent past800 prediction differs')
            period=s['candidates'][str(weight)]['periods'][name]
            metrics.check_measured(y,kinds,score,period,p['targets'],selected=True)
            fragments.append((y,kinds,score))
        labels=np.concatenate([t[0] for t in fragments]);kinds=np.concatenate([t[1] for t in fragments]);score=np.concatenate([t[2] for t in fragments])
        if len(labels)!=205960 or int(labels.sum())!=441 or array_digest(score)!=s['candidates'][str(weight)]['pooled_score_sha256']:
            raise ValueError('Independent unweighted past pooling differs')
        metrics.check_measured(labels,kinds,score,s['candidates'][str(weight)],p['targets'],selected=True)
        past_scores[str(weight)]=array_digest(score)
    selected=independent_choice(s['candidates'])
    if selected!=s['selected_key'] or s['development_rows_used']!=0:
        raise ValueError('Independent past-only choice differs')
    x,y,kinds=blocks['development'];flags={};goal_checks={}
    for weight in sorted({1,int(selected)}):
        if experiment.stopped():raise RuntimeError('STOP between independent full verifications')
        path=ROOT/f'reports/bank_xgb_type3_weighted_full-w{weight}_fit.json'
        model,fits[f'full-w{weight}']=verify_fit(path,p,blocks['full-fit'],weight,experiment.digest(experiment.SELECTION))
        entry=r['results'][str(weight)];record=experiment.read(path)
        if entry['artifact']!={key:record[key] for key in ('artifact_path','artifact_sha256','native_identity')} or entry['fit_record_sha256']!=experiment.digest(path):
            raise ValueError('Independent full artifact/record differs')
        score=model.inplace_predict(x)
        if experiment.digest(ROOT/entry['score_path'])!=entry['score_sha256'] or not np.array_equal(score,np.load(ROOT/entry['score_path'],allow_pickle=False)):
            raise ValueError('Independent all-development native probability differs')
        if entry['frozen_past_cut_evaluation']['policy']['threshold']!=s['candidates'][str(weight)]['policy']['threshold']:
            raise ValueError('Full evaluation cut is not frozen from past')
        metrics.check_measured(y,kinds,score,entry['frozen_past_cut_evaluation'],p['targets'],selected=False)
        flags[str(weight)]=metrics.check_measured(y,kinds,score,entry['development_p90_diagnostic'],p['targets'],selected=True)
        goal_checks[str(weight)]=policy.independent_goal_search(y,kinds,score,p['targets'])
        if goal_checks[str(weight)]!=entry['all_goal_threshold_search']:
            raise ValueError('Independent exhaustive goals search differs')
        for key,column in [('no_sender_history',23),('new_sender_recipient_pair',29)]:
            mask=(y==1)&(x[:,column]==0);expected={'positives':int(mask.sum()),'detected':int((mask&flags[str(weight)]).sum())}
            if entry['hard_cases'][key]!=expected:raise ValueError('Independent hard-case denominator differs')
    old=experiment.read(experiment.previous.REPORT)
    references=[('matched_full_w1',r['results']['1']['development_p90_diagnostic'],r['results']['1']['score_path']),
        ('original_w1',old['references']['depth6_800']['diagnostic'],experiment.read(experiment.previous.PLAN)['reuse_full_model']['score_path']),
        ('global_w8',old['development_p90_diagnostic'],old['score_path'])]
    for name,diagnostic,path in references:
        score=np.load(ROOT/path,allow_pickle=False)
        oldflag=score>=diagnostic['policy']['threshold'];newflag=flags[selected]
        positive=y==1
        exchange={'lost_tp':int((positive&oldflag&~newflag).sum()),'new_tp':int((positive&~oldflag&newflag).sum()),
                  'removed_fp':int((~positive&oldflag&~newflag).sum()),'new_fp':int((~positive&~oldflag&newflag).sum())}
        pertype={code.decode():{'lost':int(((y==1)&(kinds==code)&oldflag&~newflag).sum()),
                              'new':int(((y==1)&(kinds==code)&~oldflag&newflag).sum())} for code in np.unique(kinds[y==1])}
        if r['references'][name]!={'diagnostic':diagnostic,'alert_exchange':exchange,'type_exchange':pertype}:
            raise ValueError('Independent original/control/global8 exchange differs')
    expected_count=4+len({1,int(selected)})
    if (len(fits)!=expected_count or r['new_research_fits']!=expected_count or r['research_fits_total']!=68+expected_count
            or r['research_targets_passed']!=(goal_checks[selected]['selected'] is not None)
            or r['frozen_policy_targets_passed']!=r['results'][selected]['frozen_past_cut_evaluation']['all_goals_passed']):
        raise ValueError('Independent fit totals/goals differ')
    fixture=experiment.read(experiment.FIXTURE)
    for weight in (1,3,8):
        value=fixture['results'][str(weight)];expected=(4+2*(weight-1))/(20+2*(weight-1))
        if not math.isclose(value['actual_bias'],expected,rel_tol=2e-6,abs_tol=1e-9) or not value['normal_type3_weights_unchanged']:
            raise ValueError('Independent fixture row-weight mean differs')
    value={'stage':'27-48_independent_type3_verification_complete','plan_sha256':experiment.digest(experiment.PLAN),
           'selection_sha256':experiment.digest(experiment.SELECTION),'report_sha256':experiment.digest(experiment.REPORT),
           'source':source,'actual_new_fits':fits,'past_candidate_count':3,'past_period_count':6,
           'past_pooled_score_sha256':past_scores,'selected_weight':int(selected),'goal_searches':goal_checks,
           'new_research_fits':expected_count,'research_fits_total':68+expected_count,'new_models_fit_by_verifier':0,
           'native_fixture_fits_verified':3,'runtime_model_changed':False,'operational_release_ready':False,
           'seconds':round(time.monotonic()-start,3)}
    experiment.write(REPORT,value);experiment.emit(stage=value['stage'],new_research_fits=expected_count,seconds=value['seconds'])


if __name__=='__main__':
    with threadpool_limits(limits=8):verify()
