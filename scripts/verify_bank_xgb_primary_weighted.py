"""Independent weighted objective/intercept, chronological choice and native replay audit."""
from __future__ import annotations

import hashlib
import json
import math
import time

import numpy as np
import xgboost as xgb
from sklearn.metrics import average_precision_score
from threadpoolctl import threadpool_limits

import bank_xgb_primary_weighted as experiment
import verify_bank_xgb_primary_temporal as metrics
import verify_bank_xgb_primary_depth_control as independent
from select_bank_mechanism_policy import array_digest

ROOT = experiment.ROOT
REPORT = ROOT / 'reports/bank_xgb_primary_weighted_verification.json'


def verified_inputs(plan):
    """Reuse signed prior source reconstruction; verify every current input hash."""
    parent_path = ROOT/'reports/bank_xgb_primary_rolling_verification.json'
    parent = experiment.read(parent_path)
    previous = experiment.read(experiment.rolling.PLAN)
    full_plan = experiment.read(experiment.rolling.primary.PLAN)
    if (parent['plan_sha256'] != experiment.digest(experiment.rolling.PLAN)
            or parent['report_sha256'] != experiment.digest(experiment.rolling.REPORT)
            or parent['selection_sha256'] != experiment.digest(experiment.rolling.SELECTION)
            or parent['source']['source_rows'] != 785769):
        raise ValueError('Previously verified source reconstruction binding differs')
    blocks = {}
    populations = {**previous['populations'], **{name:full_plan['populations'][name] for name in ('full-fit','development')}}
    for name, population in populations.items():
        data = (experiment.rolling.primary.inputs(name) if name in ('full-fit','development')
                else experiment.rolling.inputs(name))
        x,y,kinds = data
        types = {kind.decode('ascii'):int(((y==1)&(kinds==kind)).sum()) for kind in np.unique(kinds[y==1])}
        observed = {'rows':len(y),'positives':int(y.sum()),'positive_types':types,
                    'feature_sha256':array_digest(x),'target_sha256':array_digest(y,kinds)}
        if x.shape!=(len(y),142) or observed!=population:
            raise ValueError('Current input differs from previously reconstructed original rows')
        if name not in ('full-fit','development') and population!=plan['populations'][name]:
            raise ValueError('Weighted protocol input differs from source proof')
        blocks[name]=data
    return blocks, {**parent['source'],'prior_source_reconstruction_reused':True,
                    'prior_verification_sha256':experiment.digest(parent_path),
                    'all_current_input_and_target_hashes_verified':True,
                    'new_source_sql_reconstruction_run':False}


def independent_choice(records):
    required = {f'{w}-{r}' for w in (1,3,8) for r in (50,100,200,400,600,800)}
    if set(records) != required:
        raise ValueError('Independent candidate grid differs')
    ranked = []
    for key, item in records.items():
        if item['policy']['threshold'] is None:
            continue
        weight, rounds = map(int, key.split('-'))
        m = item['diagnostic']
        minimum = min(t['detected']/t['positives'] for t in m['subtypes'].values())
        ranked.append(((minimum, m['confusion']['tp']/m['positives'], item['ap'], -weight, -rounds), key))
    if not ranked:
        raise ValueError('No independent feasible past candidate')
    ranked.sort(reverse=True)
    return ranked[0][1]


def verify_fit(path, plan, data, weight, rounds, selection_sha256=None):
    record = experiment.read(path)
    x, y, _ = data
    signature = record['signature']
    if (signature['plan_sha256'] != experiment.digest(experiment.PLAN) or signature['weight'] != weight
            or signature['rounds'] != rounds or signature['selection_sha256'] != selection_sha256
            or record['completed_rounds'] != rounds or record['new_research_fits'] != 1
            or record['fit_sample_rate'] != 1.0 or not record['fit_started'] or not record['serialized_predictions_verified']):
        raise ValueError('Actual weighted fit/selection/signature differs')
    population = (experiment.read(experiment.rolling.primary.PLAN)['populations']['full-fit']
                  if signature['block'] == 'full-fit' else plan['populations'][signature['block']])
    if (signature['population'] != population or population['rows'] != len(y)
            or population['feature_sha256'] != array_digest(x) or population['target_sha256'] != array_digest(data[1],data[2])):
        raise ValueError('Weighted full-row input/target population differs')
    for field in ('artifact','native_config'):
        if experiment.digest(ROOT/record[field+'_path']) != record[field+'_sha256']:
            raise ValueError('Weighted serialized config/artifact changed')
    learner = experiment.read(ROOT/record['native_config_path'])['learner']
    tree = learner['gradient_booster']['tree_train_param']
    for name, key in (('eta','learning_rate'),('lambda','reg_lambda'),('max_depth','max_depth'),
                      ('min_child_weight','min_child_weight'),('max_delta_step','max_delta_step'),
                      ('max_bin','max_bin'),('subsample','subsample'),('colsample_bytree','colsample_bytree')):
        if not np.isclose(float(tree[key]), plan['parameters'][name], rtol=1e-7,atol=0):
            raise ValueError('Independent actual fitting parameters differ')
    if (float(learner['objective']['reg_loss_param']['scale_pos_weight']) != weight
            or learner['gradient_booster']['gbtree_train_param']['tree_method'] != 'hist'
            or learner['generic_param']['device'] != 'cpu' or int(learner['generic_param']['nthread']) != 8
            or int(learner['generic_param']['seed']) != 42):
        raise ValueError('Independent native fitting weight/CPU/seed differs')
    positive, negative = int(np.count_nonzero(y==1)), int(np.count_nonzero(y==0))
    expected = 1/(1+math.exp(2*(negative-weight*positive)/(negative+weight*positive)))
    native_bias = float(json.loads(learner['learner_model_param']['base_score'])[0])
    if not math.isclose(native_bias,expected,rel_tol=2e-6,abs_tol=1e-9):
        raise ValueError('Independent weighted Newton automatic bias differs')
    model = xgb.Booster()
    model.load_model(ROOT/record['artifact_path'])
    cfg = json.loads(model.save_config())['learner']
    trees = model.get_dump(dump_format='json',with_stats=True)
    def depth(node):
        return 0 if 'leaf' in node else 1+max(depth(c) for c in node['children'])
    maximum = max(depth(json.loads(t)) for t in trees)
    tree_hash = hashlib.sha256(json.dumps(trees,separators=(',',':')).encode('utf-8')).hexdigest()
    wanted = {'rounds':rounds,'features':142,'weight':weight,'actual_base_score':native_bias,
              'actual_max_depth':maximum,'tree_dump_sha256':tree_hash}
    if (record['native_identity'] != wanted or maximum>6 or model.num_features()!=142
            or model.num_boosted_rounds()!=rounds or len(trees)!=rounds or model.feature_types!=plan['feature_types']
            or cfg['objective']['name']!='binary:logistic' or cfg['gradient_booster']['name']!='gbtree'
            or float(cfg['objective']['reg_loss_param']['scale_pos_weight'])!=weight
            or cfg['learner_model_param']['base_score']!=learner['learner_model_param']['base_score']
            or cfg['learner_model_param']['boost_from_average']!='1'):
        raise ValueError('Independent native weighted tree/auto bias identity differs')
    checkpoint = experiment.OUTPUT/f"{record['fit_id']}-checkpoint.ubj"
    if experiment.digest(checkpoint)!=record['checkpoint_sha256']:
        raise ValueError('Weighted final checkpoint changed')
    restored=xgb.Booster();restored.load_model(checkpoint)
    score=model.inplace_predict(x)
    if not np.array_equal(score,restored.inplace_predict(x)) or array_digest(score)!=record['fit_prediction_sha256']:
        raise ValueError('Independent all-fit-row checkpoint/serialization differs')
    return model, {'weight':weight,'rounds':rounds,'fit_rows':len(y),'positives':positive,
                   'actual_base_score':native_bias,'actual_max_depth':maximum}


def main():
    if experiment.stopped():
        experiment.emit(stage='stopped_before_weighted_verification')
        return
    start=time.monotonic()
    plan=experiment.specification()
    selection=experiment.read(experiment.SELECTION)
    report=experiment.read(experiment.REPORT)
    experiment.selection_contract(selection)
    if (report['plan_sha256']!=experiment.digest(experiment.PLAN)
            or report['selection_sha256']!=experiment.digest(experiment.SELECTION)
            or report['runtime_model_changed'] or report['operational_release_ready']):
        raise ValueError('Weighted report identity/readiness differs')
    blocks,source=verified_inputs(plan)
    models,actual_fits={},{}
    for weight in (1,3,8):
        for name in ('november','december'):
            if weight==1:
                record=plan['weight1_reference_fits'][name]
                model=xgb.Booster();model.load_model(ROOT/record['artifact_path'])
                # The old source model identity includes the unweighted positive-fraction bias.
                independent.verify_source_model(model,blocks[name+'-fit'][1],record['native_identity'])
            else:
                path=ROOT/f'reports/bank_xgb_primary_weighted_w{weight}-{name}_fit.json'
                model,actual_fits[f'w{weight}-{name}']=verify_fit(path,plan,blocks[name+'-fit'],weight,800)
            models[weight,name]=model
    for weight in (1,3,8):
        for rounds in (50,100,200,400,600,800):
            item=selection['candidates'][f'{weight}-{rounds}']
            parts=[]
            for name in ('november','december'):
                x,y,kinds=blocks[name+'-validation']
                values=models[weight,name].inplace_predict(x,iteration_range=(0,rounds))
                path=experiment.CACHE/f'w{weight}-{name}-{rounds}-scores.npy'
                if experiment.digest(path)!=item['periods'][name]['score_sha256'] or not np.array_equal(values,np.load(path,allow_pickle=False)):
                    raise ValueError('Independent weighted past prefix differs')
                metrics.check_measured(y,kinds,values,item['periods'][name],plan['targets'],selected=True)
                parts.append((y,kinds,values))
            y,kinds,score=(np.concatenate([p[i] for p in parts]) for i in range(3))
            if len(y)!=205960 or int(y.sum())!=441 or array_digest(score)!=item['pooled_score_sha256']:
                raise ValueError('Independent weighted chronological pool differs')
            metrics.check_measured(y,kinds,score,item,plan['targets'],selected=True)
    selected=independent_choice(selection['candidates'])
    weight,rounds=map(int,selected.split('-'))
    cut=selection['candidates'][selected]['policy']['threshold']
    if (selection['selected_key']!=selected or report['selected_weight']!=weight or report['selected_rounds']!=rounds
            or report['frozen_threshold']!=cut or report['frozen_past_cut_evaluation']['policy']['threshold']!=cut):
        raise ValueError('Independent weakest-type-first past choice/cut differs')
    xf,yf,_=blocks['full-fit']
    x,y,kinds=blocks['development']
    if weight==1:
        artifact=report['artifact']
        model=xgb.Booster();model.load_model(ROOT/artifact['artifact_path'])
        full=xgb.Booster();full.load_model(ROOT/plan['reuse_full_model']['artifact_path'])
        trees,bias=independent.verify_source_model(full,yf,plan['reuse_full_model']['native_identity'])
        if (experiment.digest(ROOT/artifact['artifact_path'])!=artifact['artifact_sha256']
                or model.get_dump(dump_format='json',with_stats=True)!=trees[:rounds]
                or model.num_boosted_rounds()!=rounds or model.num_features()!=142 or model.feature_types!=full.feature_types
                or json.loads(model.save_config())['learner']['learner_model_param']['base_score']!=bias
                or not np.array_equal(model.inplace_predict(xf),full.inplace_predict(xf,iteration_range=(0,rounds)))
                or array_digest(model.inplace_predict(xf))!=artifact['fit_predictions_sha256']
                or artifact['serialized_all_fit_rows_verified']!=len(yf) or artifact['serialized_all_development_rows_verified']!=len(y)
                or artifact['new_models_fit']!=0 or not artifact['first_original_trees_unchanged']):
            raise ValueError('Independent unweighted full prefix reuse differs')
        fit_count=4
    else:
        path=ROOT/f'reports/bank_xgb_primary_weighted_full-w{weight}_fit.json'
        model,actual_fits['full']=verify_fit(path,plan,blocks['full-fit'],weight,rounds,experiment.digest(experiment.SELECTION))
        record=experiment.read(path)
        if (report['final_fit_record_sha256']!=experiment.digest(path)
                or report['artifact']!={key:record[key] for key in ('artifact_path','artifact_sha256','native_identity')}):
            raise ValueError('Selected weighted final artifact differs')
        fit_count=5
    score=model.inplace_predict(x)
    if experiment.digest(ROOT/report['score_path'])!=report['score_sha256'] or not np.array_equal(score,np.load(ROOT/report['score_path'],allow_pickle=False)):
        raise ValueError('Independent weighted full-development predictions differ')
    metrics.check_measured(y,kinds,score,report['frozen_past_cut_evaluation'],plan['targets'],selected=False)
    flags=metrics.check_measured(y,kinds,score,report['development_p90_diagnostic'],plan['targets'],selected=True)
    goals=independent.independent_goal_search(y,kinds,score,plan['targets'])
    if (goals!=report['all_goal_threshold_search'] or report['research_targets_passed']!=(goals['selected'] is not None)
            or report['frozen_policy_targets_passed']!=report['frozen_past_cut_evaluation']['all_goals_passed']
            or report['new_research_fits']!=fit_count or report['research_fits_total']!=63+fit_count):
        raise ValueError('Independent goals/actual fit counts differ')
    previous=experiment.read(experiment.rolling.REPORT)
    paths={'depth6_800':plan['reuse_full_model']['score_path'],
           'depth3_200':experiment.read(experiment.rolling.primary.REPORT)['score_path'],
           'depth6_200':experiment.read(experiment.rolling.reuse.REPORT)['comparisons']['200']['score_path']}
    for name,path in paths.items():
        values=np.load(ROOT/path,allow_pickle=False)
        item=report['references'][name]
        oldflags=metrics.check_measured(y,kinds,values,item['diagnostic'],plan['targets'],selected=True)
        if (item['diagnostic']!=previous['references'][name]['diagnostic'] or item['score_sha256']!=array_digest(values)
                or independent.independent_exchange(y,oldflags,flags)!=item['alert_exchange']):
            raise ValueError('Independent weighted alert exchange/reference differs')
    for name,feature in (('no_sender_history','sender_all_count_log'),('new_sender_recipient_pair','recipient_all_count_log')):
        mask=(y==1)&(x[:,plan['feature_names'].index(feature)]==0)
        if report['diagnostic_hard_cases'][name]!={'positives':int(mask.sum()),'detected':int((mask&flags).sum())}:
            raise ValueError('Independent weighted history hard cases differ')
    result={'stage':'27-46_weighted_independently_verified','plan_sha256':experiment.digest(experiment.PLAN),
            'selection_sha256':experiment.digest(experiment.SELECTION),'report_sha256':experiment.digest(experiment.REPORT),
            'source':source,'actual_fits':actual_fits,'selected_key':selected,'full_fit_rows':len(yf),'development_rows':len(y),
            'past_candidate_count':18,'per_period_prefix_count':36,'new_research_fits':fit_count,'research_fits_total':63+fit_count,
            'goal_search':goals,'runtime_model_changed':False,'operational_release_ready':False,
            'seconds':round(time.monotonic()-start,3),'evaluation_limit':plan['evaluation_limit']}
    experiment.write(REPORT,result)
    experiment.emit(stage=result['stage'],selected=selected,new_research_fits=fit_count,seconds=result['seconds'])


if __name__=='__main__':
    with threadpool_limits(limits=8):
        main()
