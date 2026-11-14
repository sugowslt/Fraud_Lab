"""27-48: type3-only row weights; past-only selection and explicit matched control."""
from __future__ import annotations

import argparse
import json
import time

import numpy as np
import xgboost as xgb
from threadpoolctl import threadpool_limits

import bank_xgb_primary_weighted as previous
from select_bank_mechanism_policy import array_digest
from select_bank_capacity_policy import eligible_policy

ROOT, rolling = previous.ROOT, previous.rolling
primary = rolling.primary
read, write, digest, emit = previous.read, previous.write, previous.digest, previous.emit
PLAN = ROOT/'reports/bank_xgb_type3_weighted_protocol.json'
SELECTION = ROOT/'reports/bank_xgb_type3_weighted_selection.json'
REPORT = ROOT/'reports/bank_xgb_type3_weighted_2022Q1.json'
PRIOR = ROOT/'data/work-state/stage27-xgb-weighted-loss-progress-20261011.json'
DESIGN = ROOT/'data/work-state/stage27-xgb-type3-weighted-learning-next-20261011.md'
FIXTURE = ROOT/'data/work-state/stage27-xgb-type3-weighted-native-fixtures-20261011.json'
DUPLICATES = ROOT/'data/work-state/stage27-xgb-type3-weighted-duplicates-20261011.json'
PAUSE = ROOT/'data/work-state/stage27-xgb-type3-weighted-pause.json'
CACHE = ROOT/'data/.bank-xgb-type3-weighted-cache'
OUTPUT = ROOT/'models/bank_window_candidates/xgb-type3-weighted'
WEIGHTS = (1, 3, 8)


def stopped():
    own = read(PAUSE)['stop'] if PAUSE.exists() else False
    if not isinstance(own, bool):
        raise ValueError('Type3 pause must be boolean')
    return primary.stopped() or own


def row_weights(y, kinds, weight):
    y, kinds = np.asarray(y), np.asarray(kinds)
    if y.ndim != 1 or kinds.shape != y.shape or not np.isin(y, [0, 1]).all() or weight not in WEIGHTS:
        raise ValueError('Type3 weights require aligned binary fit labels and declared multiplier')
    result = np.ones(len(y), dtype=np.float32)
    result[(y == 1) & (kinds.astype(str) == '3.0')] = weight
    return result


def weighted_bias(y, weights):
    if len(y) != len(weights) or not np.isin(y, [0, 1]).all() or not np.isfinite(weights).all() or (weights <= 0).any():
        raise ValueError('Weighted mean requires finite positive weights and binary labels')
    return float(np.dot(np.asarray(y, np.float64), np.asarray(weights, np.float64))/np.sum(weights, dtype=np.float64))


def validate_config(config, params):
    learner = config['learner']; tree = learner['gradient_booster']['tree_train_param']
    for key, native in (('eta', 'learning_rate'), ('lambda', 'reg_lambda'), ('max_depth', 'max_depth'),
                        ('min_child_weight', 'min_child_weight'), ('max_delta_step', 'max_delta_step'),
                        ('max_bin', 'max_bin'), ('subsample', 'subsample'), ('colsample_bytree', 'colsample_bytree')):
        if not np.isclose(float(tree[native]), params[key], rtol=1e-7, atol=0):
            raise ValueError(f'Actual type3 native parameter differs: {native}')
    if (learner['objective']['name'] != 'binary:logistic'
            or float(learner['objective']['reg_loss_param']['scale_pos_weight']) != 1
            or learner['gradient_booster']['gbtree_train_param']['tree_method'] != 'hist'
            or learner['generic_param']['device'] != 'cpu' or int(learner['generic_param']['nthread']) != 8
            or int(learner['generic_param']['seed']) != 42):
        raise ValueError('Type3 native objective/CPU/thread/seed differs')


def identity(model, y, weights):
    cfg = json.loads(model.save_config())['learner']
    bias = float(json.loads(cfg['learner_model_param']['base_score'])[0])
    trees = [json.loads(t) for t in model.get_dump(dump_format='json', with_stats=True)]
    def depth(node):
        return 0 if 'leaf' in node else 1+max(depth(child) for child in node['children'])
    maximum = max(depth(t) for t in trees)
    if (model.num_features() != 142 or model.num_boosted_rounds() != 800 or len(trees) != 800
            or maximum > 6 or model.feature_types != ['c' if i in (2, 3) else 'q' for i in range(142)]
            or cfg['objective']['name'] != 'binary:logistic' or cfg['gradient_booster']['name'] != 'gbtree'
            or cfg['learner_model_param']['boost_from_average'] != '1'
            or not np.isclose(bias, weighted_bias(y, weights), rtol=2e-6, atol=1e-9)):
        raise ValueError('Type3 native round/depth/features/weighted mean bias differs')
    return {'rounds': 800, 'features': 142, 'actual_base_score': bias, 'actual_max_depth': maximum,
            'tree_dump_sha256': rolling.reuse.tree_hash(model)}


def native_fixtures():
    if FIXTURE.exists():
        fixture = read(FIXTURE)
        if fixture['code_sha256'] != digest(__file__):
            raise ValueError('Preserve fixture: code changed')
        primary.guard(fixture['files_sha256'])
        emit(stage='completed_type3_fixtures_not_repeated', new_research_fits=0)
        return
    if stopped():
        raise RuntimeError('STOP before native contract fixtures')
    params = read(previous.PLAN)['parameters']
    x = np.random.default_rng(42).normal(size=(20, 142)).astype(np.float32)
    x[:, 2], x[:, 3] = np.arange(20)%4, np.arange(20)%7
    y = np.array([0]*16+[1]*4, np.uint8)
    kinds = np.array(['3.0']*18+['2.0']*2, dtype='S16')
    feature_types = ['c' if i in (2, 3) else 'q' for i in range(142)]
    results, files = {}, {}
    for weight in WEIGHTS:
        if stopped():
            raise RuntimeError('STOP between native fixtures')
        weights = row_weights(y, kinds, weight)
        matrix = xgb.QuantileDMatrix(x, label=y, weight=weights, max_bin=2048,
                                   feature_types=feature_types, enable_categorical=True, nthread=8)
        model = xgb.train(params, matrix, num_boost_round=2)
        cfg = json.loads(model.save_config()); validate_config(cfg, params)
        bias = float(json.loads(cfg['learner']['learner_model_param']['base_score'])[0])
        expected = weighted_bias(y, weights)
        if not np.isclose(bias, expected, rtol=2e-6, atol=1e-9):
            raise ValueError('Native row-weight intercept differs from weighted positive mean')
        path = ROOT/f'data/work-state/stage27-xgb-type3-weighted-native-fixture-w{weight}-20261011.ubj'
        model.save_model(path); restored=xgb.Booster();restored.load_model(path)
        if not np.array_equal(model.inplace_predict(x), restored.inplace_predict(x)):
            raise ValueError('Native fixture serialization differs')
        files[path.relative_to(ROOT).as_posix()] = digest(path)
        results[str(weight)] = {'rows': 20, 'positives': 4, 'weighted_type3_positives': 2,
                                'sum_weights': float(weights.sum()), 'expected_bias': expected, 'actual_bias': bias,
                                'normal_type3_weights_unchanged': bool((weights[:16] == 1).all()),
                                'scale_pos_weight': 1, 'rounds': 2, 'serialized_predictions_verified': True}
    write(FIXTURE, {'stage': 'type3_native_contract_verified', 'code_sha256': digest(__file__),
                    'fixture_fits': 3, 'new_research_fits': 0, 'results': results, 'files_sha256': files,
                    'rule': 'scale_pos_weight1 + type3-only row weights uses weighted positive mean, not class-weight Newton initialization.'})
    emit(stage='type3_native_contract_verified', results=results, fixture_fits=3, new_research_fits=0)


def prepare():
    if stopped():
        raise RuntimeError('STOP before type3 protocol freeze')
    if PLAN.exists():
        specification(); emit(stage='completed_type3_prepare_not_repeated', new_research_fits=0); return
    previous_plan, prior = read(previous.PLAN), read(PRIOR)
    guard = primary.guard(prior['files_sha256'])
    fixture = read(FIXTURE)
    if fixture['code_sha256'] != digest(__file__) or fixture['fixture_fits'] != 3:
        raise ValueError('Verified native fixture required')
    if read(DUPLICATES)['eligible_type3_research_fits'] or read(DUPLICATES)['eligible_matched_full_control']:
        raise ValueError('Existing identical fit must be reviewed/reused before this new-fit path')
    files = dict(prior['files_sha256'])
    paths = [PRIOR, DESIGN, FIXTURE, DUPLICATES, ROOT/'scripts/bank_xgb_type3_weighted.py',
             ROOT/'scripts/verify_bank_xgb_type3_weighted.py', ROOT/'tests/test_bank_xgb_type3_weighted.py']
    for path in paths:
        files[path.relative_to(ROOT).as_posix()] = digest(path)
    files.update(fixture['files_sha256']); primary.guard(files)
    CACHE.mkdir(exist_ok=True);OUTPUT.mkdir(parents=True,exist_ok=True)
    full = read(primary.PLAN)
    write(PLAN, {'stage': '27-48_type3_row_weight_contract_frozen', 'files_sha256': files, 'initial_guard': guard,
                 'parameters': previous_plan['parameters'], 'feature_names': previous_plan['feature_names'],
                 'feature_types': previous_plan['feature_types'], 'folds': previous_plan['folds'],
                 'populations': {**previous_plan['populations'], **{k: full['populations'][k] for k in ('full-fit', 'development')}},
                 'targets': previous_plan['targets'], 'weights': list(WEIGHTS), 'rounds': 800,
                 'final_preprocessor': previous_plan['final_preprocessor'],
                 'reference_past_fits': previous_plan['weight1_reference_fits'],
                 'reference_past_selection': 'reports/bank_xgb_primary_weighted_selection.json',
                 'maximum_new_research_fits': 6, 'prior_research_fits_total': 68, 'native_fixture_fits': 3,
                 'selection_rule': 'Past pooledP90/alert2% only; maximize minimum observed-type recall, overall recall, AP, smaller type3 multiplier. Fixed800 rounds; no prefix search.',
                 'row_weight_rule': 'Only FIT y=1 and FIT type=3.0 rows get3/8; all other original rows1. No type or weight in142 predictive inputs. scale_pos_weight1. QuantileDMatrix includes row weights; weighted quantile cuts are part of the weighting pipeline.',
                 'bias_rule': fixture['rule'], 'environment': previous_plan['environment'],
                 'runtime_model_changed': False, 'operational_release_ready': False,
                 'evaluation_limit': 'Seen synthetic2022Q1 development labels, not independent real-fraud validation; past type4/7 positives0 and three-hour closed-window observation remain. Research and tests do not authorize promotion.'})
    emit(stage='type3_contract_frozen', signed_files=len(files), max_new_research_fits=6, prior_research_fits=68)


def specification():
    p = read(PLAN);primary.guard(p['files_sha256'])
    base = read(previous.PLAN)
    if (p['parameters'] != base['parameters'] or p['parameters']['scale_pos_weight'] != 1
            or p['weights'] != list(WEIGHTS) or p['rounds'] != 800 or p['maximum_new_research_fits'] != 6
            or p['prior_research_fits_total'] != 68 or p['targets'] != base['targets']
            or p['feature_names'] != list(primary.NAMES) or p['environment']['xgboost'] != xgb.__version__):
        raise ValueError('Frozen type3 protocol changed')
    return p


def inputs(block):
    return primary.inputs(block) if block in ('full-fit', 'development') else rolling.inputs(block)


class Checkpoint(xgb.callback.TrainingCallback):
    def __init__(self, record, path, checkpoint):
        self.record, self.path, self.checkpoint = record, path, checkpoint
        self.start = time.monotonic()

    def after_iteration(self, model, epoch, evals_log):
        rounds, stop = model.num_boosted_rounds(), stopped()
        if rounds%50 == 0 or rounds == 800 or stop:
            temp = self.checkpoint.with_suffix('.tmp.ubj'); model.save_model(temp);temp.replace(self.checkpoint)
            self.record.update(stage='checkpointed', completed_rounds=rounds, checkpoint_sha256=digest(self.checkpoint))
            write(self.path, self.record)
            emit(stage='type3_checkpoint', fit=self.record['fit_id'], rounds=rounds, stop=stop,
                 seconds=round(time.monotonic()-self.start, 3))
        return stop


def fit(plan, fit_id, block, weight, selection_sha256=None):
    if block == 'development' or block not in ('november-fit', 'december-fit', 'full-fit'):
        raise ValueError('Type3 fit must use declared past block')
    x, y, kinds = inputs(block)
    weights = row_weights(y, kinds, weight)
    population = plan['populations'][block]
    if population['feature_sha256'] != array_digest(x) or population['target_sha256'] != array_digest(y, kinds):
        raise ValueError('Full original fit population differs')
    weight_path = CACHE/f'{fit_id}-weights.npy'
    if weight_path.exists():
        if not np.array_equal(np.load(weight_path,allow_pickle=False),weights):
            raise ValueError('Preserve weights: array changed')
    else:
        primary.save_array(weight_path, weights)
    path=ROOT/f'reports/bank_xgb_type3_weighted_{fit_id}_fit.json'
    checkpoint,artifact=OUTPUT/f'{fit_id}-checkpoint.ubj',OUTPUT/f'{fit_id}.ubj'
    signature={'plan_sha256':digest(PLAN),'fit_id':fit_id,'block':block,'type3_weight':weight,'rounds':800,
               'population':population,'weights_sha256':digest(weight_path),'selection_sha256':selection_sha256}
    record=read(path) if path.exists() else {'signature':signature,'fit_id':fit_id,'stage':'prepared','completed_rounds':0,
          'fit_started':False,'new_research_fits':0,'fit_sample_rate':1.0,'training_segments':[],
          'weights_path':weight_path.relative_to(ROOT).as_posix(),'weighted_type3_rows':int(((y==1)&(kinds.astype(str)=='3.0')).sum())}
    if record['signature'] != signature:
        raise ValueError('Preserve fit: type3 resume signature differs')
    if 'artifact_sha256' in record:
        if digest(artifact)!=record['artifact_sha256']:
            raise ValueError('Completed type3 artifact changed')
        emit(stage='completed_type3_fit_not_repeated',fit=fit_id,new_research_fits=0);return record
    if stopped():
        write(path,record);return None
    completed,model=record['completed_rounds'],None
    if completed:
        if digest(checkpoint)!=record['checkpoint_sha256']:
            raise ValueError('Type3 checkpoint changed')
        model=xgb.Booster();model.load_model(checkpoint)
        if model.num_boosted_rounds()!=completed:
            raise ValueError('Type3 checkpoint round mismatch')
        model.set_param(plan['parameters'])
    if completed<800:
        if not completed and record['fit_started']:
            raise ValueError('Started without checkpoint; investigate instead of fitting again')
        matrix=xgb.QuantileDMatrix(x,label=y,weight=weights,max_bin=2048,
                                  feature_types=plan['feature_types'],enable_categorical=True,nthread=8)
        if stopped():write(path,record);return None
        record.update(fit_started=True,new_research_fits=1);write(path,record)
        emit(stage='type3_fit_started',fit=fit_id,rows=len(y),positives=int(y.sum()),type3_weight=weight,start_round=completed)
        start=time.monotonic()
        model=xgb.train(plan['parameters'],matrix,num_boost_round=800-completed,xgb_model=model,
                        callbacks=[Checkpoint(record,path,checkpoint)])
        record['training_segments'].append({'start_round':completed,'end_round':model.num_boosted_rounds(),
                                            'seconds':round(time.monotonic()-start,3)})
        del matrix
    if model.num_boosted_rounds()!=800:
        record['stage']='paused_training';write(path,record);return None
    cfg=json.loads(model.save_config());validate_config(cfg,plan['parameters'])
    native=OUTPUT/f'{fit_id}-native-config.json';write(native,cfg)
    before=model.inplace_predict(x);model.save_model(artifact)
    restored=xgb.Booster();restored.load_model(artifact)
    if not np.array_equal(before,restored.inplace_predict(x)):
        raise ValueError('Type3 serialized predictions differ on all original fit rows')
    record.update(stage='completed_fit',completed_rounds=800,native_identity=identity(restored,y,weights),
          artifact_path=artifact.relative_to(ROOT).as_posix(),artifact_sha256=digest(artifact),
          native_config_path=native.relative_to(ROOT).as_posix(),native_config_sha256=digest(native),
          fit_prediction_sha256=array_digest(before),serialized_predictions_verified=True)
    write(path,record);emit(stage='type3_fit_completed',fit=fit_id,type3_weight=weight,actual_base_score=record['native_identity']['actual_base_score'])
    return record


def choose(candidates):
    if set(candidates)!={'1','3','8'}:
        raise ValueError('All three fixed800 past candidates required')
    feasible=[(int(key),item) for key,item in candidates.items() if item['policy']['threshold'] is not None]
    if not feasible:raise ValueError('No past P90/alert2% candidate; do not relax policy')
    def rank(pair):
        weight,item=pair;m=item['diagnostic']
        return min(t['recall'] for t in m['subtypes'].values()),m['recall'],item['ap'],-weight
    return str(max(feasible,key=rank)[0])


def selection_contract(s):
    if (s['plan_sha256']!=digest(PLAN) or s['development_rows_used']!=0
            or s['selected_key']!=choose(s['candidates']) or s['selected_weight']!=int(s['selected_key'])
            or s['frozen_threshold']!=s['candidates'][s['selected_key']]['policy']['threshold']):
        raise ValueError('Past-only type3 selection differs')
    primary.guard(s['fit_records_sha256'])


def select():
    plan=specification()
    if stopped():raise RuntimeError('STOP before type3 selection')
    if SELECTION.exists():selection_contract(read(SELECTION));emit(stage='completed_type3_selection_not_repeated');return
    candidates,fit_shas={},{}
    old_selection=read(ROOT/plan['reference_past_selection'])
    for weight in WEIGHTS:
        if weight==1:
            candidates['1']=old_selection['candidates']['1-800']
            for fold in plan['folds']:
                path=ROOT/f"reports/bank_xgb_primary_rolling_{fold['id']}_fit.json"
                fit_shas[path.relative_to(ROOT).as_posix()]=digest(path)
            continue
        fragments,periods=[],{}
        for fold in plan['folds']:
            if stopped():raise RuntimeError('STOP between type3 past predictions')
            name=fold['id'];path=ROOT/f'reports/bank_xgb_type3_weighted_w{weight}-{name}_fit.json';record=read(path)
            if record['completed_rounds']!=800 or digest(ROOT/record['artifact_path'])!=record['artifact_sha256']:
                raise ValueError('Complete signed type3 past fit required')
            fit_shas[path.relative_to(ROOT).as_posix()]=digest(path)
            x,y,kinds=inputs(name+'-validation');score_path=CACHE/f'w{weight}-{name}-scores.npy'
            if score_path.exists():score=np.load(score_path,allow_pickle=False)
            else:
                model=xgb.Booster(params={'nthread':8});model.load_model(ROOT/record['artifact_path'])
                score=model.inplace_predict(x);primary.save_array(score_path,score)
            periods[name]={**primary.evaluate(y,kinds,score,plan['targets'],select=True),'score_sha256':digest(score_path)}
            fragments.append((y,kinds,score))
        y,kinds,score=rolling.pool(fragments)
        candidates[str(weight)]={**primary.evaluate(y,kinds,score,plan['targets'],select=True),'periods':periods,'pooled_score_sha256':array_digest(score)}
        emit(stage='type3_past_candidate',weight=weight,ap=candidates[str(weight)]['ap'],diagnostic=candidates[str(weight)]['diagnostic'])
    key=choose(candidates)
    write(SELECTION,{'stage':'type3_past_selection_frozen','plan_sha256':digest(PLAN),'candidates':candidates,
                     'selected_key':key,'selected_weight':int(key),'selected_rounds':800,
                     'frozen_threshold':candidates[key]['policy']['threshold'],'fit_records_sha256':fit_shas,'development_rows_used':0})
    emit(stage='type3_past_selection_frozen',weight=int(key),cut=read(SELECTION)['frozen_threshold'])


def evaluate():
    plan=specification();selection=read(SELECTION);selection_contract(selection)
    if REPORT.exists():
        if read(REPORT)['plan_sha256']!=digest(PLAN) or read(REPORT)['selection_sha256']!=digest(SELECTION):
            raise ValueError('Preserve completed type3 report: binding differs')
        emit(stage='completed_type3_final_not_repeated',new_research_fits=0);return
    if stopped():raise RuntimeError('STOP before type3 full fit')
    selected=selection['selected_weight'];results={}
    for weight in sorted({1,selected}):
        record=fit(plan,f'full-w{weight}','full-fit',weight,digest(SELECTION))
        if record is None or stopped():return
        x,y,kinds=inputs('development');score_path=CACHE/f'development-w{weight}-scores.npy'
        if score_path.exists():score=np.load(score_path,allow_pickle=False)
        else:
            model=xgb.Booster(params={'nthread':8});model.load_model(ROOT/record['artifact_path'])
            score=model.inplace_predict(x);primary.save_array(score_path,score)
        cut=selection['candidates'][str(weight)]['policy']['threshold']
        diagnostic=primary.evaluate(y,kinds,score,plan['targets'],select=True)
        flags=rolling.reuse.subset_flag(score,diagnostic)
        hard={}
        for name,column in [('no_sender_history',23),('new_sender_recipient_pair',29)]:
            mask=(y==1)&(x[:,column]==0);hard[name]={'positives':int(mask.sum()),'detected':int((mask&flags).sum())}
        results[str(weight)]={'artifact':{k:record[k] for k in ('artifact_path','artifact_sha256','native_identity')},
             'fit_record_sha256':digest(ROOT/f'reports/bank_xgb_type3_weighted_full-w{weight}_fit.json'),
             'score_path':score_path.relative_to(ROOT).as_posix(),'score_sha256':digest(score_path),
             'frozen_past_cut_evaluation':primary.evaluate(y,kinds,score,plan['targets'],cut),
             'development_p90_diagnostic':diagnostic,'all_goal_threshold_search':eligible_policy(y,kinds,score,plan['targets']),
             'hard_cases':hard}
        emit(stage='type3_full_evaluated',weight=weight,ap=diagnostic['ap'],precision=diagnostic['diagnostic']['precision'],recall=diagnostic['diagnostic']['recall'])
    x,y,kinds=inputs('development');selected_item=results[str(selected)]
    candidate=np.load(ROOT/selected_item['score_path'],allow_pickle=False)
    flag=rolling.reuse.subset_flag(candidate,selected_item['development_p90_diagnostic'])
    refs={}
    old=read(previous.REPORT)
    for name,item,score_path in [('matched_full_w1',results['1']['development_p90_diagnostic'],results['1']['score_path']),
           ('original_w1',old['references']['depth6_800']['diagnostic'],read(previous.PLAN)['reuse_full_model']['score_path']),
           ('global_w8',old['development_p90_diagnostic'],old['score_path'])]:
        value=np.load(ROOT/score_path,allow_pickle=False);oldflag=rolling.reuse.subset_flag(value,item)
        subtype_exchange={}
        for code in np.unique(kinds[y==1]):
            mask=(y==1)&(kinds==code)
            subtype_exchange[code.decode()]={'lost':int((mask&oldflag&~flag).sum()),'new':int((mask&~oldflag&flag).sum())}
        refs[name]={'diagnostic':item,'alert_exchange':rolling.reuse.exchange(y,oldflag,flag),'type_exchange':subtype_exchange}
    paths=list((ROOT/'reports').glob('bank_xgb_type3_weighted_*_fit.json'))
    new_fits=sum(read(path)['new_research_fits'] for path in paths)
    if new_fits>6:raise ValueError('Declared research fit ceiling exceeded')
    write(REPORT,{'stage':'27-48_type3_candidate_goal_checked','plan_sha256':digest(PLAN),'selection_sha256':digest(SELECTION),
          'selected_weight':selected,'selected_rounds':800,'frozen_threshold':selection['frozen_threshold'],
          'results':results,'references':refs,'development_rows':len(y),'development_positives':int(y.sum()),
          'new_research_fits':new_fits,'research_fits_total':68+new_fits,'native_fixture_fits':3,
          'research_targets_passed':selected_item['all_goal_threshold_search']['selected'] is not None,
          'frozen_policy_targets_passed':selected_item['frozen_past_cut_evaluation']['all_goals_passed'],
          'runtime_model_changed':False,'operational_release_ready':False,'evaluation_limit':plan['evaluation_limit']})
    emit(stage='type3_goal_checked',selected_weight=selected,new_research_fits=new_fits,
         research_fits_total=68+new_fits,goals=read(REPORT)['research_targets_passed'])


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('action',choices=['fixtures','prepare','fit','select','evaluate'])
    parser.add_argument('--weight',type=int,choices=[3,8]);parser.add_argument('--fold',choices=['november','december'])
    args=parser.parse_args()
    with threadpool_limits(limits=8):
        if args.action=='fit':
            if args.weight is None or args.fold is None:parser.error('fit requires weight and fold')
            fit(specification(),f'w{args.weight}-{args.fold}',args.fold+'-fit',args.weight)
        elif args.action=='fixtures':native_fixtures()
        else:globals()[args.action]()
