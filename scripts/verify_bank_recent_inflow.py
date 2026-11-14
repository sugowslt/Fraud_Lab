"""Independent SQL-prefix new-input audit and native/score/count verification; no fits."""
import argparse
import bisect
import gc
import hashlib
import itertools
import json
import math
import sqlite3
import time
from collections import defaultdict
from datetime import datetime

import numpy as np
import xgboost as xgb
from sklearn.metrics import average_precision_score
from threadpoolctl import threadpool_limits

import bank_xgb_recent_inflow as experiment
from select_bank_mechanism_policy import array_digest
from verify_bank_xgb_balanced_types import independent_search
from verify_bank_xgb_primary_temporal import check_measured
from verify_bank_xgb_primary_depth_control import independent_goal_search
from verify_bank_xgb_type3_weighted import config_check

ROOT, CACHE = experiment.ROOT, experiment.CACHE


def input_audit():
    started = time.monotonic(); plan = experiment.specification()
    output = ROOT/'reports/bank_recent_inflow_input_verification.json'
    if output.exists():
        result = experiment.read(output)
        if result['plan_sha256'] != experiment.digest(experiment.PLAN): raise ValueError('Input audit binding differs')
        return result
    raw = np.load(CACHE/'raw148.npy', mmap_mode='r'); labels = np.load(CACHE/'y.npy')
    kinds = np.load(CACHE/'type.npy'); metadata = dict(np.load(CACHE/'metadata.npz'))
    con = sqlite3.connect(f'file:{(ROOT/"data/.bank-context-cache/stage.sqlite").as_posix()}?mode=ro', uri=True)
    con.execute('PRAGMA query_only=ON')
    # Independent SQL aggregates and binary-search prefixes, not the production incremental state.
    incoming, incoming_keys = defaultdict(list), defaultdict(list)
    query = '''SELECT recipient_bank,recipient,event_date,hour,COUNT(*),SUM(amount),MAX(amount)
               FROM events WHERE event_date<=? GROUP BY recipient_bank,recipient,event_date,hour
               ORDER BY event_date,hour'''
    for bank, account, day, hour, count, total, maximum in con.execute(query, ('20231231',)):
        key = datetime.strptime(day, '%Y%m%d').toordinal()*24+hour
        incoming[(bank,account)].append((count,total,maximum)); incoming_keys[(bank,account)].append(key)
    con.row_factory = sqlite3.Row
    cursor = con.execute('SELECT rowid,* FROM events WHERE event_date<=? ORDER BY event_date,rowid', ('20231231',))
    maps = experiment.read(ROOT/'data/.bank-context-cache/mappings.json')
    index, identity = 0, hashlib.sha256(); sender_codes, pair_codes = {}, {}
    for day, daily in itertools.groupby(cursor, key=lambda row: row['event_date']):
        experiment.require_running(); rows = [dict(row) for row in daily]
        totals, senders = defaultdict(list), defaultdict(list)
        for row in rows:
            sender = (row['sender_bank'],row['sender']); totals[(sender,row['hour'])].append(row['amount']); senders[sender].append(row)
        totals = {key: math.fsum(values) for key,values in totals.items()}
        ordered = [row for group in senders.values() for row in group]
        expected = np.empty((len(ordered),6), np.float32)
        for j,row in enumerate(ordered):
            sender = (row['sender_bank'],row['sender']); keys = incoming_keys.get(sender, [])
            now = datetime.strptime(day,'%Y%m%d').toordinal()*24+row['hour']
            prior_index = bisect.bisect_left(keys, now)-1
            if prior_index < 0: expected[j] = 0
            else:
                count,total,maximum = incoming[sender][prior_index]
                expected[j] = [1,(now-keys[prior_index])/3,math.log(1+count),math.log1p(total),
                               math.log1p(maximum),totals[(sender,row['hour'])]/total if total else 0]
            k = index+j; pair = sender+(row['recipient_bank'],row['recipient'])
            if (metadata['rowid'][k] != row['rowid'] or metadata['date'][k] != int(day) or metadata['hour'][k] != row['hour']
                or labels[k] != row['label'] or kinds[k] != row['anomaly_type'].encode()
                or metadata['sender'][k] != sender_codes.setdefault(sender,len(sender_codes))
                or metadata['pair'][k] != pair_codes.setdefault(pair,len(pair_codes))):
                raise ValueError('Independent row ID/target/metadata order differs')
        end = index+len(ordered)
        if not np.array_equal(expected, raw[index:end,142:]): raise ValueError(f'Independent SQL prefix inputs differ: {day}')
        source6 = np.asarray([[np.log1p(row['amount']),row['hour'],maps['자금구분'][row['fund']],
            maps['매체구분'][row['channel']],row['sender_bank']==row['recipient_bank'],datetime.strptime(day,'%Y%m%d').weekday()]
            for row in ordered],np.float32)
        if not np.array_equal(source6,raw[index:end,:6]): raise ValueError('Independent original raw inputs differ')
        identity.update(np.asarray([row['rowid'] for row in ordered], dtype='<i8').tobytes()); index=end
    con.close(); del incoming,incoming_keys; gc.collect()
    # Copy fidelity of all142 existing inputs; their signed prior causal reconstruction is reused.
    first, second = [np.load(ROOT/f'data/.bank-window-cache/x_{part}.npy',mmap_mode='r') for part in ('fit','tune')]
    for begin, original in ((0,first),(len(first),second)):
        if not np.array_equal(raw[begin:begin+len(original),:86], original): raise ValueError('Reused86 inputs changed')
    for start,end,folder in ((86,114,'.bank-context-v3-cache'),(114,142,'.bank-window-history-cache')):
        if not np.array_equal(raw[:,start:end],np.load(ROOT/f'data/{folder}/extra.npy',mmap_mode='r')):
            raise ValueError('Reused context/history28 inputs changed')
    if index != 3002406 or identity.hexdigest() != plan['input_metadata']['ordered_source_identity_sha256']:
        raise ValueError('Incomplete independent prefix population')
    for name,vocab in plan['preprocessors'].items():
        stop = plan['populations'][name]['stop']
        if vocab != {str(i): sorted(set(map(float,raw[:stop,i]))) for i in (2,3)}:
            raise ValueError('Vocabulary is not fit-only')
    result = {'stage':'27-52_independent_SQL_prefix_inputs_verified','plan_sha256':experiment.digest(experiment.PLAN),
        'source_rows':index,'unique_source_ids':int(len(np.unique(metadata['rowid']))),
        'ordered_source_identity_sha256':identity.hexdigest(),'new6_all_rows_exact':True,
        'old142_cache_copy_exact':True,'old142_SQL_reconstructed':False,'no_2024_rows_read':True,
        'fit_only_vocabulary_verified':True,'seconds':round(time.monotonic()-started,3),'new_research_fits':0}
    experiment.write(output,result); experiment.emit(**result); return result


def independent_predict(plan, record, population, dim):
    raw = np.load(CACHE/'raw148.npy',mmap_mode='r'); p = plan['populations'][population]
    fit_name = 'initial_fit' if population=='calibration' else 'full_past_fit'
    model = xgb.Booster(params={'nthread':8}); model.load_model(ROOT/record['artifact_path'])
    score = np.empty(p['rows'],np.float32)
    for offset in range(p['begin'],p['stop'],75000):
        experiment.require_running(); end=min(offset+75000,p['stop']); x=np.array(raw[offset:end,:dim],copy=True,order='C')
        for i in (2,3):
            values=np.asarray(plan['preprocessors'][fit_name][str(i)]); column=x[:,i].copy()
            lookup={float(value):code for code,value in enumerate(values)}
            x[:,i]=np.asarray([lookup.get(float(value),np.nan) for value in column],np.float32)
        score[offset-p['begin']:end-p['begin']]=model.inplace_predict(x)
    if not np.array_equal(score,np.load(CACHE/f'{dim}-{population}-scores.npy')):
        raise ValueError('Independent restored batch scores differ')
    return score


def verify_native(plan,record,dim,population,selection_sha):
    for key in ('artifact','native_config','checkpoint'):
        if experiment.digest(ROOT/record[key+'_path']) != record[key+'_sha256']: raise ValueError('Native evidence hash changed')
    binding=plan['fit_bindings'][f'{dim}-{population}']
    if (record['signature'] != {'plan_sha256':experiment.digest(experiment.PLAN),'fit_id':f'{dim}-{population}',
        'population':binding,'selection_sha256':selection_sha,'weights':'absent'} or record['fit_rows']!=binding['rows']
        or record['fit_sample_rate']!=1 or record['new_research_fits']!=1 or record['completed_rounds']!=800
        or not record['serialized_predictions_verified']): raise ValueError('Fit population/selection/count differs')
    y=np.load(CACHE/'y.npy')[:binding['rows']]
    if record['fit_positives']!=int(y.sum()): raise ValueError('Fit positives differ')
    cfg=experiment.read(ROOT/record['native_config_path']); config_check(cfg,plan['parameters'])
    model=xgb.Booster(params={'nthread':8}); model.load_model(ROOT/record['artifact_path'])
    checkpoint=xgb.Booster(params={'nthread':8}); checkpoint.load_model(ROOT/record['checkpoint_path'])
    bias=float(json.loads(json.loads(model.save_config())['learner']['learner_model_param']['base_score'])[0])
    trees=model.get_dump(dump_format='json',with_stats=True)
    def depth(node): return 0 if 'leaf' in node else 1+max(depth(child) for child in node['children'])
    maximum=max(map(lambda tree:depth(json.loads(tree)),trees))
    identity={'features':dim,'rounds':800,'actual_max_depth':maximum,'actual_base_score':bias,
              'tree_dump_sha256':hashlib.sha256(''.join(trees).encode()).hexdigest()}
    if (model.num_boosted_rounds()!=800 or model.num_features()!=dim or len(trees)!=800 or maximum>6
        or model.feature_types!=['c' if i in (2,3) else 'q' for i in range(dim)] or identity!=record['native_identity']
        or not np.isclose(bias,y.mean(),rtol=2e-6,atol=1e-9)
        or checkpoint.get_dump(dump_format='json',with_stats=True)!=trees): raise ValueError('Independent native identity differs')
    if record['training_segments'][0]['start_round']!=0 or record['training_segments'][-1]['end_round']!=800:
        raise ValueError('Fit round segments incomplete')
    return identity


def evaluation_audit():
    started=time.monotonic(); plan=experiment.specification(); input_audit()
    selection=experiment.read(experiment.SELECTION); report=experiment.read(experiment.REPORT)
    experiment.guard(selection['files_sha256']); experiment.guard(report['files_sha256'])
    if selection['development_rows_used']!=0 or selection['plan_sha256']!=experiment.digest(experiment.PLAN):
        raise ValueError('Past selection contract differs')
    p=plan['populations']['calibration']; y=np.load(CACHE/'y.npy')[p['begin']:p['stop']]
    kinds=np.load(CACHE/'type.npy')[p['begin']:p['stop']]; period=(np.load(CACHE/'metadata.npz')['date'][p['begin']:p['stop']]>20220315).astype(np.uint8)
    native={}; rank=[]
    for dim in (142,148):
        record=experiment.read(ROOT/f'reports/bank_recent_inflow_{dim}-initial_fit_fit.json')
        native[f'{dim}-initial_fit']=verify_native(plan,record,dim,'initial_fit',None)
        score=independent_predict(plan,record,'calibration',dim)
        search,grid=independent_search(y,kinds,score,period,plan['targets']); actual=selection['candidates'][str(dim)]
        if search!=actual['search']: raise ValueError('Independent March period search differs')
        if float(average_precision_score(y,score))!=actual['ap']: raise ValueError('Independent pooled March AP differs')
        stored=np.load(CACHE/f'{dim}-past-policy-grid.npz')
        if set(stored.files)!=set(grid) or any(not np.array_equal(stored[key],value) for key,value in grid.items()):
            raise ValueError('Full independent tie threshold grid differs')
        for pid in (0,1):
            mask=period==pid; check_measured(y[mask],kinds[mask],score[mask],actual['periods'][str(pid)],plan['targets'],selected=False)
        if search['threshold'] is not None:
            rank.append((search['minimum_period_type_recall'],search['minimum_period_recall'],actual['ap'],-dim,str(dim)))
        del score,grid; gc.collect()
    chosen=sorted(rank,reverse=True)[0][-1] if rank else None
    if chosen!=selection['selected_model'] or chosen!=report['selected_model']: raise ValueError('Independent model choice differs')
    p=plan['populations']['development']; start,end=p['begin'],p['stop']
    y=np.load(CACHE/'y.npy')[start:end]; kinds=np.load(CACHE/'type.npy')[start:end]
    flags={}; results={}
    all_meta=dict(np.load(CACHE/'metadata.npz'));meta={key:value[start:end] for key,value in all_meta.items()}
    raw=np.load(CACHE/'raw148.npy',mmap_mode='r')
    cohorts={'no_sender_history':raw[start:end,23]==0,
        'sender_absent_from_final_fit':~np.isin(meta['sender'],np.unique(all_meta['sender'][:start])),
        'pair_absent_from_final_fit':~np.isin(meta['pair'],np.unique(all_meta['pair'][:start]))}
    def check_groups(actual,alert,cohort):
        for code,info in actual.items():
            positives=(y==1)&(kinds==code.encode())&cohort;found=positives&alert
            if (info['positives']!=int(positives.sum()) or info['detected']!=int(found.sum())):
                raise ValueError('Independent grouped positives/detections differ')
            for group in ('sender','date','buckets'):
                values=meta[group] if group!='buckets' else meta['date'].astype(np.int64)*24+meta['hour']
                key=group+'_groups' if group!='buckets' else group
                if info[key]!=len(set(values[positives].tolist())) or info[key+'_detected']!=len(set(values[found].tolist())):
                    raise ValueError('Independent group support/detection differs')
    for key,actual in report['results'].items():
        dim=int(key); record=experiment.read(ROOT/f'reports/bank_recent_inflow_{dim}-full_past_fit_fit.json')
        native[f'{dim}-full_past_fit']=verify_native(plan,record,dim,'full_past_fit',experiment.digest(experiment.SELECTION))
        score=independent_predict(plan,record,'development',dim)
        flags[key]=check_measured(y,kinds,score,actual['frozen'],plan['targets'],selected=False)
        check_groups(actual['grouped_types'],flags[key],np.ones(len(y),bool))
        for name,mask in cohorts.items():
            c=actual['cohorts'][name]
            if (c['rows']!=int(mask.sum()) or c['positives']!=int(y[mask].sum()) or c['alerts']!=int(flags[key][mask].sum())
                or c['tp']!=int(((y==1)&mask&flags[key]).sum())): raise ValueError('Independent cohort counts differ')
            check_groups(c['types'],flags[key],mask)
        check_measured(y,kinds,score,actual['hindsight_development_p90_diagnostic'],plan['targets'],selected=True)
        goal=independent_goal_search(y,kinds,score,plan['targets'])
        if goal['eligible_thresholds']!=actual['all_goals_search']['eligible_policies']:
            raise ValueError('Independent simultaneous goals count differs')
        dates=np.load(CACHE/'metadata.npz')['date'][start:end]
        quarters=dates//10000*10+(dates//100%100-1)//3+1
        for quarter,metric in actual['quarters'].items():
            mask=quarters==int(quarter);check_measured(y[mask],kinds[mask],score[mask],metric,plan['targets'],selected=False)
        results[key]={'all_goals_eligible_thresholds':goal['eligible_thresholds'],'all_batch_predictions_exact':True}
        del score; gc.collect()
    if set(flags)=={'142','148'}:
        a,b=flags['142'],flags['148']
        masks={'lost_tp':(y==1)&a&~b,'new_tp':(y==1)&~a&b,'removed_fp':(y==0)&a&~b,'new_fp':(y==0)&~a&b}
        for key,mask in masks.items():
            if int(mask.sum())!=report['exchange'][key]['rows']:raise ValueError('Independent exchange differs')
    count=len(native)
    if report['new_research_fits']!=count or report['research_fits_total']!=79+count or count>4:
        raise ValueError('Research fit counts differ')
    result={'stage':'27-52_independent_native_policy_metrics_verified','plan_sha256':experiment.digest(experiment.PLAN),
        'selection_sha256':experiment.digest(experiment.SELECTION),'evaluation_sha256':experiment.digest(experiment.REPORT),
        'native_fits':native,'development':results,'new_research_fits':0,'verified_new_fits':count,
        'research_fits_total':79+count,'runtime_model_changed':False,'operational_release_ready':False,
        'seconds':round(time.monotonic()-started,3)}
    experiment.write(ROOT/'reports/bank_recent_inflow_verification.json',result);experiment.emit(**result)


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('action',choices=['inputs','evaluation'])
    with threadpool_limits(limits=8):
        {'inputs':input_audit,'evaluation':evaluation_audit}[parser.parse_args().action]()
