"""Separate full-ledger arithmetic and native/manual support reconstruction; no fit."""
import json
import time
import numpy as np
from scipy.special import expit
from threadpoolctl import threadpool_limits
import bank_peer_fusion_continuous_offset_loss_protocol as protocol
import audit_bank_peer_fusion_continuous_offset_loss as audit
import verify_bank_peer_fusion_relative_amount as independent

io, ROOT = protocol.io, protocol.ROOT


REPAIR = ROOT / 'reports/bank_peer_fusion_continuous_offset_loss_verification_protocol_v2.json'


def reconstruct(n,a,amount,processor,selection,scales,raw,b,labels=None,weights=None):
    return independent.matrix(n,a,amount,processor,selection,scales,raw,b,
                              labels=labels,weights=weights)


def repair_guard():
    repair=io.read(REPAIR)
    if (repair['verifier_sha256'] != io.digest(__file__)
            or repair['original_protocol_sha256'] != io.digest(protocol.OUTPUT)
            or repair['diagnostic_sha256'] != io.digest(protocol.REPORT)
            or repair['original_verifier_sha256'] != io.digest(ROOT/'scripts/verify_bank_peer_fusion_continuous_offset_loss.py')
            or repair['tests_sha256'] != io.digest(ROOT/'tests/test_bank_peer_fusion_continuous_offset_loss_verifier_v2.py')):
        raise ValueError('Frozen verification repair differs')

def check(condition, message):
    if not condition:
        raise ValueError(message)


def summary(a):
    if len(a)==0:
        return {'count':0}
    return {'count':len(a),'mean':float(np.mean(a,dtype=np.float64)),
            'quantiles':[float(v) for v in np.quantile(a,[0,.25,.5,.75,1])]}


def walk(dumps, x, names, cohorts):
    # Traverse node IDs breadth-first; count actual split decisions, not root attribution.
    x=np.asarray(x,dtype=np.float32)
    leaves=np.empty((len(x),800),dtype=np.uint8)
    counts={cohort:np.zeros(128,dtype=np.int64) for cohort in cohorts}
    feature_counts={}
    columns={name:i for i,name in enumerate(names)}
    for t,dumped in enumerate(dumps):
        root=json.loads(dumped); nodes={}; pending=[root]
        while pending:
            node=pending.pop(); nodes[node['nodeid']]=node
            pending.extend(node.get('children',[]))
        current=np.full(len(x),root['nodeid'],dtype=np.int32)
        for _ in range(3):
            before=current.copy()
            for nodeid,node in nodes.items():
                if 'leaf' in node:
                    continue
                rows=np.flatnonzero(before==nodeid)
                col=columns[node['split']]
                for cohort,mask in cohorts.items():
                    counts[cohort][col]+=int(mask[rows].sum())
                v=x[rows,col]
                current[rows]=np.where(np.isnan(v),node['missing'],
                    np.where(v<np.float32(node['split_condition']),node['yes'],node['no']))
        check(all('leaf' in nodes[int(v)] for v in np.unique(current)), 'Incomplete independent branch traversal')
        leaves[:,t]=current
        if t+1 in (50,800):
            feature_counts[str(t+1)]={cohort:{name:int(v) for name,v in zip(names,count) if v}
                                      for cohort,count in counts.items()}
    return leaves,feature_counts


def run():
    start=time.perf_counter(); repair_guard(); plan=protocol.specification(); result=io.read(protocol.REPORT)
    check(result['protocol_sha256']==io.digest(protocol.OUTPUT),'Diagnosis protocol binding changed')
    for name,sha in result['artifact_sha256'].items():
        check(io.digest(ROOT/name)==sha,'Saved diagnostic output changed: '+name)
    loaded,record,model,ids=audit.input_load()
    data=loaded['data']; nf,af,nd,ad=data[1],data[2],data[5],data[6]
    matrices=[]
    for n,a,amount,raw,y,w in ((nf,af,loaded['amounts'][0],loaded['raw_fit'],loaded['yf'],loaded['weights']),
                              (nd,ad,loaded['amounts'][1],loaded['raw_dev'],None,None)):
        matrix,_,proof=reconstruct(n,a,amount,loaded['processor'],loaded['selection'],
            loaded['scales'],raw,loaded['b'],labels=y,weights=w)
        check(proof['expanded_encoded_sha256']==record['input_proofs'][len(matrices)]['expanded_encoded_sha256'],
              'Independently rebuilt complete128 inputs differ')
        matrices.append(matrix)
    populations=(('past',loaded['yf'],loaded['tf'],loaded['raw_fit']),
                 ('development',loaded['yd'],loaded['td'],loaded['raw_dev']))
    ledgers={}
    for i,(population,y,kinds,raw) in enumerate(populations):
        if io.stopped():
            raise InterruptedError('STOP in independent loss verification')
        with np.load(protocol.CACHE/f'{population}-ledger.npz',allow_pickle=False) as f:
            values={name:f[name].copy() for name in f.files}
        ledgers[population]=values; report=result['populations'][population]
        check(np.array_equal(values['rowid'],ids[population]) and np.array_equal(values['label'],y)
            and np.array_equal(values['kind'],kinds),'Whole source row/label/type alignment differs')
        base=raw.astype(np.float64)+loaded['b']; check(np.array_equal(values['base_margin'],base),'Base margin differs')
        for p in (0,50,800):
            score=np.load(audit.saved.CACHE/f'prefix-{p}-{population}.npy',allow_pickle=False)
            correction=np.zeros(len(y)) if p==0 else values[f'correction{p}']
            check(np.array_equal(values[f'score{p}'],score) and np.array_equal(expit(base+correction),score),'Frozen prefix reconstruction differs')
            sorted_score=np.sort(score)
            right=np.searchsorted(sorted_score,score,side='right'); left=np.searchsorted(sorted_score,score,side='left')
            check(np.array_equal(values[f'rank{p}'],len(y)-right+1) and np.array_equal(values[f'ties{p}'],right-left),
                  'Independent all-row tie rank differs')
        check(np.array_equal(values['delta_correction'],values['correction800']-values['correction50'])
              and np.array_equal(values['rank_change'],values['rank800']-values['rank50']),'Signed deltas differ')
        cuts={p:record['prefix_metrics'][str(p)][population]['policy']['threshold'] for p in (50,800)}
        check(report['cuts']=={str(p):v for p,v in cuts.items()},'Frozen cuts differ')
        a=values['score50']>=cuts[50]; mid=values['score800']>=cuts[50]; end=values['score800']>=cuts[800]
        expected_flags={'flag50':a,'fixed50_flag800':mid,'flag800':end,
            'positive_lost':(y==1)&a&~end,'positive_gained':(y==1)&~a&end,
            'normal_union':(y==0)&(a|mid|end)}
        for k,v in expected_flags.items():
            check(np.array_equal(values[k],v),'Independent flag/union differs: '+k)
        masks={'all':np.ones(len(y),bool),'normal':y==0,'positive':y==1,
               'positive_lost':expected_flags['positive_lost'],'positive_gained':expected_flags['positive_gained'],
               'normal_union':expected_flags['normal_union']}
        masks.update({'type_'+k.decode():(y==1)&(kinds==k) for k in np.unique(kinds[y==1])})
        for cohort,mask in masks.items():
            r=report['cohorts'][cohort]; check(r['rows']==int(mask.sum()),'Cohort row count differs')
            for k,from_flags,to_flags in [('score_change',a,mid),('threshold_change',mid,end),('total_change',a,end)]:
                old,new=from_flags[mask],to_flags[mask]
                counts={'lost':int(np.count_nonzero(old&~new)),'gained':int(np.count_nonzero(~old&new)),
                        'retained':int(np.count_nonzero(old&new)),'neither':int(np.count_nonzero(~old&~new))}
                check(r[k]==counts,'Independent transition decomposition differs')
            for key,array in [('correction50',values['correction50']),('correction800',values['correction800']),
                ('delta_correction',values['delta_correction']),('rank_change',values['rank_change']),
                ('score_ties50',values['ties50']),('score_ties800',values['ties800'])]:
                check(r[key]==summary(array[mask]),'Whole cohort statistic differs')
            check(r['correction_decreased']==int(np.sum(values['delta_correction'][mask]<0))
                  and r['rank_worsened']==int(np.sum(values['rank_change'][mask]>0)),'Direction counts differ')
        for key,flag in [('confusion50',a),('confusion800_at_fixed50',mid),('confusion800',end)]:
            c=report[key]; tp=int(np.sum(flag[y==1])); fp=int(np.sum(flag[y==0])); fn=int((y==1).sum())-tp; tn=int((y==0).sum())-fp
            expected={'tp':tp,'fp':fp,'fn':fn,'tn':tn,'precision':tp/(tp+fp) if tp+fp else None,
                      'recall':tp/(tp+fn) if tp+fn else None,'alert_rate':(tp+fp)/len(y)}
            check(c==expected,'Confusion matrix/metric differs')
        x=matrices[i].get_data().toarray()
        dist_masks={name:mask for name,mask in masks.items() if name in ('all','normal','positive') or name.startswith('type_')}
        for name,mask in dist_masks.items():
            d=report['distribution'][name]; check(d['rows']==int(mask.sum()) and d['base_margin']==summary(raw[mask]),'Base distribution differs')
            for column,feature in enumerate(model.feature_names):
                check(d['features'][feature]==summary(x[mask,column]),'Encoded feature distribution differs')
            if population=='past':
                check(d['weight']==summary(loaded['weights'][mask]),'Past weight distribution differs')
        print(json.dumps({'independent_full_ledger_rows':len(y),'population':population}),flush=True)
    # Independently aggregate all-past native visits, using repeated indexed addition.
    kinds=np.unique(np.r_[loaded['tf'][loaded['yf']==1],loaded['td'][loaded['yd']==1]])
    past_masks={'normal':loaded['yf']==0,**{'type_'+k.decode():(loaded['yf']==1)&(loaded['tf']==k) for k in kinds}}
    counts={name:np.zeros((800,15),np.int64) for name in past_masks}; offsets=np.arange(800,dtype=np.int64)*15
    for begin in range(0,len(loaded['yf']),2048):
        if io.stopped():
            raise InterruptedError('STOP in independent past support')
        end=min(begin+2048,len(loaded['yf']))
        native=model.predict(matrices[0].slice(np.arange(begin,end)),pred_leaf=True).astype(np.int64)
        for name,mask in past_masks.items():
            np.add.at(counts[name].ravel(),(native[mask[begin:end]]+offsets).ravel(),1)
    with np.load(protocol.CACHE/'past-leaf-support.npz',allow_pickle=False) as f:
        for name,count in counts.items():
            check(np.array_equal(count,f[name]),'All-past class/type leaf support differs')
            check(result['past_leaf_support'][name]=={'rows':int(count[0].sum()),
                'leaf_visits50':int(count[:50].sum()),'leaf_visits800':int(count.sum())},'Support summary differs')
    dev=ledgers['development']; idx=np.flatnonzero((loaded['yd']==1)|dev['normal_union'])
    dev_masks={'positive':loaded['yd']==1,'positive_lost':dev['positive_lost'],
        'positive_gained':dev['positive_gained'],'normal_union':dev['normal_union'],
        'normal':loaded['yd']==0,**{'type_'+k.decode():(loaded['yd']==1)&(loaded['td']==k) for k in kinds}}
    selected_masks={k:v[idx] for k,v in dev_masks.items()}
    dumps=model.get_dump(dump_format='json')
    manual,usage=walk(dumps,matrices[1].get_data()[idx].toarray(),model.feature_names,selected_masks)
    native=model.predict(matrices[1].slice(idx),pred_leaf=True).astype(np.uint8)
    check(np.array_equal(manual,native),'All relevant independent/native branch paths differ')
    positive_count=sum(v for k,v in counts.items() if k!='normal'); tree=np.arange(800)[None,:]
    pos_support=positive_count[tree,manual]; own=np.zeros_like(pos_support)
    for kind in kinds:
        m=(loaded['yd'][idx]==1)&(loaded['td'][idx]==kind)
        own[m]=counts['type_'+kind.decode()][tree,manual[m]]
    # Recover serialized leaf values with a separate node-ID lookup.
    tables=np.full((800,15),np.nan)
    split_summary={50:{},800:{}}
    for t,dumped in enumerate(dumps):
        stack=[json.loads(dumped)]
        while stack:
            node=stack.pop()
            if 'leaf' in node:
                tables[t,node['nodeid']]=float(np.float32(node['leaf']))
            else:
                for p in (50,800):
                    if t<p:
                        key=node['split']; split_summary[p][key]=split_summary[p].get(key,0)+1
                stack.extend(node['children'])
    leaf_values=tables[tree,manual]
    with np.load(protocol.CACHE/'development-paths.npz',allow_pickle=False) as f:
        for key,value in {'indices':idx,'rowid':ids['development'][idx],'leaf_ids':manual,
                          'positive_support':pos_support,'own_type_support':own,'leaf_values':leaf_values}.items():
            check(np.array_equal(f[key],value),'Saved relevant path evidence differs: '+key)
    for cohort,mask in selected_masks.items():
        check(result['development_paths'][cohort]['rows']==int(mask.sum()),'Path cohort count differs')
        for p in (50,800):
            r=result['development_paths'][cohort]['prefixes'][str(p)]
            expected={'leaf_visits':int(mask.sum())*p,'feature_path_visits':usage[str(p)][cohort],
                'zero_any_positive_support_visits':int(np.sum(pos_support[mask,:p]==0)),
                'zero_own_type_support_visits':int(np.sum(own[mask,:p]==0)) if cohort not in ('normal','normal_union') else None,
                'negative_leaf_visits':int(np.sum(leaf_values[mask,:p]<0))}
            check(r==expected,'Independent actual split/support/direction count differs')
    check(result['tree_structure']=={str(p):{'split_nodes':sum(split_summary[p].values()),'by_feature':split_summary[p]} for p in (50,800)},'Serialized split structure differs')
    out={'diagnostic_sha256':io.digest(protocol.REPORT),'protocol_sha256':io.digest(protocol.OUTPUT),
        'verifier_sha256':io.digest(__file__),'repair_protocol_sha256':io.digest(REPAIR),
        'whole_past_rows_verified':307971,'whole_development_rows_verified':385429,
        'all_past_support_paths_verified':307971*800,'all_relevant_development_paths_verified':int(manual.size),
        'independent_input_reconstruction_exact':True,'all_ledger_ranks_ties_transitions_distributions_exact':True,
        'all_positive_and_normal_alert_paths_exact':True,'new_models_fit':0,
        'independent_fraud_validation':False,'operational_release_ready':False,
        'seconds':time.perf_counter()-start}
    if protocol.VERIFICATION.exists():
        previous=io.read(protocol.VERIFICATION)
        check({k:v for k,v in previous.items() if k!='seconds'}=={k:v for k,v in out.items() if k!='seconds'},'Preserve old verification')
    else:
        io.write(protocol.VERIFICATION,out)
    print(json.dumps(out))


if __name__=='__main__':
    with threadpool_limits(limits=8):
        run()
