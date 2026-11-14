"""Whole-row loss accounting and new leaf-support analysis; zero training calls."""
import json
import time
import numpy as np
import xgboost as xgb
from threadpoolctl import threadpool_limits
import bank_peer_fusion_continuous_offset_loss_protocol as protocol
import bank_peer_fusion_continuous_offset_loss as core
import experiment_bank_peer_fusion_continuous_offset as saved

io, ROOT = protocol.io, protocol.ROOT


def cohort_masks(y, kinds, all_kinds):
    return {'normal': y == 0, **{'type_'+k.decode(): (y == 1) & (kinds == k) for k in all_kinds}}


def input_load():
    # Reuse frozen source; never invoke saved.run/fit/completed verification.
    loaded = saved.load()
    record = io.read(saved.REPORT)
    if saved.signature(loaded['source']) != record['signature']:
        raise ValueError('Completed candidate source differs')
    model = xgb.Booster(model_file=saved.ARTIFACT)
    model.set_param(dict(loaded['plan']['parameters']))
    saved.adapter.validate_model(model, loaded['plan']['tree_feature_names'],800,loaded['plan']['parameters'])
    with np.load(saved.old.support.residual.SOURCE_IDS,allow_pickle=False) as source:
        ids = {'past': source['past_oof_rowids'].copy(), 'development':source['development_rowids'].copy()}
    return loaded,record,model,ids


def run():
    start = time.perf_counter()
    plan = protocol.specification()
    if protocol.REPORT.exists():
        record = io.read(protocol.REPORT)
        if record['protocol_sha256'] != io.digest(protocol.OUTPUT):
            raise ValueError('Preserve completed loss analysis with different protocol')
        for name,sha in record['artifact_sha256'].items():
            if io.digest(ROOT/name) != sha:
                raise ValueError('Completed analysis output changed')
        print(json.dumps({'completed_loss_analysis_not_repeated':True,'new_models_fit':0}))
        return
    loaded,record,model,ids = input_load()
    protocol.CACHE.mkdir(parents=True,exist_ok=True)
    dumps = model.get_dump(dump_format='json')
    names = model.feature_names
    leaf_table,path_features,split_counts,roots = core.tree_tables(dumps,names)
    all_kinds = np.unique(np.r_[loaded['tf'][loaded['yf']==1],loaded['td'][loaded['yd']==1]])
    report = {'stage':'completed_no_fit_continuous_offset_loss','protocol_sha256':io.digest(protocol.OUTPUT),
        'candidate_sha256':io.digest(saved.REPORT),'populations':{},'artifact_sha256':{},
        'past_leaf_support':{},'development_paths':{},
        'new_models_fit':0,'research_fits_total':plan['research_fits_total'],
        'runtime_model_changed':False,'independent_fraud_validation':False,'operational_release_ready':False}
    past_counts = {name:np.zeros((800,15),dtype=np.int64) for name in cohort_masks(loaded['yf'],loaded['tf'],all_kinds)}
    ledgers = {}
    for population,matrix,y,kinds,raw in [('past',loaded['train'],loaded['yf'],loaded['tf'],loaded['raw_fit']),
        ('development',loaded['dev'],loaded['yd'],loaded['td'],loaded['raw_dev'])]:
        if io.stopped():
            raise InterruptedError('STOP during loss accounting')
        zero = saved.zero_matrix(matrix)
        c50 = model.predict(zero,output_margin=True,iteration_range=(0,50)).astype(np.float64)
        c800 = np.load(saved.CACHE/f'{population}-correction.npy',allow_pickle=False)
        scores = {p:np.load(saved.CACHE/f'prefix-{p}-{population}.npy',allow_pickle=False) for p in (0,50,800)}
        cuts = {p:record['prefix_metrics'][str(p)][population]['policy']['threshold'] for p in (50,800)}
        ledger,summary = core.ledger(y,kinds,ids[population],raw,loaded['b'],c50,c800,scores,cuts)
        for p in (0,50,800):
            if summary['average_precision'][str(p)] != record['prefix_metrics'][str(p)][population]['average_precision']:
                raise ValueError('Saved metric differs from accounting')
        ledgers[population] = ledger
        summary['distribution'] = core.distributions(matrix.get_data().toarray(),names,y,kinds,raw,
            loaded['weights'] if population=='past' else None)
        report['populations'][population] = summary
        output = protocol.CACHE/f'{population}-ledger.npz'
        np.savez_compressed(output,**ledger)
        report['artifact_sha256'][output.relative_to(ROOT).as_posix()] = io.digest(output)
        if population == 'past':
            masks = cohort_masks(y,kinds,all_kinds)
            for begin in range(0,len(y),plan['chunk_rows']):
                if io.stopped():
                    raise InterruptedError('STOP during all-past leaf support')
                end = min(begin+plan['chunk_rows'],len(y))
                native = model.predict(matrix.slice(np.arange(begin,end)),pred_leaf=True).astype(np.uint8)
                for name,mask in masks.items():
                    past_counts[name] += core.leaf_counts(native,mask[begin:end])
            print(json.dumps({'all_past_leaf_support_rows':len(y),'new_models_fit':0}),flush=True)
    support_path = protocol.CACHE/'past-leaf-support.npz'
    np.savez_compressed(support_path,**past_counts)
    report['artifact_sha256'][support_path.relative_to(ROOT).as_posix()] = io.digest(support_path)
    for cohort,counts in past_counts.items():
        report['past_leaf_support'][cohort] = {'rows':int(counts[0].sum()),
            'leaf_visits50':int(counts[:50].sum()),'leaf_visits800':int(counts.sum())}
    dev = ledgers['development']; relevant = np.flatnonzero((loaded['yd']==1)|dev['normal_union'])
    native = model.predict(loaded['dev'].slice(relevant),pred_leaf=True).astype(np.uint8)
    manual = core.manual_paths(dumps,loaded['dev'].get_data()[relevant].toarray(),names)
    if not np.array_equal(native,manual):
        raise ValueError('All positive/normal-alert native and manual branches differ')
    selected_values = leaf_table[np.arange(800)[None,:],native]
    tree = np.arange(800)[None,:]
    positive_support = sum(v for k,v in past_counts.items() if k != 'normal')
    support_all = positive_support[tree,native]
    own = np.zeros_like(support_all)
    for kind in all_kinds:
        mask=(loaded['yd'][relevant]==1)&(loaded['td'][relevant]==kind)
        own[mask]=past_counts['type_'+kind.decode()][tree,native[mask]]
    # Exact native corrections in the ledger; manual sums only descriptive and bounded.
    for p in (50,800):
        reference = np.sum(selected_values[:,:p],axis=1,dtype=np.float64)
        u=np.finfo(np.float32).eps/2; gamma=p*u/(1-p*u)
        limit=gamma*np.sum(np.abs(selected_values[:,:p]),axis=1)+np.finfo(np.float64).eps*p*np.sum(np.abs(selected_values[:,:p]),axis=1)
        if np.any(np.abs(reference-dev[f'correction{p}'][relevant])>limit):
            raise ValueError('Manual contribution sum exceeds predeclared row bound')
    paths_path=protocol.CACHE/'development-paths.npz'
    np.savez_compressed(paths_path,indices=relevant,rowid=ids['development'][relevant],leaf_ids=native,
        positive_support=support_all,own_type_support=own,leaf_values=selected_values)
    report['artifact_sha256'][paths_path.relative_to(ROOT).as_posix()]=io.digest(paths_path)
    masks={'positive':loaded['yd']==1,'positive_lost':dev['positive_lost'],
        'positive_gained':dev['positive_gained'],'normal_union':dev['normal_union'],
        **cohort_masks(loaded['yd'],loaded['td'],all_kinds)}
    for cohort,mask in masks.items():
        selected=mask[relevant]; visits=core.leaf_counts(native,selected)
        report['development_paths'][cohort]={'rows':int(selected.sum()),'prefixes':{}}
        for p in (50,800):
            feature_visits=np.einsum('tl,tlf->f',visits[:p],path_features[:p],dtype=np.int64)
            report['development_paths'][cohort]['prefixes'][str(p)]={
                'leaf_visits':int(visits[:p].sum()),
                'feature_path_visits':{name:int(v) for name,v in zip(names,feature_visits) if v},
                'zero_any_positive_support_visits':int(np.sum(support_all[selected,:p]==0)),
                'zero_own_type_support_visits':int(np.sum(own[selected,:p]==0)) if cohort!='normal_union' and cohort!='normal' else None,
                'negative_leaf_visits':int(np.sum(selected_values[selected,:p]<0))}
    report['tree_structure']={str(p):{'split_nodes':int(split_counts[:p].sum()),
        'by_feature':{name:int(v) for name,v in zip(names,split_counts[:p].sum(axis=0)) if v}} for p in (50,800)}
    report['base_head_versions']=loaded['source']['base_heads']
    report['training_objective']={'loss':record['parameters']['eval_metric'],
        'first_round':record['round_loss'][0],'last_round':record['round_loss'][-1],
        'note':'Weighted fit logloss is not constrained P90 recall or unseen-type coverage'}
    report['seconds']=time.perf_counter()-start
    report['source_scope']='All past and development ledger rows; all past support paths; every development positive and union of normal alerts; no new fit.'
    io.write(protocol.REPORT,report)
    print(json.dumps({'stage':report['stage'],'rows':{p:r['rows'] for p,r in report['populations'].items()},
        'development_relevant_rows':len(relevant),'manual_native_paths':int(native.size),
        'new_models_fit':0,'seconds':report['seconds']}))


if __name__=='__main__':
    with threadpool_limits(limits=8):
        run()
