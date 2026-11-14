"""C4 fixed-grid development comparison. Inference only; no optimizer or fit calls."""
from __future__ import annotations
import ast
import gc
import hashlib
import json
import os
from pathlib import Path
import shutil
import time
import zipfile

import numpy as np
from sklearn.metrics import average_precision_score, log_loss, roc_auc_score
from colab_data_bundle import DatasetBundle, safe_name, sha

AP_TOLERANCE=1e-7
WEIGHTS=tuple(n/10 for n in range(11))
CHECKPOINTS={
    'card':('card-checkpoint-6ec88449.zip','00eb163e01214ad9214978937f2a1052c19dc05cc5ae674df5b356be8f41d86a',14),
    'bank':('bank-restored-20261016-checkpoint-e43ba886.zip','f58b8e6c8f50ba938f3d3186e047973b247dfa70588f8426e8ad2f39e97a5876',27),
}


def atomic_json(path,value):
    path=Path(path);tmp=path.with_suffix('.tmp')
    tmp.write_text(json.dumps(value,ensure_ascii=False,indent=2,allow_nan=False)+'\n',encoding='utf-8')
    os.replace(tmp,path)


def extract_inputs(path,destination,expected_sha256):
    path,destination=Path(path),Path(destination)
    if sha(path)!=expected_sha256:
        raise ValueError('Comparison package SHA-256 mismatch')
    if destination.exists():
        raise FileExistsError('Use a new extraction directory')
    with zipfile.ZipFile(path) as z:
        entries=z.infolist()
        if len(entries)>50 or len({e.filename for e in entries})!=len(entries):
            raise ValueError('Duplicate or excessive members')
        manifest=json.loads(z.read('comparison-input.json'))
        if manifest['version']!='fraud-c4-development-comparison-input-v1' or manifest['included_data_splits']!=['development']:
            raise ValueError('Development-only input required')
        if set(z.namelist())!={'comparison-input.json',*manifest['files']}:
            raise ValueError('Package members differ from manifest')
        if sum(e.file_size for e in entries)>512*2**20:
            raise ValueError('Comparison package exceeds size limit')
        destination.mkdir(parents=True)
        for name,item in manifest['files'].items():
            relative=safe_name(name)
            if '/fit/' in name or '/calibration/' in name or '/evaluation/' in name:
                raise ValueError('Only development rows may be transferred')
            data=z.read(name)
            if len(data)!=item['bytes'] or hashlib.sha256(data).hexdigest()!=item['sha256']:
                raise ValueError('Comparison package member changed')
            target=destination.joinpath(*relative.parts);target.parent.mkdir(parents=True,exist_ok=True)
            target.write_bytes(data)
        atomic_json(destination/'comparison-input.json',manifest)
    return manifest


def validate_predictions(y,tabm,catboost):
    y,t,c=map(np.asarray,(y,tabm,catboost))
    if y.ndim!=1 or t.shape!=y.shape or c.shape!=y.shape or set(np.unique(y))!={0,1}:
        raise ValueError('Both classes and exactly aligned 1D predictions are required')
    if not np.isfinite(t).all() or not np.isfinite(c).all() or np.any(t<0) or np.any(t>1) or np.any(c<0) or np.any(c>1):
        raise ValueError('Invalid probability')
    return y,t.astype(np.float64),c.astype(np.float64)


def metrics(y,p):
    return {'ap':float(average_precision_score(y,p)),'roc_auc':float(roc_auc_score(y,p)),
            'log_loss':float(log_loss(y,p,labels=[0,1]))}


def fixed_grid(y,tabm,catboost,ticks):
    y,t,c=validate_predictions(y,tabm,catboost)
    ticks=np.asarray(ticks)
    if ticks.shape!=y.shape or np.any(np.diff(ticks.astype(np.int64))<0):
        raise ValueError('Development timestamps must retain chronological row order')
    unique=np.unique(ticks)
    if len(unique)<2:
        raise ValueError('At least two development time buckets are required')
    boundary=unique[len(unique)//2]
    masks=[ticks<boundary,ticks>=boundary]
    records=[]
    for weight in WEIGHTS:
        p=weight*t+(1-weight)*c
        item={'tabm_weight':weight,'catboost_weight':1-weight,**metrics(y,p),'time_blocks':[]}
        for mask in masks:
            if len(np.unique(y[mask]))==2:
                item['time_blocks'].append({'rows':int(mask.sum()),'ap':float(average_precision_score(y[mask],p[mask]))})
            else:
                item['time_blocks'].append({'rows':int(mask.sum()),'ap':None,'reason':'one_class_only'})
        records.append(item)
    # Prefer the simpler single model on an exact AP tie.
    selected=max(records,key=lambda x:(x['ap'],x['tabm_weight'] in (0.,1.),x['tabm_weight']))
    single=max(x['ap'] for x in records if x['tabm_weight'] in (0.,1.))
    return {'weights_grid':list(WEIGHTS),'candidates':records,'selected':selected,
            'best_single_ap':single,'ap_gain_over_best_single':selected['ap']-single,
            'time_boundary_tick':int(boundary),
            'time_blocks_are_independent_holdout':False,
            'selection_scope':'development only; reused for prior model selection',
            'deployment_adopted':False,'real_fraud_validation':False}


def function_ast(source,name):
    node=next(n for n in ast.parse(source).body if isinstance(n,ast.FunctionDef) and n.name==name)
    return ast.dump(node,include_attributes=False)


def tabm_predictions(bundle,checkpoint_dir,expected_ap,expected_epoch,deadline):
    # Import only trusted separately-uploaded sources, never code inside data/model ZIPs.
    from train_tabm_colab import FraudTabM, load_snapshot, environment
    import torch
    report=json.loads((checkpoint_dir/'training-report.json').read_text(encoding='utf-8'))
    contract=report['contract']
    if environment()!=contract['environment']:
        raise ValueError('TabM inference environment differs from registered C3 environment')
    for name,key in (('train_tabm_colab.py','trainer_sha256'),('tabm_training_state.py','sampler_sha256')):
        if sha(Path(__file__).parent/name)!=contract[key]:
            raise ValueError('TabM inference source differs from C3')
    if sha(bundle.root/'bundle.json')!=contract['bundle_sha256'] or sha(bundle.root/'preprocessing.json')!=contract['preprocessing_sha256']:
        raise ValueError('C3 model and development input differ')
    saved=load_snapshot(checkpoint_dir,contract)
    if saved['best_model'] is None or saved['progress']['best_epoch']!=expected_epoch:
        raise ValueError('Registered best epoch weights are required')
    if report['progress']['best_average_precision']!=expected_ap:
        raise ValueError('Expected C3 metric differs')
    spec=json.loads((checkpoint_dir/'model_spec.json').read_text(encoding='utf-8'))
    if saved['model_spec']!=spec:
        raise ValueError('Model specification differs')
    torch.set_num_threads(2);torch.use_deterministic_algorithms(True)
    torch.backends.cuda.matmul.allow_tf32=False
    model=FraudTabM(spec).cuda();model.load_state_dict(saved['best_model'],strict=True);model.eval()
    del saved
    arrays=bundle.arrays('development');scores=np.empty(len(arrays['y']),dtype=np.float32)
    size=contract['config']['batch_size'];precision=contract['config']['precision']
    start=time.monotonic()
    with torch.inference_mode():
        for offset in range(0,len(scores),size):
            if time.monotonic()>deadline:
                raise TimeoutError('Inference budget exhausted; no model was updated')
            end=min(len(scores),offset+size)
            num,cat=bundle.pre.transform_encoded(arrays['x_num'][offset:end],arrays['x_cat'][offset:end])
            x=torch.from_numpy(np.ascontiguousarray(num)).pin_memory().to('cuda',non_blocking=True)
            c=torch.from_numpy(np.ascontiguousarray(cat)).pin_memory().to('cuda',non_blocking=True)
            with torch.autocast('cuda',dtype=torch.float16,enabled=precision=='fp16'):
                scores[offset:end]=model(x,c).float().softmax(-1).mean(1)[:,1].cpu().numpy()
    torch.cuda.synchronize()
    ap=float(average_precision_score(arrays['y'],scores))
    if abs(ap-expected_ap)>AP_TOLERANCE:
        raise ValueError(f'C3 AP reproduction failed: {ap} vs {expected_ap}')
    receipt={'best_epoch':expected_epoch,'batch_size':size,'precision':precision,
             'expected_ap':expected_ap,'reproduced_ap':ap,'ap_abs_difference':abs(ap-expected_ap),
             'ap_tolerance':AP_TOLERANCE,'seconds':time.monotonic()-start,'weights_source':'best_model',
             'optimizer_created':False,'fit_called':False}
    del model,arrays,x,c
    gc.collect();torch.cuda.empty_cache()
    return scores,receipt


def run(inputs,checkpoints,output,max_seconds=1200):
    from train_tabm_colab import restore_training_archive
    from train_catboost_colab import pool as catboost_pool
    from catboost import CatBoostClassifier
    inputs,checkpoints,output=Path(inputs),Path(checkpoints),Path(output)
    if output.exists():
        raise FileExistsError('Comparison output already exists')
    output.mkdir(parents=True)
    manifest=json.loads((inputs/'comparison-input.json').read_text(encoding='utf-8'))
    if tuple(manifest['weights_grid'])!=WEIGHTS:
        raise ValueError('Fixed comparison grid changed')
    deadline=time.monotonic()+max_seconds;results={}
    for domain in ('card','bank'):
        atomic_json(output/'phase.json',{'domain':domain,'phase':'inference_only','financial_model_fits':0})
        b=DatasetBundle(inputs/domain);part=b.arrays('development')
        for item in b.contract['splits']['development']['files'].values():
            if sha(b.root/'development'/item['file'])!=item['sha256']:
                raise ValueError('Development feature/label order changed')
        for split in ('fit','calibration','evaluation'):
            if (b.root/split).exists():
                raise ValueError('Non-development data present')
        probe=b.contract['parity_probes']['development'];numbers,codes,_=b.batch('development',probe['indices'])
        np.testing.assert_array_equal(numbers,np.asarray(probe['numerical'],dtype=np.float32))
        np.testing.assert_array_equal(codes,np.asarray(probe['categorical'],dtype=np.int64))
        filename,digest,epoch=CHECKPOINTS[domain]
        restored=restore_training_archive(checkpoints/filename,digest,output/(domain+'-C3-checkpoint'))
        t,tabm_receipt=tabm_predictions(b,restored,manifest['domains'][domain]['tabm_expected_ap'],epoch,deadline)
        cr=json.loads((b.root/'catboost-report.json').read_text(encoding='utf-8'))
        for name in ('pool','categorical_bytes','feature_names'):
            if function_ast((b.root/'catboost-training-source.py').read_text(encoding='utf-8'),name)!=function_ast(Path(__file__).with_name('train_catboost_colab.py').read_text(encoding='utf-8'),name):
                raise ValueError('CatBoost inference preprocessing changed')
        for key in ('bundle_sha256','preprocessing_sha256'):
            if cr['contract'][key]!=manifest['domains'][domain][key]:
                raise ValueError('CatBoost input contract mismatch')
        model=CatBoostClassifier().load_model(b.root/'catboost-selected.cbm')
        c=model.predict_proba(catboost_pool(b,'development'),thread_count=2)[:,1]
        with np.load(b.root/'catboost-predictions.npz',allow_pickle=False) as previous:
            np.testing.assert_array_equal(part['y'],previous['y'])
            delta=float(np.max(np.abs(c-previous['probability'])))
            if delta>1e-12:
                raise ValueError('CatBoost regenerated row predictions differ')
        if abs(float(average_precision_score(part['y'],c))-manifest['domains'][domain]['catboost_expected_ap'])>1e-12:
            raise ValueError('CatBoost AP reproduction failed')
        result=fixed_grid(np.asarray(part['y']),t,c,np.asarray(part['tick']))
        result.update(domain=domain,rows=len(t),tabm_inference=tabm_receipt,
                      catboost_prediction_max_difference=delta,development_inputs_only=True,
                      bundle_sha256=sha(b.root/'bundle.json'),source_manifest_sha256=sha(inputs/'comparison-input.json'))
        np.savez_compressed(output/(domain+'-predictions.npz'),y=np.asarray(part['y']),tick=np.asarray(part['tick']),tabm=t,catboost=c)
        atomic_json(output/(domain+'-comparison.json'),result)
        results[domain]=result
        print('C4_DOMAIN_COMPARISON',domain,json.dumps({'selected':result['selected'],'gain':result['ap_gain_over_best_single'],'tabm':tabm_receipt}),flush=True)
        del model,part,b,t,c;gc.collect()
    atomic_json(output/'comparison-report.json',{'status':'completed_development_comparison','domains':results,
        'financial_model_fits':0,'calibration_or_evaluation_used':False,'paid_services_used':False,
        'C4_complete':False,'deployment_adopted':False,'protocol_sha256':sha(inputs/'protocol.json')})
    source_dir=output/'sources';source_dir.mkdir()
    for name in ('compare_tabm_catboost_colab.py','train_tabm_colab.py','tabm_training_state.py','train_catboost_colab.py','colab_data_bundle.py','tabular_preprocessing.py'):
        shutil.copyfile(Path(__file__).parent/name,source_dir/name)
    # Preserve result material, not redundant checkpoints containing training optimizers.
    paths=[p for p in output.rglob('*') if p.is_file() and '-C3-checkpoint' not in str(p.relative_to(output))]
    atomic_json(output/'archive-manifest.json',{'files':{str(p.relative_to(output)):{'bytes':p.stat().st_size,'sha256':sha(p)} for p in paths}})
    archive=output.with_suffix('.zip')
    with zipfile.ZipFile(archive,'x',zipfile.ZIP_DEFLATED,compresslevel=1) as z:
        for p in paths+[output/'archive-manifest.json']:
            z.write(p,p.relative_to(output))
    receipt={'path':str(archive),'bytes':archive.stat().st_size,'sha256':sha(archive)}
    print('C4_COMPARISON_DOWNLOAD',json.dumps(receipt),flush=True)
    return receipt


if __name__=='__main__':
    import argparse
    p=argparse.ArgumentParser();p.add_argument('--inputs',type=Path,required=True);p.add_argument('--checkpoints',type=Path,default=Path('/content'))
    p.add_argument('--output',type=Path,required=True);p.add_argument('--max-seconds',type=int,default=1200)
    a=p.parse_args();run(a.inputs,a.checkpoints,a.output,a.max_seconds)
