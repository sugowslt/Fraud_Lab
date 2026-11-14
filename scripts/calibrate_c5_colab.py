"""C5 calibration-only threshold selection. No model fitting or evaluation access."""
from __future__ import annotations
import gc
import hashlib
import json
from pathlib import Path
import shutil
import time
import zipfile
import numpy as np
from sklearn.metrics import average_precision_score
from colab_data_bundle import DatasetBundle,safe_name,sha
from compare_tabm_catboost_colab import CHECKPOINTS,atomic_json
from prepare_c4_development_comparison import INPUTS,ROOT

PROTOCOL={
    'version':'fraud-c5-calibration-v1','data_split':'calibration',
    'targets':{'precision':.9,'recall':.8,'each_observed_type_recall':.5},
    'max_alert_rate':{'card':None,'bank':.02},
    'candidate_tabm_weights':{'card':[1.,.6],'bank':[1.,.7]},
    'selection':'maximize recall, then precision, then fewer alerts; include entire score ties',
    'strict':'all three observed-label targets plus domain alert budget',
    'diagnostic':'precision and domain alert budget only; never a substitute for strict success',
    'evaluation_labels_used':False,'model_fits':0,'model_weight_updates':False,
    'serving_protocol':{'cpu_threads':2,'warmup_calls':20,'measured_single_calls':200,
                        'report':['p50_ms','p95_ms','peak_rss_mib','cold_start_seconds'],
                        'engineering_targets':{'warm_single_p95_ms':100.,'python_worker_peak_rss_mib':1024.},
                        'basis':'local interactive prototype engineering targets, not banking service requirements',
                        'measurement_pending':True},
}


def summarize(y,p,types,threshold):
    alert=p>=threshold;positive=y==1
    tp=int(np.sum(alert&positive));fp=int(np.sum(alert&~positive));fn=int(positive.sum())-tp;tn=len(y)-tp-fp-fn
    cohorts={str(int(t)):{'positives':int(np.sum(positive&(types==t))),
                'detected':int(np.sum(alert&positive&(types==t)))} for t in np.unique(types[positive])}
    for item in cohorts.values():
        item['recall']=item['detected']/item['positives'];item['missed']=item['positives']-item['detected']
    return {'threshold':float(threshold),'rows':len(y),'positives':int(positive.sum()),
            'tp':tp,'fp':fp,'fn':fn,'tn':tn,'alerts':tp+fp,
            'precision':tp/(tp+fp) if tp+fp else None,'recall':tp/(tp+fn),
            'false_positive_rate':fp/(fp+tn),'alert_rate':(tp+fp)/len(y),'types':cohorts}


def select_threshold(y,p,types,domain):
    y,p,types=map(np.asarray,(y,p,types))
    if domain not in PROTOCOL['max_alert_rate'] or y.ndim!=1 or p.shape!=y.shape or types.shape!=y.shape:
        raise ValueError('Invalid calibration arrays/domain')
    if set(np.unique(y))!={0,1} or not np.isfinite(p).all() or np.any(p<0) or np.any(p>1):
        raise ValueError('Both label classes and finite probabilities are required')
    order=np.argsort(-p,kind='stable');scores=p[order];labels=y[order];subtypes=types[order]
    ends=np.r_[np.flatnonzero(scores[1:]!=scores[:-1]),len(y)-1]
    counts=ends+1;tp=np.cumsum(labels,dtype=np.int64)[ends]
    precision=tp/counts;recall=tp/int(y.sum());rate=counts/len(y)
    budget=PROTOCOL['max_alert_rate'][domain]
    basic=precision>=PROTOCOL['targets']['precision']
    if budget is not None:
        basic &= rate<=budget
    strict=basic&(recall>=PROTOCOL['targets']['recall'])
    for subtype in np.unique(types[y==1]):
        mask=(labels==1)&(subtypes==subtype)
        strict &= np.cumsum(mask,dtype=np.int64)[ends]/int(mask.sum())>=PROTOCOL['targets']['each_observed_type_recall']
    def choose(mask):
        indices=np.flatnonzero(mask)
        if not len(indices):
            return None
        index=max(indices,key=lambda i:(recall[i],precision[i],-counts[i]))
        return summarize(y,p,types,scores[ends[index]])
    return {'strict':choose(strict),'diagnostic_precision_constrained':choose(basic),
            'strict_feasible':bool(strict.any()),'unique_thresholds_checked':len(ends),
            'strict_feasible_thresholds':int(strict.sum()),'precision_feasible_thresholds':int(basic.sum()),
            'ap':float(average_precision_score(y,p)),'calibration_rows':len(y),
            'positive_rate':float(y.mean()),'max_alert_rate':budget,
            'minimum_alert_rate_for_target_recall':float(np.ceil(int(y.sum())*.8)/len(y)),
            'release_ready':False,'evaluation_used':False}


def package(path):
    path=Path(path)
    if path.exists():
        raise FileExistsError('Use a new package file')
    path.parent.mkdir(parents=True,exist_ok=True)
    manifest={'version':'fraud-c5-calibration-input-v1','split':'calibration','files':{},'domains':{},'protocol':PROTOCOL}
    with zipfile.ZipFile(path,'x',zipfile.ZIP_DEFLATED,compresslevel=1) as z:
        def add(name,data):
            manifest['files'][name]={'bytes':len(data),'sha256':hashlib.sha256(data).hexdigest()};z.writestr(name,data)
        for domain,loc in INPUTS.items():
            c3=ROOT/'data/work-state/colab-c3-20261015/downloads'/loc['tabm']
            c4=ROOT/'data/work-state/colab-c4-20261016/downloads'/loc['catboost']
            bundle=json.loads((c3/'bundle.json').read_text(encoding='utf-8'))
            c3report=json.loads((c3/'training-report.json').read_text(encoding='utf-8'))
            c4report=json.loads((c4/'training-report.json').read_text(encoding='utf-8'))
            c4manifest=json.loads((c4/'archive-manifest.json').read_text(encoding='utf-8'))['files']
            for name,key in (('bundle.json','bundle_sha256'),('preprocessing.json','preprocessing_sha256')):
                if sha(c3/name)!=c3report['contract'][key] or c3report['contract'][key]!=c4report['contract'][key]:
                    raise ValueError('Preserved model inputs changed')
            if sha(c4/'selected-model.cbm')!=c4manifest['selected-model.cbm']['sha256']:
                raise ValueError('Preserved CatBoost model changed')
            for name in ('bundle.json','preprocessing.json'):
                add(domain+'/'+name,(c3/name).read_bytes())
            original=ROOT/'data/colab-upload-v2-20261015'/f'fraud-{domain}-retained-v2.zip'
            if sha(original)!=loc['data_sha256']:
                raise ValueError('Original dataset archive changed')
            with zipfile.ZipFile(original) as source:
                for item in bundle['splits']['calibration']['files'].values():
                    name='calibration/'+item['file'];data=source.read(name)
                    if len(data)!=item['bytes'] or hashlib.sha256(data).hexdigest()!=item['sha256']:
                        raise ValueError('Calibration payload changed')
                    add(domain+'/'+name,data)
            add(domain+'/catboost-selected.cbm',(c4/'selected-model.cbm').read_bytes())
            manifest['domains'][domain]={'rows':bundle['splits']['calibration']['rows'],
                    'bundle_sha256':sha(c3/'bundle.json'),'preprocessing_sha256':sha(c3/'preprocessing.json'),
                    'catboost_model_sha256':sha(c4/'selected-model.cbm')}
        add('protocol.json',(json.dumps(PROTOCOL,sort_keys=True,indent=2)+'\n').encode())
        z.writestr('calibration-input.json',json.dumps(manifest,ensure_ascii=False,indent=2)+'\n')
    result={'file':str(path),'bytes':path.stat().st_size,'sha256':sha(path),'domains':manifest['domains'],
            'protocol_sha256':hashlib.sha256((json.dumps(PROTOCOL,sort_keys=True,indent=2)+'\n').encode()).hexdigest()}
    atomic_json(path.with_suffix('.json'),result);return result


def extract_package(path,destination,digest):
    path,destination=Path(path),Path(destination)
    if sha(path)!=digest:
        raise ValueError('Calibration archive SHA-256 mismatch')
    if destination.exists():
        raise FileExistsError('Use a new extraction directory')
    with zipfile.ZipFile(path) as z:
        manifest=json.loads(z.read('calibration-input.json'))
        if manifest['split']!='calibration' or manifest['protocol']!=PROTOCOL or len(z.infolist())!=len(set(z.namelist())):
            raise ValueError('Invalid calibration contract')
        if set(z.namelist())!={'calibration-input.json',*manifest['files']} or sum(i.file_size for i in z.infolist())>256*2**20:
            raise ValueError('Invalid calibration package members/size')
        destination.mkdir(parents=True)
        for name,item in manifest['files'].items():
            relative=safe_name(name)
            if any('/'+s+'/' in name for s in ('fit','development','evaluation')):
                raise ValueError('Non-calibration split present')
            data=z.read(name)
            if len(data)!=item['bytes'] or hashlib.sha256(data).hexdigest()!=item['sha256']:
                raise ValueError('Calibration payload integrity mismatch')
            target=destination.joinpath(*relative.parts);target.parent.mkdir(parents=True,exist_ok=True);target.write_bytes(data)
        atomic_json(destination/'calibration-input.json',manifest)
    return manifest


def predict_tabm(bundle,checkpoint,epoch):
    from train_tabm_colab import FraudTabM,load_snapshot,environment
    import torch
    report=json.loads((checkpoint/'training-report.json').read_text(encoding='utf-8'));contract=report['contract']
    if environment()!=contract['environment'] or sha(bundle.root/'bundle.json')!=contract['bundle_sha256'] or sha(bundle.root/'preprocessing.json')!=contract['preprocessing_sha256']:
        raise ValueError('C3 environment/input contract differs')
    for name,key in (('train_tabm_colab.py','trainer_sha256'),('tabm_training_state.py','sampler_sha256')):
        if sha(Path(__file__).parent/name)!=contract[key]:
            raise ValueError('C3 source differs')
    saved=load_snapshot(checkpoint,contract)
    if saved['progress']['best_epoch']!=epoch or saved['best_model'] is None:
        raise ValueError('Registered best epoch is required')
    torch.set_num_threads(2);torch.use_deterministic_algorithms(True);torch.backends.cuda.matmul.allow_tf32=False
    model=FraudTabM(saved['model_spec']).cuda();model.load_state_dict(saved['best_model']);model.eval();del saved
    arrays=bundle.arrays('calibration');p=np.empty(len(arrays['y']),dtype=np.float32)
    size=contract['config']['batch_size'];start=time.monotonic()
    with torch.inference_mode():
        for offset in range(0,len(p),size):
            if time.monotonic()-start>600:
                raise TimeoutError('Calibration inference budget exhausted')
            end=min(offset+size,len(p));num,cat=bundle.pre.transform_encoded(arrays['x_num'][offset:end],arrays['x_cat'][offset:end])
            x=torch.from_numpy(np.ascontiguousarray(num)).pin_memory().to('cuda',non_blocking=True)
            c=torch.from_numpy(np.ascontiguousarray(cat)).pin_memory().to('cuda',non_blocking=True)
            with torch.autocast('cuda',dtype=torch.float16,enabled=contract['config']['precision']=='fp16'):
                p[offset:end]=model(x,c).float().softmax(-1).mean(1)[:,1].cpu().numpy()
    del model,arrays,x,c;gc.collect();torch.cuda.empty_cache();return p


def predict_catboost(bundle):
    from catboost import CatBoostClassifier,FeaturesData,Pool
    from train_catboost_colab import categorical_bytes,feature_names
    arrays=bundle.arrays('calibration');n=len(arrays['y']);width=bundle.contract['numerical_width_with_masks']
    num=np.empty((n,width),np.float32);cat=np.empty((n,len(bundle.pre.categorical_names)),object)
    for start in range(0,n,65536):
        end=min(n,start+65536);v,c=bundle.pre.transform_encoded(arrays['x_num'][start:end],arrays['x_cat'][start:end])
        num[start:end]=v;cat[start:end]=categorical_bytes(c,bundle.pre.category_cardinalities)
    names=feature_names(bundle);pool=Pool(FeaturesData(num_feature_data=num,cat_feature_data=cat,num_feature_names=names[:width],cat_feature_names=names[width:]))
    return CatBoostClassifier().load_model(bundle.root/'catboost-selected.cbm').predict_proba(pool,thread_count=2)[:,1]


def run(inputs,output,checkpoint_parent):
    from train_tabm_colab import restore_training_archive
    inputs,output,checkpoint_parent=Path(inputs),Path(output),Path(checkpoint_parent)
    if output.exists():
        raise FileExistsError('Use a new calibration output directory')
    output.mkdir(parents=True);manifest=json.loads((inputs/'calibration-input.json').read_text(encoding='utf-8'))
    if manifest['protocol']!=PROTOCOL:
        raise ValueError('Frozen protocol changed')
    results={}
    for domain in ('card','bank'):
        b=DatasetBundle(inputs/domain)
        if any((b.root/s).exists() for s in ('fit','development','evaluation')):
            raise ValueError('Calibration-only data required')
        for item in b.contract['splits']['calibration']['files'].values():
            if sha(b.root/'calibration'/item['file'])!=item['sha256']:
                raise ValueError('Calibration rows changed')
        probe=b.contract['parity_probes']['calibration'];num,cat,_=b.batch('calibration',probe['indices'])
        np.testing.assert_array_equal(num,np.asarray(probe['numerical'],np.float32));np.testing.assert_array_equal(cat,np.asarray(probe['categorical'],np.int64))
        filename,digest,epoch=CHECKPOINTS[domain]
        cp=restore_training_archive(checkpoint_parent/filename,digest,output/(domain+'-checkpoint'))
        t=predict_tabm(b,cp,epoch);c=predict_catboost(b);a=b.arrays('calibration');rows={}
        for weight in PROTOCOL['candidate_tabm_weights'][domain]:
            scores=weight*t.astype(np.float64)+(1-weight)*c
            rows[str(weight)]=select_threshold(a['y'],scores,a['subtype'],domain)
        results[domain]={'candidates':rows,'rows':len(t),'types_observed':sorted(str(int(v)) for v in np.unique(a['subtype'][a['y']==1])),
            'calibration_input_identity':manifest['domains'][domain],'all_domain_types_validated':False}
        np.savez_compressed(output/(domain+'-calibration-predictions.npz'),y=np.asarray(a['y']),subtype=np.asarray(a['subtype']),tick=np.asarray(a['tick']),tabm=t,catboost=c)
        atomic_json(output/(domain+'-calibration.json'),results[domain]);print('C5_CALIBRATION_DOMAIN',domain,json.dumps(results[domain]),flush=True)
        del b,t,c,a;gc.collect()
    report={'status':'completed_calibration_selection','protocol':PROTOCOL,'protocol_sha256':sha(inputs/'protocol.json'),
            'domains':results,'financial_model_fits':0,'evaluation_used':False,'C5_complete':False,'deployment_ready':False}
    atomic_json(output/'calibration-report.json',report);shutil.copyfile(inputs/'protocol.json',output/'protocol.json')
    sources=output/'sources';sources.mkdir()
    for name in ('calibrate_c5_colab.py','compare_tabm_catboost_colab.py','prepare_c4_development_comparison.py','train_tabm_colab.py','tabm_training_state.py','train_catboost_colab.py','colab_data_bundle.py','tabular_preprocessing.py'):
        shutil.copyfile(Path(__file__).parent/name,sources/name)
    paths=[p for p in output.rglob('*') if p.is_file() and '-checkpoint' not in str(p.relative_to(output))]
    atomic_json(output/'archive-manifest.json',{'files':{str(p.relative_to(output)):{'bytes':p.stat().st_size,'sha256':sha(p)} for p in paths}})
    archive=output.with_suffix('.zip')
    with zipfile.ZipFile(archive,'x',zipfile.ZIP_DEFLATED,compresslevel=1) as z:
        for p in paths+[output/'archive-manifest.json']:
            z.write(p,p.relative_to(output))
    receipt={'file':str(archive),'bytes':archive.stat().st_size,'sha256':sha(archive)}
    print('C5_CALIBRATION_DOWNLOAD',json.dumps(receipt),flush=True);return receipt


if __name__=='__main__':
    import argparse
    p=argparse.ArgumentParser();p.add_argument('action',choices=['package','run']);p.add_argument('--output',type=Path,required=True);p.add_argument('--inputs',type=Path);p.add_argument('--checkpoint-parent',type=Path,default=Path('/content'))
    a=p.parse_args()
    if a.action=='package':
        print(json.dumps(package(a.output),indent=2))
    else:
        run(a.inputs,a.output,a.checkpoint_parent)
