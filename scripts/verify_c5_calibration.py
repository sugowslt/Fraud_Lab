"""Verify C5 calibration output using original row hashes and sklearn PR thresholds."""
from __future__ import annotations
import hashlib,io,json
from pathlib import Path
import shutil,zipfile
import numpy as np
from sklearn.metrics import average_precision_score,confusion_matrix,precision_recall_curve
from colab_data_bundle import safe_name,sha

ROOT=Path(__file__).resolve().parents[1]


def verify(path,digest,output):
    path,output=Path(path),Path(output)
    if sha(path)!=digest:
        raise ValueError('Result archive hash mismatch')
    if output.exists():
        raise FileExistsError('Use a new verification directory')
    with zipfile.ZipFile(path) as z:
        entries=z.infolist();manifest=json.loads(z.read('archive-manifest.json'))['files']
        if len(entries)>50 or len({x.filename for x in entries})!=len(entries) or sum(x.file_size for x in entries)>128*2**20:
            raise ValueError('Invalid archive size/member count')
        if set(z.namelist())!={'archive-manifest.json',*manifest}:
            raise ValueError('Archive manifest differs')
        for name,item in manifest.items():
            safe_name(name)
            with z.open(name) as stream:
                if z.getinfo(name).file_size!=item['bytes'] or hashlib.file_digest(stream,'sha256').hexdigest()!=item['sha256']:
                    raise ValueError('Archive member changed')
        report=json.loads(z.read('calibration-report.json'));protocol=report['protocol']
        frozen=json.loads((ROOT/'data/work-state/colab-c5-20261016/C5-policy-frozen.json').read_text(encoding='utf-8'))
        if protocol!=frozen or hashlib.sha256(z.read('protocol.json')).hexdigest()!=report['protocol_sha256']:
            raise ValueError('Policy differs from pre-inference frozen protocol')
        if report['financial_model_fits'] or report['evaluation_used'] or report['deployment_ready']:
            raise ValueError('Calibration boundary violated')
        result={'status':'locally_verified_with_independent_PR_scan','archive_sha256':digest,'archive_bytes':path.stat().st_size,'domains':{},'evaluation_used':False,'C5_complete':False}
        locations={'card':'card-00eb163e01214ad9','bank':'bank-f58b8e6c8f50ba93'}
        for domain,name in locations.items():
            bpath=ROOT/'data/work-state/colab-c3-20261015/downloads'/name/'bundle.json';bundle=json.loads(bpath.read_text(encoding='utf-8'))
            original=report['domains'][domain]
            if sha(bpath)!=original['calibration_input_identity']['bundle_sha256']:
                raise ValueError('C3 identity differs')
            with np.load(io.BytesIO(z.read(domain+'-calibration-predictions.npz')),allow_pickle=False) as a:
                for key in ('y','subtype','tick'):
                    if hashlib.sha256(a[key].tobytes()).hexdigest()!=bundle['splits']['calibration']['files'][key]['sha256']:
                        raise ValueError('Calibration label/subtype/time order changed')
                y,types=a['y'],a['subtype'];checks={}
                for weight,recorded in original['candidates'].items():
                    w=float(weight);scores=w*a['tabm'].astype(np.float64)+(1-w)*a['catboost']
                    if abs(float(average_precision_score(y,scores))-recorded['ap'])>1e-12:
                        raise ValueError('AP recomputation differs')
                    prec,rec,thresholds=precision_recall_curve(y,scores)
                    counts=len(y)-np.searchsorted(np.sort(scores),thresholds,side='left')
                    basic=prec[:-1]>=protocol['targets']['precision'];cap=protocol['max_alert_rate'][domain]
                    if cap is not None:
                        basic &= counts/len(y)<=cap
                    strict=basic&(rec[:-1]>=protocol['targets']['recall'])
                    for kind in np.unique(types[y==1]):
                        positives=np.sort(scores[(y==1)&(types==kind)])
                        strict &= (len(positives)-np.searchsorted(positives,thresholds,side='left'))/len(positives)>=protocol['targets']['each_observed_type_recall']
                    if len(thresholds)!=recorded['unique_thresholds_checked'] or int(strict.sum())!=recorded['strict_feasible_thresholds']:
                        raise ValueError('Independent all-threshold scan differs')
                    for key,mask in (('strict',strict),('diagnostic_precision_constrained',basic)):
                        selected=recorded[key]
                        if bool(mask.any())!=(selected is not None):
                            raise ValueError('Feasibility result differs')
                        if selected is None:
                            continue
                        alert=scores>=selected['threshold'];tn,fp,fn,tp=map(int,confusion_matrix(y,alert,labels=[0,1]).ravel())
                        if any(selected[k]!=v for k,v in dict(tn=tn,fp=fp,fn=fn,tp=tp).items()):
                            raise ValueError('Confusion matrix differs')
                        best=max(np.flatnonzero(mask),key=lambda i:(rec[i],prec[i],-counts[i]))
                        if float(thresholds[best])!=selected['threshold']:
                            raise ValueError('Selected threshold is not the frozen policy optimum')
                        for kind,item in selected['types'].items():
                            if int(np.sum(alert&(y==1)&(types==int(kind))))!=item['detected']:
                                raise ValueError('Subtype detection count differs')
                    checks[weight]={'strict_feasible':recorded['strict_feasible'],'strict':recorded['strict'],
                                    'diagnostic':recorded['diagnostic_precision_constrained'],'ap':recorded['ap'],
                                    'independent_thresholds_checked':len(thresholds)}
                result['domains'][domain]=checks
        output.mkdir(parents=True)
        for item in entries:
            target=output.joinpath(*safe_name(item.filename).parts);target.parent.mkdir(parents=True,exist_ok=True)
            with z.open(item) as src,target.open('xb') as out:
                shutil.copyfileobj(src,out,length=2**20)
    (output/'local-verification.json').write_text(json.dumps(result,indent=2)+'\n',encoding='utf-8')
    return result


if __name__=='__main__':
    import argparse
    p=argparse.ArgumentParser();p.add_argument('--archive',type=Path,required=True);p.add_argument('--sha256',required=True);p.add_argument('--output',type=Path,required=True)
    a=p.parse_args();print(json.dumps(verify(a.archive,a.sha256,a.output),indent=2))
