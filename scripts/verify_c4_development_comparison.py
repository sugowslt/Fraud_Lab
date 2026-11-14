"""Verify and independently recompute a downloaded C4 development comparison."""
from __future__ import annotations
import hashlib
import io
import json
from pathlib import Path
import shutil
import zipfile
import numpy as np

from colab_data_bundle import safe_name,sha
from compare_tabm_catboost_colab import fixed_grid

ROOT=Path(__file__).resolve().parents[1]


def verify(archive,expected_sha256,output):
    archive,output=Path(archive),Path(output)
    if sha(archive)!=expected_sha256:
        raise ValueError('Downloaded comparison archive SHA-256 mismatch')
    if output.exists():
        raise FileExistsError('Use a new verification output directory')
    with zipfile.ZipFile(archive) as z:
        entries=z.infolist()
        if len(entries)>50 or len({x.filename for x in entries})!=len(entries) or sum(x.file_size for x in entries)>128*2**20:
            raise ValueError('Invalid comparison archive size/members')
        for item in entries:
            safe_name(item.filename)
        manifest=json.loads(z.read('archive-manifest.json'))['files']
        if set(z.namelist())!={'archive-manifest.json',*manifest}:
            raise ValueError('Archive members differ from manifest')
        for name,item in manifest.items():
            with z.open(name) as stream:
                if z.getinfo(name).file_size!=item['bytes'] or hashlib.file_digest(stream,'sha256').hexdigest()!=item['sha256']:
                    raise ValueError('Archive member digest mismatch')
        report=json.loads(z.read('comparison-report.json'))
        if report['financial_model_fits']!=0 or report['calibration_or_evaluation_used'] or report['deployment_adopted']:
            raise ValueError('Development-only comparison boundary violated')
        result={'status':'locally_verified_and_recomputed','archive_sha256':expected_sha256,'archive_bytes':archive.stat().st_size,
                'domains':{},'new_financial_fits':0,'final_evaluation_or_adoption_claim':False}
        known={'card':'card-00eb163e01214ad9','bank':'bank-f58b8e6c8f50ba93'}
        for domain in ('card','bank'):
            original=ROOT/'data/work-state/colab-c3-20261015/downloads'/known[domain]/'bundle.json'
            bundle=json.loads(original.read_text(encoding='utf-8'))
            recorded=report['domains'][domain]
            if sha(original)!=recorded['bundle_sha256']:
                raise ValueError('Original C3 bundle identity differs')
            with np.load(io.BytesIO(z.read(domain+'-predictions.npz')),allow_pickle=False) as arr:
                for name in ('y','tick'):
                    if hashlib.sha256(arr[name].tobytes()).hexdigest()!=bundle['splits']['development']['files'][name]['sha256']:
                        raise ValueError('Development labels/timestamps differ from source row order')
                fresh=fixed_grid(arr['y'],arr['tabm'],arr['catboost'],arr['tick'])
            for expected,actual in zip(recorded['candidates'],fresh['candidates'],strict=True):
                if expected['tabm_weight']!=actual['tabm_weight'] or abs(expected['ap']-actual['ap'])>1e-12:
                    raise ValueError('Local candidate AP recomputation differs')
                for expected_block,actual_block in zip(expected['time_blocks'],actual['time_blocks'],strict=True):
                    if expected_block['rows']!=actual_block['rows'] or expected_block['ap'] is None and actual_block['ap'] is not None:
                        raise ValueError('Local chronological block comparison differs')
                    if expected_block['ap'] is not None and (actual_block['ap'] is None or abs(expected_block['ap']-actual_block['ap'])>1e-12):
                        raise ValueError('Local time-block AP differs')
            if fresh['selected']['tabm_weight']!=recorded['selected']['tabm_weight']:
                raise ValueError('Selected development candidate differs')
            result['domains'][domain]={'rows':recorded['rows'],'selected_tabm_weight':fresh['selected']['tabm_weight'],
                'selected_ap':fresh['selected']['ap'],'best_single_ap':fresh['best_single_ap'],
                'ap_gain_over_best_single':fresh['ap_gain_over_best_single'],
                'tabm_ap_reproduction_difference':recorded['tabm_inference']['ap_abs_difference'],
                'catboost_prediction_max_difference':recorded['catboost_prediction_max_difference'],
                'time_blocks':fresh['selected']['time_blocks']}
        output.mkdir(parents=True)
        for item in entries:
            path=output.joinpath(*safe_name(item.filename).parts);path.parent.mkdir(parents=True,exist_ok=True)
            with z.open(item) as source,path.open('xb') as target:
                shutil.copyfileobj(source,target,length=2**20)
    (output/'local-verification.json').write_text(json.dumps(result,indent=2)+'\n',encoding='utf-8')
    return result


if __name__=='__main__':
    import argparse
    p=argparse.ArgumentParser();p.add_argument('--archive',type=Path,required=True);p.add_argument('--sha256',required=True);p.add_argument('--output',type=Path,required=True)
    a=p.parse_args();print(json.dumps(verify(a.archive,a.sha256,a.output),indent=2))
