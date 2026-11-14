"""Verify downloaded C4 archives without deserializing a model or executing code."""
from __future__ import annotations
import argparse
import hashlib
import io
import json
from pathlib import Path
import shutil
import stat
import zipfile

import numpy as np
from sklearn.metrics import average_precision_score
from colab_data_bundle import safe_name, sha

ROOT = Path(__file__).resolve().parents[1]


def verify(archive_path, output_root, expected_sha256):
    archive_path, output_root = Path(archive_path), Path(output_root)
    digest = sha(archive_path)
    if digest != expected_sha256:
        raise ValueError('Downloaded archive SHA-256 mismatch')
    with zipfile.ZipFile(archive_path) as z:
        entries = z.infolist()
        names = {x.filename for x in entries}
        if len(names) != len(entries) or len(names) > 100 or sum(x.file_size for x in entries) > 2*2**30:
            raise ValueError('Invalid archive size/member count')
        for item in entries:
            safe_name(item.filename)
            if stat.S_ISLNK(item.external_attr >> 16) or item.flag_bits & 1:
                raise ValueError('Unsupported archive member')
        manifest = json.loads(z.read('archive-manifest.json'))['files']
        if names != {'archive-manifest.json', *manifest}:
            raise ValueError('Archive members disagree with manifest')
        for name, item in manifest.items():
            if z.getinfo(name).file_size != item['bytes']:
                raise ValueError('Archive member size mismatch')
            with z.open(name) as reader:
                if hashlib.file_digest(reader,'sha256').hexdigest() != item['sha256']:
                    raise ValueError('Archive member hash mismatch')
        contract = json.loads(z.read('contract.json'))
        if contract['version'] != 'fraud-catboost-c4-v1':
            raise ValueError('Unknown training contract')
        for name, expected in {'train_catboost_colab.py':contract['trainer_sha256'],**contract['runtime_sources']}.items():
            if hashlib.sha256(z.read('sources/'+name)).hexdigest() != expected:
                raise ValueError('Training source differs from preserved source')
        execution = json.loads(z.read('last-execution.json'))
        result = {'archive_sha256':digest,'archive_bytes':archive_path.stat().st_size,
                  'domain':contract['domain'],'execution':execution,
                  'model_deserialized_locally':False,'C4_complete':False,
                  'final_evaluation_or_deployment_claim':False}
        if execution['status'] == 'completed_candidate':
            report = json.loads(z.read('training-report.json'))
            if report['contract'] != contract or report['status'] != 'completed_candidate':
                raise ValueError('Report and contract disagree')
            for name,key in (('bundle.json','bundle_sha256'),('preprocessing.json','preprocessing_sha256')):
                if hashlib.sha256(z.read(name)).hexdigest() != contract[key]:
                    raise ValueError('Input contract hash mismatch')
            bundle = json.loads(z.read('bundle.json'))
            if contract['calibration_or_evaluation_used_for_selection'] or contract['paid_services_used']:
                raise ValueError('Training boundary violated')
            with np.load(io.BytesIO(z.read('development-predictions.npz')),allow_pickle=False) as pred:
                y,p = pred['y'],pred['probability']
                if y.shape != (contract['split_rows']['development'],) or p.shape != y.shape:
                    raise ValueError('Development row count/order contract mismatch')
                if not np.isfinite(p).all() or np.any(p<0) or np.any(p>1):
                    raise ValueError('Invalid predicted probability')
                if hashlib.sha256(y.tobytes()).hexdigest() != bundle['splits']['development']['files']['y']['sha256']:
                    raise ValueError('Development labels/order changed')
                ap = float(average_precision_score(y,p))
                if abs(ap-report['development']['ap']) > 1e-12:
                    raise ValueError('Recomputed development AP differs')
            if not 0 < report['selected_tree_count'] <= report['full_tree_count']:
                raise ValueError('Invalid selected model tree count')
            if not all(z.getinfo(n).file_size > 0 for n in ('selected-model.cbm','full-model.cbm')):
                raise ValueError('Missing model payload')
            result.update(development_ap=ap,full_trees=report['full_tree_count'],
                          selected_trees=report['selected_tree_count'],
                          save_load_max_probability_difference=report['save_load_max_probability_difference'])
        elif not execution['snapshot_exists']:
            raise ValueError('Incomplete candidate has no resumable snapshot')
        target = output_root/(contract['domain']+'-'+digest[:16])
        if target.exists():
            raise FileExistsError('Preserved target already exists')
        target.mkdir(parents=True)
        for entry in entries:
            destination = target.joinpath(*safe_name(entry.filename).parts)
            destination.parent.mkdir(parents=True,exist_ok=True)
            with z.open(entry) as src, destination.open('xb') as out:
                shutil.copyfileobj(src,out,length=2**20)
    result.update(status='locally_verified_and_preserved',preserved_directory=str(target))
    (target/'local-verification.json').write_text(json.dumps(result,indent=2)+'\n',encoding='utf-8')
    return result


if __name__ == '__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--archive',type=Path,required=True)
    parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--sha256',required=True)
    args=parser.parse_args()
    print(json.dumps(verify(args.archive,args.output,args.sha256),indent=2))
