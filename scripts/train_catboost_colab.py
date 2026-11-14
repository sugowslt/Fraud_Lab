"""Independent C4 candidate. Native GPU snapshots; fit/development only."""
from __future__ import annotations
import argparse
from datetime import datetime, timezone
import gc
import hashlib
import importlib.metadata
import json
import os
from pathlib import Path
import platform
import shutil
import signal
import subprocess
import sys
import tarfile
import time
import uuid
import zipfile

import numpy as np
from colab_data_bundle import DatasetBundle, VERSION, safe_name, sha

PARAMS = dict(iterations=3000, learning_rate=.05, depth=6, l2_leaf_reg=3.,
              loss_function='Logloss', eval_metric='PRAUC:type=Classic',
              random_seed=20261016, task_type='GPU', devices='0', gpu_ram_part=.6,
              thread_count=2, bootstrap_type='No', max_ctr_complexity=1,
              use_best_model=False, early_stopping_rounds=150, metric_period=25)


def atomic_json(path, value):
    path = Path(path)
    tmp = path.with_suffix(path.suffix+'.tmp')
    tmp.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False)+'\n', encoding='utf-8')
    os.replace(tmp, path)


def extract_bank(archive, destination):
    """Read only the pinned bank transport; never execute its runtime sources."""
    archive, destination = Path(archive), Path(destination)
    if archive.stat().st_size != 457555624 or sha(archive) != '94f669be623c8e0c35ded051b166fbb347789f0a83a10f510b768463151d6d10':
        raise ValueError('Bank transport integrity mismatch')
    if destination.exists():
        raise FileExistsError('Use a new extraction directory')
    if shutil.disk_usage(destination.parent).free < 5*2**30:
        raise RuntimeError('Insufficient free disk')
    destination.mkdir()
    contract, seen = None, set()
    with tarfile.open(archive, 'r|xz') as stream:
        for member in stream:
            path = safe_name(member.name)
            if not member.isfile() or member.name in seen:
                raise ValueError('Non-regular or duplicate tar member')
            if contract is None:
                if member.name != 'bundle.json' or member.size != 100695:
                    raise ValueError('Pinned manifest must be first')
                raw = stream.extractfile(member).read()
                if hashlib.sha256(raw).hexdigest() != '388f7480a3fded5095ac5c4ff19b3e61618676c57ee8f400a8ea036074b1fd91':
                    raise ValueError('Manifest integrity mismatch')
                contract = json.loads(raw)
                if contract['version'] != VERSION or contract['domain'] != 'bank':
                    raise ValueError('Wrong bundle contract')
                atomic_json(destination/'bundle.json', contract)
            else:
                expected = contract['files'].get(member.name)
                if expected is None or expected['bytes'] != member.size:
                    raise ValueError('Unexpected member or size')
                target = destination.joinpath(*path.parts)
                target.parent.mkdir(parents=True, exist_ok=True)
                digest = hashlib.sha256()
                with stream.extractfile(member) as src, target.open('xb') as out:
                    while block := src.read(2**20):
                        digest.update(block)
                        out.write(block)
                if digest.hexdigest() != expected['sha256']:
                    raise ValueError('Payload integrity mismatch')
            seen.add(member.name)
    if contract is None or seen != {'bundle.json', *contract['files']}:
        raise ValueError('Incomplete bundle')
    return DatasetBundle(destination).validate_parity()


def categorical_bytes(codes, cardinalities):
    codes = np.asarray(codes)
    if codes.ndim != 2 or codes.shape[1] != len(cardinalities) or codes.dtype.kind not in 'iu':
        raise ValueError('Category shape/type mismatch')
    result = np.empty(codes.shape, dtype=object)
    for col, count in enumerate(cardinalities):
        if np.any(codes[:, col] < 0) or np.any(codes[:, col] >= count):
            raise ValueError('Category outside fitted codebook')
        lookup = np.asarray([str(i).encode('utf-8') for i in range(count)], dtype=object)
        result[:, col] = lookup[codes[:, col]]
    return result


def feature_names(bundle):
    names = bundle.pre.numerical_names
    result = names + ['missing::'+n for n in names] + bundle.pre.categorical_names
    if len(result) != len(set(result)):
        raise ValueError('Duplicate feature names')
    return result


def pool(bundle, split):
    if split not in ('fit', 'development'):
        raise ValueError('C4 selection may only read fit/development')
    from catboost import FeaturesData, Pool
    arrays = bundle.arrays(split)
    n = len(arrays['y'])
    width = bundle.contract['numerical_width_with_masks']
    numbers = np.empty((n, width), dtype=np.float32)
    cats = np.empty((n, len(bundle.pre.categorical_names)), dtype=object)
    for start in range(0, n, 65536):
        end = min(n, start+65536)
        num, code = bundle.pre.transform_encoded(arrays['x_num'][start:end], arrays['x_cat'][start:end])
        if num.shape[1] != width or not np.isfinite(num).all():
            raise ValueError('Numerical contract mismatch')
        numbers[start:end] = num
        cats[start:end] = categorical_bytes(code, bundle.pre.category_cardinalities)
    names = feature_names(bundle)
    data = FeaturesData(num_feature_data=numbers, cat_feature_data=cats,
                        num_feature_names=names[:width], cat_feature_names=names[width:])
    result = Pool(data, label=np.asarray(arrays['y']))
    del data, numbers, cats, arrays
    gc.collect()
    return result


def environment():
    gpu = subprocess.check_output(['nvidia-smi', '--query-gpu=name,driver_version', '--format=csv,noheader'], text=True).strip()
    return {'python':platform.python_version(), 'gpu':gpu,
            **{k:importlib.metadata.version(k) for k in ('catboost', 'numpy', 'scikit-learn')}}


def contract_for(bundle):
    if importlib.metadata.version('catboost') != '1.2.10':
        raise ValueError('Pinned CatBoost 1.2.10 is required')
    for split in ('fit', 'development'):
        for item in bundle.contract['splits'][split]['files'].values():
            path = bundle.root/split/item['file']
            if path.stat().st_size != item['bytes'] or sha(path) != item['sha256']:
                raise ValueError('Fit/development payload changed after extraction')
    return {'version':'fraud-catboost-c4-v1', 'domain':bundle.contract['domain'],
            'bundle_sha256':sha(bundle.root/'bundle.json'),
            'preprocessing_sha256':sha(bundle.root/'preprocessing.json'),
            'trainer_sha256':sha(__file__), 'environment':environment(), 'params':PARAMS,
            'runtime_sources':{n:sha(Path(__file__).parent/n) for n in ('tabular_preprocessing.py','colab_data_bundle.py')},
            'feature_names':feature_names(bundle),
            'split_rows':{s:bundle.contract['splits'][s]['rows'] for s in ('fit','development')},
            'selection':'development sklearn average_precision at every 25 trees plus last tree',
            'early_stopping_proxy':'native PRAUC; not identical to sklearn average_precision',
            'fit_scope':'all designated fit rows; no bootstrap subsampling',
            'gpu_training_bitwise_deterministic':False,
            'calibration_or_evaluation_used_for_selection':False,
            'drive_mounted':False, 'paid_services_used':False}


def freeze_contract(path, contract):
    path = Path(path)
    if path.exists():
        if json.loads(path.read_text(encoding='utf-8')) != contract:
            raise ValueError('Resume contract differs; do not reuse this candidate directory')
    else:
        atomic_json(path, contract)


def worker(root, out):
    from catboost import CatBoostClassifier
    from sklearn.metrics import average_precision_score, log_loss, roc_auc_score
    bundle = DatasetBundle(root)
    contract = contract_for(bundle)
    freeze_contract(out/'contract.json', contract)
    full = out/'full-model.cbm'
    model = CatBoostClassifier(**PARAMS)
    dev = None
    if not full.exists():
        print('BUILDING_FULL_FIT_POOL', contract['split_rows'], flush=True)
        fit = pool(bundle, 'fit')
        dev = pool(bundle, 'development')
        atomic_json(out/'phase.json', {'phase':'fitting', 'time':time.time(), 'snapshot_preexisting':(out/'snapshot.bin').exists()})
        model.set_params(train_dir=str(out/'native'))
        model.fit(fit, eval_set=dev, save_snapshot=True, snapshot_file=str(out/'snapshot.bin'), snapshot_interval=60, verbose=25)
        model.save_model(full)
        atomic_json(out/'fit-summary.json', {'tree_count':model.tree_count_, 'native_best_iteration':model.best_iteration_,
                                          'best_score':model.best_score_})
        del fit
        gc.collect()
    else:
        model.load_model(full)
    if dev is None:
        dev = pool(bundle, 'development')
    atomic_json(out/'phase.json', {'phase':'development_selection', 'time':time.time()})
    y = np.asarray(bundle.arrays('development')['y'])
    records, best_ap, best_count, best_p = [], -1., None, None
    # CatBoost's final staged item includes the remaining trees when not divisible by 25.
    for index, pred in enumerate(model.staged_predict_proba(dev, eval_period=25, thread_count=2), 1):
        count = min(index*25, model.tree_count_)
        p = np.asarray(pred[:, 1], dtype=np.float64)
        ap = float(average_precision_score(y, p))
        records.append({'trees':count, 'development_ap':ap})
        if ap > best_ap:
            best_ap, best_count, best_p = ap, count, p.copy()
    if best_count is None:
        raise ValueError('No model prefix evaluated')
    selected = model.copy()
    selected.shrink(best_count)
    selected.save_model(out/'selected-model.cbm')
    restored = CatBoostClassifier().load_model(out/'selected-model.cbm')
    restored_p = restored.predict_proba(dev, thread_count=2)[:, 1]
    difference = float(np.max(np.abs(restored_p-best_p)))
    if difference > 1e-12:
        raise ValueError('Selected model save/load prediction mismatch')
    np.savez_compressed(out/'development-predictions.npz', y=y, probability=best_p)
    shutil.copyfile(bundle.root/'bundle.json', out/'bundle.json')
    shutil.copyfile(bundle.root/'preprocessing.json', out/'preprocessing.json')
    metrics = {'ap':best_ap, 'roc_auc':float(roc_auc_score(y,best_p)), 'log_loss':float(log_loss(y,best_p))}
    atomic_json(out/'training-report.json', {'status':'completed_candidate', 'contract':contract,
                'full_tree_count':model.tree_count_, 'selected_tree_count':best_count,
                'development':metrics, 'prefix_scores':records,
                'save_load_max_probability_difference':difference,
                'development_rows':len(y), 'real_fraud_validation':False,
                'C4_complete':False, 'timestamp_utc':datetime.now(timezone.utc).isoformat()})
    print('C4_CANDIDATE_COMPLETED', json.dumps(metrics), 'trees',best_count, flush=True)


def archive_result(out):
    paths = [p for p in out.rglob('*') if p.is_file() and p.name != 'archive-manifest.json' and p.suffix != '.tmp']
    receipt = {'files':{str(p.relative_to(out)):{'bytes':p.stat().st_size,'sha256':sha(p)} for p in paths}}
    atomic_json(out/'archive-manifest.json', receipt)
    path = out.parent/(out.name+'-'+uuid.uuid4().hex[:8]+'.zip')
    with zipfile.ZipFile(path, 'x', zipfile.ZIP_DEFLATED, compresslevel=1) as z:
        for p in out.rglob('*'):
            if p.is_file() and p.suffix != '.tmp':
                z.write(p, p.relative_to(out))
    return {'path':str(path),'bytes':path.stat().st_size,'sha256':sha(path)}


def run(root, out, max_seconds):
    if max_seconds < 60 or max_seconds > 1200:
        raise ValueError('Execution budget must be 60..1200 seconds')
    out.mkdir(parents=True, exist_ok=True)
    contract = contract_for(DatasetBundle(root))
    freeze_contract(out/'contract.json', contract)
    source_root = out/'sources'
    source_root.mkdir(exist_ok=True)
    for name, expected in {'train_catboost_colab.py':contract['trainer_sha256'], **contract['runtime_sources']}.items():
        source = Path(__file__).parent/name
        if sha(source) != expected:
            raise ValueError('Source changed after contract validation')
        destination = source_root/name
        if destination.exists() and sha(destination) != expected:
            raise ValueError('Preserved source differs from resume contract')
        if not destination.exists():
            shutil.copyfile(source, destination)
    start = time.monotonic()
    log = out/('execution-'+uuid.uuid4().hex[:8]+'.log')
    with log.open('w',encoding='utf-8') as output:
        child = subprocess.Popen([sys.executable, '-u', str(Path(__file__).resolve()), 'worker', '--root',str(root),'--out',str(out)], stdout=output, stderr=subprocess.STDOUT)
        timed_out = False
        try:
            child.wait(timeout=max_seconds)
        except subprocess.TimeoutExpired:
            timed_out = True
            child.send_signal(signal.SIGINT)
            try:
                child.wait(timeout=30)
            except subprocess.TimeoutExpired:
                child.terminate()
                child.wait(timeout=30)
        finally:
            if child.poll() is None:
                child.terminate()
                child.wait()
    report = out/'training-report.json'
    status = 'completed_candidate' if child.returncode == 0 and report.exists() else ('paused_time_budget' if timed_out else 'failed')
    value = {'status':status, 'elapsed_seconds':time.monotonic()-start, 'child_exit_code':child.returncode,
             'snapshot_exists':(out/'snapshot.bin').exists(), 'report_exists':report.exists(),
             'log':log.name, 'C4_complete':False}
    atomic_json(out/'last-execution.json',value)
    value['archive'] = archive_result(out)
    print(json.dumps(value,indent=2),flush=True)
    return value


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('action', choices=['run','worker','extract-bank'])
    parser.add_argument('--root', type=Path, required=True)
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--max-seconds', type=int, default=1200)
    args = parser.parse_args()
    if args.action == 'extract-bank':
        print(json.dumps(extract_bank(args.root,args.out)))
    elif args.action == 'worker':
        worker(args.root,args.out)
    else:
        sys.exit(1 if run(args.root,args.out,args.max_seconds)['status'] == 'failed' else 0)
