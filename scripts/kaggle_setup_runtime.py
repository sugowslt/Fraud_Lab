"""Kaggle synthetic preflight only. No dataset upload, model service or paid API."""
import hashlib
import importlib.metadata
import json
import os
from pathlib import Path
import platform
import subprocess
import sys
import time
import uuid
import zipfile

os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG', ':4096:8')
PINS = {'tabm': '0.0.3', 'rtdl-num-embeddings': '0.0.12', 'catboost': '1.2.10'}


def dependencies():
    needed = []
    for name, wanted in PINS.items():
        try:
            installed = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            installed = None
        if installed != wanted:
            needed.append(name+'=='+wanted)
    if needed:
        subprocess.run([sys.executable, '-m', 'pip', 'install', '--disable-pip-version-check', *needed], check=True)
    return {name: importlib.metadata.version(name) for name in PINS}


def run(output_root='/kaggle/working/fraud-lab'):
    if not Path('/kaggle/working').is_dir():
        raise RuntimeError('Run only in a Kaggle notebook')
    import torch
    if not torch.cuda.is_available() or torch.cuda.get_device_name(0) != 'Tesla T4':
        raise RuntimeError('Free T4 GPU required; no automatic fallback or paid resources')
    for name, version in PINS.items():
        if importlib.metadata.version(name) != version:
            raise RuntimeError('Run dependency preparation first')
    import numpy as np
    from smoke_tabm_goal_colab import run as next_update
    from smoke_tabm_goal_loop import run as whole_loop
    from catboost import CatBoostClassifier
    parent = Path(output_root);parent.mkdir(parents=True, exist_ok=True)
    output = parent/('setup-'+time.strftime('%Y%m%dT%H%M%SZ', time.gmtime())+'-'+uuid.uuid4().hex[:8]);output.mkdir()
    env = {'python': platform.python_version(), 'packages': {name: importlib.metadata.version(name) for name in ('torch', 'numpy', 'scikit-learn', *PINS)},
           'cuda': str(torch.version.cuda), 'gpus': [{'index': i, 'name': torch.cuda.get_device_name(i),
                'memory_bytes': torch.cuda.get_device_properties(i).total_memory} for i in range(torch.cuda.device_count())],
           'cpu_count': os.cpu_count(), 'run_type': os.environ.get('KAGGLE_KERNEL_RUN_TYPE'),
           'parallel_GPU_training_enabled': False}
    (output/'environment.json').write_text(json.dumps(env, indent=2)+'\n')
    updates = next_update();loops = whole_loop(output/'full-loop')
    # Independent tree-model GPU save/load smoke uses generated values only.
    gen = np.random.default_rng(83);x = gen.normal(size=(128, 4));y = (x[:, 0]+x[:, 1] > 0).astype(int)
    model = CatBoostClassifier(iterations=12, depth=3, random_seed=83, task_type='GPU', devices='0',
                               thread_count=2, gpu_ram_part=.3, verbose=False, allow_writing_files=False).fit(x, y)
    p = model.predict_proba(x)[:, 1];path = output/'synthetic-catboost.cbm';model.save_model(path)
    q = CatBoostClassifier().load_model(path).predict_proba(x, thread_count=2)[:, 1]
    np.testing.assert_array_equal(p, q)
    report = {'status': 'passed', 'environment': env, 'TabM_next_update': updates,
              'TabM_whole_loop': loops, 'CatBoost': {'save_load_max_abs_difference': float(np.max(np.abs(p-q)))},
              'synthetic_only': True, 'financial_data_loaded': False, 'financial_model_fits': 0,
              'cloud_billing_configured': False, 'external_paid_APIs_called': False, 'deployment_ready': False}
    (output/'kaggle-preflight.json').write_text(json.dumps(report, indent=2)+'\n')
    paths = [p for p in output.rglob('*') if p.is_file()]
    digest = lambda p: hashlib.sha256(p.read_bytes()).hexdigest()
    (output/'archive-manifest.json').write_text(json.dumps({'files': {str(p.relative_to(output)): {'bytes': p.stat().st_size,'sha256': digest(p)} for p in paths}}, indent=2)+'\n')
    archive = output.with_suffix('.zip')
    with zipfile.ZipFile(archive, 'x', zipfile.ZIP_DEFLATED, compresslevel=1) as z:
        for p in paths+[output/'archive-manifest.json']:
            z.write(p, p.relative_to(output))
    receipt = {'file': str(archive), 'bytes': archive.stat().st_size, 'sha256': digest(archive), 'financial_model_fits': 0}
    print('KAGGLE_PREFLIGHT_DOWNLOAD', json.dumps(receipt), flush=True)
    return receipt
