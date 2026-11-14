"""FP32 versus frozen FP16 inference; same weights/rows, no optimizer or fitting."""
from __future__ import annotations
import argparse
import gc
import json
from pathlib import Path
import time
import zipfile
import numpy as np
from colab_data_bundle import DatasetBundle, sha
from calibrate_c5_colab import select_threshold, PROTOCOL


def run(root, prior, output):
    from train_tabm_colab import FraudTabM, load_snapshot, environment, atomic_json
    import torch
    root, prior, output = map(Path, (root, prior, output))
    if output.exists():
        raise FileExistsError('Use a new numerical audit output')
    output.mkdir(parents=True)
    torch.set_num_threads(2);torch.use_deterministic_algorithms(True);torch.backends.cuda.matmul.allow_tf32=False
    results = {}
    for domain, epoch in [('card', 14), ('bank', 27)]:
        bundle = DatasetBundle(root/domain)
        if any((bundle.root/s).exists() for s in ('fit', 'development', 'evaluation')):
            raise ValueError('Calibration-only inputs required')
        cp = prior/(domain+'-checkpoint')
        contract = json.loads((cp/'training-report.json').read_text())['contract']
        if environment() != contract['environment'] or sha(bundle.root/'bundle.json') != contract['bundle_sha256'] or sha(bundle.root/'preprocessing.json') != contract['preprocessing_sha256']:
            raise ValueError('Environment/input contract changed')
        for name, key in [('train_tabm_colab.py', 'trainer_sha256'), ('tabm_training_state.py', 'sampler_sha256')]:
            if sha(Path(__file__).parent/name) != contract[key]:
                raise ValueError('Frozen model source changed')
        saved = load_snapshot(cp, contract)
        if saved['progress']['best_epoch'] != epoch:
            raise ValueError('Wrong best weights')
        model = FraudTabM(saved['model_spec']).cuda();model.load_state_dict(saved['best_model']);model.eval();del saved
        a = bundle.arrays('calibration')
        for item in bundle.contract['splits']['calibration']['files'].values():
            if sha(bundle.root/'calibration'/item['file']) != item['sha256']:
                raise ValueError('Calibration rows changed')
        previous = np.load(prior/(domain+'-calibration-predictions.npz'), allow_pickle=False)
        for key in ('y', 'subtype', 'tick'):
            np.testing.assert_array_equal(previous[key], a[key])
        n = len(a['y']);fp32 = np.empty(n, np.float32);fp16 = np.empty(n, np.float32)
        start = time.monotonic()
        with torch.inference_mode():
            for offset in range(0, n, contract['config']['batch_size']):
                if time.monotonic()-start > 600:
                    raise TimeoutError('Numerical audit budget exhausted')
                end = min(n, offset+contract['config']['batch_size'])
                num, cat = bundle.pre.transform_encoded(a['x_num'][offset:end], a['x_cat'][offset:end])
                x, c = [torch.from_numpy(np.ascontiguousarray(v)).pin_memory().to('cuda', non_blocking=True) for v in (num, cat)]
                for enabled, target in [(True, fp16), (False, fp32)]:
                    with torch.autocast('cuda', dtype=torch.float16, enabled=enabled):
                        target[offset:end] = model(x, c).float().softmax(-1).mean(1)[:, 1].cpu().numpy()
        np.testing.assert_array_equal(fp16, previous['tabm'])
        scores = {'fp16': fp16, 'fp32': fp32,
                  'fp32_mix': {'card': .6, 'bank': .7}[domain]*fp32.astype(np.float64)+(1-{'card': .6, 'bank': .7}[domain])*previous['catboost']}
        result = {'same_weights': True, 'fp16_reproduction_exact': True, 'new_fits': 0,
                  'environment': environment(), 'best_epoch': epoch, 'rows': n,
                  'seconds_both_passes_not_serving_benchmark': time.monotonic()-start,
                  'max_abs_probability_delta': float(np.max(np.abs(fp32-fp16))),
                  'mean_abs_probability_delta': float(np.mean(np.abs(fp32-fp16))),
                  'probability_changed_rows': int(np.sum(fp32 != fp16)),
                  'candidates': {key: select_threshold(a['y'], p, a['subtype'], domain) for key, p in scores.items()}}
        results[domain] = result
        np.savez_compressed(output/(domain+'-numerical-predictions.npz'), y=a['y'], subtype=a['subtype'], tick=a['tick'], fp16=fp16, fp32=fp32, catboost=previous['catboost'])
        atomic_json(output/(domain+'-numerical-audit.json'), result)
        print('NUMERICAL_AUDIT_DOMAIN', domain, json.dumps(result), flush=True)
        del model, a, previous, fp16, fp32, x, c;gc.collect();torch.cuda.empty_cache()
    atomic_json(output/'numerical-audit.json', {'domains': results, 'new_fits': 0, 'evaluation_used': False,
                'independent_validation': False, 'calibration_diagnostic_only': True, 'protocol': PROTOCOL})
    (output/'audit_c5_fp32_colab.py').write_bytes(Path(__file__).read_bytes())
    paths = list(output.iterdir())
    atomic_json(output/'archive-manifest.json', {'files': {p.name: {'sha256': sha(p), 'bytes': p.stat().st_size} for p in paths}})
    archive = output.with_suffix('.zip')
    with zipfile.ZipFile(archive, 'x', zipfile.ZIP_DEFLATED, compresslevel=1) as z:
        for p in paths+[output/'archive-manifest.json']:
            z.write(p, p.name)
    print('NUMERICAL_AUDIT_DOWNLOAD', json.dumps({'path': str(archive), 'bytes': archive.stat().st_size, 'sha256': sha(archive)}), flush=True)


if __name__ == '__main__':
    p = argparse.ArgumentParser();p.add_argument('--inputs', required=True);p.add_argument('--prior', required=True);p.add_argument('--output', required=True)
    a = p.parse_args();run(a.inputs, a.prior, a.output)
