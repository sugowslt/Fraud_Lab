"""Independent local PR scan and row/source integrity of the numerical audit."""
import hashlib
import io
import json
from pathlib import Path
import zipfile
import numpy as np
from sklearn.metrics import average_precision_score, precision_recall_curve, confusion_matrix
from colab_data_bundle import safe_name, sha

ROOT = Path(__file__).resolve().parents[1]


def verify(path, output):
    path, output = Path(path), Path(output)
    digest = '6baf8ad83eee3bc59a91ad70048063a657abe8676589977de6c47e0abcad56a6'
    if sha(path) != digest or output.exists():
        raise ValueError('Archive identity differs or output exists')
    result = {'archive_sha256': digest, 'domains': {}, 'evaluation_used': False, 'new_fits': 0}
    with zipfile.ZipFile(path) as z:
        manifest = json.loads(z.read('archive-manifest.json'))['files']
        if set(z.namelist()) != {*manifest, 'archive-manifest.json'} or len(z.namelist()) != len(set(z.namelist())) or sum(x.file_size for x in z.infolist()) > 64*2**20:
            raise ValueError('Unexpected archive members')
        for name, item in manifest.items():
            safe_name(name)
            data = z.read(name)
            if len(data) != item['bytes'] or hashlib.sha256(data).hexdigest() != item['sha256']:
                raise ValueError('Archive member differs')
        if z.read('audit_c5_fp32_colab.py') != (ROOT/'scripts/audit_c5_fp32_colab.py').read_bytes():
            raise ValueError('Executed source differs')
        report = json.loads(z.read('numerical-audit.json'))
        policy = json.loads((ROOT/'data/work-state/colab-c5-20261016/C5-policy-frozen.json').read_text())
        if report['protocol'] != policy or report['new_fits'] or report['evaluation_used'] or report['independent_validation']:
            raise ValueError('Scope/policy differs')
        prior = ROOT/'data/work-state/colab-c5-20261016/downloads/calibration-9d39681209a6411f'
        for domain, record in report['domains'].items():
            with np.load(io.BytesIO(z.read(domain+'-numerical-predictions.npz')), allow_pickle=False) as a, np.load(prior/(domain+'-calibration-predictions.npz'), allow_pickle=False) as b:
                for key in ('y', 'subtype', 'tick', 'catboost'):
                    np.testing.assert_array_equal(a[key], b[key])
                np.testing.assert_array_equal(a['fp16'], b['tabm'])
                delta = np.abs(a['fp32']-a['fp16'])
                assert float(delta.max()) == record['max_abs_probability_delta']
                # NumPy 2.1.3 (Colab) vs 2.5.3 (Windows) float32 reductions can differ
                # by two ULPs. Keep array/hash equality exact; bound only this aggregate.
                mean64 = float(delta.mean(dtype=np.float64))
                remote_mean = record['mean_abs_probability_delta']
                assert abs(mean64-remote_mean) <= 4*abs(float(np.spacing(np.float32(remote_mean))))
                assert int((delta != 0).sum()) == record['probability_changed_rows']
                checks = {}
                for model, recorded in record['candidates'].items():
                    w = {'card': .6, 'bank': .7}[domain]
                    p = w*a['fp32'].astype(np.float64)+(1-w)*a['catboost'] if model == 'fp32_mix' else a[model]
                    y, types = a['y'], a['subtype']
                    assert abs(average_precision_score(y, p)-recorded['ap']) < 1e-12
                    prec, rec, thresholds = precision_recall_curve(y, p)
                    counts = len(y)-np.searchsorted(np.sort(p), thresholds, side='left')
                    basic = prec[:-1] >= .9
                    cap = policy['max_alert_rate'][domain]
                    if cap is not None:
                        basic &= counts/len(y) <= cap
                    strict = basic & (rec[:-1] >= .8)
                    for t in np.unique(types[y == 1]):
                        s = np.sort(p[(y == 1) & (types == t)])
                        strict &= (len(s)-np.searchsorted(s, thresholds, side='left'))/len(s) >= .5
                    assert len(thresholds) == recorded['unique_thresholds_checked']
                    assert int(strict.sum()) == recorded['strict_feasible_thresholds']
                    for key, mask in [('strict', strict), ('diagnostic_precision_constrained', basic)]:
                        chosen = recorded[key]
                        assert (chosen is not None) == bool(mask.any())
                        if chosen is None:
                            continue
                        i = max(np.flatnonzero(mask), key=lambda j: (rec[j], prec[j], -counts[j]))
                        assert float(thresholds[i]) == chosen['threshold']
                        tn, fp, fn, tp = map(int, confusion_matrix(y, p >= chosen['threshold'], labels=[0, 1]).ravel())
                        assert all(chosen[k] == v for k, v in dict(tn=tn, fp=fp, fn=fn, tp=tp).items())
                    checks[model] = {'thresholds_checked': len(thresholds), 'strict_feasible': bool(strict.any()), 'ap': recorded['ap']}
                result['domains'][domain] = {'candidates': checks,
                    'mean_probability_delta_local_float64': mean64,
                    'remote_float32_mean': remote_mean,
                    'mean_aggregation_absolute_difference': abs(mean64-remote_mean),
                    'aggregate_tolerance': 'four float32 ULPs; prediction arrays/hashes remain exact'}
        output.mkdir(parents=True)
        for name in z.namelist():
            safe_name(name);(output/name).write_bytes(z.read(name))
    result['status'] = 'passed_independent_PR_scan_and_exact_fp16_parity'
    (output/'local-verification.json').write_text(json.dumps(result, indent=2)+'\n')
    return result


if __name__ == '__main__':
    import argparse
    p = argparse.ArgumentParser();p.add_argument('--archive', required=True);p.add_argument('--output', required=True)
    a = p.parse_args();print(json.dumps(verify(a.archive, a.output), indent=2))
