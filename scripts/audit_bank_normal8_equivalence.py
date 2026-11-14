"""Small first-fold cached-input equivalence audit; no model fit or policy tuning."""
import json
import math
import sqlite3
import numpy as np
import experiment_bank_context_v3 as v3
import experiment_bank_normal_profile as profile


def segment(cache, prefix, start, end):
    first = np.load(cache / f'{prefix}_fit.npy', mmap_mode='r')
    if end <= len(first): return first[start:end]
    second = np.load(cache / f'{prefix}_tune.npy', mmap_mode='r')
    if start >= len(first): return second[start-len(first):end-len(first)]
    return np.concatenate((first[start:], second[:end-len(first)]))


def main():
    fold = v3.read(v3.old.PROTOCOL)['selection_folds'][0]
    con = sqlite3.connect(f'file:{v3.old.base.CACHE / "stage.sqlite"}?mode=ro', uri=True)
    a = con.execute('SELECT COUNT(*) FROM events WHERE event_date<?', (fold['development_start'],)).fetchone()[0]
    b = con.execute('SELECT COUNT(*) FROM events WHERE event_date<=?', (fold['development_end'],)).fetchone()[0]
    con.close()
    original = segment(v3.old.window.CACHE, 'x', a, b)
    extra = np.load(v3.CACHE / 'extra.npy', mmap_mode='r')[a:b]
    y = segment(v3.old.graph.CACHE, 'y', a, b)
    kinds = segment(v3.old.graph.CACHE, 'type', a, b)
    names = profile.profile.FEATURES + profile.profile.CONTEXT
    columns = [v3.FEATURE_NAMES.index(name) for name in names]
    x = np.column_stack([original[:,i] if i < 86 else extra[:,i-86] for i in columns])
    baseline = v3.read(profile.fine.report_path(fold))['signature']['base']['population']
    channel_column = names.index('channel_code')
    raw = x[:,channel_column].copy(); x[:,channel_column] = -1
    for code, value in enumerate(baseline['category_vocabulary_from_fit_only']['3']):
        x[raw == value,channel_column] = code
    rows, points = [], []
    for point in np.unique(x[(y == 1) & (kinds == b'7.0')],axis=0):
        equal = np.all(x == point,axis=1)
        positives = int((equal & (y == 1) & (kinds == b'7.0')).sum())
        negatives = int((equal & (y == 0)).sum())
        rows.append({'type7_positives': positives, 'same_input_normals': negatives,
                     'all_same_input_positives': int((equal & (y == 1)).sum())})
        points.append((positives, negatives))
    total = sum(p for p,_ in points); needed = math.ceil(total / 2)
    costs = [0] + [math.inf] * total
    for positives, negatives in points:
        previous = costs.copy()
        for count in range(total+1-positives):
            costs[count+positives] = min(costs[count+positives], previous[count]+negatives)
    minimum_fp = min(costs[needed:]) if total else None
    report = {'stage': 'normal8_type7_equivalence_audit_completed', 'fold': fold,
              'rows': len(y), 'type7_positives': total, 'unique_type7_inputs_with_context': len(rows),
              'groups': rows, 'minimum_fp_to_detect_half_type7_using_only_this_representation': minimum_fp,
              'input_target_sha256': v3.array_digest(x,y,kinds),
              'scope': 'Cached eight features plus context equivalence. Not original-source revalidation or a bound on the 114-feature supervised/gated model.',
              'runtime_model_changed': False}
    v3.old.write_json(v3.ROOT / 'reports' / 'bank_normal8_equivalence.json',report)
    print(json.dumps(report),flush=True)


if __name__ == '__main__': main()
