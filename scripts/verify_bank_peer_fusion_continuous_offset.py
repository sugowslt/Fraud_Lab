"""Reconstruct every input and prefix from frozen source; no training or adoption."""
import json
import numpy as np
from scipy.special import expit
from threadpoolctl import threadpool_limits
import experiment_bank_peer_fusion_continuous_offset as candidate
import verify_bank_peer_fusion_relative_amount as independent

bound, ROOT = candidate.bound, candidate.ROOT
OUTPUT = ROOT / 'reports/bank_peer_fusion_continuous_offset128_2022Q1_verification.json'


def run():
    if bound.stopped():
        raise InterruptedError('STOP before independent verification')
    record = bound.read(candidate.REPORT)
    candidate.verify_completed(record)
    loaded = candidate.load()
    if candidate.signature(loaded['source']) != record['signature']:
        raise ValueError('Independent original source reconstruction differs')
    _, nf, af, yf, tf, nd, ad, yd, td, _, _, _ = loaded['data']
    matrices = []
    for n, a, amount, raw, y, w, trained in (
        (nf, af, loaded['amounts'][0], loaded['raw_fit'], yf, loaded['weights'], loaded['train']),
        (nd, ad, loaded['amounts'][1], loaded['raw_dev'], None, None, loaded['dev'])):
        matrix, unknown, proof = independent.matrix(n, a, amount, loaded['processor'], loaded['selection'],
            loaded['scales'], raw, loaded['b'], labels=y, weights=w)
        if (not np.array_equal(matrix.get_data().toarray(), trained.get_data().toarray())
                or not np.array_equal(matrix.get_base_margin(), trained.get_base_margin())
                or not np.array_equal(matrix.get_label(), trained.get_label())
                or not np.array_equal(matrix.get_weight(), trained.get_weight())):
            raise ValueError('Independent full128 input/label/weight/base reconstruction differs')
        matrices.append(matrix)
    model = candidate.restore(candidate.ARTIFACT, bound.digest(candidate.ARTIFACT), record['signature'], loaded, 800)
    proof50 = candidate.first50_equal(model, loaded)
    if proof50 != record['original_first50']:
        raise ValueError('Original50 full population proof differs')
    for name, matrix, raw, y, kinds in (
        ('past', matrices[0], loaded['raw_fit'], yf, tf),
        ('development', matrices[1], loaded['raw_dev'], yd, td)):
        scores, delta, numeric, proof = candidate.adapter.compose(model, matrix, raw, loaded['b'],
            loaded['plan']['parameters'], stop=bound.stopped)
        if (not np.array_equal(scores, np.load(candidate.CACHE/(name+'.npy'), allow_pickle=False))
                or not np.array_equal(delta, np.load(candidate.CACHE/(name+'-correction.npy'), allow_pickle=False))
                or numeric != record['native_numeric'][name] or proof != record['tree_bound']):
            raise ValueError('Entire serialized score/correction/numeric proof differs')
        zero = candidate.zero_matrix(matrix)
        for count in loaded['plan']['diagnostic_prefixes']:
            if bound.stopped():
                raise InterruptedError('STOP during prefix verification')
            correction = np.zeros(len(raw)) if count == 0 else model.predict(zero, output_margin=True, iteration_range=(0,count)).astype(np.float64)
            values = expit(raw.astype(np.float64) + loaded['b'] + correction)
            if (not np.array_equal(values, np.load(candidate.CACHE/f'prefix-{count}-{name}.npy', allow_pickle=False))
                    or candidate.metrics(y, kinds, values, loaded['plan']['targets']) != record['prefix_metrics'][str(count)][name]):
                raise ValueError('Every saved prefix/metric/tie differs')
    comparisons = {name: candidate.metrics(yd, td, values, loaded['plan']['targets'])
                   for name, values in candidate.controls(loaded).items()}
    if comparisons != record['comparisons']:
        raise ValueError('Five unchanged comparisons differ')
    positive_indices, paths = candidate.adapter.positive_paths(model, matrices[1], yd)
    with np.load(candidate.CACHE/'all-positive-paths.npz', allow_pickle=False) as stored:
        with np.load(candidate.old.support.residual.SOURCE_IDS, allow_pickle=False) as ids:
            if (not np.array_equal(stored['indices'], positive_indices) or not np.array_equal(stored['leaf_ids'], paths)
                    or not np.array_equal(stored['source_rowids'], ids['development_rowids'][positive_indices])
                    or not np.array_equal(stored['kinds'], td[positive_indices])):
                raise ValueError('Every positive raw rowid/type/native/manual path differs')
    exchanges = {name: candidate.alert_exchanges(yd, td, values,
        np.load(candidate.SCORES, allow_pickle=False), comparisons[name]['policy'], record['diagnostic']['policy'])
        for name,values in candidate.controls(loaded).items()}
    if exchanges != record['alert_exchanges']:
        raise ValueError('All control alert exchanges differ')
    result = {'record_sha256': bound.digest(candidate.REPORT), 'execution_sha256': bound.digest(candidate.protocol.OUTPUT),
        'verifier_sha256': bound.digest(__file__), 'past_rows': len(yf), 'development_rows': len(yd),
        'independent_full_input_reconstruction_exact': True, 'all_saved_scores_and_prefixes_exact': True,
        'all_numeric_row_bounds_passed': True, 'original_first50_exact': True, 'five_comparisons_exact': True,
        'all_positive_paths_verified': int(paths.size), 'all_alert_exchanges_exact': True,
        'new_models_fit': 0, 'independent_fraud_validation': False, 'operational_release_ready': False}
    if OUTPUT.exists() and bound.read(OUTPUT) != result:
        raise ValueError('Preserve previous independent verification')
    if not OUTPUT.exists():
        bound.write(OUTPUT, result)
    print(json.dumps(result))


if __name__ == '__main__':
    with threadpool_limits(limits=8):
        run()
