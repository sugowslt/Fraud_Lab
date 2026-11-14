"""One all-past128/800 candidate; same one-round updates as original128/50."""
import json
import time
import numpy as np
from scipy.special import expit
from sklearn.metrics import average_precision_score
from threadpoolctl import threadpool_limits
import xgboost as xgb
import bank_peer_fusion_continuous_offset_protocol as protocol
import bank_peer_fusion_continuous_offset_adapter as adapter
import experiment_bank_peer_fusion_relative_amount as old
from verify_bank_peer_fusion_calibrated_audit import direct_goal

bound, ROOT = protocol.bound, protocol.ROOT
REPORT = ROOT / 'reports/bank_peer_fusion_continuous_offset128_2022Q1.json'
FOLDER = ROOT / 'models/bank_window_candidates/peer-fusion/continuous-offset128-800/2022Q1'
CHECKPOINT, ARTIFACT = FOLDER / 'checkpoint.ubj', FOLDER / 'model.ubj'
CACHE = ROOT / 'data/.bank-peer-fusion-cache/continuous-offset128-800'
SCORES = CACHE / 'development.npy'


def signature(source):
    return {'execution_protocol_sha256': bound.digest(protocol.OUTPUT), 'source_signature': source,
            'code_sha256': {name: bound.digest(ROOT / name) for name in protocol.CODE},
            'xgboost_version': xgb.__version__}


def load():
    plan = protocol.specification()
    data = old.source.load_data()
    _, nf, af, yf, tf, nd, ad, yd, td, controls, source, processor = data
    previous = bound.read(old.REPORT)
    if old.signature(source) != previous['signature']:
        raise ValueError('Original128 source signature changed')
    old.verify_parts(previous)
    saved = old.source.load_processor(ROOT / previous['processor_path'], previous['processor_sha256'])
    if not old.baseline.context.same_preprocessor(saved, processor):
        raise ValueError('Frozen past-only processor differs')
    scales = old.adapter.load_scale(ROOT / previous['amount_scale_path'], previous['amount_scale_sha256'])
    selection = bound.read(ROOT / previous['selection_path'])
    amounts = old.load_amounts()
    raw_fit, raw_dev = nf[:, 0].astype(np.float32), nd[:, 0].astype(np.float32)
    weights = old.baseline.linear.past_weights(yf, tf).astype(np.float32)
    b = previous['scalar_b']
    matrices, proofs = [], []
    for n, a, amount, raw, y, w in ((nf, af, amounts[0], raw_fit, yf, weights),
                                  (nd, ad, amounts[1], raw_dev, None, None)):
        matrix, unknown, proof = old.adapter.prepare(n, a, amount, saved, selection, scales,
            processor_sha=previous['processor_sha256'], scale_sha=previous['amount_scale_sha256'],
            raw_margin=raw, b=b, labels=y, weights=w)
        matrices.append(matrix); proofs.append(proof)
    for proof, recorded in zip(proofs, (previous['matrix_signature'], previous['development_matrix_signature']), strict=True):
        if any(proof[key] != recorded[key] for key in proof):
            raise ValueError('All encoded128 values differ from original50')
    if (bound.digest(LEARNING := protocol.LEARNING) != plan['learning_sha256']
            or len(yf) != 307971 or int(yf.sum()) != 609 or len(yd) != 385429 or int(yd.sum()) != 1034
            or bound.read(LEARNING)['frozen_scalar_b'] != b
            or old.v3.array_digest(matrices[0].get_weight()) != previous['matrix_signature']['native_weights_sha256']
            or not np.array_equal(matrices[0].get_label(), yf.astype(np.float32))):
        raise ValueError('Original full population/scalar/labels/weights required')
    return {'plan': plan, 'source': source, 'previous': previous, 'data': data,
            'amounts': amounts, 'processor': saved, 'scales': scales, 'selection': selection,
            'train': matrices[0], 'dev': matrices[1], 'input_proofs': proofs,
            'yf': yf, 'tf': tf, 'yd': yd, 'td': td, 'raw_fit': raw_fit, 'raw_dev': raw_dev,
            'weights': weights, 'b': b, 'controls': controls}


def zero_matrix(matrix):
    return xgb.DMatrix(matrix.get_data(), base_margin=np.zeros(matrix.num_row(), dtype=np.float32),
                       feature_names=matrix.feature_names, feature_types=matrix.feature_types, nthread=8)


def metrics(y, kinds, scores, targets):
    result = old.baseline.experiment.peer.history.diagnostic(y, kinds, scores, targets)
    checked, eligible = direct_goal(y, kinds, scores, targets)
    return {'diagnostic': result['diagnostic'], 'policy': result['policy'], 'average_precision': result['ap'],
            'distinct_thresholds_checked': checked, 'all_four_goal_eligible_thresholds': eligible}


def controls(loaded):
    paths = {'calibrated123_50': old.calibrated.SCORES,
             'context122_50': old.original.SCORES, 'relative128_50': old.SCORES}
    standalone = bound.read(ROOT / 'reports/bank_peer_fusion_standalone129_2022Q1.json')
    paths['standalone129_800'] = ROOT / standalone['score_path']
    result = {'history142': loaded['controls']['history142']}
    result.update({name: np.load(path, allow_pickle=False) for name, path in paths.items()})
    if len(result) != 5 or any(value.shape != loaded['yd'].shape for value in result.values()):
        raise ValueError('Five aligned unchanged controls required')
    return result


def alert_exchanges(y, kinds, before, after, old_policy, new_policy):
    old_flags = before >= old_policy['threshold'] if old_policy['feasible'] else np.zeros(len(y), dtype=bool)
    new_flags = after >= new_policy['threshold'] if new_policy['feasible'] else np.zeros(len(y), dtype=bool)
    lost, gained = old_flags & ~new_flags, ~old_flags & new_flags
    return {'positive_lost': int((lost & (y==1)).sum()), 'positive_gained': int((gained & (y==1)).sum()),
            'normal_removed': int((lost & (y==0)).sum()), 'normal_added': int((gained & (y==0)).sum()),
            'by_type': {kind.decode(): {'lost': int((lost & (y==1) & (kinds==kind)).sum()),
                'gained': int((gained & (y==1) & (kinds==kind)).sum())} for kind in np.unique(kinds[y==1])}}


def attrs(sig):
    return {'continuous_offset_version': '1', 'continuous_offset_signature': old.source.fingerprint(sig),
            'continuous_offset_execution': bound.digest(protocol.OUTPUT)}


def restore(path, sha, sig, loaded, rounds):
    if bound.digest(path) != sha:
        raise ValueError('New checkpoint checksum changed')
    model = xgb.Booster(model_file=path)
    if any(model.attr(key) != value for key, value in attrs(sig).items()):
        raise ValueError('New model/source binding changed')
    model.set_param(dict(loaded['plan']['parameters']))
    adapter.validate_model(model, loaded['plan']['tree_feature_names'], rounds, loaded['plan']['parameters'])
    return model


def first50_equal(model, loaded):
    reference = xgb.Booster(model_file=ROOT / loaded['previous']['artifact_path'])
    prefix = model[:50]
    if prefix.get_dump(dump_format='json') != reference.get_dump(dump_format='json'):
        raise ValueError('First50 trees differ; preserve candidate and investigate')
    for matrix in (loaded['train'], loaded['dev']):
        zero = zero_matrix(matrix)
        if not np.array_equal(prefix.predict(zero, output_margin=True), reference.predict(zero, output_margin=True)):
            raise ValueError('All original50 correction outputs differ')
    return {'trees_exact': True, 'past_rows_exact': len(loaded['yf']),
            'development_rows_exact': len(loaded['yd'])}


def verify_completed(record):
    protocol.specification()
    if record['signature']['execution_protocol_sha256'] != bound.digest(protocol.OUTPUT):
        raise ValueError('Completed model execution binding changed')
    for name, sha in record['artifact_sha256'].items():
        if bound.digest(ROOT / name) != sha:
            raise ValueError('Completed output changed: ' + name)
    if record['completed_rounds'] != 800 or record['eligible_past_row_uses'] != 307971*800:
        raise ValueError('Complete full-past800 coverage required')


def run():
    if bound.stopped():
        raise InterruptedError('STOP before candidate action')
    if REPORT.exists() and bound.read(REPORT)['stage'] == 'completed_continuous_offset_first_fold':
        verify_completed(bound.read(REPORT))
        print(json.dumps({'completed_candidate_not_repeated': True, 'new_models_fit_this_call': 0})); return
    start = time.monotonic()
    loaded = load()
    plan, sig = loaded['plan'], signature(loaded['source'])
    record = bound.read(REPORT) if REPORT.exists() else {
        'stage': 'prepared_continuous_offset', 'signature': sig, 'completed_rounds': 0,
        'fit_rows': 307971, 'fit_positives': 609, 'fit_sample_rate': 1., 'round_loss': [],
        'actual_new_candidate_fits': 0, 'new_base_normal_scalar_scaler_fits': 0,
        'input_proofs': loaded['input_proofs'], 'parameters': plan['parameters'], 'scalar_b': loaded['b'],
        'runtime_model_changed': False, 'independent_fraud_validation': False, 'operational_release_ready': False}
    if record['signature'] != sig or record['input_proofs'] != loaded['input_proofs']:
        raise ValueError('Checkpoint source or full inputs changed')
    completed = record['completed_rounds']
    if len(record['round_loss']) != completed:
        raise ValueError('Round loss coverage differs')
    if completed:
        model = restore(ROOT / record['checkpoint_path'], record['checkpoint_sha256'], sig, loaded, completed)
    else:
        if any(path.exists() for path in (CHECKPOINT, ARTIFACT, FOLDER/'checkpoint-even.ubj', FOLDER/'checkpoint-odd.ubj')):
            raise ValueError('Unrecorded candidate model exists; preserve for review')
        model = None
    FOLDER.mkdir(parents=True, exist_ok=True); CACHE.mkdir(parents=True, exist_ok=True)
    if completed >= 50 and 'original_first50' not in record:
        record['original_first50'] = first50_equal(model, loaded)
    bound.write(REPORT, record)
    if bound.stopped():
        return
    record['actual_new_candidate_fits'] = 1
    bound.write(REPORT, record)
    def checkpoint(model, count, loss):
        proof, _ = adapter.validate_model(model, plan['tree_feature_names'], count, plan['parameters'])
        model.set_attr(**attrs(sig))
        # Write the other slot first; atomic JSON commit keeps the last durable slot resumable.
        slot = FOLDER / ('checkpoint-even.ubj' if count % 2 == 0 else 'checkpoint-odd.ubj')
        old.source.save_model(model, slot)
        record['round_loss'].append(loss)
        record.update(stage='checkpointed_continuous_offset', completed_rounds=count,
                      checkpoint_path=slot.relative_to(ROOT).as_posix(),
                      checkpoint_sha256=bound.digest(slot), eligible_past_row_uses=count*307971,
                      tree_bound=proof)
        bound.write(REPORT, record)
        if count == 50:
            record['original_first50'] = first50_equal(model, loaded)
            bound.write(REPORT, record)
        if count == 1 or count % 50 == 0:
            print(json.dumps({'round': count, 'past_weighted_logloss': loss, 'leaves': proof['leaves']}), flush=True)
    model, completed = adapter.fit_rounds(model, loaded['train'], plan['parameters'], completed, 800,
                                          checkpoint, bound.stopped)
    if completed != 800 or bound.stopped():
        return
    if 'original_first50' not in record:
        record['original_first50'] = first50_equal(model, loaded)
    dev_scores, dev_delta, dev_numeric, proof = adapter.compose(model, loaded['dev'], loaded['raw_dev'], loaded['b'], plan['parameters'], stop=bound.stopped)
    fit_scores, fit_delta, fit_numeric, _ = adapter.compose(model, loaded['train'], loaded['raw_fit'], loaded['b'], plan['parameters'], stop=bound.stopped)
    old.source.save_model(model, ARTIFACT)
    artifact_hashes = {}
    for path, values in ((SCORES, dev_scores), (CACHE/'past.npy', fit_scores),
                         (CACHE/'development-correction.npy', dev_delta), (CACHE/'past-correction.npy', fit_delta)):
        old.v3.old.save_scores(path, values)
        artifact_hashes[path.relative_to(ROOT).as_posix()] = bound.digest(path)
    for path in (ROOT / record['checkpoint_path'], ARTIFACT):
        artifact_hashes[path.relative_to(ROOT).as_posix()] = bound.digest(path)
    restored = restore(ARTIFACT, bound.digest(ARTIFACT), sig, loaded, 800)
    if not np.array_equal(restored.predict(zero_matrix(loaded['dev']), output_margin=True), dev_delta.astype(np.float32)):
        raise ValueError('Serialized native full correction differs')
    positive_indices, positive_leaf_ids = adapter.positive_paths(model, loaded['dev'], loaded['yd'])
    with np.load(old.support.residual.SOURCE_IDS, allow_pickle=False) as ids:
        positive_source_ids = ids['development_rowids'][positive_indices]
    positive_path = CACHE / 'all-positive-paths.npz'
    temporary = positive_path.with_suffix('.tmp.npz')
    np.savez_compressed(temporary, indices=positive_indices, source_rowids=positive_source_ids,
                        leaf_ids=positive_leaf_ids, kinds=loaded['td'][positive_indices])
    temporary.replace(positive_path)
    artifact_hashes[positive_path.relative_to(ROOT).as_posix()] = bound.digest(positive_path)
    prefix_metrics = {}
    zero_dev, zero_fit = zero_matrix(loaded['dev']), zero_matrix(loaded['train'])
    for count in plan['diagnostic_prefixes']:
        if bound.stopped():
            return
        pop = {}
        for name, matrix, raw, y, kinds in (('past', zero_fit, loaded['raw_fit'], loaded['yf'], loaded['tf']),
                                          ('development', zero_dev, loaded['raw_dev'], loaded['yd'], loaded['td'])):
            delta = np.zeros(len(raw)) if count == 0 else model.predict(matrix, output_margin=True, iteration_range=(0,count)).astype(np.float64)
            scores = expit(raw.astype(np.float64) + loaded['b'] + delta)
            path = CACHE / f'prefix-{count}-{name}.npy'
            old.v3.old.save_scores(path, scores)
            artifact_hashes[path.relative_to(ROOT).as_posix()] = bound.digest(path)
            pop[name] = metrics(y, kinds, scores, plan['targets'])
        prefix_metrics[str(count)] = pop
    comparisons = {name: metrics(loaded['yd'], loaded['td'], values, plan['targets'])
                   for name, values in controls(loaded).items()}
    final_metrics = metrics(loaded['yd'], loaded['td'], dev_scores, plan['targets'])
    exchanges = {name: alert_exchanges(loaded['yd'], loaded['td'], values, dev_scores,
                    comparisons[name]['policy'], final_metrics['policy']) for name, values in controls(loaded).items()}
    record.update(stage='completed_continuous_offset_first_fold', completed_rounds=800,
        tree_bound=proof, native_numeric={'past': fit_numeric, 'development': dev_numeric},
        diagnostic=final_metrics, alert_exchanges=exchanges,
        all_positive_manual_native_paths_exact=True, positive_path_count=int(positive_leaf_ids.size),
        past_diagnostic=metrics(loaded['yf'], loaded['tf'], fit_scores, plan['targets']),
        prefix_metrics=prefix_metrics, comparisons=comparisons, artifact_sha256=artifact_hashes,
        seconds=time.monotonic()-start, no_evaluation_label_prefix_selection=True)
    bound.write(REPORT, record)
    print(json.dumps({'stage': record['stage'], 'average_precision': record['diagnostic']['average_precision'],
        'all_four_goal_eligible_thresholds': record['diagnostic']['all_four_goal_eligible_thresholds'],
        'seconds': record['seconds']}), flush=True)


if __name__ == '__main__':
    with threadpool_limits(limits=8):
        run()
