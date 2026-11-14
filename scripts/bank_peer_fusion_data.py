"""Load signed, row-aligned data for strictly past fusion prediction blocks."""
import sqlite3

import numpy as np

import bank_peer_fusion_protocol as design

experiment = design.experiment
v3 = experiment.v3
PROTOCOL_SHA256 = 'ead7af221736958ab0631352e565b4576dfb62ebb4b7956fa051466ce92983d1'


def specification():
    plan = v3.read(design.OUTPUT)
    if (v3.old.digest(design.OUTPUT) != PROTOCOL_SHA256
            or plan['design_code_sha256'] != v3.old.digest(design.__file__)
            or plan['support_audit_sha256'] != v3.old.digest(design.support.OUTPUT)):
        raise ValueError('Frozen fusion design changed')
    for path, sha in plan['dependencies_sha256'].items():
        if v3.old.digest(v3.ROOT / path) != sha:
            raise ValueError('Frozen fusion dependency changed')
    normal_plan, _, _, _ = experiment.specification()
    history_plan, _, _ = experiment.peer.history.specification()
    if (plan['targets'] != normal_plan['targets']
            or plan['base_supervised']['parameters'] != history_plan['parameters']
            or plan['base_supervised']['rounds'] != history_plan['rounds']
            or plan['base_supervised']['parameters_source_sha256'] != v3.old.digest(experiment.peer.history.PLAN)):
        raise ValueError('Frozen fusion full-past model parameters differ')
    return plan, normal_plan, history_plan


def validate_population(block, data):
    xf, yf, tf, xd, yd, td, _, population = data
    if (xf.shape != (block['base_fit_rows'], 194) or xd.shape != (block['prediction_rows'], 194)
            or len(yf) != len(xf) or len(tf) != len(xf) or len(yd) != len(xd) or len(td) != len(xd)
            or not np.isin(yf, [0, 1]).all() or not np.isin(yd, [0, 1]).all()
            or int(yf.sum()) != block['base_fit_positives']
            or int(yd.sum()) != block['prediction_positives']
            or population['verified_rows'] != len(xf) + len(xd)):
        raise ValueError('Original full-past prediction block population differs')
    numeric = [i for i in range(194) if i not in (2, 3)]
    for matrix in (xf, xd):
        if not np.isfinite(matrix[:, numeric]).all():
            raise ValueError('Nonfinite numeric fusion inputs')
        cats = matrix[:, [2, 3]]
        valid = np.isnan(cats) | (np.isfinite(cats) & (cats >= 0) & (cats == np.floor(cats)))
        if not valid.all():
            raise ValueError('Invalid past-encoded categories')


def load_block(start):
    plan, normal_plan, history_plan = specification()
    block = next((b for b in plan['temporal_prediction_blocks'] if b['prediction_start'] == start), None)
    if block is None:
        raise ValueError('Undeclared fusion prediction block')
    folders = (experiment.peer.builder.CACHE, experiment.peer.history.history.CACHE,
               v3.CACHE, v3.old.window.CACHE, v3.old.graph.CACHE)
    if any(not (folder / 'complete.json').is_file() for folder in folders):
        raise ValueError('Completed caches required; no implicit feature rebuild')
    meta = experiment.peer.builder.prepare()
    experiment.peer.validate_cache(meta)
    if meta['extra_sha256'] != normal_plan['peer_cache_sha256']:
        raise ValueError('Frozen peer cache differs')
    fold = {'id': 'fusion-oof-' + start, 'fit_end': block['base_fit_end'],
            'development_start': start, 'development_end': block['prediction_end']}
    con = sqlite3.connect(f'file:{v3.old.base.CACHE / "stage.sqlite"}?mode=ro', uri=True)
    try:
        a = con.execute('SELECT COUNT(*) FROM events WHERE event_date<?', (start,)).fetchone()[0]
        b = con.execute('SELECT COUNT(*) FROM events WHERE event_date<=?', (block['prediction_end'],)).fetchone()[0]
    finally:
        con.close()
    if (a, b - a) != (block['base_fit_rows'], block['prediction_rows']):
        raise ValueError('Original source date boundaries differ')
    parent = meta['signature']['parent_history']
    base = v3.dataset(fold, parent['signature']['base_context'])
    history_extra = np.load(experiment.peer.history.history.CACHE / 'extra.npy', mmap_mode='r', allow_pickle=False)
    if tuple(history_extra.shape) != tuple(parent['shape']):
        raise ValueError('Signed history cache shape differs')
    data142 = experiment.peer.history.augment(base, history_extra, a, b)
    peer_extra = np.load(experiment.peer.builder.CACHE / 'extra.npy', mmap_mode='r', allow_pickle=False)
    if tuple(peer_extra.shape) != tuple(meta['shape']):
        raise ValueError('Signed peer cache shape differs')
    data = experiment.peer.augment(data142, peer_extra, a, b)
    validate_population(block, data)
    signature = {'protocol_sha256': PROTOCOL_SHA256, 'data_code_sha256': v3.old.digest(__file__),
                 'block': block, 'source_cache_signature': meta,
                 'feature_sha256': v3.array_digest(data[0], data[3]),
                 'target_sha256': v3.array_digest(data[1], data[4], data[2], data[5]),
                 'source_population': data[7], 'feature_names': list(experiment.peer.FEATURE_NAMES),
                 'environment': {'numpy': np.__version__, 'xgboost': __import__('xgboost').__version__,
                                 'scipy': __import__('scipy').__version__, 'sklearn': __import__('sklearn').__version__}}
    return plan, normal_plan, history_plan, block, data, signature
