"""Five-class card TabM training contracts, without service-model promotion."""
from __future__ import annotations

import hashlib
import importlib.metadata
import json
import os
from pathlib import Path
import platform
import random
import uuid
import warnings

import numpy as np
import torch
from rtdl_num_embeddings import PiecewiseLinearEmbeddings
from sklearn.metrics import average_precision_score
from tabm import TabM

from card_tabm_model import FraudTabM
from tabm_training_state import EpochCursor
from tabular_preprocessing import TabularPreprocessor

SOURCE_TYPES = (0, 3, 5, 9, 17)
PLAN_VERSION = 'card-subtype-training-plan-v1'


def sha(path):
    with Path(path).open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def read_json(path):
    return json.loads(Path(path).read_text(encoding='utf-8-sig'))


def atomic_json(path, value):
    path = Path(path)
    temporary = path.with_name(path.name + '.' + uuid.uuid4().hex + '.partial')
    with temporary.open('x', encoding='utf-8') as stream:
        stream.write(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + '\n')
        stream.flush()
        os.fsync(stream.fileno())
    os.replace(temporary, path)


def cpu_copy(value):
    if isinstance(value, torch.Tensor):
        return value.detach().cpu().clone()
    if isinstance(value, dict):
        return {k: cpu_copy(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return type(value)(cpu_copy(v) for v in value)
    return value


def assert_same(left, right):
    if isinstance(left, torch.Tensor):
        if not isinstance(right, torch.Tensor) or not torch.equal(left.cpu(), right.cpu()):
            raise AssertionError('Restored tensor differs')
    elif isinstance(left, dict):
        if left.keys() != right.keys():
            raise AssertionError('Restored mapping differs')
        for k in left:
            assert_same(left[k], right[k])
    elif isinstance(left, (list, tuple)):
        if len(left) != len(right):
            raise AssertionError('Restored sequence differs')
        for a, b in zip(left, right):
            assert_same(a, b)
    elif left != right:
        raise AssertionError('Restored value differs')


def ensure_finite(value):
    if isinstance(value, torch.Tensor):
        if value.is_floating_point() and not bool(torch.isfinite(value).all()):
            raise FloatingPointError('Nonfinite model/optimizer state')
    elif isinstance(value, dict):
        for item in value.values():
            ensure_finite(item)
    elif isinstance(value, (list, tuple)):
        for item in value:
            ensure_finite(item)


def seed_all(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def rng_state():
    state = np.random.get_state()
    return {'python': random.getstate(), 'numpy': [state[0], state[1].tolist(), *state[2:]],
            'torch': torch.get_rng_state(), 'cuda': torch.cuda.get_rng_state_all() if torch.cuda.is_available() else []}


def restore_rng(state):
    random.setstate(state['python'])
    n = state['numpy']
    np.random.set_state((n[0], np.asarray(n[1], dtype=np.uint32), *n[2:]))
    torch.set_rng_state(state['torch'].cpu())
    if state['cuda']:
        if not torch.cuda.is_available():
            raise ValueError('CUDA checkpoint requires the same CUDA profile')
        torch.cuda.set_rng_state_all([v.cpu() for v in state['cuda']])


def state_fingerprint(state):
    digest = hashlib.sha256()
    for name, value in sorted(state.items()):
        tensor = value.detach().cpu().contiguous()
        digest.update(name.encode())
        digest.update(str(tensor.dtype).encode())
        digest.update(str(tuple(tensor.shape)).encode())
        digest.update(tensor.numpy().tobytes())
    return digest.hexdigest()


def encode_targets(labels, types):
    labels, types = np.asarray(labels), np.asarray(types)
    if labels.ndim != 1 or types.shape != labels.shape or not len(labels):
        raise ValueError('Aligned nonempty label arrays required')
    if labels.dtype.kind not in 'iu' or types.dtype.kind not in 'iu':
        raise ValueError('Integer labels required')
    if not np.isin(labels, (0, 1)).all() or not np.isin(types, SOURCE_TYPES).all():
        raise ValueError('Unsupported source label/type')
    if np.any((labels == 0) != (types == 0)):
        raise ValueError('Normal/type and positive/type labels disagree')
    result = np.zeros(labels.shape, np.int64)
    for code, source in enumerate(SOURCE_TYPES[1:], 1):
        result[types == source] = code
    return result


class FiveClassTabM(torch.nn.Module):
    def __init__(self, spec):
        super().__init__()
        self.k = spec['k']
        with warnings.catch_warnings():
            warnings.filterwarnings('ignore', message='.*just two bin edges.*')
            embeddings = PiecewiseLinearEmbeddings(
                [torch.tensor(b, dtype=torch.float32) for b in spec['bins']],
                spec['d_embedding'], activation=False, version='B')
        self.tabm = TabM.make(n_num_features=spec['n_num_features'], cat_cardinalities=spec['cat_cardinalities'],
                              d_out=5, num_embeddings=embeddings, k=spec['k'], n_blocks=spec['n_blocks'],
                              d_block=spec['d_block'], dropout=spec['dropout'])

    def forward(self, numbers, categories):
        return self.tabm(torch.asinh(numbers), categories)


def paired_initialization(spec, seed):
    seed_all(seed)
    binary = FraudTabM(spec).state_dict()
    candidate = FiveClassTabM(spec)
    state = candidate.state_dict()
    common = {k: v.clone() for k, v in binary.items() if k in state and state[k].shape == v.shape}
    changed = sorted(set(state) - set(common))
    if changed != ['tabm.output.bias', 'tabm.output.weight']:
        raise ValueError('Only the output layer may differ')
    state.update(common)
    candidate.load_state_dict(state)
    assert_same(common, {k: candidate.state_dict()[k] for k in common})
    evidence = {'seed': seed, 'shared_tensor_count': len(common), 'shared_fingerprint': state_fingerprint(common),
                'fresh_binary_fingerprint': state_fingerprint(binary), 'five_class_fingerprint': state_fingerprint(state),
                'changed_tensors': changed, 'inherited_trained_weights': False,
                'comparison_limit': 'Fresh paired initialization, not proof of the historical C-calendar training initialization.'}
    return candidate, {'binary': cpu_copy(binary), 'five_class': cpu_copy(state), 'evidence': evidence}


def validate_logits(logits):
    if logits.ndim != 3 or logits.shape[-1] != 5 or not bool(torch.isfinite(logits).all()):
        raise FloatingPointError('Finite [batch,branches,5] logits required')


def branch_probabilities(logits):
    validate_logits(logits)
    return logits.float().softmax(-1).mean(1)


def anomaly_scores(logits):
    """Equivalent to mean(sum(softmax(...)[1:])), bounded without score clipping.

    Combining the four abnormal logits through logsumexp avoids FP32 sums
    slightly exceeding1 and preserves tiny abnormal scores near normal=1.
    """
    validate_logits(logits)
    values = logits.float()
    combined = torch.logsumexp(values[..., 1:], dim=-1) - values[..., 0]
    return combined.sigmoid().mean(1)


def weighted_branch_loss(logits, targets, weights):
    if logits.ndim != 3 or logits.shape[-1] != 5 or not len(logits) or not logits.shape[1] or targets.shape != (len(logits),) or weights.shape != targets.shape:
        raise ValueError('Invalid weighted branch loss shape')
    if targets.dtype != torch.long or bool(((targets < 0) | (targets >= 5)).any()):
        raise ValueError('Five-class integer targets required')
    if not bool(torch.isfinite(weights).all()) or not bool((weights > 0).all()):
        raise ValueError('Positive finite row weights required')
    branches = logits.shape[1]
    loss = torch.nn.functional.cross_entropy(logits.flatten(0, 1), targets.repeat_interleave(branches), reduction='none')
    return (loss.reshape(-1, branches).mean(1) * weights).sum() / weights.sum()


def optimize(model, optimizer, batch):
    numbers, categories, targets, weights = batch
    before = cpu_copy(rng_state())
    model.train()
    optimizer.zero_grad(set_to_none=True)
    try:
        with torch.autocast(numbers.device.type, enabled=False):
            loss = weighted_branch_loss(model(numbers, categories), targets, weights)
        if not bool(torch.isfinite(loss)):
            raise FloatingPointError('Nonfinite FP32 loss; no optimizer step')
        loss.backward()
        norm = torch.nn.utils.clip_grad_norm_(model.parameters(), 1., error_if_nonfinite=True)
    except (FloatingPointError, RuntimeError):
        optimizer.zero_grad(set_to_none=True)
        restore_rng(before)
        raise
    optimizer.step()
    ensure_finite(model.state_dict())
    ensure_finite(optimizer.state_dict())
    return float(loss.detach().cpu()), float(norm.detach().cpu())


class CardTrainingData:
    """Only fit/development arrays are opened. Labels are never features."""
    def __init__(self, root, plan):
        self.root = Path(root).resolve()
        if sha(self.root / 'bundle.json') != plan['bundle_sha256'] or sha(self.root / 'preprocessing.json') != plan['preprocessing_sha256']:
            raise ValueError('Frozen data/preprocessing contract changed')
        self.contract = read_json(self.root / 'bundle.json')
        if self.contract['version'] != 'fraud-card-calendar-inputs-v1' or self.contract['domain'] != 'card':
            raise ValueError('Calendar card bundle required')
        self.pre = TabularPreprocessor.load(self.root / 'preprocessing.json')
        if len(self.pre.numerical_names) != 134 or len(self.pre.categorical_names) != 15:
            raise ValueError('Frozen134+15 feature contract required')
        if self.pre.numerical_names != self.contract['numerical_names'] or self.pre.categorical_names != self.contract['categorical_names']:
            raise ValueError('Preprocessing and bundle columns disagree')
        self.parts, self.targets = {}, {}
        for split in ('fit', 'development'):
            part = self.contract['splits'][split]
            if part['rows'] != plan['populations'][split]['rows']:
                raise ValueError('Training/development population changed')
            expected = {'x_num': ('<f4', [part['rows'], 134]), 'x_cat': ('<u4', [part['rows'], 15]),
                        'y': ('u1', [part['rows']]), 'subtype': ('u1', [part['rows']]), 'tick': ('<i4', [part['rows']])}
            if set(part['files']) != set(expected):
                raise ValueError('Unexpected split array kinds')
            arrays = {}
            for name, (dtype, shape) in expected.items():
                item = part['files'][name]
                if item['file'] != name + '.bin' or item['dtype'] != dtype or item['shape'] != shape:
                    raise ValueError('Split array representation changed')
                path = self.root / split / item['file']
                if path.is_symlink() or path.stat().st_size != item['bytes'] or sha(path) != item['sha256']:
                    raise ValueError('Training/selection payload changed: ' + split + '/' + name)
                if item['bytes'] != int(np.prod(shape)) * np.dtype(dtype).itemsize:
                    raise ValueError('Array size and shape disagree')
                arrays[name] = np.memmap(path, mode='r', dtype=dtype, shape=tuple(shape))
            target = encode_targets(arrays['y'], arrays['subtype'])
            counts = {str(i): int((target == i).sum()) for i in range(5)}
            if counts != plan['populations'][split]['class_counts'] or not all(counts.values()):
                raise ValueError('Five-class population changed')
            self.parts[split], self.targets[split] = arrays, target
        if int(self.parts['fit']['tick'].max()) >= int(self.parts['development']['tick'].min()):
            raise ValueError('Fit/development time overlap')
        if self.pre.state['training_rows'] != len(self.targets['fit']) or self.pre.state['fit_scope'] != 'training_split_only':
            raise ValueError('Preprocessor must be fitted only on all eligible fit rows')
        if not plan.get('synthetic_only', False) and (len(self.targets['fit']), len(self.targets['development'])) != (1359347, 84916):
            raise ValueError('Full retained financial population required')
        self.class_weights = np.asarray(plan['class_weights'], np.float32)
        if self.class_weights.shape != (5,) or not np.isfinite(self.class_weights).all() or np.any(self.class_weights <= 0):
            raise ValueError('Five positive finite class weights required')

    def batch(self, split, indices, device):
        if split not in self.parts:
            raise ValueError('Only fit and development may be read')
        arrays = self.parts[split]
        numbers, categories = self.pre.transform_encoded(arrays['x_num'][indices], arrays['x_cat'][indices])
        targets = np.array(self.targets[split][indices], dtype=np.int64, copy=True)
        values = (np.ascontiguousarray(numbers), np.ascontiguousarray(categories), targets, self.class_weights[targets])
        return tuple(torch.from_numpy(np.ascontiguousarray(value)).to(device) for value in values)


def development_policy(labels, scores, types, baseline, precision_floor=.9, alert_cap=.05):
    labels, scores, types = map(np.asarray, (labels, scores, types))
    encode_targets(labels, types)
    if set(np.unique(labels)) != {0, 1} or scores.shape != labels.shape or not np.isfinite(scores).all() or np.any((scores < 0) | (scores > 1)):
        raise ValueError('Aligned binary labels and finite probabilities required')
    if set(np.unique(types[labels == 1])) != set(SOURCE_TYPES[1:]):
        raise ValueError('All four positive development types required')
    order = np.argsort(-scores, kind='stable')
    sorted_scores = scores[order]
    ends = np.r_[np.flatnonzero(sorted_scores[:-1] != sorted_scores[1:]), len(labels)-1]
    counts = ends + 1
    tp = np.cumsum(labels[order], dtype=np.int64)[ends]
    precision, recall = tp / counts, tp / int(labels.sum())
    eligible = np.flatnonzero((precision >= precision_floor) & (counts / len(labels) <= alert_cap))
    point = None
    if len(eligible):
        chosen = max(eligible, key=lambda i: (recall[i], precision[i], sorted_scores[ends[i]]))
        threshold = float(sorted_scores[ends[chosen]])
        alert = scores >= threshold
        recalls = {str(t): float((alert & (labels == 1) & (types == t)).sum() / ((labels == 1) & (types == t)).sum()) for t in SOURCE_TYPES[1:]}
        point = {'threshold_development_only': threshold, 'precision': float(precision[chosen]), 'recall': float(recall[chosen]),
                 'alerts': int(counts[chosen]), 'rows': len(labels), 'type_recalls': recalls}
    strict = point is not None and point['recall'] >= baseline['recall'] and all(point['type_recalls'][t] >= v for t, v in baseline['type_recalls'].items())
    ap = float(average_precision_score(labels, scores))
    scalar = min([1., point['recall'] / baseline['recall'], *[point['type_recalls'][t] / v for t, v in baseline['type_recalls'].items()]]) if point else 0.
    return {'AP': ap, 'operating_point': point, 'non_regression_gate_passed': bool(strict),
            'selection_key': [int(strict), scalar, point['recall'] if point else 0., ap],
            'scope': 'reused_development_only_not_independent_validation', 'deployment_ready': False}


def save_checkpoint(output, model, optimizer, scheduler, cursor, progress, best, contract, spec):
    ensure_finite((model.state_dict(), optimizer.state_dict(), best))
    output = Path(output)
    name = f'checkpoint-e{cursor.epoch:03}-s{cursor.steps:08}-{uuid.uuid4().hex[:8]}.pt'
    path = output / name
    temporary = path.with_suffix('.partial')
    snapshot = {'version': 'card-subtype-checkpoint-v1', 'contract': contract, 'spec': spec,
                'model': cpu_copy(model.state_dict()), 'optimizer': cpu_copy(optimizer.state_dict()),
                'scheduler': scheduler.state_dict(), 'cursor': cursor.state_dict(),
                'progress': cpu_copy(progress), 'best': cpu_copy(best), 'rng': cpu_copy(rng_state())}
    with temporary.open('xb') as stream:
        torch.save(snapshot, stream)
        stream.flush()
        os.fsync(stream.fileno())
    os.replace(temporary, path)
    pointer = {'file': name, 'bytes': path.stat().st_size, 'sha256': sha(path)}
    atomic_json(output / 'latest.json', pointer)
    return pointer


def load_checkpoint(output, contract):
    output = Path(output)
    pointer = read_json(output / 'latest.json')
    name = pointer['file']
    if not isinstance(name, str) or name in ('.', '..') or any(v in name for v in ('/', '\\', ':', '\x00')):
        raise ValueError('Unsafe checkpoint pointer')
    path = output / name
    if path.is_symlink() or path.stat().st_size != pointer['bytes'] or sha(path) != pointer['sha256']:
        raise ValueError('Checkpoint hash/size mismatch')
    saved = torch.load(path, map_location='cpu', weights_only=True)
    if saved['version'] != 'card-subtype-checkpoint-v1' or saved['contract'] != contract:
        raise ValueError('Implementation, data, plan, mode or environment differs; refusing resume')
    EpochCursor(**saved['cursor'])
    ensure_finite((saved['model'], saved['optimizer'], saved['best']))
    return saved


def restore_objects(model, optimizer, scheduler, saved):
    model.load_state_dict(saved['model'])
    optimizer.load_state_dict(saved['optimizer'])
    scheduler.load_state_dict(saved['scheduler'])
    restore_rng(saved['rng'])


def environment(device, threads):
    return {'python': platform.python_version(), 'device': device, 'threads': threads,
            **{name: importlib.metadata.version(name) for name in ('numpy', 'torch', 'tabm', 'rtdl-num-embeddings', 'scikit-learn')},
            'gpu': torch.cuda.get_device_name(0) if device == 'cuda' else None,
            'cuda': str(torch.version.cuda) if device == 'cuda' else None}
