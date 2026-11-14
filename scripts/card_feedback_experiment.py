from __future__ import annotations

from contextlib import contextmanager
from dataclasses import dataclass, asdict
from datetime import date
import importlib.metadata
import json
import math
import os
from pathlib import Path
import platform
import shutil
import time
import uuid

import numpy as np
import torch

import card_subtype_training as core
from card_feedback_sampling import CANDIDATES, CyclicSampler, SamplingCursor, digest, fit_strata
from card_feedback_policy import fixed_policy, select_policy, VERSION as POLICY_VERSION

PREPARATION_VERSION = 'card-feedback-preparation-v1'
CHECKPOINT_VERSION = 'card-feedback-checkpoint-v1'
SOURCES = ('card_subtype_training.py', 'train_card_subtype.py', 'tabm_training_state.py',
           'card_tabm_model.py', 'tabular_preprocessing.py', 'card_feedback_sampling.py',
           'card_feedback_policy.py', 'card_feedback_experiment.py', 'prepare_card_feedback.py',
           'train_card_feedback.py')
PACKAGES = ('numpy', 'torch', 'tabm', 'rtdl-num-embeddings', 'scikit-learn')
WEIGHTS = [1., 4.146949291229248, 16.587797164916992, 6.874342918395996, 4.491141319274902]


def library_versions():
    return {name: importlib.metadata.version(name).split('+')[0] for name in PACKAGES}


def runtime_environment(device, threads):
    return {**core.environment('cuda' if device == 'cuda:0' else device, threads),
            'device': device, 'platform': platform.platform(),
            'deterministic': torch.are_deterministic_algorithms_enabled(),
            'tf32_matmul': torch.backends.cuda.matmul.allow_tf32,
            'tf32_cudnn': torch.backends.cudnn.allow_tf32,
            'cublas_workspace_config': os.environ.get('CUBLAS_WORKSPACE_CONFIG')}


def development_diagnostics(part, scores, policy):
    days, inverse = np.unique(part['tick'] // 24, return_inverse=True)
    periods = np.asarray([date.fromordinal(int(day)).strftime('%Y-%m') for day in days])[inverse]
    result = {'score_quantiles': {}, 'period_blocks': []}
    for name, mask in (('all', np.ones(len(scores), dtype=bool)), ('normal', part['y'] == 0),
                       ('abnormal', part['y'] == 1)):
        result['score_quantiles'][name] = np.quantile(scores[mask], [0, .1, .5, .9, .99, 1]).tolist()
    for period in np.unique(periods):
        mask = periods == period
        block = {'period': str(period), 'rows': int(mask.sum()), 'positive_rows': int(part['y'][mask].sum()),
                 'type_counts': {str(code): int(np.sum(part['subtype'][mask] == code)) for code in core.SOURCE_TYPES}}
        if policy['selected'] is not None and len(np.unique(part['y'][mask])) == 2:
            block['selected_policy'] = fixed_policy(part['y'][mask], scores[mask], part['subtype'][mask],
                                                    policy['selected']['threshold'])
        result['period_blocks'].append(block)
    return result


def file_ref(path):
    path = Path(path)
    return {'file': path.name, 'bytes': path.stat().st_size, 'sha256': core.sha(path)}


def checked_file(root, reference):
    name = reference['file']
    if not isinstance(name, str) or name in ('', '.', '..') or any(c in name for c in '/\\:\0'):
        raise ValueError('Unsafe artifact reference')
    path = Path(root) / name
    if path.is_symlink() or path.stat().st_size != reference['bytes'] or core.sha(path) != reference['sha256']:
        raise ValueError('Artifact hash/size changed: ' + name)
    return path


def save_torch(path, value):
    temporary = path.with_name(path.name + '.' + uuid.uuid4().hex + '.partial')
    with temporary.open('xb') as stream:
        torch.save(value, stream)
        stream.flush()
        os.fsync(stream.fileno())
    os.replace(temporary, path)


@dataclass(frozen=True)
class SegmentBudget:
    seconds: float = 1200
    updates: int | None = None

    def __post_init__(self):
        if isinstance(self.seconds, bool) or not math.isfinite(self.seconds) or not 0 < self.seconds <= 1200:
            raise ValueError('Segment must be greater than zero and at most 1200 seconds')
        if self.updates is not None and (type(self.updates) is not int or self.updates < 0):
            raise ValueError('Update budget must be a nonnegative integer')


@dataclass(frozen=True)
class Training:
    last_evaluated_update: int = 0


@dataclass(frozen=True)
class PendingEvaluation:
    update: int


@dataclass(frozen=True)
class SegmentResult:
    status: str
    checkpoint: dict
    total_updates: int
    total_processed_rows: int
    segment_updates: int
    segment_processed_rows: int
    evaluated_updates: tuple
    elapsed_seconds: float
    timing_scope: str = 'run_segment fit/evaluation/checkpoint I/O only; excludes preparation, open/verification/model loading and report publication'


@dataclass(frozen=True)
class PreparedExperiment:
    root: Path
    contract_sha256: str

    @classmethod
    def prepare(cls, plan, feedback_plan, bundle, spec, output, *, synthetic=False,
                batch_size=1024, evaluation_interval=1000, seed=20261015):
        """Validate retained arrays and create fresh CPU weights, without fitting."""
        plan, feedback_plan, bundle, spec, output = map(Path, (plan, feedback_plan, bundle, spec, output))
        original, feedback, model_spec = map(core.read_json, (plan, feedback_plan, spec))
        if original['version'] != core.PLAN_VERSION or feedback['version'] != 'card-feedback-retraining-plan-v1':
            raise ValueError('Unrecognized source plan')
        if bool(original.get('synthetic_only', False)) != synthetic:
            raise ValueError('Explicit synthetic mode must match the data contract')
        if type(batch_size) is not int or batch_size < 1 or type(evaluation_interval) is not int or evaluation_interval < 1:
            raise ValueError('Positive integer batch size and evaluation interval required')
        if type(seed) is not int or seed < 0:
            raise ValueError('Nonnegative integer seed required')
        if core.sha(spec) != original['spec_sha256']:
            raise ValueError('Model specification differs from immutable data plan')
        if not synthetic:
            if (batch_size, evaluation_interval) != (1024, 1000) or original['class_weights'] != WEIGHTS:
                raise ValueError('Financial comparison settings cannot change')
            if (model_spec['n_num_features'], len(model_spec['cat_cardinalities']), model_spec['k'],
                    model_spec['n_blocks'], model_spec['d_block']) != (268, 15, 32, 3, 256):
                raise ValueError('Financial model architecture changed')
        pins = original.get('library_versions', library_versions())
        if pins != library_versions():
            raise ValueError('Prepared library versions differ from pinned versions')
        data = core.CardTrainingData(bundle, original)
        if synthetic and (max(len(data.targets[split]) for split in data.targets) > 4096
                          or model_spec['d_block'] > 32 or model_spec['n_blocks'] > 2):
            raise ValueError('Synthetic mode is limited to tiny fixtures')
        fit = data.parts['fit']
        normal = fit['y'] == 0
        if synthetic:
            strata, strata_info = np.arange(int(normal.sum()), dtype=np.int64) % 2, {'synthetic_only': True}
        else:
            strata, strata_info = fit_strata(fit['tick'][normal],
                fit['x_num'][normal, data.pre.numerical_names.index('amount_log')],
                fit['x_cat'][normal, data.pre.categorical_names.index('가맹점승인업종코드')])
        sampler = CyclicSampler(fit['y'], strata, seed=seed,
                                source_sha256=digest(data.contract['splits']['fit']))
        output.mkdir(parents=True, exist_ok=False)
        (output / 'sources').mkdir()
        sources = {}
        for name in SOURCES:
            shutil.copyfile(Path(__file__).parent / name, output / 'sources' / name)
            sources[name] = file_ref(output / 'sources' / name)
        for source, name in ((plan, 'data-plan.json'), (feedback_plan, 'feedback-plan.json'),
                             (spec, 'model_spec.json'), (bundle / 'bundle.json', 'bundle.json'),
                             (bundle / 'preprocessing.json', 'preprocessing.json')):
            shutil.copyfile(source, output / name)
        np.save(output / 'normal-strata.npy', strata, allow_pickle=False)
        before = core.cpu_copy(core.rng_state())
        try:
            core.seed_all(seed)
            model = core.FiveClassTabM(model_spec).cpu().float()
            state = core.cpu_copy(model.state_dict())
            rng = core.cpu_copy(core.rng_state())
            rng['cuda'] = []
            initialization = {'version': 'card-feedback-fresh-initialization-v1', 'model': state,
                              'rng': rng, 'model_fingerprint': core.state_fingerprint(state),
                              'seed': seed, 'inherited_trained_weights': False}
            save_torch(output / 'initialization.pt', initialization)
        finally:
            core.restore_rng(before)
        files = {name: file_ref(output / name) for name in ('data-plan.json', 'feedback-plan.json',
                 'model_spec.json', 'bundle.json', 'preprocessing.json', 'normal-strata.npy', 'initialization.pt')}
        contract = {'version': PREPARATION_VERSION, 'mode': 'synthetic' if synthetic else 'financial',
                    'files': files, 'sources': sources, 'libraries': pins,
                    'candidates': list(CANDIDATES), 'sampler': sampler.contract,
                    'strata': strata_info, 'initialization_fingerprint': initialization['model_fingerprint'],
                    'data_plan': {key: original[key] for key in ('bundle_sha256', 'preprocessing_sha256',
                                  'populations', 'class_weights')},
                    'config': {'batch_size': batch_size, 'evaluation_interval': evaluation_interval,
                               'seed': seed, 'learning_rate': .002, 'weight_decay': .0003,
                               'gradient_clip_norm': 1., 'precision': 'FP32',
                               'scheduler': None, 'early_stopping': None},
                    'policy': {'version': POLICY_VERSION, 'overall_recall': .98,
                               'type_recall': .90, 'review_cap': .06},
                    'deployment_ready': False, 'paid_services': False}
        core.atomic_json(output / 'preparation.json', contract)
        seal = {'version': PREPARATION_VERSION, 'contract': file_ref(output / 'preparation.json')}
        core.atomic_json(output / 'seal.json', seal)
        return cls.read(output, expected_sha256=seal['contract']['sha256'])

    @classmethod
    def read(cls, root, *, expected_sha256=None):
        root = Path(root).resolve()
        seal = core.read_json(root / 'seal.json')
        if seal['version'] != PREPARATION_VERSION or seal['contract']['file'] != 'preparation.json':
            raise ValueError('Legacy or unknown preparation refused')
        contract = core.read_json(checked_file(root, seal['contract']))
        if expected_sha256 is not None and seal['contract']['sha256'] != expected_sha256:
            raise ValueError('Prepared contract differs from expected SHA256')
        if contract['version'] != PREPARATION_VERSION or contract['libraries'] != library_versions():
            raise ValueError('Preparation version or libraries changed')
        if contract['candidates'] != list(CANDIDATES) or set(contract['sources']) != set(SOURCES):
            raise ValueError('Candidate/source contract changed')
        for reference in contract['files'].values():
            checked_file(root, reference)
        for name, reference in contract['sources'].items():
            checked_file(root / 'sources', reference)
            if core.sha(Path(__file__).parent / name) != reference['sha256']:
                raise ValueError('Executing source differs from prepared source: ' + name)
        return cls(root, seal['contract']['sha256'])

    @property
    def contract(self):
        self.read(self.root, expected_sha256=self.contract_sha256)
        return core.read_json(self.root / 'preparation.json')

    @contextmanager
    def open_candidate(self, candidate, output, bundle, *, resume=False, arm=False,
                       device='cpu', threads=2, free_t4=False):
        """Claim exactly one writer. An abandoned claim requires an operator decision."""
        if not arm:
            raise ValueError('Runtime is disarmed; explicit arm is required')
        if candidate not in CANDIDATES:
            raise ValueError('Unknown candidate')
        if type(threads) is not int or threads < 1:
            raise ValueError('Positive thread count required')
        output = Path(output).resolve()
        output.mkdir(parents=True, exist_ok=True)
        lock = output / 'writer.lock'
        token = uuid.uuid4().hex
        try:
            descriptor = os.open(lock, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
        except FileExistsError as error:
            raise ValueError('Writer already claimed; never automatically break writer.lock') from error
        try:
            with os.fdopen(descriptor, 'w') as stream:
                json.dump({'token': token, 'pid': os.getpid()}, stream)
                stream.flush()
                os.fsync(stream.fileno())
            contract = self.contract
            if contract['mode'] == 'financial':
                if device != 'cuda:0' or not free_t4 or not torch.cuda.is_available():
                    raise ValueError('Financial runtime requires explicit free T4 GPU0 attestation')
                if torch.cuda.get_device_name(0) != 'Tesla T4':
                    raise ValueError('Only Tesla T4 GPU0 is authorized')
                if os.environ.get('CUBLAS_WORKSPACE_CONFIG') not in (':4096:8', ':16:8'):
                    raise ValueError('Set deterministic CUBLAS_WORKSPACE_CONFIG before CUDA initialization')
            elif contract['mode'] != 'synthetic' or device != 'cpu':
                raise ValueError('Synthetic contract requires CPU')
            torch.set_num_threads(threads)
            torch.use_deterministic_algorithms(True)
            torch.backends.cuda.matmul.allow_tf32 = False
            torch.backends.cudnn.allow_tf32 = False
            experiment = FeedbackExperiment(self, candidate, output, bundle, resume=resume,
                                            device=device, threads=threads)
            experiment.writer_token = token
            yield experiment
        finally:
            if lock.exists() and core.read_json(lock).get('token') == token:
                lock.unlink()


class FeedbackExperiment:

    def __init__(self, prepared, candidate, output, bundle, *, resume, device, threads):
        self.prepared, self.output, self.device = prepared, output, device
        self.protocol = prepared.contract
        self.config = self.protocol['config']
        self.contract = {'preparation_sha256': prepared.contract_sha256, 'candidate': candidate,
                         'environment': runtime_environment(device, threads)}
        if (output / 'failure.json').exists():
            raise ValueError('Numerical failure requires operator investigation; automatic resume refused')
        if not resume and any(p.name != 'writer.lock' for p in output.iterdir()):
            raise ValueError('Fresh candidate directory must be empty')
        plan = core.read_json(prepared.root / 'data-plan.json')
        self.data = core.CardTrainingData(bundle, plan)
        strata = np.load(prepared.root / 'normal-strata.npy', allow_pickle=False)
        self.sampler = CyclicSampler(self.data.parts['fit']['y'], strata, seed=self.config['seed'],
                                    source_sha256=digest(self.data.contract['splits']['fit']))
        if self.sampler.contract != self.protocol['sampler']:
            raise ValueError('Sampler/data contract changed')
        self.spec = core.read_json(prepared.root / 'model_spec.json')
        core.seed_all(self.config['seed'])
        self.model = core.FiveClassTabM(self.spec).to(device).float()
        self.optimizer = torch.optim.AdamW(self.model.parameters(), lr=.002, weight_decay=.0003,
                                           foreach=False, fused=False)
        self.cursor = SamplingCursor(self.sampler, candidate, self.config['batch_size'])
        self.phase = Training()
        self.progress = {'losses': [], 'gradient_norms': [], 'history': [], 'best': None}
        if resume:
            self.pointer = core.read_json(output / 'latest.json')
            saved = self._read_checkpoint(self.pointer)
            self.model.load_state_dict(saved['model'])
            self.optimizer.load_state_dict(saved['optimizer'])
            if saved['scheduler'] is not None or any(group['lr'] != .002 or group['weight_decay'] != .0003
                                                     for group in self.optimizer.param_groups):
                raise ValueError('Constant AdamW contract changed')
            self.cursor = SamplingCursor(self.sampler, candidate, self.config['batch_size'], saved['cursor'])
            self.progress = saved['progress']
            state = saved['phase']
            if set(state) == {'last_evaluated_update'}:
                self.phase = Training(**state)
            elif set(state) == {'update'}:
                self.phase = PendingEvaluation(**state)
            else:
                raise ValueError('Invalid checkpoint phase')
            self._validate_progress()
            self.rng = saved['rng']
            core.restore_rng(self.rng)
        else:
            saved = torch.load(prepared.root / 'initialization.pt', map_location='cpu', weights_only=True)
            if saved['version'] != 'card-feedback-fresh-initialization-v1' or saved['inherited_trained_weights']:
                raise ValueError('Only sealed fresh initialization is allowed')
            if core.state_fingerprint(saved['model']) != self.protocol['initialization_fingerprint']:
                raise ValueError('Fresh initialization fingerprint changed')
            self.model.load_state_dict(saved['model'])
            core.restore_rng(saved['rng'])
            self.rng = core.cpu_copy(core.rng_state())
            self._checkpoint()
        self.failed = False

    def _read_checkpoint(self, pointer):
        saved = torch.load(checked_file(self.output, pointer), map_location='cpu', weights_only=True)
        if saved['version'] != CHECKPOINT_VERSION or saved['contract'] != self.contract:
            raise ValueError('Legacy checkpoint or changed contract/environment refused')
        core.ensure_finite((saved['model'], saved['optimizer']))
        if saved['model_fingerprint'] != core.state_fingerprint(saved['model']):
            raise ValueError('Checkpoint model fingerprint changed')
        return saved

    def _validate_progress(self):
        steps, interval = self.cursor.steps, self.config['evaluation_interval']
        expected = list(range(interval, steps + 1, interval))
        if isinstance(self.phase, PendingEvaluation):
            if steps != self.phase.update or steps % interval or steps == 0:
                raise ValueError('Invalid pending evaluation boundary')
            expected = expected[:-1]
        elif self.phase.last_evaluated_update != (expected[-1] if expected else 0):
            raise ValueError('Training phase skipped an evaluation')
        if [entry['update'] for entry in self.progress['history']] != expected:
            raise ValueError('Evaluation history is incomplete or duplicated')
        if len(self.progress['losses']) != steps or len(self.progress['gradient_norms']) != steps:
            raise ValueError('Update progress differs from cursor')
        if not all(math.isfinite(v) for v in self.progress['losses'] + self.progress['gradient_norms']):
            raise ValueError('Nonfinite progress')
        for entry in self.progress['history']:
            manifest_path = checked_file(self.output, entry['manifest'])
            manifest = core.read_json(manifest_path)
            if entry['update'] != manifest['update'] or entry['policy'] != manifest['policy']:
                raise ValueError('History and evaluation manifest disagree')
            self._verify_evaluation(manifest, entry['pending'], entry['model_fingerprint'])

    def _checkpoint(self):
        core.ensure_finite((self.model.state_dict(), self.optimizer.state_dict()))
        snapshot = {'version': CHECKPOINT_VERSION, 'contract': self.contract,
                    'model': core.cpu_copy(self.model.state_dict()),
                    'model_fingerprint': core.state_fingerprint(self.model.state_dict()),
                    'optimizer': core.cpu_copy(self.optimizer.state_dict()), 'rng': core.cpu_copy(self.rng),
                    'cursor': self.cursor.state_dict(), 'phase': asdict(self.phase),
                    'progress': core.cpu_copy(self.progress), 'scheduler': None}
        path = self.output / f'checkpoint-{self.cursor.steps:09d}-{uuid.uuid4().hex}.pt'
        save_torch(path, snapshot)
        pointer = file_ref(path)
        core.atomic_json(self.output / 'latest.json', pointer)
        self.pointer = pointer
        return pointer

    def _verify_evaluation(self, manifest, pending, model_fingerprint):
        if (manifest['version'] != 'card-feedback-development-v1' or manifest['contract'] != self.contract
                or manifest['pending_checkpoint'] != pending or manifest['model_fingerprint'] != model_fingerprint
                or manifest['sources'] != self.protocol['sources']
                or manifest['development_source'] != self.data.contract['splits']['development']):
            raise ValueError('Evaluation provenance differs')
        snapshot = self._read_checkpoint(pending)
        if snapshot['phase'] != {'update': manifest['update']} or snapshot['model_fingerprint'] != model_fingerprint:
            raise ValueError('Evaluation is not bound to its pending model checkpoint')
        with np.load(checked_file(self.output, manifest['scores']), allow_pickle=False) as stored:
            arrays = {key: stored[key] for key in stored.files}
        part = self.data.parts['development']
        expected = {'row_ordinal', 'y', 'subtype', 'tick', 'score', 'probabilities'}
        if set(arrays) != expected or manifest['arrays'] != {
                key: {'shape': list(value.shape), 'dtype': value.dtype.str} for key, value in arrays.items()}:
            raise ValueError('Development score schema changed')
        if not np.array_equal(arrays['row_ordinal'], np.arange(len(part['y']), dtype=np.int64)):
            raise ValueError('Development row alignment changed')
        for name in ('y', 'subtype', 'tick'):
            if not np.array_equal(arrays[name], part[name]):
                raise ValueError('Development provenance column changed: ' + name)
        score, probabilities = arrays['score'], arrays['probabilities']
        rows = len(part['y'])
        if score.shape != (rows,) or probabilities.shape != (rows, 5) or score.dtype != np.float32 or probabilities.dtype != np.float32:
            raise ValueError('Full FP32 development scores required')
        if (not np.isfinite(score).all() or not np.isfinite(probabilities).all()
                or np.any((score < 0) | (score > 1)) or np.any((probabilities < 0) | (probabilities > 1))
                or not np.allclose(probabilities.sum(1), 1., atol=2e-6, rtol=0)
                or not np.allclose(score, probabilities[:, 1:].sum(1), atol=2e-6, rtol=0)):
            raise ValueError('Invalid development probabilities')
        policy = select_policy(part['y'], score, part['subtype'])
        if manifest['policy'] != policy:
            raise ValueError('Saved policy does not match complete scores')
        if manifest['diagnostics'] != development_diagnostics(part, score, policy):
            raise ValueError('Saved diagnostics do not match complete scores')
        return policy

    def _evaluate(self, deadline, stop, clock):
        pending = self.pointer.copy()
        fingerprint = core.state_fingerprint(self.model.state_dict())
        name = f'development-{self.cursor.steps:09d}-{pending["sha256"][:16]}'
        manifest_path = self.output / (name + '.json')
        if manifest_path.exists():
            manifest = core.read_json(manifest_path)
            policy = self._verify_evaluation(manifest, pending, fingerprint)
        else:
            part = self.data.parts['development']
            rows = len(part['y'])
            scores, probabilities = np.empty(rows, np.float32), np.empty((rows, 5), np.float32)
            before, training = core.cpu_copy(core.rng_state()), self.model.training
            try:
                self.model.eval()
                with torch.inference_mode():
                    for start in range(0, rows, self.config['batch_size']):
                        if stop() or clock() >= deadline:
                            return False
                        end = min(start + self.config['batch_size'], rows)
                        batch = self.data.batch('development', np.arange(start, end), self.device)
                        logits = self.model(batch[0], batch[1])
                        scores[start:end] = core.anomaly_scores(logits).cpu().numpy()
                        probabilities[start:end] = core.branch_probabilities(logits).cpu().numpy()
                if stop() or clock() >= deadline:
                    return False
            finally:
                core.restore_rng(before)
                self.model.train(training)
            arrays = {'row_ordinal': np.arange(rows, dtype=np.int64), 'y': np.array(part['y']),
                      'subtype': np.array(part['subtype']), 'tick': np.array(part['tick']),
                      'score': scores, 'probabilities': probabilities}
            score_path = self.output / (name + '-' + uuid.uuid4().hex[:12] + '.npz')
            if score_path.exists():
                raise FileExistsError(score_path)
            temporary = score_path.with_suffix('.partial')
            with temporary.open('xb') as stream:
                np.savez(stream, **arrays)
                stream.flush()
                os.fsync(stream.fileno())
            os.replace(temporary, score_path)
            policy = select_policy(part['y'], scores, part['subtype'])
            manifest = {'version': 'card-feedback-development-v1', 'update': self.cursor.steps,
                        'contract': self.contract, 'pending_checkpoint': pending, 'model_fingerprint': fingerprint,
                        'sources': self.protocol['sources'], 'development_source': self.data.contract['splits']['development'],
                        'preprocessing_sha256': self.protocol['data_plan']['preprocessing_sha256'],
                        'scores': file_ref(score_path), 'arrays': {key: {'shape': list(value.shape), 'dtype': value.dtype.str}
                                                                 for key, value in arrays.items()},
                        'policy': policy, 'diagnostics': development_diagnostics(part, scores, policy),
                        'deployment_ready': False}
            self._verify_evaluation(manifest, pending, fingerprint)
            if stop() or clock() >= deadline:
                return False
            self._crash_point('before_manifest')
            core.atomic_json(manifest_path, manifest)
        if stop() or clock() >= deadline:
            return False
        self._crash_point('after_manifest')
        entry = {'update': self.cursor.steps, 'manifest': file_ref(manifest_path), 'pending': pending,
                 'model_fingerprint': fingerprint, 'policy': policy}
        self.progress['history'].append(entry)
        selected = policy['selected']
        if selected is not None:
            best = self.progress['best']
            if best is None or selected['alerts'] < best['policy']['selected']['alerts']:
                self.progress['best'] = entry
        self.phase = Training(self.cursor.steps)
        self._checkpoint()
        return True

    def _crash_point(self, point):
        pass

    def run_segment(self, budget=SegmentBudget(), *, stop=lambda: False, clock=time.monotonic):
        lock = self.output / 'writer.lock'
        if not lock.exists() or core.read_json(lock).get('token') != self.writer_token:
            raise ValueError('Writer context has closed or changed')
        self.prepared.read(self.prepared.root, expected_sha256=self.prepared.contract_sha256)
        if runtime_environment(self.device, torch.get_num_threads()) != self.contract['environment']:
            raise ValueError('Live execution environment changed')
        if self.failed:
            raise ValueError('Failed live state cannot continue')
        started = clock()
        deadline, first_step, first_row = started + budget.seconds, self.cursor.steps, self.cursor.processed_rows
        core.restore_rng(self.rng)
        status = 'paused_budget'
        try:
            while True:
                if stop():
                    status = 'paused_stop'
                    break
                if clock() >= deadline:
                    break
                if isinstance(self.phase, PendingEvaluation):
                    if not self._evaluate(deadline, stop, clock):
                        status = 'paused_stop' if stop() else 'paused_budget'
                        break
                if budget.updates is not None and self.cursor.steps - first_step >= budget.updates:
                    break
                if stop() or clock() >= deadline:
                    status = 'paused_stop' if stop() else 'paused_budget'
                    break
                if not len(self.cursor.peek()):
                    self.cursor.finish_pass()
                indices = self.cursor.peek()
                loss, norm = core.optimize(self.model, self.optimizer, self.data.batch('fit', indices, self.device))
                self.cursor.commit(len(indices))
                self.progress['losses'].append(loss)
                self.progress['gradient_norms'].append(norm)
                self.rng = core.cpu_copy(core.rng_state())
                if self.cursor.steps % self.config['evaluation_interval'] == 0:
                    self.phase = PendingEvaluation(self.cursor.steps)
                    self._checkpoint()
        except (FloatingPointError, RuntimeError) as error:
            self.failed = True
            core.atomic_json(self.output / 'failure.json', {'error': str(error), 'last_valid_checkpoint': self.pointer,
                             'unpublished_updates': self.cursor.steps, 'automatic_resume_allowed': False})
            status = 'numerical_failure'
        if not self.failed and not isinstance(self.phase, PendingEvaluation):
            self._checkpoint()
        result = SegmentResult(status, self.pointer.copy(), self.cursor.steps, self.cursor.processed_rows,
                               self.cursor.steps - first_step, self.cursor.processed_rows - first_row,
                               tuple(entry['update'] for entry in self.progress['history']), clock() - started)
        core.atomic_json(self.output / ('segment-' + uuid.uuid4().hex + '.json'),
                         {**asdict(result), 'contract': self.contract, 'starting_updates': first_step,
                          'budget': asdict(budget), 'completed_sampled_passes': self.cursor.pass_index})
        return result
