"""Bounded, resumable TabM training on the verified C2 fit/development splits.

No network, Drive mount, paid fallback, calibration tuning or evaluation fitting.
Run in the free Colab GPU runtime; download the returned checkpoint archive.
"""
from __future__ import annotations
import argparse
import copy
from datetime import datetime, timezone
import gc
import hashlib
import importlib.metadata
import json
import os
from pathlib import Path
import platform
import random
import time
import uuid
import warnings
import zipfile

os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG', ':4096:8')
import numpy as np
import torch
from sklearn.metrics import average_precision_score, log_loss, roc_auc_score
from tabm import TabM
from rtdl_num_embeddings import PiecewiseLinearEmbeddings
from colab_data_bundle import DatasetBundle, sha
from tabm_training_state import EpochCursor, fit_piecewise_bins

VERSION = 'fraud-tabm-training-v1'


def atomic_json(path, value):
    path = Path(path)
    temporary = path.with_suffix(path.suffix+'.tmp')
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False)+'\n', encoding='utf-8')
    os.replace(temporary, path)


def environment():
    return {'python': platform.python_version(), 'numpy': np.__version__,
            **{name: str(importlib.metadata.version(name))
               for name in ('torch', 'tabm', 'rtdl-num-embeddings', 'scikit-learn')},
            'gpu': torch.cuda.get_device_name(0), 'cuda': str(torch.version.cuda)}


def seed_all(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def rng_state():
    nr = np.random.get_state()
    return {'python': random.getstate(), 'numpy': [nr[0], nr[1].tolist(), *nr[2:]],
            'torch': torch.get_rng_state(), 'cuda': torch.cuda.get_rng_state_all()}


def restore_rng(state):
    random.setstate(state['python'])
    nr = state['numpy']
    np.random.set_state((nr[0], np.asarray(nr[1], dtype=np.uint32), *nr[2:]))
    torch.set_rng_state(state['torch'].cpu())
    torch.cuda.set_rng_state_all([s.cpu() for s in state['cuda']])


def cpu_copy(value):
    if isinstance(value, torch.Tensor):
        return value.detach().cpu().clone()
    if isinstance(value, dict):
        return {k: cpu_copy(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return type(value)(cpu_copy(v) for v in value)
    return copy.deepcopy(value)


class FraudTabM(torch.nn.Module):
    def __init__(self, spec):
        super().__init__()
        self.k = spec['k']
        # asinh is also applied at inference: no model-specific server shortcut.
        # The explicit constant intervals are recorded in model_spec.json.
        with warnings.catch_warnings():
            warnings.filterwarnings('ignore', message='.*just two bin edges.*')
            embeddings = PiecewiseLinearEmbeddings(
                [torch.tensor(b, dtype=torch.float32) for b in spec['bins']],
                spec['d_embedding'], activation=False, version='B')
        self.tabm = TabM.make(n_num_features=spec['n_num_features'],
                              cat_cardinalities=spec['cat_cardinalities'], d_out=2,
                              num_embeddings=embeddings, k=spec['k'],
                              n_blocks=spec['n_blocks'], d_block=spec['d_block'],
                              dropout=spec['dropout'])

    def forward(self, numbers, categories):
        return self.tabm(torch.asinh(numbers), categories)


class TrainingData:
    def __init__(self, bundle):
        self.bundle = bundle
        # Only these two splits are read by model optimization/selection.
        self.parts = {name: bundle.arrays(name) for name in ('fit', 'development')}

    def batch(self, split, indices):
        arrays = self.parts[split]
        num, cat = self.bundle.pre.transform_encoded(arrays['x_num'][indices], arrays['x_cat'][indices])
        labels = np.array(arrays['y'][indices], dtype=np.int64, copy=True)
        result = [torch.from_numpy(np.ascontiguousarray(v)).pin_memory()
                  for v in (num, cat, labels)]
        return [v.to('cuda', non_blocking=True) for v in result]


def fresh(spec, config):
    model = FraudTabM(spec).cuda()
    optimizer = torch.optim.AdamW(model.parameters(), lr=config['learning_rate'],
                                  weight_decay=config['weight_decay'])
    scaler = torch.amp.GradScaler('cuda', enabled=config['precision']=='fp16', init_scale=1024.)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode='max', factor=0.5, patience=3, min_lr=1e-5)
    return model, optimizer, scaler, scheduler


def optimize(objects, batch, precision, class_weights):
    model, optimizer, scaler, _ = objects
    x, c, y = batch
    model.train()
    for _ in range(8):
        before = torch.cuda.get_rng_state()
        optimizer.zero_grad(set_to_none=True)
        with torch.autocast('cuda', dtype=torch.float16, enabled=precision=='fp16'):
            logits = model(x, c)
            # Train each ensemble member independently; average probabilities only at inference.
            target = y[:, None].expand(-1, model.k).reshape(-1)
            loss = torch.nn.functional.cross_entropy(logits.float().reshape(-1, 2), target,
                                                      weight=class_weights)
        if not torch.isfinite(loss):
            raise FloatingPointError('Non-finite training loss; cursor not advanced')
        scaler.scale(loss).backward()
        scaler.unscale_(optimizer)
        norm = torch.nn.utils.clip_grad_norm_(model.parameters(), 1., error_if_nonfinite=False)
        old_scale = scaler.get_scale()
        if not torch.isfinite(norm) and not scaler.is_enabled():
            raise FloatingPointError('Non-finite full-precision gradient; cursor not advanced')
        scaler.step(optimizer)
        scaler.update()
        if scaler.get_scale() < old_scale:
            # AMP skipped this update. Retry the same rows and dropout draws.
            torch.cuda.set_rng_state(before)
            continue
        return float(loss.detach().cpu())
    raise FloatingPointError('Eight AMP retries failed; cursor not advanced')


@torch.inference_mode()
def score_development(model, data, batch_size, precision):
    model.eval()
    labels = np.asarray(data.parts['development']['y'])
    scores = np.empty(len(labels), dtype=np.float32)
    for start in range(0, len(labels), batch_size):
        x, c, _ = data.batch('development', slice(start, start+batch_size))
        with torch.autocast('cuda', dtype=torch.float16, enabled=precision=='fp16'):
            scores[start:start+len(x)] = model(x, c).float().softmax(-1).mean(1)[:, 1].cpu().numpy()
    if not np.isfinite(scores).all() or len(np.unique(labels)) != 2:
        raise ValueError('Development probabilities/labels invalid')
    return {'average_precision': float(average_precision_score(labels, scores)),
            'roc_auc': float(roc_auc_score(labels, scores)),
            'log_loss': float(log_loss(labels, scores, labels=[0, 1])),
            'rows': len(labels), 'positives': int(labels.sum()),
            'scope': 'development_only_not_final_or_real_fraud_performance'}


def save_snapshot(output, objects, cursor, progress, contract, spec, best):
    model, optimizer, scaler, scheduler = objects
    name = f'checkpoint-e{cursor.epoch:03d}-s{cursor.steps:08d}-{uuid.uuid4().hex[:8]}.pt'
    path = output/name
    temporary = path.with_suffix('.partial')
    torch.save({'model': model.state_dict(), 'optimizer': optimizer.state_dict(),
                'scaler': scaler.state_dict(), 'scheduler': scheduler.state_dict(),
                'rng': rng_state(), 'cursor': cursor.state_dict(), 'progress': progress,
                'contract': contract, 'model_spec': spec, 'best_model': best}, temporary)
    os.replace(temporary, path)
    pointer = {'file': path.name, 'sha256': sha(path), 'bytes': path.stat().st_size}
    atomic_json(output/'latest.json', pointer)
    return pointer


def load_snapshot(output, contract):
    pointer = json.loads((output/'latest.json').read_text(encoding='utf-8'))
    if Path(pointer['file']).name != pointer['file']:
        raise ValueError('Invalid checkpoint pointer')
    path = output/pointer['file']
    if path.stat().st_size != pointer['bytes'] or sha(path) != pointer['sha256']:
        raise ValueError('Checkpoint hash/size mismatch')
    saved = torch.load(path, map_location='cpu', weights_only=True)
    if saved['contract'] != contract:
        raise ValueError('Data, implementation, environment or configuration changed; refusing resume')
    return saved


def restore_objects(objects, saved):
    for item, key in zip(objects, ('model', 'optimizer', 'scaler', 'scheduler')):
        item.load_state_dict(saved[key])
    restore_rng(saved['rng'])


def assert_same(expected, actual):
    if isinstance(expected, torch.Tensor):
        torch.testing.assert_close(expected.cpu(), actual.cpu(), atol=1e-6, rtol=0)
    elif isinstance(expected, dict):
        if expected.keys() != actual.keys():
            raise AssertionError('Restored state keys differ')
        for key in expected:
            assert_same(expected[key], actual[key])
    elif isinstance(expected, (list, tuple)):
        if len(expected) != len(actual):
            raise AssertionError('Restored state lengths differ')
        for a, b in zip(expected, actual):
            assert_same(a, b)
    elif expected != actual:
        raise AssertionError('Restored state values differ')


def actual_resume_audit(output, objects, data, cursor, progress, contract, spec, best, weights):
    """Compare one real next update uninterrupted vs restored; keep only restored branch."""
    save_snapshot(output, objects, cursor, progress, contract, spec, best)
    indices = cursor.peek()
    batch = data.batch('fit', indices)
    expected_loss = optimize(objects, batch, contract['config']['precision'], weights)
    expected = cpu_copy([obj.state_dict() for obj in objects])
    expected_rng = cpu_copy(rng_state())
    saved = load_snapshot(output, contract)
    restore_objects(objects, saved)
    restored_cursor = EpochCursor(**saved['cursor'])
    np.testing.assert_array_equal(indices, restored_cursor.peek())
    actual_loss = optimize(objects, batch, contract['config']['precision'], weights)
    assert_same(expected, [obj.state_dict() for obj in objects])
    assert_same(expected_rng, rng_state())
    if abs(expected_loss-actual_loss) > 1e-6:
        raise AssertionError('Restored next-update loss differs')
    cursor.commit(len(indices))
    progress['epoch_loss_sum'] += actual_loss*len(indices)
    progress['epoch_loss_rows'] += len(indices)
    report = {'passed': True, 'sample_order_equal': True, 'rng_equal': True,
              'model_optimizer_scaler_scheduler_equal_atol': 1e-6,
              'next_update_loss_abs_difference': abs(expected_loss-actual_loss),
              'reference_branch_discarded': True, 'effective_optimizer_updates': 1,
              'physical_optimizer_updates': 2, 'actual_fit_rows': len(indices)}
    progress['resume_audit'] = report
    atomic_json(output/'resume-audit.json', report)
    save_snapshot(output, objects, cursor, progress, contract, spec, best)
    return report


def profile(data, spec, output, seed):
    results = []
    n = len(data.parts['fit']['y'])
    for precision, size in (('fp32', 512), ('fp16', 512), ('fp16', 1024), ('fp16', 2048)):
        seed_all(seed)
        gc.collect()
        torch.cuda.empty_cache()
        config = {'learning_rate': .002, 'weight_decay': .0003, 'precision': precision}
        objects = None
        try:
            objects = fresh(spec, config)
            indices = np.random.default_rng(seed).choice(n, size=size*8, replace=False)
            probe = data.batch('fit', indices[:min(size, 256)])
            objects[0].eval()
            with torch.inference_mode():
                reference = objects[0](*probe[:2]).float().softmax(-1).mean(1)
                with torch.autocast('cuda', dtype=torch.float16, enabled=precision=='fp16'):
                    reduced = objects[0](*probe[:2]).float().softmax(-1).mean(1)
                delta = float((reference-reduced).abs().max().cpu())
            del probe, reference, reduced
            for i in range(2):
                optimize(objects, data.batch('fit', indices[i*size:(i+1)*size]), precision, None)
            torch.cuda.synchronize()
            torch.cuda.reset_peak_memory_stats()
            start = time.perf_counter()
            for i in range(2, 8):
                optimize(objects, data.batch('fit', indices[i*size:(i+1)*size]), precision, None)
            torch.cuda.synchronize()
            elapsed = time.perf_counter()-start
            reserved = torch.cuda.max_memory_reserved()
            results.append({'precision': precision, 'batch_size': size, 'passed': delta <= .005,
                            'initial_probability_max_abs_difference': delta,
                            'rows_per_second': 6*size/elapsed,
                            'peak_reserved_mib': reserved/2**20,
                            'within_memory_budget': reserved < torch.cuda.get_device_properties(0).total_memory*.6})
        except torch.cuda.OutOfMemoryError as exc:
            results.append({'precision': precision, 'batch_size': size, 'passed': False,
                            'reason': 'cuda_oom', 'message': str(exc)[:200]})
        finally:
            objects = None
            gc.collect()
            torch.cuda.empty_cache()
        print(json.dumps({'actual_data_profile': results[-1]}), flush=True)
    eligible = [r for r in results if r['passed'] and r['within_memory_budget']]
    if not eligible:
        raise RuntimeError('No measured stable execution profile; paid fallback disabled')
    fastest = max(r['rows_per_second'] for r in eligible)
    selected = min((r for r in eligible if r['rows_per_second'] >= fastest*.95),
                   key=lambda r: r['batch_size'])
    report = {'results': results, 'selected': selected, 'input': 'actual_fit_rows',
              'bundle_contract_sha256': sha(data.bundle.root/'bundle.json'),
              'model_spec_sha256': hashlib.sha256(json.dumps(spec, sort_keys=True).encode()).hexdigest(),
              'profile_models_discarded': True, 'accuracy_comparison': False,
              'includes_cpu_preprocessing_and_host_to_device': True}
    atomic_json(output/'profile.json', report)
    return report


def checkpoint_archive(output):
    pointer = json.loads((output/'latest.json').read_text(encoding='utf-8'))
    target = output.parent/(output.name+'-checkpoint-'+uuid.uuid4().hex[:8]+'.zip')
    names = ['latest.json', pointer['file'], 'training-report.json', 'model_spec.json',
             'preprocessing.json', 'bundle.json', 'profile.json', 'resume-audit.json',
             'train_tabm_colab.py', 'tabm_training_state.py']
    with zipfile.ZipFile(target, 'x', compression=zipfile.ZIP_DEFLATED, compresslevel=1) as archive:
        for name in names:
            source = output/name
            if source.exists():
                archive.write(source, name)
    atomic_json(target.with_suffix('.json'), {'file': target.name, 'sha256': sha(target),
                                            'bytes': target.stat().st_size})
    return target


def restore_training_archive(archive, expected_sha256, destination):
    """Restore a previously downloaded checkpoint; never execute its code."""
    archive, destination = Path(archive), Path(destination)
    if not expected_sha256 or sha(archive) != expected_sha256:
        raise ValueError('Downloaded checkpoint archive SHA-256 mismatch')
    if destination.exists():
        raise FileExistsError('Restore into a new folder; existing training is preserved')
    with zipfile.ZipFile(archive) as source:
        items = source.infolist()
        if (len(items) > 20 or len({i.filename for i in items}) != len(items)
                or sum(i.file_size for i in items) > 2*2**30):
            raise ValueError('Invalid checkpoint archive size/members')
        for item in items:
            if (Path(item.filename).name != item.filename or '/' in item.filename
                    or '\\' in item.filename or ':' in item.filename or item.flag_bits & 1
                    or item.filename in ('', '.', '..')):
                raise ValueError('Unsafe checkpoint archive member')
        destination.mkdir(parents=True)
        for item in items:
            # Exclusive regular files: symlinks are not recreated by extraction.
            with source.open(item) as stream, (destination/item.filename).open('xb') as target:
                import shutil
                shutil.copyfileobj(stream, target, length=2**20)
    pointer = json.loads((destination/'latest.json').read_text())
    if Path(pointer['file']).name != pointer['file'] or sha(destination/pointer['file']) != pointer['sha256']:
        raise ValueError('Restored checkpoint payload hash mismatch')
    return destination


def train(bundle_root, output, max_seconds=1200, max_epochs=50, patience=8,
          seed=20261015, class_weight='none', resume=True):
    if (max_seconds < 30 or max_epochs < 1 or patience < 1 or seed < 0
            or class_weight not in ('none', 'sqrt')):
        raise ValueError('Invalid bounded training configuration')
    if not torch.cuda.is_available():
        raise RuntimeError('Free Colab CUDA GPU required; no paid fallback')
    torch.set_num_threads(min(2, os.cpu_count() or 1))
    torch.use_deterministic_algorithms(True)
    torch.backends.cuda.matmul.allow_tf32 = False
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    bundle = DatasetBundle(bundle_root)
    data = TrainingData(bundle)
    fit_rows = len(data.parts['fit']['y'])
    positive = int(np.sum(data.parts['fit']['y']))
    if not 0 < positive < fit_rows:
        raise ValueError('Fit labels must contain both classes')
    env = environment()
    config = {'seed': seed, 'max_epochs': max_epochs, 'patience': patience,
              'min_improvement': 1e-5, 'learning_rate': .002, 'weight_decay': .0003,
              'class_weight': class_weight, 'selection_metric': 'development_average_precision',
              'numeric_transform': 'asinh_then_fit_quantile_PLE_B',
              'sampling': 'every_fit_row_once_per_epoch_no_drop_last_no_resampling'}
    sample_indices = np.random.default_rng(seed).choice(fit_rows, min(50000, fit_rows), replace=False)
    sample, _ = bundle.pre.transform_encoded(data.parts['fit']['x_num'][sample_indices],
                                             data.parts['fit']['x_cat'][sample_indices])
    bins, constants = fit_piecewise_bins(sample, 48)
    del sample
    spec = {'n_num_features': bundle.contract['numerical_width_with_masks'],
            'cat_cardinalities': bundle.pre.category_cardinalities, 'bins': bins,
            'constant_sample_features': constants, 'bin_fit_rows': len(sample_indices),
            'bin_fit_scope': 'deterministic_fit_only_sample_no_labels',
            'k': 32, 'n_blocks': 3, 'd_block': 256, 'dropout': .1, 'd_embedding': 12,
            'numeric_transform': 'torch.asinh_before_PLE'}
    if (output/'profile.json').exists():
        measured_profile = json.loads((output/'profile.json').read_text())
        if (measured_profile['bundle_contract_sha256'] != sha(bundle.root/'bundle.json')
                or measured_profile['model_spec_sha256'] != hashlib.sha256(
                    json.dumps(spec, sort_keys=True).encode()).hexdigest()):
            raise ValueError('Saved throughput profile belongs to different inputs/model')
    else:
        measured_profile = profile(data, spec, output, seed)
    config.update({key: measured_profile['selected'][key] for key in ('batch_size', 'precision')})
    contract = {'version': VERSION, 'domain': bundle.contract['domain'],
                'variant': bundle.contract['variant'], 'bundle_sha256': sha(Path(bundle_root)/'bundle.json'),
                'preprocessing_sha256': sha(Path(bundle_root)/'preprocessing.json'),
                'trainer_sha256': sha(__file__),
                'sampler_sha256': sha(Path(__file__).with_name('tabm_training_state.py')),
                'environment': env, 'config': config}
    atomic_json(output/'model_spec.json', spec)
    for name in ('preprocessing.json', 'bundle.json'):
        (output/name).write_bytes((Path(bundle_root)/name).read_bytes())
    for name in ('train_tabm_colab.py', 'tabm_training_state.py'):
        (output/name).write_bytes(Path(__file__).with_name(name).read_bytes())
    seed_all(seed)
    objects = fresh(spec, config)
    cursor = EpochCursor(fit_rows, config['batch_size'], seed)
    progress = {'history': [], 'best_average_precision': -1., 'best_epoch': None,
                'bad_epochs': 0, 'epoch_loss_sum': 0., 'epoch_loss_rows': 0,
                'resume_audit': None, 'training_seconds': 0.}
    best = None
    if (output/'latest.json').exists():
        if not resume:
            raise FileExistsError('Existing training preserved; use resume or a new output folder')
        saved = load_snapshot(output, contract)
        if saved['model_spec'] != spec:
            raise ValueError('Model representation changed; refusing resume')
        restore_objects(objects, saved)
        cursor = EpochCursor(**saved['cursor'])
        progress, best = saved['progress'], saved['best_model']
        del saved
    weights = (torch.tensor([1., ((fit_rows-positive)/positive)**.5], device='cuda')
               if class_weight=='sqrt' else None)
    start = last_save = time.monotonic()
    status = 'paused_chunk_budget'
    try:
        if progress['resume_audit'] is None:
            print(json.dumps({'actual_resume_audit': actual_resume_audit(
                output, objects, data, cursor, progress, contract, spec, best, weights)}), flush=True)
        while cursor.epoch < max_epochs and progress['bad_epochs'] < patience:
            if time.monotonic()-start >= max_seconds:
                break
            indices = cursor.peek()
            if len(indices):
                loss = optimize(objects, data.batch('fit', indices), config['precision'], weights)
                cursor.commit(len(indices))
                progress['epoch_loss_sum'] += loss*len(indices)
                progress['epoch_loss_rows'] += len(indices)
            if cursor.offset == fit_rows:
                metrics = score_development(objects[0], data, config['batch_size'], config['precision'])
                ap = metrics['average_precision']
                row = {'epoch': cursor.epoch+1, 'optimizer_steps': cursor.steps,
                       'processed_fit_rows': cursor.processed_rows,
                       'training_loss': progress['epoch_loss_sum']/progress['epoch_loss_rows'],
                       'development': metrics, 'learning_rate': objects[1].param_groups[0]['lr']}
                progress['history'].append(row)
                if ap > progress['best_average_precision']+config['min_improvement']:
                    progress.update(best_average_precision=ap, best_epoch=cursor.epoch+1, bad_epochs=0)
                    best = cpu_copy(objects[0].state_dict())
                else:
                    progress['bad_epochs'] += 1
                objects[3].step(ap)
                cursor.finish_epoch()
                progress['epoch_loss_sum'] = 0.
                progress['epoch_loss_rows'] = 0
                print(json.dumps(row), flush=True)
                save_snapshot(output, objects, cursor, progress, contract, spec, best)
                last_save = time.monotonic()
            elif time.monotonic()-last_save >= 300:
                save_snapshot(output, objects, cursor, progress, contract, spec, best)
                last_save = time.monotonic()
        if progress['bad_epochs'] >= patience:
            status = 'completed_early_stopping'
        elif cursor.epoch >= max_epochs:
            status = 'completed_epoch_cap'
    except KeyboardInterrupt:
        status = 'paused_user_interrupt'
    except Exception as exc:
        # Last committed cursor is authoritative. Never claim an uncommitted update.
        status = 'failed'
        atomic_json(output/'failure.json', {'type': type(exc).__name__, 'message': str(exc)})
        raise
    finally:
        progress['training_seconds'] += time.monotonic()-start
        pointer = save_snapshot(output, objects, cursor, progress, contract, spec, best)
        report = {'version': VERSION, 'recorded_at_utc': datetime.now(timezone.utc).isoformat(),
                  'status': status, 'contract': contract, 'cursor': cursor.state_dict(),
                  'progress': progress, 'fit_rows': fit_rows, 'fit_positives': positive,
                  'unique_fit_rows_used': fit_rows if cursor.epoch else cursor.offset,
                  'all_fit_rows_seen': cursor.epoch > 0, 'checkpoint': pointer,
                  'calibration_or_evaluation_used_for_training_selection': False,
                  'development_is_final_accuracy': False, 'real_fraud_validation': False,
                  'deployment_ready': False, 'drive_mounted': False, 'paid_services_used': False}
        atomic_json(output/'training-report.json', report)
        archive = checkpoint_archive(output)
        print(json.dumps({'checkpoint_archive': str(archive), 'status': status,
                          'completed_epochs': cursor.epoch, 'optimizer_steps': cursor.steps,
                          'best_development_average_precision': progress['best_average_precision']}), flush=True)
    return {'report': report, 'archive': str(archive)}


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--bundle', required=True, type=Path)
    parser.add_argument('--output', required=True, type=Path)
    parser.add_argument('--max-seconds', type=int, default=1200)
    parser.add_argument('--max-epochs', type=int, default=50)
    parser.add_argument('--patience', type=int, default=8)
    parser.add_argument('--class-weight', choices=['none', 'sqrt'], default='none')
    args = parser.parse_args()
    train(args.bundle, args.output, args.max_seconds, args.max_epochs, args.patience,
          class_weight=args.class_weight)
