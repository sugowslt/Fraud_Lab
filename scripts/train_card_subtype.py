"""Bounded, opt-in five-class TabM training on retained card fit/development data."""
from __future__ import annotations

import argparse
import json
import math
import os
from pathlib import Path
import signal
import threading
import time


def train(bundle, spec_path, plan_path, plan_sha256, output, *, device='cpu', threads=2,
          max_seconds=1200, engineering_updates=None, stop_event=None):
    os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG', ':4096:8')
    import numpy as np
    import torch
    import card_subtype_training as core
    from tabm_training_state import EpochCursor

    started = time.perf_counter()
    if not 1 <= threads <= 16 or not 1 <= max_seconds <= 1200:
        raise ValueError('Bounded threads and at most1200seconds required')
    if engineering_updates is not None and (type(engineering_updates) is not int or not 1 <= engineering_updates <= 8):
        raise ValueError('Engineering pilot requires1..8effective updates per segment')
    if device not in ('cpu', 'cuda'):
        raise ValueError('Unsupported device')
    if device == 'cuda' and (not torch.cuda.is_available() or torch.cuda.get_device_name(0) != 'Tesla T4'):
        raise ValueError('Only the existing T4 GPU0 profile is supported; no resource allocation or paid fallback')
    bundle, spec_path, plan_path, output = map(lambda p: Path(p).resolve(), (bundle, spec_path, plan_path, output))
    if output.is_relative_to(bundle) or bundle.is_relative_to(output) or output in (spec_path.parent, plan_path.parent):
        raise ValueError('Output must be separate from source inputs')
    if core.sha(plan_path) != plan_sha256:
        raise ValueError('Frozen plan hash differs')
    plan = core.read_json(plan_path)
    if plan['version'] != core.PLAN_VERSION or plan['spec_sha256'] != core.sha(spec_path):
        raise ValueError('Plan/model specification differs')
    config = plan['training_config']
    required = {'learning_rate', 'weight_decay', 'batch_size', 'seed', 'max_epochs', 'patience', 'min_improvement'}
    if set(config) != required or not all(math.isfinite(config[k]) for k in ('learning_rate', 'weight_decay', 'min_improvement')) or config['learning_rate'] <= 0 or config['weight_decay'] < 0:
        raise ValueError('Invalid optimizer configuration')
    if any(type(config[k]) is not int or config[k] < 1 for k in ('batch_size', 'max_epochs', 'patience')) or type(config['seed']) is not int or config['seed'] < 0 or config['min_improvement'] <= 0:
        raise ValueError('Invalid epoch/selection configuration')
    spec = core.read_json(spec_path)
    for name, version in plan.get('library_versions', {}).items():
        if core.importlib.metadata.version(name).split('+')[0] != version:
            raise ValueError('Pinned library differs: ' + name)
    if spec['n_num_features'] != 268 or len(spec['cat_cardinalities']) != 15 or spec['k'] != 32:
        raise ValueError('Frozen268numeric+15categorical,32branch model required')
    baseline = plan['baseline_development_floor']
    if set(baseline['type_recalls']) != {'3', '5', '9', '17'} or not 0 < baseline['recall'] <= 1 or not all(0 < v <= 1 for v in baseline['type_recalls'].values()):
        raise ValueError('Explicit baseline non-regression floors required')
    if not plan.get('synthetic_only', False):
        if config != {'learning_rate': .002, 'weight_decay': .0003, 'batch_size': 1024, 'seed': 20261015,
                       'max_epochs': 50, 'patience': 12, 'min_improvement': 1e-5}:
            raise ValueError('Financial experiment controls must remain fixed')
    torch.set_num_threads(threads)
    torch.use_deterministic_algorithms(True)
    torch.backends.cuda.matmul.allow_tf32 = False
    sources = ['card_subtype_training.py', 'train_card_subtype.py', 'card_tabm_model.py',
               'tabm_training_state.py', 'tabular_preprocessing.py']
    contract = {'version': 'card-subtype-training-contract-v1', 'plan_sha256': plan_sha256,
                'bundle_sha256': plan['bundle_sha256'], 'preprocessing_sha256': plan['preprocessing_sha256'],
                'spec_sha256': plan['spec_sha256'], 'environment': core.environment(device, threads),
                'source_sha256': {n: core.sha(Path(__file__).with_name(n)) for n in sources},
                'execution_mode': 'engineering_pilot' if engineering_updates is not None else 'full_training',
                'classes': list(core.SOURCE_TYPES), 'precision': 'fp32', 'loss': 'weighted_branch_CE_sum_over_row_weight_sum',
                'gradient_clip_norm': 1., 'synthetic_only': bool(plan.get('synthetic_only', False))}
    data = core.CardTrainingData(bundle, plan)
    if output.exists() and not (output / 'latest.json').exists():
        raise FileExistsError('Use a new output or a verified resumable checkpoint; existing files preserved')
    resuming = output.exists()
    if resuming:
        previous = core.read_json(output / 'training-report.json')
        if previous['status'] not in ('paused_chunk_budget', 'paused_update_budget', 'paused_stop_request', 'paused_development_budget'):
            raise ValueError('Terminal or failed runs cannot resume automatically')
        saved = core.load_checkpoint(output, contract)
        if saved['spec'] != spec or saved['cursor'] != previous['cursor'] or saved['progress'] != previous['progress']:
            raise ValueError('Checkpoint and training report disagree')
        initialization = core.read_json(output / 'initialization.json')
        if core.sha(output / 'paired-initialization.pt') != initialization['file_sha256']:
            raise ValueError('Paired initialization evidence changed')
        for name, expected in {**contract['source_sha256'], 'experiment-plan.json': plan_sha256,
                               'model_spec.json': contract['spec_sha256'], 'bundle.json': contract['bundle_sha256'],
                               'preprocessing.json': contract['preprocessing_sha256']}.items():
            if core.sha(output / name) != expected:
                raise ValueError('Preserved recovery source changed: ' + name)
        core.seed_all(config['seed'])
        model = core.FiveClassTabM(spec).to(device)
    else:
        model, initial = core.paired_initialization(spec, config['seed'])
        model = model.to(device)
        output.mkdir(parents=True)
        torch.save(initial, output / 'paired-initialization.pt')
        initialization = {**initial['evidence'], 'file_sha256': core.sha(output / 'paired-initialization.pt')}
        core.atomic_json(output / 'initialization.json', initialization)
        for name in sources:
            (output / name).write_bytes(Path(__file__).with_name(name).read_bytes())
        (output / 'experiment-plan.json').write_bytes(plan_path.read_bytes())
        (output / 'model_spec.json').write_bytes(spec_path.read_bytes())
        (output / 'preprocessing.json').write_bytes((bundle / 'preprocessing.json').read_bytes())
        (output / 'bundle.json').write_bytes((bundle / 'bundle.json').read_bytes())
    optimizer = torch.optim.AdamW(model.parameters(), lr=config['learning_rate'], weight_decay=config['weight_decay'])
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode='max', factor=.5, patience=3, min_lr=1e-5)
    cursor = EpochCursor(len(data.targets['fit']), config['batch_size'], config['seed'])
    progress = {'history': [], 'bad_epochs': 0, 'epoch_loss_sum': 0., 'epoch_loss_rows': 0,
                'best_ap': -1., 'best_key': [-1., -1., -1., -1.], 'reference_branch_updates': 0,
                'resume_audits': [], 'segment_times': [], 'measured_batches': []}
    best = {'AP': None, 'goals': None}
    if resuming:
        core.restore_objects(model, optimizer, scheduler, saved)
        cursor, progress, best = EpochCursor(**saved['cursor']), saved['progress'], saved['best']
        expected_cursor = (len(data.targets['fit']), config['batch_size'], config['seed'])
        if (cursor.rows, cursor.batch_size, cursor.seed) != expected_cursor:
            raise ValueError('Cursor population, batch size or seed changed')
        del saved
    startup_seconds = time.perf_counter() - started
    initial_steps = cursor.steps
    update_limit = initial_steps + engineering_updates if engineering_updates is not None else None
    if update_limit is not None and update_limit > 8:
        raise ValueError('Pilot is limited to8cumulative effective updates; use a separate full-data experiment')
    stop_event = stop_event or threading.Event()
    deadline = started + max_seconds
    last_save = time.perf_counter()
    status = 'paused_chunk_budget'

    def save():
        return core.save_checkpoint(output, model, optimizer, scheduler, cursor, progress, best, contract, spec)

    def commit(loss, count):
        cursor.commit(count)
        progress['epoch_loss_sum'] += loss * count
        progress['epoch_loss_rows'] += count

    # Every attempted update has an already-persisted recovery point.
    save()
    def audit_next_update():
        indices = cursor.peek()
        if not len(indices):
            return
        before = core.load_checkpoint(output, contract)
        batch = data.batch('fit', indices, device)
        begin = time.perf_counter()
        expected_loss, _ = core.optimize(model, optimizer, batch)
        expected = core.cpu_copy((model.state_dict(), optimizer.state_dict(), scheduler.state_dict(), core.rng_state()))
        core.restore_objects(model, optimizer, scheduler, before)
        np.testing.assert_array_equal(indices, EpochCursor(**before['cursor']).peek())
        actual_loss, _ = core.optimize(model, optimizer, batch)
        core.assert_same(expected, (model.state_dict(), optimizer.state_dict(), scheduler.state_dict(), core.rng_state()))
        if expected_loss != actual_loss:
            raise AssertionError('Actual next weighted update differs after restore')
        commit(actual_loss, len(indices))
        progress['reference_branch_updates'] += 1
        progress['resume_audits'].append({'passed': True, 'actual_fit_batch_rows': len(indices),
            'loss_delta': actual_loss - expected_loss, 'exact_model_optimizer_scheduler_RNG': True,
            'effective_updates': 1, 'physical_updates': 2, 'elapsed_seconds': time.perf_counter() - begin})
        save()

    try:
        if not stop_event.is_set() and not (output / 'STOP').exists() and time.perf_counter() < deadline:
            audit_next_update()
        while cursor.epoch < config['max_epochs'] and progress['bad_epochs'] < config['patience']:
            if stop_event.is_set() or (output / 'STOP').exists():
                status = 'paused_stop_request'
                break
            if time.perf_counter() >= deadline:
                break
            if update_limit is not None and cursor.steps >= update_limit:
                status = 'paused_update_budget'
                break
            indices = cursor.peek()
            if len(indices):
                begin = time.perf_counter()
                loss, norm = core.optimize(model, optimizer, data.batch('fit', indices, device))
                elapsed = time.perf_counter() - begin
                commit(loss, len(indices))
                if len(progress['measured_batches']) < 32:
                    progress['measured_batches'].append({'rows': len(indices), 'seconds': elapsed, 'loss': loss, 'gradient_norm_before_clip': norm})
            if cursor.offset == cursor.rows:
                model.eval()
                scores = np.empty(len(data.targets['development']), np.float32)
                complete = True
                with torch.inference_mode():
                    for offset in range(0, len(scores), config['batch_size']):
                        if time.perf_counter() >= deadline or stop_event.is_set() or (output / 'STOP').exists():
                            complete = False
                            break
                        batch = data.batch('development', slice(offset, offset + config['batch_size']), device)
                        values = core.anomaly_scores(model(*batch[:2]))
                        scores[offset:offset+len(values)] = values.cpu().numpy()
                if not complete:
                    status = 'paused_development_budget'
                    break
                dev = data.parts['development']
                policy = core.development_policy(dev['y'], scores, dev['subtype'], baseline)
                key = policy['selection_key']
                ap_better = policy['AP'] > progress['best_ap'] + config['min_improvement']
                goal_better = tuple(key) > tuple(progress['best_key'])
                reset = ap_better or key[0] > progress['best_key'][0] or key[1] > progress['best_key'][1] + config['min_improvement']
                progress['bad_epochs'] = 0 if reset else progress['bad_epochs'] + 1
                if ap_better:
                    progress['best_ap'] = policy['AP']
                    best['AP'] = core.cpu_copy(model.state_dict())
                if goal_better:
                    progress['best_key'] = list(key)
                    best['goals'] = core.cpu_copy(model.state_dict())
                progress['history'].append({'epoch': cursor.epoch+1, 'processed_fit_rows': cursor.processed_rows,
                    'optimizer_steps': cursor.steps, 'development': policy,
                    'training_loss': progress['epoch_loss_sum'] / progress['epoch_loss_rows']})
                scheduler.step(policy['AP'])
                cursor.finish_epoch()
                progress['epoch_loss_sum'], progress['epoch_loss_rows'] = 0., 0
                save()
                print(json.dumps({'completed_epoch': cursor.epoch, 'development_AP': policy['AP'],
                    'non_regression_gate_passed': policy['non_regression_gate_passed']}), flush=True)
            if time.perf_counter() - last_save >= 60:
                save()
                last_save = time.perf_counter()
        if cursor.epoch >= config['max_epochs']:
            status = 'completed_epoch_cap'
        elif progress['bad_epochs'] >= config['patience']:
            status = 'completed_early_stopping'
    except BaseException as exc:
        # Do not replace the last valid snapshot with a partially applied/invalid update.
        core.atomic_json(output / 'failure.json', {'exception_type': type(exc).__name__, 'actual_message': str(exc),
            'last_committed_cursor': cursor.state_dict(), 'latest_pointer_preserved': True})
        core.atomic_json(output / 'training-report.json', {'status': 'failed', 'contract': contract, 'cursor': cursor.state_dict(),
            'deployment_ready': False, 'last_valid_checkpoint': core.read_json(output / 'latest.json')})
        raise
    progress['segment_times'].append({'startup_seconds': startup_seconds, 'total_seconds': time.perf_counter()-started,
        'effective_updates': cursor.steps-initial_steps})
    pointer = save()
    report = {'status': status, 'contract': contract, 'cursor': cursor.state_dict(), 'progress': progress, 'checkpoint': pointer,
              'execution_mode': contract['execution_mode'], 'full_data_training_started': engineering_updates is None and cursor.steps > 0,
              'completed_fit_epochs': cursor.epoch, 'calibration_or_evaluation_arrays_opened': False, 'paid_services_used': False,
              'deployment_ready': False, 'performance_improvement_demonstrated': False}
    core.atomic_json(output / 'training-report.json', report)
    return report


def main():
    parser = argparse.ArgumentParser()
    for name in ('bundle', 'spec', 'plan', 'plan-sha256', 'output'):
        parser.add_argument('--' + name)
    parser.add_argument('--device', choices=('cpu', 'cuda'), default='cpu')
    parser.add_argument('--threads', type=int, default=2)
    parser.add_argument('--max-seconds', type=int, default=1200)
    parser.add_argument('--engineering-updates', type=int)
    parser.add_argument('--authorize-training', action='store_true')
    args = parser.parse_args()
    if not args.authorize_training:
        print('DISARMED: no data read, model loaded, optimizer update or resource allocation.')
        return
    if any(getattr(args, name) is None for name in ('bundle', 'spec', 'plan', 'plan_sha256', 'output')):
        parser.error('Authorized execution requires bundle, spec, plan, plan-sha256 and a separate output')
    stop = threading.Event()
    signal.signal(signal.SIGINT, lambda *_: stop.set())
    report = train(args.bundle, args.spec, args.plan, args.plan_sha256, args.output, device=args.device,
                   threads=args.threads, max_seconds=args.max_seconds, engineering_updates=args.engineering_updates, stop_event=stop)
    print(json.dumps({'status': report['status'], 'cursor': report['cursor'], 'execution_mode': report['execution_mode'],
                      'deployment_ready': False}), flush=True)


if __name__ == '__main__':
    main()
