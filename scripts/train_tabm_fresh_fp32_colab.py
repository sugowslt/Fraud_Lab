"""C5 fresh FP32 v4: seeded initialization without inherited model or optimizer."""
from __future__ import annotations
import argparse
import gc
import hashlib
import json
from pathlib import Path
import shutil
import time
import uuid
import zipfile
import numpy as np
from colab_data_bundle import DatasetBundle, sha
from tabm_goal_policy import weight_table, development_policy, advance_progress
from tabm_training_state import EpochCursor

BASE_SHA = '0b2a18f7459fbc14ba94fb9cac84349c280f9435a6a0cfbfcbbcb1a5a77d28c9'
SAMPLER_SHA = '11fe13992affd855c37338f01cbcc6f96f195045fe88845ccd11fcdf669c285b'
FROZEN_SOURCES = {'train_tabm_goal_colab.py': 'ca59d44b0e9c2eded3dcc9c3146530ab6e92dfed0af90cbf1896d494c471cf33', 'tabm_goal_policy.py': 'ddf7cadd6fc72b817305a51163d3c0be69923f2ecdf33c2c60973262c8ad8e3e', 'train_tabm_colab.py': '0b2a18f7459fbc14ba94fb9cac84349c280f9435a6a0cfbfcbbcb1a5a77d28c9', 'tabm_training_state.py': '11fe13992affd855c37338f01cbcc6f96f195045fe88845ccd11fcdf669c285b', 'calibrate_c5_colab.py': 'e35bffece03f1fa53dee26e0051de1207f84e606bc31e0614b3f54ef6d04d4d9', 'colab_data_bundle.py': 'd31fcba2b18f6630482ac9c89f0b16e651de3fa923adaaab7c77241435bff70f', 'tabular_preprocessing.py': '49dad0e8d34fef4a46c39407e5285f561fac3747c2990f949c40e544e60a61d9', 'compare_tabm_catboost_colab.py': '763f79b113819a0d339dfaa46a62962fcf033ef56d9ef1972c4bde25a5ce6ac2', 'prepare_c4_development_comparison.py': 'ed3f479bf08c9d95eaa66d58db2b0f1ef4490f11639337818f384baf8788e797', 'train_tabm_stable_colab.py': '891f9aee57903f6b45e6b7f765e938a2add0b014714cd12d297d0ac898141ae0', 'train_tabm_fp32_colab.py': '3542911e48d2f2ddaf57fe75eb04a1668ee8bedf0f0d4be6e60567007652854d'}
FROZEN_PLAN_SHA = 'a7fdf9ca25cf603e8f14b5470a2d269cc758e6910053e79866a92df439f0e0c3'


def optimize(objects, batch, precision, table):
    import torch
    if precision != 'fp32': raise ValueError('Direct FP32 protocol required')
    model,optimizer,scaler,_=objects
    assert not scaler.is_enabled()
    x,c,y,subtype=batch
    weights=torch.where(y==1,table[subtype],1.)
    model.train();optimizer.zero_grad(set_to_none=True)
    before=torch.cuda.get_rng_state()
    with torch.autocast('cuda',enabled=False):
        logits=model(x,c);targets=y[:,None].expand(-1,model.k).reshape(-1)
        per_row=torch.nn.functional.cross_entropy(logits.reshape(-1,2),targets,reduction='none').reshape(-1,model.k).mean(1)
        loss=(per_row*weights).sum()/weights.sum()
    if not bool(torch.isfinite(loss)):
        torch.cuda.set_rng_state(before)
        raise FloatingPointError('Nonfinite FP32 loss; no optimizer step or cursor commit')
    loss.backward()
    norm=torch.nn.utils.clip_grad_norm_(model.parameters(),1.,error_if_nonfinite=False)
    if not bool(torch.isfinite(norm)):
        optimizer.zero_grad(set_to_none=True)
        torch.cuda.set_rng_state(before)
        raise FloatingPointError('Nonfinite FP32 gradient; no optimizer step or cursor commit')
    optimizer.step()
    return float(loss.detach().cpu())


def record_update(progress, objects):
    progress['numerical_stability']['successful_updates']+=1
    progress['numerical_stability']['fp32_updates']+=1


def restore_fp32(objects,saved):
    """Preserve model, optimizer, scheduler and RNG; disable only AMP scaler."""
    import train_tabm_colab as base
    saved=base.cpu_copy(saved)
    objects[0].load_state_dict(saved['model'])
    objects[1].load_state_dict(saved['optimizer'])
    objects[3].load_state_dict(saved['scheduler'])
    assert not objects[2].is_enabled() and objects[2].state_dict()=={}
    base.restore_rng(saved['rng'])


def ensure_finite_state(value, name='state'):
    import torch
    if isinstance(value, torch.Tensor):
        if value.is_floating_point() and not bool(torch.isfinite(value).all()):
            raise FloatingPointError('Nonfinite incoming '+name)
    elif isinstance(value, dict):
        for key, item in value.items(): ensure_finite_state(item, name+'.'+str(key))
    elif isinstance(value, (list, tuple)):
        for i, item in enumerate(value): ensure_finite_state(item, name+'.'+str(i))


def resume_audit(base, output, objects, data, cursor, progress, contract, spec, best, table):
    base.save_snapshot(output, objects, cursor, progress, contract, spec, best)
    indices = cursor.peek();batch = data.batch('fit', indices)
    if not len(indices):
        report={'passed':True,'at_epoch_boundary':True,'next_update_loss_delta':None,
                'effective_updates':0,'physical_updates':0}
        progress['resume_audit']=report;base.atomic_json(output/'resume-audit.json',report)
        return
    expected_loss = optimize(objects, batch, 'fp32', table)
    expected = base.cpu_copy([x.state_dict() for x in objects]);rng = base.cpu_copy(base.rng_state())
    saved = base.load_snapshot(output, contract);restore_fp32(objects, saved)
    np.testing.assert_array_equal(indices, EpochCursor(**saved['cursor']).peek())
    actual_loss = optimize(objects, batch, 'fp32', table)
    base.assert_same(expected, [x.state_dict() for x in objects]);base.assert_same(rng, base.rng_state())
    if abs(expected_loss-actual_loss) > 1e-6:
        raise AssertionError('Restored weighted next update differs')
    cursor.commit(len(indices));record_update(progress, objects);progress['epoch_loss_sum'] += actual_loss*len(indices);progress['epoch_loss_rows'] += len(indices)
    report = {'passed': True, 'next_update_loss_delta': abs(expected_loss-actual_loss),
              'same_order_rng_optimizer_scaler_scheduler': True, 'effective_updates': 1, 'physical_updates': 2}
    progress['resume_audit'] = report;base.atomic_json(output/'resume-audit.json', report)
    base.save_snapshot(output, objects, cursor, progress, contract, spec, best)


def archive_checkpoint(base, output):
    pointer = json.loads((output/'latest.json').read_text())
    _checkpoint_name(pointer['file'])
    if sha(output/pointer['file']) != pointer['sha256'] or (output/pointer['file']).stat().st_size != pointer['bytes']:
        raise ValueError('Checkpoint pointer hash/size differs')
    names = ['latest.json', pointer['file'], 'training-report.json', 'model_spec.json', 'bundle.json', 'preprocessing.json',
             'resume-audit.json', 'experiment-plan.json', 'initialization.json', *source_names()]
    required = set(names)-{'resume-audit.json'}
    if not required.issubset(p.name for p in output.iterdir() if p.is_file()):
        raise ValueError('Required recovery files missing; refusing incomplete archive')
    paths = [output/n for n in names if (output/n).exists()]
    base.atomic_json(output/'archive-manifest.json', {'files': {p.name: {'bytes': p.stat().st_size, 'sha256': sha(p)} for p in paths}})
    target = output.parent/(output.name+'-checkpoint-'+uuid.uuid4().hex[:8]+'.zip')
    with zipfile.ZipFile(target, 'x', zipfile.ZIP_DEFLATED, compresslevel=1) as z:
        for p in paths+[output/'archive-manifest.json']:
            z.write(p, p.name)
    return {'path': str(target), 'sha256': sha(target), 'bytes': target.stat().st_size}


def _checkpoint_name(name):
    if not isinstance(name, str) or not name or name in ('.', '..') or any(c in name for c in ('/', '\\', ':', '\x00')):
        raise ValueError('Unsafe checkpoint archive member')


def restore_goal_archive(archive, expected_sha256, destination):
    """Validate all declared files before extraction. Never execute archive code."""
    archive, destination = Path(archive), Path(destination)
    if not expected_sha256 or sha(archive) != expected_sha256:
        raise ValueError('Goal archive SHA-256 differs')
    if destination.exists():
        raise FileExistsError('Use a new restore directory; existing files preserved')
    with zipfile.ZipFile(archive) as z:
        items = z.infolist()
        if len(items) > 32 or len({i.filename for i in items}) != len(items) or sum(i.file_size for i in items) > 2*2**30:
            raise ValueError('Archive member count/size invalid')
        for item in items:
            _checkpoint_name(item.filename)
            if item.flag_bits & 1:
                raise ValueError('Encrypted member unsupported')
        if 'archive-manifest.json' not in z.namelist() or z.getinfo('archive-manifest.json').file_size > 2**20:
            raise ValueError('Missing/excessive recovery manifest')
        manifest = json.loads(z.read('archive-manifest.json'))['files']
        if set(z.namelist()) != {'archive-manifest.json', *manifest}:
            raise ValueError('Recovery manifest members differ')
        mandatory = {'latest.json', 'training-report.json', 'model_spec.json', 'bundle.json', 'preprocessing.json', 'experiment-plan.json', *source_names()}
        if not mandatory.issubset(manifest):
            raise ValueError('Required recovery files missing')
        for name, item in manifest.items():
            with z.open(name) as src:
                if z.getinfo(name).file_size != item['bytes'] or hashlib.file_digest(src, 'sha256').hexdigest() != item['sha256']:
                    raise ValueError('Recovery member hash/size differs')
        pointer = json.loads(z.read('latest.json'));_checkpoint_name(pointer['file'])
        if pointer['file'] not in manifest or manifest[pointer['file']] != {k: pointer[k] for k in ('bytes', 'sha256')}:
            raise ValueError('Recovery pointer differs from manifest')
        report=json.loads(z.read('training-report.json'))
        if (report.get('contract',{}).get('version')!='fraud-tabm-goal-training-fresh-fp32-v4'
            or 'initialization.json' not in manifest):
            raise ValueError('Fresh-v4 archive required; B/v2/v3 inheritance is forbidden')
        destination.mkdir(parents=True)
        for item in items:
            with z.open(item) as src, (destination/item.filename).open('xb') as dst:
                shutil.copyfileobj(src, dst, length=2**20)
    return destination


def source_names():
    return ['train_tabm_goal_colab.py', 'tabm_goal_policy.py', 'train_tabm_colab.py', 'tabm_training_state.py',
            'calibrate_c5_colab.py', 'colab_data_bundle.py', 'tabular_preprocessing.py',
            'compare_tabm_catboost_colab.py', 'prepare_c4_development_comparison.py', 'train_tabm_stable_colab.py', 'train_tabm_fp32_colab.py', 'train_tabm_fresh_fp32_colab.py']


def train(bundle_root, prior, plan_path, output, candidate, max_seconds=1200, diagnostic=False):
    import torch
    import train_tabm_colab as base
    if sha(Path(base.__file__)) != BASE_SHA or sha(Path(__file__).with_name('tabm_training_state.py')) != SAMPLER_SHA:
        raise ValueError('Frozen C3 source changed')
    if not torch.cuda.is_available() or torch.cuda.get_device_name(0) != 'Tesla T4' or not 30 <= max_seconds <= 1200:
        raise RuntimeError('Bounded free T4 runtime required; no paid fallback')
    bundle_root, prior, plan_path, output = map(Path, (bundle_root, prior, plan_path, output))
    plan = json.loads(plan_path.read_text(encoding='utf-8'))
    if plan['version'] != 'fraud-tabm-goal-aware-retraining-v1' or candidate not in plan['candidates']:
        raise ValueError('Frozen experiment plan/candidate required')
    if diagnostic != (plan.get('synthetic_only') is True):
        raise ValueError('Synthetic diagnostics require explicit opt-in; financial plan cannot use it')
    if not diagnostic and sha(plan_path)!=FROZEN_PLAN_SHA:
        raise ValueError('Financial experiment plan changed')
    for name,h in FROZEN_SOURCES.items():
        if sha(Path(__file__).with_name(name))!=h:
            raise ValueError('Frozen source changed: '+name)
    bundle = DatasetBundle(bundle_root);old = json.loads((prior/'training-report.json').read_text())['contract']
    if sha(bundle_root/'bundle.json') != old['bundle_sha256'] or sha(bundle_root/'preprocessing.json') != old['preprocessing_sha256']:
        raise ValueError('Prior representation belongs to different inputs')
    spec = json.loads((prior/'model_spec.json').read_text())
    class Data(base.TrainingData):
        def batch(self, split, indices):
            result = super().batch(split, indices)
            if split == 'fit':
                subtype = np.array(self.parts[split]['subtype'][indices], dtype=np.int64, copy=True)
                result.append(torch.from_numpy(subtype).pin_memory().to('cuda', non_blocking=True))
            return result
    # Only these arrays are opened. Calibration/evaluation paths are never requested.
    data = Data(bundle);fit = data.parts['fit'];dev = data.parts['development']
    for split in ('fit', 'development'):
        for item in bundle.contract['splits'][split]['files'].values():
            if sha(bundle_root/split/item['file']) != item['sha256']:
                raise ValueError('Training/selection payload changed')
    weights, weighting = weight_table(fit['y'], fit['subtype'], candidate)
    expected = plan['domains'][bundle.contract['domain']]
    if weighting['fit_rows'] != expected['fit_rows'] or weighting['fit_positives'] != expected['fit_positives']:
        raise ValueError('Training population changed')
    expected_types=expected.get('fit_subtype_counts')
    if expected_types is not None and {k:v['count'] for k,v in weighting['types'].items()}!=expected_types:
        raise ValueError('Fit subtype population changed')
    controls = plan['controls']
    config = {'learning_rate': controls['learning_rate'], 'weight_decay': controls['weight_decay'], 'precision': 'fp32',
              'batch_size': controls['batch_size'], 'seed': controls['seed'], 'max_epochs': controls['max_epochs'],
              'patience': controls['patience_epochs'], 'min_improvement': controls['min_improvement'], 'candidate': candidate}
    sources = source_names()
    contract = {'version': 'fraud-tabm-goal-training-fresh-fp32-v4', 'domain': bundle.contract['domain'], 'config': config, 'weighting': weighting,
                'plan_sha256': sha(plan_path), 'bundle_sha256': sha(bundle_root/'bundle.json'), 'preprocessing_sha256': sha(bundle_root/'preprocessing.json'),
                'spec_sha256': sha(prior/'model_spec.json'), 'sources': {n: sha(Path(__file__).with_name(n)) for n in sources}, 'environment': base.environment()}
    contract['synthetic_only']=diagnostic
    contract['numerical_protocol']={'version':'fresh_direct_fp32_v1','initialization':'seed_only',
        'training_precision':'fp32','development_precision':'fp32','AMP_scaler':'disabled',
        'inherited_model_weights':False,'inherited_optimizer':False,
        'precision_override_from_plan':controls['precision'],
        'reason':'Use validated direct FP32 from the first update; preserve the original plan file.'}
    output.mkdir(parents=True, exist_ok=True)
    if any(output.iterdir()) and not (output/'latest.json').exists():
        raise FileExistsError('Nonempty output without a checkpoint; preserve it')
    torch.set_num_threads(2);torch.use_deterministic_algorithms(True);torch.backends.cuda.matmul.allow_tf32=False
    base.seed_all(config['seed']);objects = base.fresh(spec, config);table = torch.tensor(weights, device='cuda')
    cursor = EpochCursor(len(fit['y']), config['batch_size'], config['seed'])
    progress = {'history': [], 'bad_epochs': 0, 'epoch_loss_sum': 0., 'epoch_loss_rows': 0, 'resume_audit': None, 'training_seconds': 0.}
    best = {'ap': None, 'goals': None}
    progress['numerical_stability']={'successful_updates':0,'fp32_updates':0,
        'fp16_updates':0,'fp32_retry_updates':0,'skipped_rows':0}
    initialization={'version':'seed_only_fp32_v1','seed':config['seed'],'initial_cursor':cursor.state_dict(),
        'model_factory':'train_tabm_colab.fresh','spec_sha256':contract['spec_sha256'],
        'inherited_model_weights':False,'inherited_optimizer':False,'synthetic_only':diagnostic}
    if (output/'latest.json').exists():
        previous=json.loads((output/'training-report.json').read_text())
        if previous['status'] not in ('paused_chunk_budget','paused_user_interrupt'):
            raise ValueError('Only a paused fresh-v4 checkpoint can resume; terminal/failed models preserved')
        saved=base.load_snapshot(output,contract)
        if previous['contract']!=contract or saved['model_spec']!=spec or saved['cursor']!=previous['cursor'] or saved['progress']!=previous['progress']:
            raise ValueError('Fresh-v4 checkpoint/report/spec state differs')
        if any(saved['cursor'][k]!=v for k,v in {'rows':len(fit['y']),'batch_size':config['batch_size'],'seed':config['seed']}.items()):
            raise ValueError('Fresh-v4 cursor belongs to different rows, batch size or seed')
        if saved['progress']['numerical_stability']['successful_updates']!=saved['cursor']['steps']:
            raise ValueError('Fresh-v4 successful-update count differs from cursor')
        if json.loads((output/'initialization.json').read_text())!=initialization:
            raise ValueError('Seed-only initialization evidence changed')
        for key in ('model','optimizer','best_model'):ensure_finite_state(saved[key],key)
        restore_fp32(objects,saved)
        base.assert_same([saved[k] for k in ('model','optimizer','scheduler')],[objects[i].state_dict() for i in (0,1,3)])
        base.assert_same(saved['rng'],base.rng_state())
        cursor=EpochCursor(**saved['cursor']);progress,best=saved['progress'],saved['best_model']
        progress['resume_audit']=None
        del saved
    else:
        base.atomic_json(output/'initialization.json',initialization)
    for name in ('bundle.json', 'preprocessing.json'):
        (output/name).write_bytes((bundle_root/name).read_bytes())
    for name in sources:
        (output/name).write_bytes(Path(__file__).with_name(name).read_bytes())
    base.atomic_json(output/'model_spec.json', spec);(output/'experiment-plan.json').write_bytes(plan_path.read_bytes())
    start = last_save = time.monotonic();status = 'paused_chunk_budget'
    try:
        if progress['resume_audit'] is None:
            resume_audit(base, output, objects, data, cursor, progress, contract, spec, best, table)
        while cursor.epoch < config['max_epochs'] and progress['bad_epochs'] < config['patience']:
            if time.monotonic()-start >= max_seconds:
                break
            if progress['resume_audit'] is None and cursor.offset<cursor.rows:
                resume_audit(base,output,objects,data,cursor,progress,contract,spec,best,table)
                continue
            indices = cursor.peek()
            if len(indices):
                loss = optimize(objects, data.batch('fit', indices), config['precision'], table);cursor.commit(len(indices));record_update(progress, objects)
                progress['epoch_loss_sum'] += loss*len(indices);progress['epoch_loss_rows'] += len(indices)
            if cursor.offset == cursor.rows:
                objects[0].eval();p = np.empty(len(dev['y']), np.float32)
                with torch.inference_mode():
                    for off in range(0, len(p), config['batch_size']):
                        x, c, _ = data.batch('development', slice(off, off+config['batch_size']))
                        with torch.autocast('cuda', enabled=False):
                            scores = objects[0](x, c).float().softmax(-1).mean(1)[:, 1]
                        if not bool(torch.isfinite(scores).all()):
                            raise FloatingPointError('Nonfinite FP32 development scores')
                        p[off:off+len(x)] = scores.cpu().numpy()
                policy = development_policy(dev['y'], p, dev['subtype'], bundle.contract['domain'], dev['tick'])
                policy['absent_fit_types_not_validated'] = sorted(set(weighting['types'])-set(str(int(v)) for v in np.unique(dev['subtype'][dev['y'] == 1])))
                progress, ap_better, goal_better = advance_progress(progress, policy, cursor.epoch+1, config['min_improvement'])
                for key, improved in [('ap', ap_better), ('goals', goal_better)]:
                    if improved:
                        best[key] = base.cpu_copy(objects[0].state_dict())
                row = {'epoch': cursor.epoch+1, 'optimizer_steps': cursor.steps, 'processed_fit_rows': cursor.processed_rows,
                       'precision_protocol':config['precision'], 'development': policy, 'training_loss': progress['epoch_loss_sum']/progress['epoch_loss_rows']}
                progress['history'].append(row);objects[3].step(policy['selection']['ap']);cursor.finish_epoch()
                progress['epoch_loss_sum'] = 0.;progress['epoch_loss_rows'] = 0.
                if progress['resume_audit'].get('at_epoch_boundary'):
                    progress['resume_audit']=None
                print(json.dumps(row), flush=True)
                base.save_snapshot(output, objects, cursor, progress, contract, spec, best);last_save = time.monotonic()
            elif time.monotonic()-last_save >= 300:
                base.save_snapshot(output, objects, cursor, progress, contract, spec, best);last_save = time.monotonic()
        if progress['bad_epochs'] >= config['patience']:
            status = 'completed_early_stopping'
        elif cursor.epoch >= config['max_epochs']:
            status = 'completed_epoch_cap'
    except KeyboardInterrupt:
        status = 'paused_user_interrupt'
    except Exception as exc:
        status = 'failed';base.atomic_json(output/'failure.json', {'type': type(exc).__name__, 'message': str(exc)});raise
    finally:
        progress['training_seconds'] += time.monotonic()-start
        pointer = base.save_snapshot(output, objects, cursor, progress, contract, spec, best)
        report = {'status': status, 'contract': contract, 'cursor': cursor.state_dict(), 'progress': progress, 'checkpoint': pointer,
                  'calibration_or_evaluation_used': False, 'deployment_ready': False, 'paid_services_used': False, 'synthetic_only':diagnostic, 'financial_model_fits':0 if diagnostic else 1}
        base.atomic_json(output/'training-report.json', report)
        print('GOAL_CHECKPOINT_DOWNLOAD', json.dumps(archive_checkpoint(base, output)), flush=True)
    return report


if __name__ == '__main__':
    p=argparse.ArgumentParser()
    for name in ('bundle','prior','plan','output','candidate'):p.add_argument('--'+name,required=True)
    p.add_argument('--max-seconds',type=int,default=1200);args=p.parse_args()
    train(args.bundle,args.prior,args.plan,args.output,args.candidate,max_seconds=args.max_seconds)
