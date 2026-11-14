"""Synthetic-only full-loop/ZIP/resume equivalence checks for both domains."""
from __future__ import annotations
from contextlib import redirect_stdout
import json
from pathlib import Path
import tempfile
from unittest.mock import patch
import numpy as np
from colab_data_bundle import sha
from tabular_preprocessing import TabularPreprocessor
from tabm_training_state import fit_piecewise_bins


def fixture(root, domain):
    bundle = root/'input';bundle.mkdir()
    gen = np.random.default_rng(71)
    raw = gen.normal(size=(107, 2)).astype(np.float32)
    pre = TabularPreprocessor(['synthetic_f0', 'synthetic_f1'], ['synthetic_category']).fit_encoded(raw, [{'a': 2, 'b': 3}])
    pre.save(bundle/'preprocessing.json')
    contract = {'version': 'fraud-colab-bundle-v1', 'domain': domain, 'numerical_names': pre.numerical_names,
                'categorical_names': pre.categorical_names, 'numerical_width_with_masks': 4, 'splits': {}}
    for split, rows in [('fit', 107), ('development', 64)]:
        folder = bundle/split;folder.mkdir()
        x = raw if split == 'fit' else gen.normal(size=(rows, 2)).astype(np.float32)
        y = (np.arange(rows) % 3 != 0).astype('u1')
        types = np.where(y == 1, np.where(np.arange(rows) % 2, 1, 3), 0).astype('u1')
        values = {'x_num': x, 'x_cat': gen.integers(2, 4, size=(rows, 1), dtype=np.uint32),
                  'y': y, 'subtype': types, 'tick': (1000+np.arange(rows)//4).astype('<i4')}
        files = {}
        for name, a in values.items():
            path = folder/(name+'.bin');a.tofile(path)
            files[name] = {'file': path.name, 'bytes': path.stat().st_size, 'sha256': sha(path), 'dtype': a.dtype.str, 'shape': list(a.shape)}
        contract['splits'][split] = {'rows': rows, 'files': files}
    (bundle/'bundle.json').write_text(json.dumps(contract))
    prior = root/'synthetic-prior';prior.mkdir()
    (prior/'training-report.json').write_text(json.dumps({'synthetic_only': True, 'contract': {
        'bundle_sha256': sha(bundle/'bundle.json'), 'preprocessing_sha256': sha(bundle/'preprocessing.json')}}))
    x, _ = pre.transform_encoded(raw, np.full((len(raw), 1), 2, np.uint32));bins, constants = fit_piecewise_bins(x, 8)
    spec = {'n_num_features': 4, 'cat_cardinalities': [4], 'bins': bins, 'constant_sample_features': constants,
            'd_embedding': 4, 'k': 4, 'n_blocks': 1, 'd_block': 16, 'dropout': .1}
    (prior/'model_spec.json').write_text(json.dumps(spec))
    # This is an isolated synthetic test contract, not the financial experiment plan.
    plan = {'version': 'fraud-tabm-goal-aware-retraining-v1', 'synthetic_only': True, 'candidates': {c: {} for c in 'ABC'},
            'controls': {'learning_rate': .002, 'weight_decay': .0003, 'precision': 'fp16', 'batch_size': 16,
                         'seed': 41, 'max_epochs': 2, 'patience_epochs': 12, 'min_improvement': 1e-5},
            'domains': {domain: {'fit_rows': 107, 'fit_positives': int(np.sum(np.arange(107) % 3 != 0))}}}
    p = root/'synthetic-experiment.json';p.write_text(json.dumps(plan))
    return bundle, prior, p


def run(output):
    import torch
    import train_tabm_colab as base
    import train_tabm_goal_colab as goal
    output = Path(output)
    if output.exists():
        raise FileExistsError('Preserve prior synthetic results')
    output.mkdir(parents=True)
    records = []
    with (output/'synthetic-full-loop.log').open('w') as log:
        with redirect_stdout(log):
            for domain in ('card', 'bank'):
                for candidate in 'ABC':
                    with tempfile.TemporaryDirectory(prefix='fraud-synthetic-loop-') as tmp:
                        root = Path(tmp);bundle, prior, plan = fixture(root, domain)
                        ref = root/'reference'
                        reference = goal.train(bundle, prior, plan, ref, candidate, max_seconds=30)
                        assert reference['status'] == 'completed_epoch_cap'
                        interrupted = root/'interrupted';calls = 0;original = goal.optimize
                        def interrupt_before_next_update(*args, **kwargs):
                            nonlocal calls
                            calls += 1
                            if calls == 3:  # two physical updates in the resume audit, one retained
                                raise KeyboardInterrupt()
                            return original(*args, **kwargs)
                        with patch.object(goal, 'optimize', side_effect=interrupt_before_next_update):
                            paused = goal.train(bundle, prior, plan, interrupted, candidate, max_seconds=30)
                        assert paused['status'] == 'paused_user_interrupt'
                        assert paused['cursor']['epoch'] == 0 and paused['cursor']['offset'] == 16
                        archives = list(root.glob('interrupted-checkpoint-*.zip'));assert len(archives) == 1
                        restored = goal.restore_goal_archive(archives[0], sha(archives[0]), root/'restored')
                        resumed = goal.train(bundle, prior, plan, restored, candidate, max_seconds=30)
                        assert resumed['status'] == 'completed_epoch_cap' and resumed['cursor'] == reference['cursor']
                        a = base.load_snapshot(ref, reference['contract']);b = base.load_snapshot(restored, resumed['contract'])
                        for key in ('model', 'optimizer', 'scaler', 'scheduler', 'rng', 'best_model'):
                            base.assert_same(a[key], b[key])
                        for kind in ('ap', 'goals'):
                            assert b['best_model'][kind] is not None
                        pa, pb = dict(a['progress']), dict(b['progress'])
                        pa.pop('training_seconds');pb.pop('training_seconds');base.assert_same(pa, pb)
                        # Restore a completed archive too, retaining both best snapshots.
                        final = list(root.glob('restored-checkpoint-*.zip'));assert len(final) == 1
                        complete = goal.restore_goal_archive(final[0], sha(final[0]), root/'completed-restored')
                        c = base.load_snapshot(complete, resumed['contract']);base.assert_same(b['best_model'], c['best_model'])
                        records.append({'domain': domain, 'candidate': candidate, 'epochs': 2, 'fit_rows_per_epoch': 107,
                                        'processed_fit_rows': resumed['cursor']['processed_rows'], 'optimizer_steps': resumed['cursor']['steps'],
                                        'paused_at_rows': 16, 'both_best_snapshots_restored': True,
                                        'uninterrupted_vs_ZIP_resumed_state_equal_atol': 1e-6,
                                        'model_optimizer_scaler_scheduler_rng_progress_checked': True})
                        del a, b, c;torch.cuda.empty_cache()
    report = {'status': 'passed', 'checks': len(records), 'records': records, 'financial_model_fits': 0,
              'synthetic_only': True, 'environment': base.environment()}
    base.atomic_json(output/'synthetic-full-loop.json', report)
    print('GOAL_FULL_LOOP_SMOKE', json.dumps(report), flush=True)
    return report


if __name__ == '__main__':
    import argparse
    p = argparse.ArgumentParser();p.add_argument('--output', required=True);a = p.parse_args();run(a.output)
