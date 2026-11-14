"""Synthetic GPU-only next-update restoration checks. No financial fit."""
import json
from pathlib import Path
import tempfile
import numpy as np
from tabm_training_state import EpochCursor
from tabm_goal_policy import weight_table


def run():
    import torch
    import train_tabm_colab as base
    from train_tabm_goal_colab import resume_audit
    torch.set_num_threads(2);torch.use_deterministic_algorithms(True);torch.backends.cuda.matmul.allow_tf32=False
    records = []
    for candidate in 'ABC':
        base.seed_all(53)
        spec = {'n_num_features': 2, 'cat_cardinalities': [4], 'bins': [[-1., 0., 1.], [-1., 0., 1.]],
                'd_embedding': 4, 'k': 4, 'n_blocks': 1, 'd_block': 16, 'dropout': .1}
        config = {'learning_rate': .002, 'weight_decay': .0003, 'precision': 'fp16'}
        objects = base.fresh(spec, config)
        y = np.array([0]*24+[1]*8);t = np.array([0]*24+[1]*6+[3]*2)
        weights, _ = weight_table(y, t, candidate)
        gen = np.random.default_rng(3);x = gen.normal(size=(32, 2)).astype(np.float32);cat = gen.integers(0, 4, size=(32, 1))
        class Data:
            def batch(self, split, indices):
                assert split == 'fit'
                return [torch.as_tensor(a[indices], device='cuda') for a in (x, cat, y, t)]
        cursor = EpochCursor(32, 16, 7)
        progress = {'epoch_loss_sum': 0., 'epoch_loss_rows': 0, 'best_ap': .2, 'best_goal_key': [0, 0., 0., .2]}
        contract = {'synthetic_only': True, 'candidate': candidate, 'environment': base.environment()}
        with tempfile.TemporaryDirectory(prefix='fraud-goal-smoke-') as tmp:
            out = Path(tmp)
            resume_audit(base, out, objects, Data(), cursor, progress, contract, spec,
                         {'ap': base.cpu_copy(objects[0].state_dict()), 'goals': None}, torch.tensor(weights, device='cuda'))
            restored = base.load_snapshot(out, contract)
            assert restored['cursor'] == cursor.state_dict()
            assert restored['progress'] == progress
            assert restored['best_model']['ap'] is not None and restored['best_model']['goals'] is None
            try:
                base.load_snapshot(out, {**contract, 'candidate': 'changed'})
            except ValueError:
                pass
            else:
                raise AssertionError('Changed contract was accepted')
            records.append({'candidate': candidate, 'resume': progress['resume_audit'], 'changed_contract_rejected': True})
        del objects;torch.cuda.empty_cache()
    result = {'status': 'passed', 'financial_model_fits': 0, 'synthetic_resume_checks': records, 'environment': base.environment()}
    print('GOAL_SYNTHETIC_SMOKE', json.dumps(result), flush=True)
    return result


if __name__ == '__main__':
    run()
