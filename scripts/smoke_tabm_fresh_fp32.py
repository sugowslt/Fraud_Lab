"""GPU tests using generated values only; never financial training or accuracy evidence."""
from contextlib import redirect_stdout
import hashlib
import json
from pathlib import Path
import tempfile
import time
from unittest.mock import patch
import numpy as np
from colab_data_bundle import DatasetBundle, sha
from smoke_tabm_goal_loop import fixture
from tabm_goal_policy import weight_table
from tabm_training_state import EpochCursor

def compare_snapshots(base,a,b):
    for key in ('model','optimizer','scaler','scheduler','rng','best_model','cursor'):
        base.assert_same(a[key],b[key])
    pa,pb=dict(a['progress']),dict(b['progress'])
    for p in (pa,pb):
        p.pop('training_seconds');p.pop('resume_audit')
    base.assert_same(pa,pb)

def loops(output):
    import torch
    import train_tabm_colab as base
    import train_tabm_fresh_fp32_colab as fresh
    rows=[];accesses=[];original_arrays=DatasetBundle.arrays
    def audited_arrays(self,split):
        assert split in ('fit','development'),'Later split access forbidden'
        accesses.append(split)
        return original_arrays(self,split)
    with patch.object(DatasetBundle,'arrays',audited_arrays):
        for domain in ('bank','card'):
            with tempfile.TemporaryDirectory(prefix='synthetic-loop-',dir=output) as tmp:
                root=Path(tmp);bundle,prior,plan=fixture(root,domain)
                reference=fresh.train(bundle,prior,plan,root/'reference','C',max_seconds=30,diagnostic=True)
                assert reference['status']=='completed_epoch_cap'
                a=base.load_snapshot(root/'reference',reference['contract'])
                assert reference['cursor']['steps']==14 and reference['cursor']['processed_rows']==214
                init=json.loads((root/'reference/initialization.json').read_bytes())
                assert init['initial_cursor']['steps']==0 and init['initial_cursor']['epoch']==0
                assert not init['inherited_model_weights'] and not init['inherited_optimizer']
                original=fresh.optimize;calls=0
                def stop_before_next_update(*args,**kwargs):
                    nonlocal calls
                    calls+=1
                    if calls==3:raise KeyboardInterrupt()
                    return original(*args,**kwargs)
                with patch.object(fresh,'optimize',side_effect=stop_before_next_update):
                    paused=fresh.train(bundle,prior,plan,root/'interrupted','C',max_seconds=30,diagnostic=True)
                assert paused['status']=='paused_user_interrupt' and paused['cursor']['offset']==16
                path=next(root.glob('interrupted-checkpoint-*.zip'))
                restored=fresh.restore_goal_archive(path,sha(path),root/'restored')
                resumed=fresh.train(bundle,prior,plan,restored,'C',max_seconds=30,diagnostic=True)
                b=base.load_snapshot(restored,resumed['contract']);compare_snapshots(base,a,b)
                rows.append({'domain':domain,'case':'mid_epoch_ZIP_resume','passed':True,'epochs':2,
                    'optimizer_steps':14,'processed_synthetic_rows':214,'state_equal_atol':1e-6})
                original_policy=fresh.development_policy
                def stop_at_epoch_boundary(*args,**kwargs):raise KeyboardInterrupt()
                with patch.object(fresh,'development_policy',side_effect=stop_at_epoch_boundary):
                    boundary=fresh.train(bundle,prior,plan,root/'boundary','C',max_seconds=30,diagnostic=True)
                assert boundary['status']=='paused_user_interrupt' and boundary['cursor']['offset']==107
                path=next(root.glob('boundary-checkpoint-*.zip'))
                restored=fresh.restore_goal_archive(path,sha(path),root/'boundary-restored')
                end=fresh.train(bundle,prior,plan,restored,'C',max_seconds=30,diagnostic=True)
                c=base.load_snapshot(restored,end['contract']);compare_snapshots(base,a,c)
                rows.append({'domain':domain,'case':'epoch_boundary_ZIP_resume','passed':True,'epochs':2,
                    'optimizer_steps':14,'processed_synthetic_rows':214,'state_equal_atol':1e-6})
                pointer=(restored/'latest.json').read_bytes()
                try:fresh.train(bundle,prior,plan,restored,'C',max_seconds=30,diagnostic=True)
                except ValueError as exc:assert 'Only a paused' in str(exc)
                else:raise AssertionError('Terminal replay accepted')
                assert (restored/'latest.json').read_bytes()==pointer
                rows.append({'domain':domain,'case':'terminal_replay_rejected','passed':True})
                del a,b,c;torch.cuda.empty_cache()
    return {'cases':rows,'array_splits_opened':sorted(set(accesses)),
            'financial_arrays_opened':False,'later_splits_opened':False}

def full_shapes(specs,plan):
    import torch
    import train_tabm_colab as base
    import train_tabm_fresh_fp32_colab as fresh
    records=[]
    for domain,spec in specs.items():
        base.seed_all(20261015);config={'learning_rate':.002,'weight_decay':.0003,'precision':'fp32'}
        objects=base.fresh(spec,config);initial=base.cpu_copy(objects[0].state_dict())
        assert not objects[2].is_enabled() and not objects[1].state_dict()['state']
        base.seed_all(20261015);repeat=base.fresh(spec,config)
        base.assert_same(initial,repeat[0].state_dict());del repeat,initial
        counts=plan['domains'][domain]['fit_subtype_counts'];total=plan['domains'][domain]['fit_rows']
        y=np.zeros(total,dtype='u1');kinds=np.zeros(total,dtype='u1');offset=0
        for kind,count in counts.items():y[offset:offset+count]=1;kinds[offset:offset+count]=int(kind);offset+=count
        table,metadata=weight_table(y,kinds,'C');table=torch.tensor(table,device='cuda');del y,kinds
        gen=np.random.default_rng(20261015);batch_size=1024
        numbers=torch.tensor(gen.uniform(-10,10,size=(batch_size,spec['n_num_features'])).astype('float32'),device='cuda')
        categories=torch.tensor(np.column_stack([gen.integers(0,n,size=batch_size) for n in spec['cat_cardinalities']]),dtype=torch.int64,device='cuda')
        labels=torch.tensor((np.arange(batch_size)%3!=0).astype('int64'),device='cuda')
        subtypes=torch.tensor(np.resize(np.array([int(v) for v in counts],dtype='int64'),batch_size),device='cuda')
        batch=[numbers,categories,labels,subtypes]
        torch.cuda.reset_peak_memory_stats(0);torch.cuda.synchronize();start=time.monotonic();losses=[]
        for _ in range(64):losses.append(fresh.optimize(objects,batch,'fp32',table))
        torch.cuda.synchronize();seconds=time.monotonic()-start
        for obj in objects:fresh.ensure_finite_state(obj.state_dict())
        steps=[int(v['step'].item()) for v in objects[1].state_dict()['state'].values() if 'step' in v]
        assert steps and min(steps)==max(steps)==64 and np.isfinite(losses).all()
        saved={'model':base.cpu_copy(objects[0].state_dict()),'optimizer':base.cpu_copy(objects[1].state_dict()),
            'scheduler':base.cpu_copy(objects[3].state_dict()),'rng':base.cpu_copy(base.rng_state())}
        expected_loss=fresh.optimize(objects,batch,'fp32',table)
        expected=base.cpu_copy([o.state_dict() for o in objects]);expected_rng=base.cpu_copy(base.rng_state())
        fresh.restore_fp32(objects,saved);actual_loss=fresh.optimize(objects,batch,'fp32',table)
        base.assert_same(expected,[o.state_dict() for o in objects]);base.assert_same(expected_rng,base.rng_state())
        assert expected_loss==actual_loss
        # Deliberately injected nonfinite gradient tests the guard, not a training incident.
        before=base.cpu_copy([o.state_dict() for o in objects]);rng=base.cpu_copy(base.rng_state())
        first_parameter=next(objects[0].parameters());hook=first_parameter.register_hook(lambda grad:torch.full_like(grad,float('nan')))
        try:
            with patch.object(objects[1],'step',wraps=objects[1].step) as step:
                try:fresh.optimize(objects,batch,'fp32',table)
                except FloatingPointError as exc:assert 'Nonfinite FP32 gradient' in str(exc)
                else:raise AssertionError('Nonfinite gradient was accepted')
                assert not step.called
        finally:hook.remove()
        base.assert_same(before,[o.state_dict() for o in objects]);base.assert_same(rng,base.rng_state())
        records.append({'domain':domain,'passed':True,'synthetic_only':True,'numerical_inputs':spec['n_num_features'],
            'categorical_inputs':len(spec['cat_cardinalities']),'ensemble_members':spec['k'],'batch_size':1024,
            'sequential_updates':64,'synthetic_row_presentations':65536,'finite_losses':64,
            'optimizer_states_checked':len(steps),'successful_step_range':[min(steps),max(steps)],
            'measured_64_update_seconds':seconds,'peak_GPU_memory_bytes':torch.cuda.max_memory_allocated(0),
            'seed_only_initial_state_reproducible':True,'next_update_after_restore_loss_delta':abs(actual_loss-expected_loss),
            'deliberate_nonfinite_gradient_rejected_before_step':True,'state_and_rng_unchanged_after_rejection':True,
            'C_weighting_from_frozen_fit_counts':metadata,'accuracy_measured':False})
        del objects,batch,numbers,categories,labels,subtypes,table,saved,expected,before;torch.cuda.empty_cache()
    return records

def run(output,specs_path,plan_path):
    import torch
    import train_tabm_colab as base
    import train_tabm_fresh_fp32_colab as fresh
    assert torch.cuda.is_available() and torch.cuda.get_device_name(0)=='Tesla T4'
    assert base.environment()=={'python':'3.13.15','numpy':'2.1.3','torch':'2.11.0+cu128','tabm':'0.0.3',
        'rtdl-num-embeddings':'0.0.12','scikit-learn':'1.6.1','gpu':'Tesla T4','cuda':'12.8'}
    torch.set_num_threads(2);torch.use_deterministic_algorithms(True);torch.backends.cuda.matmul.allow_tf32=False
    output=Path(output)
    if output.exists():raise FileExistsError('Preserve existing preflight')
    output.mkdir(parents=True)
    with (output/'synthetic-only.log').open('w') as stream,redirect_stdout(stream):
        loop_report=loops(output)
        shapes=full_shapes(json.loads(Path(specs_path).read_bytes()),json.loads(Path(plan_path).read_bytes()))
    report={'status':'passed','synthetic_only':True,'financial_model_fits':0,'candidate_C_financial_fit_started':False,
        'financial_data_arrays_loaded':False,'model_accuracy_or_performance_measured':False,
        'loops':loop_report,'full_shapes':shapes,'environment':base.environment(),
        'source_hashes':{n:sha(Path(fresh.__file__).with_name(n)) for n in fresh.source_names()},
        'paid_services_used':False,'service_model_changed':False,'deployment_ready':False}
    base.atomic_json(output/'C-fresh-preflight.json',report)
    print('C_FRESH_PREFLIGHT',json.dumps(report),flush=True)
    return report
