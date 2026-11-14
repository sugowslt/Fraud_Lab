"""Verify measured goal-training results and recovery files without torch.load."""
import argparse
import json
from pathlib import Path
from colab_data_bundle import sha
from tabm_training_state import EpochCursor
from train_tabm_goal_colab import restore_goal_archive, source_names

ROOT = Path(__file__).resolve().parents[1]


def validate_report(report, plan, domain, candidate):
    contract=report['contract'];config=contract['config'];controls=plan['controls']
    expected={'learning_rate':controls['learning_rate'],'weight_decay':controls['weight_decay'],
              'precision':controls['precision'],'batch_size':controls['batch_size'],'seed':controls['seed'],
              'max_epochs':controls['max_epochs'],'patience':controls['patience_epochs'],
              'min_improvement':controls['min_improvement'],'candidate':candidate}
    if contract['domain']!=domain or config!=expected or report['calibration_or_evaluation_used'] is not False:
        raise ValueError('Wrong experiment configuration or holdout use')
    if report['status'] not in ('paused_chunk_budget','paused_user_interrupt','completed_early_stopping','completed_epoch_cap'):
        raise ValueError('Unsuccessful training report')
    cursor=EpochCursor(**report['cursor']);population=plan['domains'][domain]
    weighting=contract['weighting']
    if (cursor.rows!=population['fit_rows'] or cursor.batch_size!=config['batch_size'] or cursor.seed!=config['seed']
            or weighting['candidate']!=candidate or weighting['fit_rows']!=cursor.rows
            or weighting['fit_positives']!=population['fit_positives']):
        raise ValueError('Training population or sampler differs')
    if candidate=='A' and (weighting['negative_weight']!=1 or weighting['positive_mean_weight']!=1
                          or any(v['weight']!=1 for v in weighting['types'].values())):
        raise ValueError('Unweighted control differs')
    progress=report['progress'];history=progress['history']
    if len(history)!=cursor.epoch or [r['epoch'] for r in history]!=list(range(1,cursor.epoch+1)):
        raise ValueError('Completed epoch history differs from cursor')
    for row in history:
        if row['processed_fit_rows']!=row['epoch']*cursor.rows:
            raise ValueError('Completed epoch did not retain all fit rows')
        if row['development']['scope']!='development_only_reused_not_independent_validation':
            raise ValueError('Selection population differs')
    audit=progress['resume_audit']
    if not audit['passed'] or audit['next_update_loss_delta']>1e-6:
        raise ValueError('Actual weighted update restoration audit failed')
    if history and not all(1<=progress[k]<=cursor.epoch for k in ('best_ap_epoch','best_goal_epoch')):
        raise ValueError('Missing best-checkpoint epoch references')
    return {'status':report['status'],'domain':domain,'candidate':candidate,'cursor':cursor.state_dict(),
            'training_seconds':progress['training_seconds'],'best_ap':progress.get('best_ap'),
            'best_ap_epoch':progress.get('best_ap_epoch'),'best_goal_epoch':progress.get('best_goal_epoch'),
            'latest_development':history[-1]['development'] if history else None,
            'best_ap_development':history[progress['best_ap_epoch']-1]['development'] if history else None,
            'best_goals_development':history[progress['best_goal_epoch']-1]['development'] if history else None,
            'actual_next_update_resume_audit':audit,'neural_tensor_state_loaded_locally':False,
            'actual_real_checkpoint_GPU_resumption_pending':True,'deployment_ready':False}


def validate_continuation(report, prior):
    if report['contract'] != prior['contract']:
        raise ValueError('Resume contract changed')
    before=EpochCursor(**prior['cursor']);after=EpochCursor(**report['cursor'])
    old=prior['progress'];new=report['progress']
    if (after.processed_rows<=before.processed_rows or after.steps<=before.steps
            or new['training_seconds']<=old['training_seconds']):
        raise ValueError('No measured continuation after prior checkpoint')
    if new['history'][:len(old['history'])]!=old['history']:
        raise ValueError('Prior completed epoch history changed')
    return {'prior_cursor':before.state_dict(),'additional_fit_rows':after.processed_rows-before.processed_rows,
            'additional_optimizer_steps':after.steps-before.steps,
            'additional_training_seconds':new['training_seconds']-old['training_seconds'],
            'prior_epoch_history_preserved':True,'resume_contract_unchanged':True}


def verify(archive, digest, destination, domain, candidate, prior_report=None):
    destination=Path(destination)
    restored=restore_goal_archive(archive,digest,destination)
    report=json.loads((restored/'training-report.json').read_text(encoding='utf-8'))
    plan_path=ROOT/'data/work-state/colab-c5-20261016/retraining-experiment-v1.json'
    plan=json.loads(plan_path.read_text(encoding='utf-8'));contract=report['contract']
    if contract['plan_sha256']!=sha(plan_path) or sha(restored/'experiment-plan.json')!=sha(plan_path):
        raise ValueError('Frozen experiment plan differs')
    for name in source_names():
        if sha(restored/name)!=contract['sources'][name] or sha(restored/name)!=sha(ROOT/'scripts'/name):
            raise ValueError('Frozen trainer sources differ')
    for name,key in [('bundle.json','bundle_sha256'),('preprocessing.json','preprocessing_sha256'),('model_spec.json','spec_sha256')]:
        if sha(restored/name)!=contract[key]:
            raise ValueError('Model input representation differs')
    registry=json.loads((ROOT/'data/work-state/kaggle-training-20261017/inputs/training-inputs.json').read_text(encoding='utf-8'))
    import zipfile
    with zipfile.ZipFile(ROOT/registry['packages'][domain]['file']) as inputs:
        for name in ('bundle.json','preprocessing.json'):
            if (restored/name).read_bytes()!=inputs.read('bundle/'+name):
                raise ValueError('Registered training inputs differ')
        if (restored/'model_spec.json').read_bytes()!=inputs.read('prior/reference/model_spec.json'):
            raise ValueError('Registered architecture differs')
    summary=validate_report(report,plan,domain,candidate)
    if prior_report is not None:
        summary['measured_continuation']=validate_continuation(report,json.loads(Path(prior_report).read_text(encoding='utf-8')))
    summary.update(archive=str(Path(archive)),archive_sha256=sha(archive),restored_directory=str(restored),
                   archive_manifest_and_checkpoint_pointer_verified=True,source_files_verified=len(source_names()))
    return summary


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--archive',type=Path,required=True);p.add_argument('--sha256',required=True)
    p.add_argument('--destination',type=Path,required=True);p.add_argument('--domain',choices=['card','bank'],required=True)
    p.add_argument('--candidate',choices=['A','B','C'],required=True);p.add_argument('--report',type=Path,required=True)
    p.add_argument('--prior-report',type=Path)
    a=p.parse_args()
    if a.report.exists():raise FileExistsError('Preserve existing verification report')
    result=verify(a.archive,a.sha256,a.destination,a.domain,a.candidate,a.prior_report)
    a.report.parent.mkdir(parents=True,exist_ok=True);a.report.write_text(json.dumps(result,indent=2)+'\n',encoding='utf-8')
    print(json.dumps({k:v for k,v in result.items() if not k.endswith('development')},indent=2))
