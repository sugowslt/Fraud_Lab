"""Freeze a no-fit diagnosis; never replace a completed experiment or its goals."""
import argparse
from pathlib import Path
import bank_peer_fusion_continuous_offset_bound as io

ROOT = io.ROOT
PRIOR = ROOT / 'data/work-state/stage27-continuous-offset-progress-20261010.json'
PRIOR_SHA = 'd8f3634e4ce367f70a0fc7f3d60de08e79a22872995a26bdcc4a304fac74a02c'
DESIGN = ROOT / 'data/work-state/stage27-continuous-offset-next-20261010.md'
OUTPUT = ROOT / 'reports/bank_peer_fusion_continuous_offset_loss_protocol.json'
REPORT = ROOT / 'reports/bank_peer_fusion_continuous_offset_loss.json'
VERIFICATION = ROOT / 'reports/bank_peer_fusion_continuous_offset_loss_verification.json'
CACHE = ROOT / 'data/.bank-peer-fusion-cache/continuous-offset-loss'
CODE = ('scripts/bank_peer_fusion_continuous_offset_loss_protocol.py',
        'scripts/bank_peer_fusion_continuous_offset_loss.py',
        'scripts/audit_bank_peer_fusion_continuous_offset_loss.py',
        'scripts/verify_bank_peer_fusion_continuous_offset_loss.py',
        'tests/test_bank_peer_fusion_continuous_offset_loss.py')


def guard():
    if io.stopped():
        raise InterruptedError('STOP before no-fit diagnosis')
    if io.digest(PRIOR) != PRIOR_SHA:
        raise ValueError('Preserve stage27-41 completion')
    prior = io.read(PRIOR)
    for name, sha in prior['files_sha256'].items():
        if io.digest(ROOT / name) != sha:
            raise ValueError('Prior evidence changed: ' + name)
    return prior


def expected():
    prior = guard()
    return {'stage': '27-42_no_fit_continuous_offset_loss', 'prior_sha256': PRIOR_SHA,
        'design_sha256': io.digest(DESIGN),
        'code_sha256': {name: io.digest(ROOT / name) for name in CODE},
        'populations': {'past': {'rows': 307971, 'positives': 609},
                        'development': {'rows': 385429, 'positives': 1034}},
        'prefixes': [0, 50, 800], 'chunk_rows': 4096,
        'targets': {'precision': .9, 'recall': .8, 'each_observed_type_recall': .5,
                    'maximum_alert_rate': .02},
        'thresholds': 'Reuse each saved population-specific diagnostic50/800 cut; inclusive >=; never retune.',
        'decomposition': 'score50@cut50 -> score800@cut50 -> score800@cut800; signed transitions, no causal claim',
        'ranks': '1+count(strictly higher scores), inclusive ties kept; all rows, including warmup',
        'numeric': 'Scores must exactly match saved prefixes. Native correction50/800 plus binary64 frozen base must reproduce scores exactly. Manual leaf sums use declared gamma_n rowwise bounds.',
        'paths': 'Count all past leaf visits by normal/positive type; inspect every development positive and union of normal50/800/fixed50 alerts, every tree; independent manual branches.',
        'distributions': 'Every128 encoded feature plus base margin, by class/type; all-row mean and min/q25/median/q75/max, no feature selection or significance claims.',
        'limitations': ['Seen synthetic development labels; not real-fraud validation',
            'Leaf support and feature traversal are descriptive, not causal feature attribution',
            'Different temporal base-head versions are observational, not an isolated ablation'],
        'new_models_fit': 0, 'runtime_model_changed': False,
        'independent_fraud_validation': False, 'operational_release_ready': False,
        'research_fits_total': prior['research_fits_total']}


def specification():
    plan = io.read(OUTPUT)
    if plan != expected():
        raise ValueError('Frozen loss diagnosis contract differs')
    return plan


def main():
    argparse.ArgumentParser().parse_args()
    value = expected()
    if OUTPUT.exists() and io.read(OUTPUT) != value:
        raise ValueError('Preserve previous declaration')
    if not OUTPUT.exists():
        io.write(OUTPUT, value)
    print({'no_fit_code_frozen': True, 'protocol_sha256': io.digest(OUTPUT)})


if __name__ == '__main__':
    main()
