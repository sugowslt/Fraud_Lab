"""Reject unsupported novelty alerts using a separate supervised-score gate."""
import numpy as np
import bank_joint_policy as joint


def flags(supervised, novelty, policy):
    result = np.zeros(len(supervised), dtype=bool)
    if policy['supervised_threshold'] is not None:
        result |= supervised >= policy['supervised_threshold']
    if policy['novelty_threshold'] is not None:
        result |= (novelty >= policy['novelty_threshold']) & (supervised >= policy['gate_threshold'])
    return result


def search(labels, kinds, supervised, novelty, novelty_cuts, gates, targets):
    if (not gates or not novelty_cuts or any(c is None or c <= 0 for c in novelty_cuts)
            or any(not np.isfinite(c) or not 0 <= c <= 1 for c in gates)):
        raise ValueError('Gated policy requires positive novelty cuts and finite gates')
    selected, diagnostic, checks, eligible, zero_gate_control = None, None, [], 0, None
    for i, gate in enumerate(gates):
        gated_novelty = np.where(supervised >= gate, novelty, 0.0)
        # Include disabled novelty once; all positive cuts preserve the gate.
        cuts = ([None] if i == 0 else []) + novelty_cuts
        result = joint.search(labels, kinds, supervised, gated_novelty, cuts, targets)
        if gate == 0:
            zero_gate_control = result
        checks.extend({'gate_threshold': float(gate), **row} for row in result['checks'])
        eligible += result['eligible_policies']
        for key in ('selected', 'diagnostic'):
            candidate = result[key]
            if candidate is None:
                continue
            candidate = {**candidate, 'gate_threshold': float(gate)}
            previous = selected if key == 'selected' else diagnostic
            if previous is None or (-candidate['tp'], candidate['fp']) < (-previous['tp'], previous['fp']):
                if key == 'selected': selected = candidate
                else: diagnostic = candidate
    return {'checks': checks, 'eligible_policies': eligible, 'selected': selected, 'diagnostic': diagnostic,
            'zero_gate_control': zero_gate_control}
