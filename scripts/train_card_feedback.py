"""Explicitly armed, single-candidate, bounded feedback experiment invocation."""
from __future__ import annotations

import argparse
from dataclasses import asdict
import json
import os
from pathlib import Path
import signal
import threading


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--arm', action='store_true')
    parser.add_argument('--preparation', type=Path)
    parser.add_argument('--expected-preparation-sha256')
    parser.add_argument('--bundle', type=Path)
    parser.add_argument('--output', type=Path)
    parser.add_argument('--candidate', choices=('all_rows_control', 'normal10_to_abnormal1', 'normal5_to_abnormal1'))
    parser.add_argument('--device', choices=('cpu', 'cuda:0'), default='cuda:0')
    parser.add_argument('--free-t4', action='store_true', help='Explicit operator attestation that GPU0 is a free resource')
    parser.add_argument('--resume', action='store_true')
    parser.add_argument('--seconds', type=float, default=1200)
    parser.add_argument('--updates', type=int)
    parser.add_argument('--threads', type=int, default=2)
    parser.add_argument('--stop-file', type=Path)
    args = parser.parse_args(argv)
    if not args.arm:
        print(json.dumps({'armed': False, 'status': 'disarmed', 'optimizer_updates': 0}))
        return 0
    if not all((args.preparation, args.expected_preparation_sha256, args.bundle, args.output, args.candidate)):
        parser.error('Armed execution requires explicit preparation SHA256, bundle, output and one candidate')
    os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG', ':4096:8')
    from card_feedback_experiment import PreparedExperiment, SegmentBudget
    budget = SegmentBudget(args.seconds, args.updates)
    prepared = PreparedExperiment.read(args.preparation, expected_sha256=args.expected_preparation_sha256)
    stopped = threading.Event()
    previous = {}
    for event in (signal.SIGINT, signal.SIGTERM):
        previous[event] = signal.signal(event, lambda *_: stopped.set())
    stop_file = args.stop_file or args.output / 'STOP'
    try:
        with prepared.open_candidate(args.candidate, args.output, args.bundle, resume=args.resume,
                arm=True, device=args.device, threads=args.threads, free_t4=args.free_t4) as experiment:
            report = experiment.run_segment(budget, stop=lambda: stopped.is_set() or stop_file.exists())
        print(json.dumps(asdict(report), allow_nan=False))
        return 2 if report.status == 'numerical_failure' else 0
    finally:
        for event, handler in previous.items():
            signal.signal(event, handler)


if __name__ == '__main__':
    raise SystemExit(main())
