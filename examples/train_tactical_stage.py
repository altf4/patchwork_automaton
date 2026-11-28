"""Run matched replay-only and 80% replay / 20% tactical Hartford imitation updates."""
import argparse
import json
import os
from pathlib import Path

from patchwork_automaton.replay.tactical_stage import run


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--replay', required=True, type=Path, help='Admitted ordinary replay dataset.json')
    p.add_argument('--tactical', required=True, type=Path, help='Packed tactical dataset.json including row metadata')
    p.add_argument('--parent', required=True, type=Path, help='Frozen imitation parent policy.keras')
    p.add_argument('--parent-sha256', required=True)
    p.add_argument('--output', required=True, type=Path, help='Supervised stage experiment directory')
    p.add_argument('--updates', type=int, default=1000, help='Upper bound per arm; the smaller data budget limits both arms')
    p.add_argument('--checkpoints', type=int, default=4)
    p.add_argument('--max-tactical-passes', type=int, default=2)
    p.add_argument('--max-parent-presentations', type=int, default=16)
    p.add_argument('--batch-size', type=int, default=256)
    p.add_argument('--tactical-batch-size', type=int, default=128)
    p.add_argument('--replay-validation-samples', type=int, default=16384)
    p.add_argument('--replay-ce-tolerance', type=float, default=.02, help='Maximum replay validation CE increase in nats over imitation')
    p.add_argument('--learning-rate', type=float, default=3e-5)
    p.add_argument('--seed', type=int, default=42)
    p.add_argument('--device', choices=('cpu', 'gpu'), default='gpu')
    p.add_argument('--reserve-gib', type=int, default=10)
    args = p.parse_args()
    os.environ.setdefault('KERAS_BACKEND', 'tensorflow')
    os.environ.setdefault('MPLCONFIGDIR', '/tmp/arena-native-mpl')
    result = run(args)
    print(json.dumps(dict(status=result['status'], selection=str(args.output/'selection.json'))), flush=True)
    if result['status'] != 'selected':
        raise SystemExit(2)


if __name__ == '__main__':
    main()
