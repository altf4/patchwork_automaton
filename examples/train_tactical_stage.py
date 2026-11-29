"""Train on an 80% replay / 20% procedural supervised objective."""
import argparse
import json
import os
from pathlib import Path

from patchwork_automaton.replay.tactical_stage import run


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--replay', required=True, type=Path, help='Admitted ordinary replay dataset.json')
    p.add_argument('--tactical', required=True, type=Path, help='Packed tactical dataset.json including row metadata')
    p.add_argument('--parent', required=True, type=Path, help='Frozen starting policy.keras')
    p.add_argument('--parent-sha256', required=True)
    p.add_argument('--output', required=True, type=Path, help='Supervised stage experiment directory')
    p.add_argument('--protocol', choices=('matched', 'fixed-dose'), default='matched',
                   help='Train matched arms or apply a fixed-dose mixed stage to one checkpoint')
    p.add_argument('--min-tactical-presentations', type=int,
                   help='Fixed-dose total procedural decision presentations, after covering every training parent')
    p.add_argument('--parents-per-routine', type=int, help='Fixed-dose number of distinct training positions per routine')
    p.add_argument('--cutoff-source', type=Path,
                   help='Published cutoff manifest with sealed actual counts under the original per-routine target')
    p.add_argument('--updates', type=int, help='Upper bound per arm; the smaller data budget limits both arms')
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
    if args.protocol == 'fixed-dose':
        if args.updates is not None or args.min_tactical_presentations is None or args.parents_per_routine is None:
            p.error('Fixed-dose requires --min-tactical-presentations and --parents-per-routine and sets updates from the dose')
    elif args.min_tactical_presentations is not None or args.parents_per_routine is not None or args.cutoff_source is not None:
        p.error('Fixed-dose budgets require --protocol fixed-dose')
    elif args.updates is None:
        args.updates = 1000
    os.environ.setdefault('KERAS_BACKEND', 'tensorflow')
    os.environ.setdefault('MPLCONFIGDIR', '/tmp/arena-native-mpl')
    result = run(args)
    print(json.dumps(dict(status=result['status'], selection=str(args.output/'selection.json'))), flush=True)
    if result['status'] != 'selected':
        raise SystemExit(2)


if __name__ == '__main__':
    main()
