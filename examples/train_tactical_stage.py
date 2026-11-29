"""Pre-train on ordinary replay and the saved tactical curricula before RL."""
import argparse
import json
import os
from pathlib import Path

from patchwork_automaton.replay.tactical_stage import run


def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--replay', type=Path, help='Admitted ordinary replay dataset.json (defaults to the Control replay on Raytracer)')
    p.add_argument('--curriculum', type=Path, help='Saved Control curriculum archive directory (discovered by default)')
    p.add_argument('--curriculum-cache', type=Path, help='Directory for the verified, reusable training arrays')
    p.add_argument('--supplement', type=Path, help='Relocated packed/dataset.json for the registered ETB removal supplement')
    p.add_argument('--tactical', type=Path, help='Explicit packed dataset for a historical or custom protocol')
    p.add_argument('--parent', required=True, type=Path, help='Frozen starting policy.keras')
    p.add_argument('--parent-sha256', help='Expected starting checkpoint hash (required for matched and fixed-dose experiments)')
    p.add_argument('--output', required=True, type=Path, help='Supervised stage experiment directory')
    p.add_argument('--protocol', choices=('standard', 'control', 'matched', 'fixed-dose'),
                   help='Defaults to standard with both saved curricula. Use control for the original 38-routine stage.')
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
    p.add_argument('--check-only', action='store_true', help='Verify the saved supplement and report the planned standard stages')
    p.add_argument('--device', choices=('cpu', 'gpu'), default='gpu')
    p.add_argument('--reserve-gib', type=int, default=10)
    args = p.parse_args(argv)
    if args.protocol is None:
        args.protocol = 'matched' if args.tactical is not None else 'standard'
        saved = args.output / 'protocol.json'
        if args.protocol == 'standard' and saved.is_file() and json.loads(saved.read_bytes()).get('format') == 'control-pretraining-v1':
            args.protocol = 'control'
    if args.check_only and args.protocol != 'standard':
        p.error('--check-only requires the standard curriculum')
    if args.supplement is not None and args.protocol != 'standard':
        p.error('--supplement requires the standard curriculum')
    if args.protocol in ('standard', 'control'):
        if any(getattr(args, k) is not None for k in ('tactical', 'updates', 'min_tactical_presentations',
                                                     'parents_per_routine', 'cutoff_source')):
            p.error('Control uses the sealed curriculum, cutoff and fixed presentation budget')
        from patchwork_automaton.replay.control_pretraining import PARENTS_PER_ROUTINE, PRESENTATIONS
        args.min_tactical_presentations = PRESENTATIONS
        args.parents_per_routine = PARENTS_PER_ROUTINE
        if args.replay is None:
            args.replay = Path.home() / 'Code/mtgo-bot/replays/numpy/full-staged-pr687-20261117/dataset.json'
        if (args.seed, args.learning_rate, args.batch_size, args.tactical_batch_size, args.checkpoints,
            args.max_tactical_passes, args.max_parent_presentations, args.replay_validation_samples) != (
                42, 3e-5, 256, 128, 4, 2, 16, 16384):
            p.error('The Control protocol uses the registered optimizer, batch sizes, seed and validation schedule')
        return args
    if args.curriculum is not None or args.curriculum_cache is not None:
        p.error('The saved curriculum archive is used by the Control protocol')
    if args.replay is None or args.tactical is None or args.parent_sha256 is None:
        p.error('Matched and fixed-dose protocols require --replay, --tactical and --parent-sha256')
    if args.protocol == 'fixed-dose':
        if args.updates is not None or args.min_tactical_presentations is None or args.parents_per_routine is None:
            p.error('Fixed-dose requires --min-tactical-presentations and --parents-per-routine and sets updates from the dose')
    elif args.min_tactical_presentations is not None or args.parents_per_routine is not None or args.cutoff_source is not None:
        p.error('Fixed-dose budgets require --protocol fixed-dose')
    elif args.updates is None:
        args.updates = 1000
    return args


def main():
    args = parse_args()
    os.environ.setdefault('KERAS_BACKEND', 'tensorflow')
    os.environ.setdefault('MPLCONFIGDIR', '/tmp/arena-native-mpl')
    if args.check_only:
        from patchwork_automaton.replay.etb_pretraining import plan
        print(json.dumps(plan(args)), flush=True)
        return
    result = run(args)
    summary = dict(status=result['status'], selection=str(args.output/'selection.json'))
    if 'pretraining_status' in result:
        summary.update(pretraining_status=result['pretraining_status'], checkpoint=str(args.output/result['checkpoint']))
    print(json.dumps(summary), flush=True)
    if result['status'] != 'selected':
        raise SystemExit(2)


if __name__ == '__main__':
    main()
