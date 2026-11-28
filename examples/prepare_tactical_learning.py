"""Pack verified tactical data and score private decision prefixes with a frozen actor."""
import argparse
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('manifest', type=Path)
    parser.add_argument('policy', type=Path)
    parser.add_argument('output', type=Path)
    parser.add_argument('--runtime', type=Path, required=True)
    parser.add_argument('--policy-sha256', required=True)
    parser.add_argument('--temperature', type=float, default=.5)
    parser.add_argument('--score-partitions', nargs='*', default=['validation'],
                        choices=('training', 'validation', 'test'))
    parser.add_argument('--workers', type=int, default=1, help='Parallel native replay and encoding workers')
    parser.add_argument('--verify-encoder', action='store_true')
    args = parser.parse_args()
    from patchwork_automaton.neural.devices import configure_runtime
    configure_runtime('cpu', hide_gpu=True)
    from patchwork_automaton.replay.tactical_learning import prepare
    result = prepare(args.manifest, args.policy, args.output, args.runtime, args.policy_sha256,
                     temperature=args.temperature, score_partitions=args.score_partitions,
                     verify_encoder=args.verify_encoder, workers=args.workers)
    print(f"Packed {sum(s['samples'] for s in result['shards'])} policy choices, including decoder factors, in {args.output}")


if __name__ == '__main__':
    main()
