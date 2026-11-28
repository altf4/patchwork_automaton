"""Sample complete bounded puzzle trajectories using a frozen opponent."""
import argparse
import json
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('manifest', type=Path)
    parser.add_argument('learner', type=Path)
    parser.add_argument('opponent', type=Path)
    parser.add_argument('output', type=Path, help='New JSONL file for episode outcomes')
    parser.add_argument('--runtime', type=Path, required=True)
    parser.add_argument('--learner-sha256', required=True)
    parser.add_argument('--opponent-sha256', required=True)
    parser.add_argument('--partition', default='validation', choices=('training', 'validation', 'test'))
    parser.add_argument('--repetitions', default=1, type=int)
    parser.add_argument('--seed', default=42, type=int)
    parser.add_argument('--temperature', default=.5, type=float)
    parser.add_argument('--limit', type=int)
    args = parser.parse_args()
    from patchwork_automaton.neural.devices import configure_runtime
    configure_runtime('cpu', hide_gpu=True)
    from patchwork_automaton.replay.tactical_episodes import evaluate
    print(json.dumps(evaluate(args.manifest, args.runtime, args.learner, args.opponent,
                              args.learner_sha256, args.opponent_sha256, args.output,
                              args.partition, args.repetitions, args.seed, args.temperature, args.limit)))


if __name__ == '__main__':
    main()
