"""Compare packed tactical score reports and optional matched native full-game JSONL files."""
import argparse
import json
from pathlib import Path
import numpy as np

from patchwork_automaton.replay.tactical_transfer import compare_games, compare_puzzles


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('replay_scores', type=Path)
    parser.add_argument('mixed_scores', type=Path)
    parser.add_argument('--partition', choices=('training', 'validation', 'test'), default='validation')
    parser.add_argument('--families', nargs='+', default=['combat', 'removal', 'stack', 'timing'])
    parser.add_argument('--replay-games', type=Path)
    parser.add_argument('--mixed-games', type=Path)
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--replicates', type=int, default=2000)
    args = parser.parse_args()
    if args.replicates < 2 or (args.replay_games is None) != (args.mixed_games is None):
        parser.error('Provide at least two bootstrap replicates and both full-game files together.')
    rng = np.random.default_rng(args.seed)
    result = dict(seed=args.seed, replicates=args.replicates, puzzles=compare_puzzles(
        args.replay_scores, args.mixed_scores, args.partition, rng, args.replicates, args.families))
    if args.replay_games:
        result['full_games'] = compare_games(args.replay_games, args.mixed_games, rng, args.replicates,
            result['puzzles']['replay_checkpoint_sha256'], result['puzzles']['mixed_checkpoint_sha256'])
    print(json.dumps(result, indent=2, sort_keys=True, allow_nan=False))


if __name__ == '__main__':
    main()
