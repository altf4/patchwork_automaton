"""Generate explicit per-family training and holdout quotas, including real flips."""
import argparse
from pathlib import Path

from patchwork_automaton.replay.tactical_challenges import FLIP_FAMILIES, balanced_corpus
from patchwork_automaton.replay.tactical_dataset import FAMILIES, PARTITIONS
from patchwork_automaton.replay.tactical_combo import FAMILIES as COMBO_FAMILIES


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--runtime', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--families', nargs='+', choices=('all', 'combo', *FAMILIES), default=['combat'])
    parser.add_argument('--purpose', choices=('coverage','flips'), default='coverage')
    for part in PARTITIONS:
        parser.add_argument('--' + part, type=int, default=0, help=f'Independent {part} parents per family')
    parser.add_argument('--holdout-card-seed', type=int, help='Reserve individual nonbasic Standard identities for validation and test (5%% each)')
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--max-attempts', type=int, help='Maximum proposals per family')
    parser.add_argument('--max-nodes', type=int, default=6000)
    parser.add_argument('--horizon', choices=('current_combat','return_attack'), default='return_attack')
    args = parser.parse_args()
    applicable = FLIP_FAMILIES if args.purpose == 'flips' else FAMILIES
    families = applicable if args.families == ['all'] else args.families
    if 'combo' in families:
        families = [name for option in families for name in
                    ([f for f in COMBO_FAMILIES if f in applicable] if option == 'combo' else [option])]
    result = balanced_corpus(args.runtime, args.output, families=families, purpose=args.purpose,
                             quotas={p:getattr(args,p) for p in PARTITIONS}, seed=args.seed,
                             max_attempts=args.max_attempts, holdout_card_seed=args.holdout_card_seed, max_nodes=args.max_nodes, horizon=args.horizon)
    print(f"Wrote {result['independent_parents']} independent parents and {result['records']} records to {args.output}")


if __name__ == '__main__':
    main()
