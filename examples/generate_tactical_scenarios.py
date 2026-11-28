"""Generate independent, engine-graded Magic decision positions."""
import argparse
import json
from pathlib import Path

from patchwork_automaton.replay.tactical_combat_roles import MATCHUPS
from patchwork_automaton.replay.tactical_dataset import FAMILIES, PARTITIONS, generate_dataset


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--runtime', type=Path, required=True, help='Verified schema-227 Direct runtime directory')
    parser.add_argument('--output', type=Path, required=True, help='New directory for the replayable corpus')
    parser.add_argument('--family', choices=(*FAMILIES,'all'), default='combat')
    parser.add_argument('--combat-matchup', choices=MATCHUPS, help='Request a combat role arrangement; defaults to a mixture')
    parser.add_argument('--holdout-card-seed', type=int, help='Reserve individual nonbasic Standard identities for validation and test (5%% each)')
    parser.add_argument('--seed', type=int, default=42)
    from patchwork_automaton.replay.tactical_combo_decks import MECHANISMS
    parser.add_argument('--combo-mechanism', choices=MECHANISMS, help='Focus a combo routine on one interaction')
    parser.add_argument('--combo-start', choices=('mixed', 'natural', 'conditioned'), default='mixed')
    parser.add_argument('--combo-deck-seed', type=int, help='Keep one pilot list fixed across game seeds')
    parser.add_argument('--combo-opponent-seed', type=int, help='Keep one opposing list fixed across game seeds')
    parser.add_argument('--count', type=int, default=100, help='Independent parent positions')
    parser.add_argument('--partition', choices=(*PARTITIONS,'all'), default='all')
    parser.add_argument('--max-nodes', type=int, default=6000)
    parser.add_argument('--max-attempts', type=int)
    parser.add_argument('--horizon', choices=('return_attack','current_combat'), default='return_attack')
    parser.add_argument('--variants', nargs='*', choices=('pressure','seat_swap'), default=[])
    args = parser.parse_args()
    print(json.dumps(generate_dataset(**vars(args)), indent=2))


if __name__ == '__main__':
    main()
