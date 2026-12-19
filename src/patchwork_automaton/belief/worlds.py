"""Sample hypothetical worlds for a single public position."""

import argparse
from pathlib import Path

import numpy as np

from .sampler import BeliefSampler, HiddenObject, Position
from .schema import read_json


def load_public(path):
    data = read_json(path)
    return Position(
        np.asarray(data['events'], dtype=np.int32),
        np.asarray(data['board'], dtype=np.int32).reshape(-1, 5),
        tuple(HiddenObject(**v) for v in data.get('hidden', [])),
    )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--pack', type=Path, required=True)
    p.add_argument('--model', type=Path, required=True)
    p.add_argument('--catalog', type=Path, required=True)
    p.add_argument('--deck-checkpoint', type=Path)
    p.add_argument('--calibration', type=Path)
    p.add_argument('--match-checkpoint', type=Path)
    p.add_argument('--first-game', type=Path, help='Public summary for the same opponent')
    p.add_argument('--example', required=True, type=Path)
    p.add_argument('--draws', type=int, default=4)
    p.add_argument('--seed', type=int, default=42)
    args = p.parse_args()
    earlier = None
    if args.first_game:
        if not args.match_checkpoint:
            p.error('--first-game needs --match-checkpoint')
        from .deck_match import FirstGame

        prior = read_json(args.first_game)
        earlier = FirstGame(prior['size'], tuple(prior['opponent']), tuple(prior['ours']))
    sampler = BeliefSampler.load(
        args.pack,
        args.model / 'best.npz',
        args.catalog,
        deck_checkpoint=args.deck_checkpoint,
        calibration=args.calibration,
        match_checkpoint=args.match_checkpoint,
    )
    observation = load_public(args.example)
    for i, world in enumerate(
        sampler.sample(
            observation, args.draws, np.random.default_rng(args.seed), first_game=earlier
        )
    ):
        source = (
            f'catalogue list {world.list_id}' if world.list_id is not None else 'generated list'
        )
        if earlier is not None:
            source = 'postboard estimate'
        print(f'World {i + 1}, {source}')
        if args.deck_checkpoint:
            for zone, cards in world.deck.named(sampler.names).items():
                print(' ', zone, sum(cards.values()))
                for name, n in cards.items():
                    print('    ', n, name)
        print('  Hand', [sampler.names[c] for c in world.hand])
        print('  Hidden objects', {k: sampler.names[c] for k, c in world.objects.items()})
        print(
            '  Library',
            len(world.library),
            'cards. Top three',
            [sampler.names[c] for c in world.library[:3]],
        )


if __name__ == '__main__':
    main()
