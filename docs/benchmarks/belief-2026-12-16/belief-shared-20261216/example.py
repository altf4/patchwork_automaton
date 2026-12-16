"""Synthetic public prefix, one inference, many internally consistent worlds."""

from collections import Counter
from dataclasses import replace
from pathlib import Path

import numpy as np

from patchwork_automaton.belief.sampler import Position
from patchwork_automaton.belief.schema import E, S
from patchwork_automaton.belief.shared.api import JointSampler


def main():
    model = JointSampler.load(Path(__file__).resolve().parent)
    mountain = model.lookup['Mountain']
    events = np.zeros((3, E), np.int32)
    events[:, 0] = 1
    events[:, 1] = [3, 3, 11]
    events[:, 2] = 1
    events[:, 3:9] = [20, 20, 7, 7, 53, 53]
    events[1:, 5] = 6
    events[1:, 9] = 1
    events[1:, 11] = 1
    events[1, S] = mountain
    position = Position(events, np.array([[mountain, 1, 0, 0, 0]], np.int32))
    forecast = model.infer(position, game=1, queue='Ladder')
    rng = np.random.default_rng(42)
    worlds = forecast.sample(64, rng)
    assert forecast.deck.at_least(mountain) == 1.0
    print('Most likely deck families after one Mountain')
    for name, p in forecast.deck.families[:3]:
        print(f'{p:6.1%}  {name}')
    print(f'Estimated chance of at least two Mountains  {forecast.deck.at_least(mountain, 2):.1%}')
    print('One consensus main for inspection')
    for i, n in forecast.deck.consensus.main:
        print(f'{n:2d}  {model.names[i]}')
    print('First sampled hand', ', '.join(model.names[i] for i in worlds[0].hand))
    for w in worlds:
        assert len(w.hand) == 6 and len(w.library) == 53
        assert Counter([mountain, *w.hand, *w.library]) == Counter(dict(w.deck.main))
    print('Distinct sampled mains', len({w.deck.main for w in worlds}))

    # Add two synthetic known identities. A real caller must learn these from
    # authorized observations such as a public reveal.
    hand = worlds[0].hand[0]
    top = worlds[0].library[0]
    known = replace(position, known_hand=(hand,), known_library=((0, top),))
    _, constrained = model.sample(known, 16, rng, queue='Ladder')
    for w in constrained:
        assert hand in w.hand and w.library[0] == top
        assert Counter([mountain, *w.hand, *w.library]) == Counter(dict(w.deck.main))
    print('Verified 64 ordinary worlds and 16 with fixed cards.')


if __name__ == '__main__':
    main()
