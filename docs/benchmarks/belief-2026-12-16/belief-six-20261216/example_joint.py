"""Check the combined decoder, list scores and opponent weights without replay data."""

import argparse
from collections import Counter
from pathlib import Path

import numpy as np

from patchwork_automaton.belief.sampler import Position
from patchwork_automaton.belief.schema import E
from joint_sampler import JointHands


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--bundle', type=Path, required=True)
    p.add_argument('--joint', type=Path, default=Path(__file__).resolve().parent / 'fit/joint')
    args = p.parse_args()
    sampler = JointHands(args.bundle, args.joint)
    events = np.zeros((2, E), np.int32)
    events[:, :9] = [[1, 3, 1, 20, 20, 7, 7, 53, 53], [1, 11, 1, 20, 20, 7, 7, 53, 53]]
    board = np.zeros((0, 5), np.int32)
    before = Position(events[:1], board)
    now = Position(events, board)
    memory = sampler.memory()
    memory.update(before.events)
    kept = sampler.infer(now, 64, np.random.default_rng(42), earlier=[before], memory=memory)
    reference = sampler.infer(now, 64, np.random.default_rng(42))
    plain = sampler.infer(
        now, 64, np.random.default_rng(42), earlier=[before], memory=memory, update=False
    )
    assert kept.worlds == reference.worlds == plain.worlds
    np.testing.assert_allclose(plain.weights, 1 / 64)
    np.testing.assert_allclose(kept.expectation(np.ones((64, 3))), np.ones(3))
    assert kept.updates == 1 and reference.updates == 0
    np.testing.assert_allclose(reference.weights, 1 / 64)
    assert 1 <= kept.effective_size < 64
    assert np.ptp(kept.weights) > 0
    for world in kept.worlds:
        assert len(world.hand) == 7 and len(world.library) == 53
        assert Counter(world.hand + world.library) == Counter(dict(world.deck.main))
    burn = {
        sampler.names.index(x) for x in ('Burst Lightning', 'Lightning Helix', 'Lightning Strike')
    }
    assert 0 <= kept.probability_held(burn, 2) <= kept.probability_held(burn) <= 1
    print(
        'Validated',
        len(kept.worlds),
        'hypotheses with',
        kept.updates,
        'public interval and effective sample size',
        round(kept.effective_size, 3),
    )


if __name__ == '__main__':
    main()
