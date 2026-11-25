"""Temporal credit, stored rollout admission, and native PPO packing."""

import numpy as np
import pytest

from patchwork_automaton.neural.advantages import terminal_gae
from patchwork_automaton.replay.intermediate_credit import intermediate_targets


@pytest.mark.parametrize('outcome', [-1., 0., 1.])
def test_terminal_settlement_and_control(outcome):
    values = [.1, .4, -.25]
    potentials = [0., .15, -.08]
    returns, advantages = intermediate_targets(values, potentials, [2, 7, 12], outcome,
                                              arm='archetype', lam=1.)
    np.testing.assert_allclose(returns, outcome - np.array(potentials), atol=1e-7)
    np.testing.assert_allclose(advantages, returns - values, atol=1e-7)
    assert returns[0] == outcome
    control, advantage = intermediate_targets(values, [0., 0., 0.], [2, 7, 12], outcome,
                                              arm='control', lam=.95)
    np.testing.assert_array_equal(control, np.full(3, outcome))
    np.testing.assert_allclose(advantage, terminal_gae(values, outcome, lam=.95), atol=1e-7)


def test_factors_do_not_decay_time_or_duplicate_progress():
    returns, advantages = intermediate_targets([.2, -.1, .3, 0.], [0., .1, .1, -.05],
                                              [11, 14, 14, 18], 1., arm='archetype', lam=.95)
    np.testing.assert_allclose(returns, [1., .9, .9, 1.05], atol=1e-7)
    np.testing.assert_allclose(advantages, [.700125, .9475, .5475, 1.05], atol=1e-6)


@pytest.mark.parametrize('potentials,revisions,arm', [
    ([.01, .01], [1, 2], 'archetype'),
    ([0., np.nan], [1, 2], 'archetype'),
    ([0., .21], [1, 2], 'archetype'),
    ([0., .01], [1, 1], 'archetype'),
    ([0., .01], [2, 1], 'archetype'),
    ([0., .01], [1, 2], 'control'),
    ([[0.], [.01]], [1, 2], 'archetype'),
])
def test_invalid_temporal_metadata(potentials, revisions, arm):
    with pytest.raises(ValueError):
        intermediate_targets([0., 0.], potentials, revisions, 1., arm=arm, lam=.95)
