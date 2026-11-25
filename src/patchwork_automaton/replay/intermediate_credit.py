"""Temporal targets for Hartford archetype reward experiments."""
import numpy as np

from .intermediate_rewards import POTENTIAL_SCALE


def intermediate_targets(values, potentials, revisions, outcome, *, arm, lam):
    """Full critic returns and GAE for one seat in one complete game, gamma=1.

    Factors of the same engine response take zero game time. The trace decays
    only across responses. Each factor still has its own behavior value.
    """
    values = np.asarray(values, dtype=np.float32)
    potentials = np.asarray(potentials)
    revisions = np.asarray(revisions)
    if (values.ndim != 1 or not len(values) or not np.isfinite(values).all()
            or outcome not in (-1., 0., 1.) or not 0 <= lam <= 1):
        raise ValueError('Invalid intermediate reward trajectory')
    if (potentials.shape != values.shape or potentials.dtype.kind not in 'iuf'
            or not np.isfinite(potentials).all() or potentials[0] != 0
            or np.any(np.abs(potentials) > float(np.float32(POTENTIAL_SCALE)))):
        raise ValueError('Expected finite, bounded, initially zero reward potentials')
    if arm not in ('control', 'archetype') or (arm == 'control' and np.any(potentials != 0)):
        raise ValueError('Invalid reward potentials for the specified experiment arm')
    if (revisions.shape != values.shape or revisions.dtype.kind not in 'iu' or revisions[0] < 0
            or np.any(revisions[1:] < revisions[:-1])
            or np.any((revisions[1:] == revisions[:-1]) & (potentials[1:] != potentials[:-1]))):
        raise ValueError('Expected chronological reward revisions, with one potential per response')

    # r_t = outcome_if_terminal + Phi(next) - Phi(now), with Phi(terminal)=0.
    # The remaining undiscounted reward is therefore outcome - Phi(now).
    returns = np.asarray(outcome - potentials, dtype=np.float32)
    advantages = np.empty_like(values)
    last = len(values) - 1
    advantages[last] = returns[last] - values[last]
    for i in range(last - 1, -1, -1):
        delta = float(potentials[i + 1]) - float(potentials[i]) + float(values[i + 1]) - float(values[i])
        decay = 1. if revisions[i] == revisions[i + 1] else lam
        advantages[i] = delta + decay * float(advantages[i + 1])
    return returns, advantages
