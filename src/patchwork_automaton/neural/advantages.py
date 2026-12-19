"""Frozen actor credit assignment for complete learner-decision trajectories."""
import math
import numpy as np


def terminal_gae(values, reward, *, lam):
    """GAE(gamma=1, lambda) over one complete, terminal-outcome game.

    There is one transition per recorded learner decision, including forced
    actions. Intermediate rewards are zero; only the last decision receives
    the outcome. The terminal bootstrap is zero, including protocol-adjudicated
    draws: these are complete games under the experiment's existing objective,
    not truncated segments to bootstrap. Never join different games or seats.
    """
    values = np.asarray(values, np.float32)
    if values.ndim != 1 or not np.isfinite(values).all():
        raise ValueError('GAE requires finite, one-dimensional behavior values')
    if not math.isfinite(lam) or not 0 <= lam <= 1 or reward not in (-1., 0., 1.):
        raise ValueError('Invalid GAE lambda or terminal outcome')
    if lam == 1:
        return np.asarray(reward - values, np.float32)
    advantages = np.empty(len(values), np.float32)
    following_value = following_advantage = 0.
    for index in range(len(values) - 1, -1, -1):
        delta = (reward if index == len(values) - 1 else 0.) + following_value - float(values[index])
        following_advantage = delta + lam * following_advantage
        advantages[index] = following_advantage
        following_value = float(values[index])
    return advantages
