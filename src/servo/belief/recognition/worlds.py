"""Sample complete catalogue mains. The consensus list is a separate point decision."""

import numpy as np

from ..retrieval import softmax
from .templates import propose

# The checkpoint records its original producer's digest.
SELECTION_SOURCE = '5b48979856274f0f5fe73ee3bad74337c265695097047e4004f8f149e203d7c5'
LIMIT = 256
GRID = (0.0, 0.025, 0.05, 0.1, 0.2, 0.4, 0.8, 1.6)


def ranked(bank, features, shown, neural, empirical, *, offset=0.5):
    """Soft evidence relative to the same queue prior, without extra unearned votes for popular cards."""
    size, game, queue = map(int, features)
    exposed = shown[shown > 0].tolist()
    index, p, valid = propose(bank, size, exposed, game, queue, limit=LIMIT, offset=offset)
    if not valid:
        return None
    slot = bank.slot[index, :size]
    if (slot < 0).any():
        raise ValueError('Unknown template copy')
    advantage = (neural - empirical)[slot].sum(axis=1, dtype=float)
    return index, np.log(p), advantage


def distribution(proposals, strength):
    if proposals is None:
        raise ValueError('No compatible complete list')
    index, log, advantage = proposals
    return index, softmax(log + strength * advantage)


def validate_selection(selection, signature):
    if (
        selection['signature'] != signature
        or selection['split'] != 1
        or selection['smoke']
        or selection['limit'] != LIMIT
        or list(GRID) != selection['grid']
        or selection['source'] != SELECTION_SOURCE
    ):
        raise ValueError('Wrong world calibration')
    for k in ('public', 'event', 'match'):
        if selection['strength'][k] != GRID[int(np.argmin(selection['scores'][k]))]:
            raise ValueError('Wrong selection')
    return selection['strength']
