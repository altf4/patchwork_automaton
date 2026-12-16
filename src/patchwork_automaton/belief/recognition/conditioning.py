"""Apply the calibrated family likelihood to complete deck hypotheses."""

from itertools import product

import numpy as np

from ..retrieval import softmax
from .posterior import BINS, MODES
from .worlds import LIMIT, ranked

# The checkpoint records its original producer's digest.
CONDITIONING_SOURCE = '791847dbbbc35014392e9ed79979934e66f1b64e72b37e791d9dc0faf34ef303'
GRID = np.asarray(list(product((0, 0.05, 0.10, 0.20, 0.40, 0.80), (0, 0.25, 0.5, 0.75, 1.0))))
GROUPS = 3 * (len(BINS) + 1)


def evidence(bank, features, shown, net, base, row):
    proposal = ranked(bank, features, shown, net.copies[row], base.copies[row])
    if proposal is None:
        raise ValueError('No compatible lists')
    ix, log, residual = proposal
    family = bank.tags[ix]
    # Adjust relative odds, leaving an unlabelled candidate neutral.
    eps = 1.0e-7
    p = net.family[row, family].astype(float)
    q = base.family[row, family].astype(float)
    ratio = np.where(family >= 0, np.clip(np.log(p + eps) - np.log(q + eps), -5.0, 5.0), 0.0)
    return ix, log, np.stack([residual, ratio])


def law(info, weights):
    ix, log, features = info
    delta = np.asarray(weights) @ features
    return ix, softmax(log + delta)


def choose(sums, counts):
    """Use 150 pseudo-positions from the same stage to stabilize sparse evidence bins."""
    k = 1 + len(BINS)
    total = sums.reshape(3, k, -1).sum(1)
    n = counts.reshape(3, k).sum(1)
    default = total.sum(0) / n.sum()
    avg = np.where(n[:, None] > 0, total / np.maximum(n[:, None], 1), default)
    shrink = sums + 150 * np.repeat(avg, k, axis=0)
    return {
        'soft': GRID[shrink.argmin(1)].tolist(),
        'copy_only': GRID[np.where(GRID[None, :, 1] == 0, shrink, np.inf).argmin(1)].tolist(),
        'family_only': GRID[np.where(GRID[None, :, 0] == 0, shrink, np.inf).argmin(1)].tolist(),
    }


def validate(record, signature):
    if (
        record['signature'] != signature
        or record['split'] != 1
        or record['source'] != CONDITIONING_SOURCE
        or record['limit'] != LIMIT
        or record['grid'] != GRID.tolist()
        or record['bins'] != list(BINS)
    ):
        raise ValueError('Inconsistent family correction')
    for mode in MODES:
        row = record['settings'][mode]
        if choose(np.asarray(row['sums']), np.asarray(row['counts'])) != row['chosen']:
            raise ValueError('Expected validation selections')
    return {mode: record['settings'][mode]['chosen'] for mode in MODES}
