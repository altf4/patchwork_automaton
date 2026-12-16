"""Validate the calibration bundled with a saved joint predictor."""

import numpy as np

from ..recognition.conditioning import validate
from ..recognition.posterior import MODES
from ..schema import read_json


# The checkpoint records its original producer's digest.
DECISION_FIT_SOURCE = '419229c0bb262c46b2e0a350d93060bef2e0e9489a7a575690e1c5f8c32c6de6'


def optimum(terms):
    # Brier score along a line is quadratic. Blend by the exact minimizer on [0,1].
    a, b = np.moveaxis(terms, -1, 0)
    return np.clip(np.divide(-a, 2 * b, out=np.zeros_like(b), where=b > 1e-12), 0.0, 1.0)


def pool(terms, counts):
    """Same 150-observation regularizer as the separate reader."""
    part = terms.reshape(3, -1, 2, 2)
    total = part.sum(1)
    avg = total / np.maximum(1, counts.reshape(3, -1).sum(1))[:, None, None]
    avg = np.where((total[:, :, 1] > 0)[:, :, None], avg, total.sum(0) / max(1, counts.sum()))
    return optimum((part + 150 * avg[:, None, :, :]).reshape(-1, 2, 2))


def checked(path, signature):
    result = read_json(path)
    supported = {DECISION_FIT_SOURCE}
    if 'end_steps' in result and 'decision_frames' not in result:
        # The original boundary-only recipe and bundle are still supported.
        supported.add('9f211af69757d5d619de7903e99f19184a34927d224713e1c8388ce8374df0c0')
    if result['smoke'] or result['source_fit'] not in supported:
        raise ValueError('A full validation calibration is required')
    samples = validate(result, signature)
    table = {}
    for key in MODES:
        row = result['settings'][key]
        w = pool(np.asarray(row['terms']), np.asarray(row['ends']))
        if (
            not np.allclose(w, row['weights'], atol=1.0e-10, rtol=1.0e-10)
            or sum(row['counts']) != result['positions']
            or not np.isfinite(w).all()
        ):
            raise ValueError('Invalid calibration')
        table[key] = (w, np.array(samples[key]['soft']))
    return table
