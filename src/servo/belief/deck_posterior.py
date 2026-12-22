"""Calibrated catalogue ranking and conditional generation for closed lists."""

import numpy as np
import tensorflow as tf


def public_bins(exposed):
    """Regimes with 0, 1–2, 3–5, 6–9 and at least 10 known physical copies."""
    return np.searchsorted([0, 2, 5, 9], exposed, side='left')


def first_probabilities(gen, z, base, size):
    """Predict an unknown physical copy before selecting any deck or generating a prefix."""
    left = tf.convert_to_tensor(size - base.sum(1), tf.int32)
    fixed = tf.convert_to_tensor(base, tf.int32)
    logits, _ = gen.net.decode(
        tf.convert_to_tensor(z, tf.float32),
        fixed,
        tf.zeros_like(fixed),
        left,
        tf.zeros_like(left),
        gen.token,
        gen.keys,
    )
    return tf.nn.softmax(logits).numpy()


def factors(decks, observed, logprior, exposure, old_score, p):
    """Per-candidate log likelihood terms. No true registration enters this function."""
    ids = decks[:, :, 0]
    qty = decks[:, :, 1] - observed[ids]
    if (qty < 0).any():
        raise ValueError('Incompatible catalogue hypothesis')
    residual = qty.sum(1, keepdims=True)
    # Affinity of the predicted distribution with the unseen portion of each list.
    affinity = np.sqrt(p[ids] * qty / np.maximum(1, residual)).sum(axis=1)
    a = np.column_stack([exposure - logprior, old_score, 10.0 * affinity])
    return a - a.mean(axis=0, keepdims=True)
