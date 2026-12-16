"""Duplicate-aware scoring for complete registrations on one position per match."""

import numpy as np

from .data import expand


def physical(matrix):
    """Canonical tokens for multiset intersection only. No physical-ID supervision."""
    n, k, v = matrix.shape
    rows, samples, card = np.nonzero(matrix)
    idx, ordinal = expand(matrix[rows, samples, card].astype(np.int32))
    token = (rows[idx] * v + card[idx]) * 256 + ordinal
    return token, rows[idx] * k + samples[idx]


def similarity(matrix):
    """Mean multiset overlap of each draw with all other draws of the same position."""
    n, k, v = matrix.shape
    if k < 2:
        raise ValueError('Need two draws for a distribution score')
    tokens, draw = physical(matrix)
    _, ix, freq = np.unique(tokens, return_inverse=True, return_counts=True)
    return np.bincount(draw, weights=freq[ix] - 1, minlength=n * k).reshape(n, k) / (k - 1)


def measure(truth, side, visible, draws, extras, land):
    """Score samples and a medoid selected without access to the registered answers.

    The copy score is the sum of Brier scores over indicators count(card) >= r,
    divided by the unknown inventory. Computing cross-overlap with different
    draws removes the positive finite-sample bias. Lower scores are better.
    """
    n, k, v = draws.shape
    known = visible.sum(1)
    size = truth.sum(1)
    hidden = size - known
    if np.any(visible > truth) or np.any(draws < visible[:, None, :]) or np.any(hidden <= 0):
        raise ValueError('Missing confirmed copies or no unknown cards')
    if not np.array_equal(draws.sum(2), np.broadcast_to(size[:, None], (n, k))):
        raise ValueError('Incorrect sampled size')
    agree = similarity(draws)
    side_agree = similarity(extras)
    side_size = extras.sum(2)
    # Same tie-break as representative(): minimize L1 over entire sets, main first.
    tie = 2 * np.rint(side_agree * (k - 1)) - (k - 2) * side_size
    best = np.where(agree == agree.max(1, keepdims=True), tie, -np.inf).argmax(1)
    rows = np.arange(n)
    overlap = np.minimum(truth[:, None, :], draws).sum(2)
    hit = overlap.mean(1)
    exact = overlap == size[:, None]
    side_hit = np.minimum(side[:, None, :], extras).sum(2)
    target_size = side.sum(1)
    total = side_size + target_size[:, None]
    f1 = np.divide(2.0 * side_hit, total, out=np.ones((n, k)), where=total > 0)
    side_exact = 2 * side_hit == total
    lands = draws[:, :, land].sum(2)
    return dict(
        unknown_overlap=(hit - known) / hidden,
        full_overlap=hit / size,
        correct_copies=hit,
        top_unknown_overlap=(overlap[rows, best] - known) / hidden,
        top_full_overlap=overlap[rows, best] / size,
        top_exact=exact[rows, best].astype(float),
        exact=exact.mean(1),
        any_exact=exact.any(1).astype(float),
        count_score=(size - 2.0 * hit + agree.mean(1)) / hidden,
        diversity=(size - agree.mean(1)) / hidden,
        land_count_mae=np.abs(lands - truth[:, land].sum(1)[:, None]).mean(1),
        side_length_hit=(side_size == target_size[:, None]).mean(1),
        side_length_mae=np.abs(side_size - target_size[:, None]).mean(1),
        side_correct_copies=side_hit.mean(1),
        side_f1=f1.mean(1),
        side_exact=side_exact.mean(1),
        registration_exact=(side_exact & exact).mean(1),
        predicted_empty=(side_size == 0).mean(1),
    )


def summary(rows, mask):
    selected = {key: np.mean(a[mask], dtype=float) for key, a in rows.items()}
    return dict(positions=int(mask.sum()), **{k: float(v) for k, v in selected.items()})


def paired(rows, control, mask):
    n = int(mask.sum())
    result = dict(positions=n)
    for key, values in rows.items():
        delta = values[mask] - control[key][mask]
        margin = 1.96 * float(np.std(delta, ddof=1)) / np.sqrt(n)
        mean = float(delta.mean())
        result[key] = dict(delta=mean, low=mean - margin, high=mean + margin)
    return result
