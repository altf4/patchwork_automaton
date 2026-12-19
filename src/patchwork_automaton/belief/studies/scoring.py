"""Scores are computed only after prediction. All physical copies of a name are exchangeable."""

import numpy as np

from ..blind import marginal, BACKGROUND
from ..data import expand
from ..hands import multiset_hits
from ..schema import S
from .core import TASKS, ROLE_NAMES
from .host import HORIZON


def analytical(prob, truth, background):
    """First card sampled from the forecast vs a uniformly chosen true held copy."""
    sizes = (truth > 0).sum(1)
    row, col = expand(sizes)
    ids = np.sort(truth, axis=1)[:, ::-1][row, col]
    np.testing.assert_allclose(prob.sum(1), 1.0, rtol=2e-5, atol=1e-6)
    values = marginal(prob, background, sizes, row, ids)
    return dict(zip(('nll', 'hit', 'top', 'brier'), values.T))


def dense(index, mass, vocab):
    n = len(index)
    r = np.arange(n)
    item = index.reshape(n, -1) + r[:, None] * vocab
    return np.bincount(item.ravel(), weights=mass.ravel(), minlength=n * vocab).reshape(n, vocab)


def expected_lists(d, f, ids, pool, weights):
    """Exact expected overlap of proposed lists with all still unconfirmed copies."""
    c = d.c
    actual = c.decks_dense[c.games_for_frame[f], :, 0]
    left, _ = c.pools_and_targets(f)
    n, v = len(f), len(c.names)
    have = np.zeros((n, v), np.int32)
    have[np.arange(n)[:, None], actual] = left
    tgt = have[np.arange(n)[:, None, None], ids]
    hidden = have.sum(1)
    np.testing.assert_array_equal(pool.sum(2), np.broadcast_to(hidden[:, None], pool.shape[:2]))
    credit = np.minimum(tgt, pool).sum(2) / hidden[:, None]
    distribution = dense(ids, weights[:, :, None] * pool, v) / hidden[:, None]
    smoothed = (1.0 - BACKGROUND) * distribution + BACKGROUND * d.catalog.background
    r, i = np.nonzero(have)
    ll = np.bincount(r, weights=-have[r, i] * np.log(smoothed[r, i])) / hidden
    return dict(
        list_overlap=(credit * weights).sum(1),
        list_exact=((credit == 1) * weights).sum(1),
        list_nll=ll,
        list_top=credit[np.arange(n), weights.argmax(1)],
        support=(credit == 1).any(1).astype(float),
    )


def role_labels(d, f, truth):
    game = d.c.games_for_frame[f]
    last = d.c.eoffset[game] + d.c.games[game, 4] - 1
    end = d.now[f]
    loc = np.minimum(end[:, None] + np.arange(1, HORIZON + 1), last[:, None])
    shown = d.c.events[loc][:, :, [S, S + 2]]
    return d.role[truth].max(1), d.role[shown].max((1, 2)), end + HORIZON <= last


def direct_role_probs(d, f, truth, forecast):
    current, later, complete = role_labels(d, f, truth)
    return dict(
        current=current,
        future=later,
        complete=complete,
        p_current=forecast[:, : len(ROLE_NAMES)],
        p_future=forecast[:, len(ROLE_NAMES) :],
    )


def empirical(samples, truth, roles):
    """Score a finite ensemble, preserving dependence after particle resampling.

    Expand a duplicate name into ordinal tokens (copy >= 1, >= 2, ...).
    For each token require a forecast of its presence across the ensemble.
    The sum of squared errors divided by hand size equals 1 - 2*overlap
    + the squared length of the forecast divided by hand size.
    """
    n, k, width = samples.shape
    sizes = (truth > 0).sum(1)
    if (sizes == 0).any() or np.any((samples > 0).sum(2) != sizes[:, None]):
        raise ValueError('Inconsistent or empty hand')
    hit = multiset_hits(samples, truth)
    matched = hit.mean(1) / sizes
    rank = np.tril(samples[:, :, :, None] == samples[:, :, None, :]).sum(-1)
    rows, draw, copy = np.nonzero(samples)
    v = len(roles)
    stride = width + 1
    token = (rows * v + samples[rows, draw, copy]) * stride + rank[rows, draw, copy]
    tokens, count = np.unique(token, return_counts=True)
    squared = np.bincount(tokens // (v * stride), weights=(count / k) ** 2, minlength=n)
    brier = 1.0 - 2 * matched + squared / sizes
    result = dict(
        matched=matched,
        count_score=brier,
        any_hit=(hit > 0).mean(1),
        exact=(hit == sizes[:, None]).mean(1),
        cards=hit.mean(1),
        diversity=1.0 - squared / sizes,
    )
    errors = []
    for j, name in enumerate(TASKS):
        pred = roles[samples, j].max(2).mean(1, dtype=float)
        actual = roles[truth, j].max(1)
        result[name + '_p'] = pred
        result[name + '_brier'] = (pred - actual) ** 2
        errors.append(result[name + '_brier'])
    result['role_brier'] = np.mean(errors, axis=0)
    return result


def paired(delta, cluster, indexed=False):
    """Paired 95% intervals with a whole match as the independent sampling unit."""
    n = len(delta)
    value = float(np.mean(delta, dtype=float))
    group = cluster if indexed else np.unique(cluster, return_inverse=True)[1]
    total = np.bincount(group, weights=np.asarray(delta, dtype=float) - value)
    g = len(total)
    if g < 2:
        return dict(delta=value, clusters=g, low=None, high=None, se=None)
    se = float(np.sqrt((total @ total) * g / (g - 1)) / n)
    return dict(
        delta=value, clusters=g, low=value - 1.959964 * se, high=value + 1.959964 * se, se=se
    )
