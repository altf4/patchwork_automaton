"""Prefix-only trajectory proposals and sequential importance resampling.

Each particle proposes a complete compatible deck and a present hand. Undo
publicly accounted-for transitions to propose a history for that same world,
then apply the observation likelihoods in time order. This is an offline,
tempered update to an already history-conditioned proposal, not an exact
Bayesian posterior or a live rules-engine simulation.
"""

import numpy as np
import tensorflow as tf

from ..schema import S, MAX_SLOTS
from .opponent import group_index
from .transitions import ACT, DRAW, chains


def previous(current, mode, spent, old_size, new_size, rng):
    """Invert only observable changes. No access to a replay's actual hand."""
    n, k, width = current.shape
    if np.any((current > 0).sum(2) != new_size[:, None]):
        raise ValueError('Proposed hand out of sync')
    before = current.copy()
    exposed = np.zeros((n, width), bool)
    i, j = np.nonzero(spent)
    if len(i):
        if np.any(mode[i] != ACT):
            raise ValueError('Unknown spending event')
        place = new_size[i] + j
        before[i, :, place] = spent[i, j, None]
        exposed[i, place] = True
    # A draw-only interval has unknown arrival identities. Integrate over an
    # exchangeable assignment of those arrivals to the proposed current hand.
    draws = mode == DRAW
    if draws.any():
        h = current[draws]
        order = np.argsort(np.where(h > 0, rng.random(h.shape), 2.0), axis=-1)
        kept = np.take_along_axis(h, order, axis=-1)
        before[draws] = np.where(np.arange(width) < old_size[draws, None, None], kept, 0)
    if np.any((before > 0).sum(2) != old_size[:, None]):
        raise ValueError('Could not account for every observed hand-size change')
    return before, exposed


class Likelihood:
    def __init__(self, net, data, reference):
        self.net = net
        self.data = data
        self.reference = reference

    @tf.function(reduce_retracing=True)
    def log_likelihood(self, hand, z, state, revealed, ref):
        k = tf.shape(hand)[1]
        ids = tf.reshape(hand, [-1, MAX_SLOTS])
        x = dict(hand=ids, z=tf.repeat(z, k, axis=0), state=tf.repeat(state, k, axis=0))
        logits = tf.reshape(self.net(x), tf.shape(hand))

        # Algebraically equal to using the spent fraction for repeated copies:
        # every permutation of identical copies is equiprobable under the model
        # AND the uniform-copy reference. Their multiplicities cancel.
        def score(a):
            signed = tf.where(revealed[:, None, :], a, -a)
            return tf.reduce_sum(tf.where(hand > 0, tf.math.log_sigmoid(signed), 0.0), axis=2)

        return tf.stack([score(logits), score(ref)], axis=2)

    def __call__(self, start, hand, revealed):
        d = self.data
        n, k, _ = hand.shape
        state = d.c.events[d.now[start], :S].astype(np.int32)
        ix = group_index(np.repeat(state, k, axis=0), d.kind, d.cost, hand.reshape(n * k, -1))
        ref = self.reference[ix].reshape(hand.shape)
        return self.log_likelihood(
            hand.astype(np.int32), d.public.context[start], state, revealed, ref
        ).numpy()


def trajectories(d, links, frames, proposed, likelihood, rng, depth=12):
    """Return log likelihoods in chronological order. No observation follows a query."""
    mode, spend = links
    windows = chains(frames, mode, depth)
    n, k, _ = proposed.shape
    evidence = np.zeros((n, depth, k, 2), np.float32)
    hands = proposed.copy()
    for t in range(depth - 1, -1, -1):
        where = np.flatnonzero(windows[:, t])
        if not len(where):
            break
        end = windows[where, t]
        step = mode[end]
        now = d.c.events[d.now[end], 5]
        old = d.c.events[d.now[end - 1], 5]
        before, exposed = previous(hands[where], step, spend[end], old, now, rng)
        hands[where] = before
        active = step == ACT
        if active.any():
            evidence[where[active], t] = likelihood(
                end[active] - 1, before[active], exposed[active]
            )
    if not np.isfinite(evidence).all():
        raise FloatingPointError('Particle likelihoods')
    return evidence, mode[windows], (spend[windows] > 0).any(2)


def systematic(weights, uniforms):
    """One uniform per row, stratified across the entire cumulative mass."""
    n, k = weights.shape
    cdf = weights.cumsum(1, dtype=np.float64)
    if np.any(weights < 0) or (cdf[:, -1] <= 0).any() or not np.isfinite(cdf).all():
        raise ValueError('Invalid resampling mass')
    cdf /= cdf[:, -1:]
    edges = (np.arange(k)[None, :] + uniforms[:, None]) / k
    # Searchsorted on each row separately avoids rounding at row boundaries.
    return np.asarray(
        [np.searchsorted(cdf[i], edges[i], side='right') for i in range(n)], dtype=np.int32
    ).reshape(n, k)


def resample(loglike, active, strength, uniforms, threshold=0.5):
    """Keep whole trajectories intact, including their proposed deck, until final draw."""
    n, h, k = loglike.shape
    index = np.tile(np.arange(k, dtype=np.int32), (n, 1))
    cumulative = np.zeros((n, k), np.float64)
    steps = np.zeros(n, np.int32)
    lowest = np.full(n, float(k))
    last = np.max(np.where(active, np.arange(h), -1), axis=1)
    for j in range(h):
        rows = np.flatnonzero(active[:, j])
        if not len(rows):
            continue
        cumulative[rows] += strength * np.take_along_axis(loglike[rows, j], index[rows], axis=1)
        logw = cumulative[rows]
        prob = np.exp(logw - logw.max(1, keepdims=True))
        prob /= prob.sum(1, keepdims=True)
        ess = 1.0 / (prob**2).sum(1)
        lowest[rows] = np.minimum(lowest[rows], ess)
        final = last[rows] == j
        refresh = final | (ess < threshold * k)
        chosen = rows[refresh]
        if len(chosen):
            ix = systematic(prob[refresh], uniforms[chosen, j])
            index[chosen] = np.take_along_axis(index[chosen], ix, axis=1)
            steps[chosen] += (~final[refresh]).astype(np.int32)
            cumulative[chosen] = 0.0
    unique = 1 + np.count_nonzero(np.diff(np.sort(index, axis=1), axis=1), axis=1)
    return index, dict(min_ess=lowest, ancestry=unique, intermediate=steps)
