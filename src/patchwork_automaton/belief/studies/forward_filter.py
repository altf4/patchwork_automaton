"""Follow-up to the trajectory filter. Roll anonymous survivors forward from an earlier prefix.

The proposal is conditioned on the public observations through the query. It
reserves every required exposed copy exactly once and samples which draws
delivered those copies. Remaining arrivals are filled in forward time. After
an intermediate resampling, descendants can draw different new identities.
No held label, event after the query, or private registration is needed.
"""

import numpy as np
import tensorflow as tf

from ..hands import draw_cdf
from ..network import log_masked
from ..schema import MAX_SLOTS
from .hand import slot_shift
from .particle import previous, systematic
from .transitions import ACT, DRAW, chains

SURVIVOR = 1


def schedule(sizes, modes, spent, k, rng):
    """Sample arrival times, retaining markers for unknown survivors in each earlier hand.

    The reverse construction allocates only timing, never a hidden card
    identity. The last hand consists entirely of anonymous survivors.
    """
    n, depth = modes.shape
    now = np.where(np.arange(MAX_SLOTS) < sizes[:, -1:, None], SURVIVOR, 0).astype(np.int16)
    now = now.repeat(k, axis=1)
    prior = np.empty((n, depth, k, MAX_SLOTS), np.int16)
    born = np.zeros((n, depth, k), np.int16)
    revealed = np.zeros((n, depth, MAX_SLOTS), bool)
    for t in reversed(range(depth)):
        j = modes[:, t]
        old, mask = previous(now, j, spent[:, t], sizes[:, t], sizes[:, t + 1], rng)
        born[:, t] = (now == SURVIVOR).sum(2) - (old == SURVIVOR).sum(2)
        prior[:, t] = old
        revealed[:, t] = mask
        now = old
    if np.any(born < 0) or np.any(born[modes != DRAW] != 0):
        raise ValueError('Arrival on a non-draw step')
    return prior, born, revealed


def assemble(markers, carried):
    """Supply names to anonymous copies, leaving committed public spends untouched."""
    mask = markers == SURVIVOR
    if np.any(mask.sum(-1) != (carried > 0).sum(-1)):
        raise ValueError('Wrong survivor count')
    order = np.maximum(0, mask.cumsum(-1) - 1)
    return np.where(mask, np.take_along_axis(carried, order, axis=-1), markers)


def draw_uniform(names, inventory, carried, quantity, random):
    """In-place update to the forward particles, without replacement."""
    base = np.count_nonzero(carried, axis=2)
    for i in range(int(quantity.max(initial=0))):
        r, p = np.nonzero(quantity > i)
        remaining = inventory[r, p]
        cdf = np.cumsum(remaining, axis=1)
        if (cdf[:, -1] <= 0).any():
            raise ValueError('Exhausted library')
        pick = (cdf <= random[r, p, i, None] * cdf[:, -1:]).sum(1)
        carried[r, p, base[r, p] + i] = names[r, p, pick]
        inventory[r, p, pick] -= 1


class Opening:
    def __init__(self, d, table):
        self.m = d.model
        self.cards = d.cards
        self.keys = table.keys
        self.ids = table.ids

    @tf.function(reduce_retracing=True)
    def __call__(self, z, deck, pool, earliest, u):
        n, k = tf.shape(deck)[0], tf.shape(deck)[1]
        deck = tf.reshape(deck, [-1])
        ids = tf.gather(self.ids, deck)
        remaining = tf.reshape(pool, tf.shape(ids))
        hand = tf.reshape(earliest, [-1, MAX_SLOTS])
        fixed = tf.where(hand > SURVIVOR, hand, 0)
        prefix = tf.reduce_sum(tf.gather(self.cards, fixed), axis=1)
        start = tf.reduce_sum(tf.cast(fixed > 0, tf.int32), axis=1)
        target = tf.reduce_sum(tf.cast(hand == SURVIVOR, tf.int32), axis=1)
        features = self.m.features(
            self.cards, tf.repeat(z, k, axis=0), tf.gather(self.keys, deck), ids
        )
        generated = tf.zeros_like(hand)
        for t in tf.range(tf.reduce_max(target)):
            active = target > t
            shift = slot_shift(self.m, features, prefix, start + t)
            p = tf.nn.softmax(log_masked(remaining) + shift)
            ix = draw_cdf(tf.where(active[:, None], p, 1.0), tf.reshape(u[:, :, t], [-1]))
            new = tf.where(active, tf.gather(ids, ix, batch_dims=1), 0)
            prefix += tf.gather(self.cards, new)
            remaining -= tf.one_hot(ix, tf.shape(ids)[1]) * tf.cast(active[:, None], tf.float32)
            generated += tf.one_hot(t, MAX_SLOTS, dtype=tf.int32)[None, :] * new[:, None]
        tf.debugging.assert_non_negative(remaining)
        return tf.reshape(generated, [n, k, MAX_SLOTS]), tf.reshape(remaining, tf.shape(pool))


def proposals(d, links, opening, frames, decks, rng, depth):
    mode, spent = links
    idx = chains(frames, mode, depth)
    modes = mode[idx]
    start = frames - (modes > 0).sum(1)
    points = start[:, None] + np.column_stack([np.zeros(len(frames), int), (modes > 0).cumsum(1)])
    if np.any(points[:, -1] != frames) or np.any(idx[modes > 0] != points[:, 1:][modes > 0]):
        raise ValueError('Invalid public interval')
    sizes = d.c.events[d.now[points], 5]
    k = decks.shape[1]
    prior, born, revealed = schedule(sizes, modes, spent[idx], k, rng)
    # Subtract exposed copies as of the query. Future spends in the prefix are
    # already reserved. Only the final anonymous hand and library remain here.
    rows = d.catalog.decks[decks]
    names = rows[:, :, :, 0]
    count = rows[:, :, :, 1]
    known = d.public.public[frames]
    visible = np.zeros((len(frames), len(d.c.names)), np.int16)
    r, i = np.nonzero(known)
    np.add.at(visible, (r, known[r, i]), 1)
    inventory = count - visible[np.arange(len(frames))[:, None, None], names]
    if np.any(inventory < 0):
        raise ValueError('Incompatible particle')
    u = rng.random((len(frames), k, MAX_SLOTS))
    opening_hand, remaining = opening(
        d.public.context[start],
        decks.astype(np.int32),
        inventory.astype(np.float32),
        prior[:, 0].astype(np.int32),
        u,
    )
    n = len(frames)
    draw = rng.random((n, depth, k, int(born.max(initial=1))))
    offsets = rng.random((n, depth))
    return dict(
        steps=idx,
        modes=modes,
        prior=prior,
        born=born,
        revealed=revealed,
        names=names,
        hand=opening_hand.numpy().astype(np.int16),
        pool=remaining.numpy().astype(np.int16),
        uniforms=draw,
        offsets=offsets,
        inventory=inventory,
    )


def advance(plan, likelihood, strength, base, threshold=0.5):
    modes = plan['modes']
    n, depth = modes.shape
    hand = plan['hand'].copy()
    k = hand.shape[1]
    pool = plan['pool'].copy()
    ancestor = np.tile(np.arange(k), (n, 1))
    weights = np.zeros((n, k), float)
    last = np.max(np.where(modes == ACT, np.arange(depth), -1), axis=1)
    intermediate = np.zeros(n, np.int32)
    total_replicated = np.zeros(n, np.int32)
    for t in range(depth):
        draw = np.flatnonzero(modes[:, t] == DRAW)
        if len(draw):
            parent = ancestor[draw]
            take = plan['born'][draw[:, None], t, parent]
            names = plan['names'][draw[:, None], parent]
            occupied, inv = hand[draw].copy(), pool[draw].copy()
            draw_uniform(names, inv, occupied, take, plan['uniforms'][draw, t])
            hand[draw], pool[draw] = occupied, inv
        act = np.flatnonzero(modes[:, t] == ACT)
        if len(act) and strength > 0:
            markers = plan['prior'][act[:, None], t, ancestor[act]]
            before = assemble(markers, hand[act])
            ends = plan['steps'][act, t]
            log = likelihood(ends - 1, before, plan['revealed'][act, t])[:, :, 0]
            weights[act] += strength * log
            prob = np.exp(weights[act] - weights[act].max(1, keepdims=True))
            prob /= prob.sum(1, keepdims=True)
            final = last[act] == t
            choose = final | ((prob**2).sum(1) > 1.0 / (k * threshold))
            rows = act[choose]
            if len(rows):
                parent = systematic(prob[choose], plan['offsets'][rows, t])
                for item in (hand, pool, ancestor):
                    item[rows] = item[rows[:, None], parent]
                weights[rows] = 0.0
                intermediate[rows] += ~final[choose]
                total_replicated[rows] += (np.diff(parent, axis=1) == 0).sum(1).astype(np.int32)
    # Every unspent copy is returned in either the library or the current hand.
    if np.any(pool < 0) or np.any((hand > 0).sum(2) != (base > 0).sum(2)):
        raise ValueError('Invalid final size or negative inventory')
    original = plan['inventory'][np.arange(n)[:, None], ancestor]
    names = plan['names'][np.arange(n)[:, None], ancestor]
    remaining = original.copy()
    r, j, p = np.nonzero(hand)
    selected = names[r, j] == hand[r, j, p, None]
    if np.any(selected.sum(1) != 1):
        raise ValueError('Invented card')
    np.subtract.at(remaining, (r, j, selected.argmax(1)), 1)
    if not np.array_equal(remaining, pool):
        raise ValueError('Inconsistent final copies')
    hand[last < 0] = base[last < 0]
    return hand, dict(
        intermediate=intermediate, resampled=total_replicated, steps=(modes == ACT).sum(1)
    )
