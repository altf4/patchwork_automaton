"""Estimate copy probabilities and complete, size-constrained main decks."""

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import tensorflow as tf

from ..schema import digest
from .bank import Bank
from .model import load

BINS = (1, 2, 3, 6, 10)
MODES = ('public', 'event', 'match')


@dataclass
class Distribution:
    # Probability of each unconfirmed copy threshold. Known ones are masked out.
    copies: np.ndarray
    family: np.ndarray


def labels_for(x):
    seen = (x['seen'] > 0).sum(1)
    part = np.where(x['extra'][:, 1] == 1, 0, 1 + np.any(x['first'] > 0, axis=1).astype(np.int32))
    return np.searchsorted(BINS, seen, side='right') + part * (len(BINS) + 1)


def bound(space, prob, shown):
    """Ignore the first k coordinates for k confirmed copies. Do this after forecasting."""
    idx = space.index(shown)
    rr, cc = np.nonzero(idx >= 0)
    prob[rr, idx[rr, cc]] = 0
    return prob


def coherent(space, raw, shown, size):
    """Enforce monotone copy probabilities and the known total by a shared odds shift.

    Sorting only within one name gives the same sum of probabilities. Confirmed
    thresholds are forced to one before sorting, and removed from the output.
    """
    observed = space.index(shown)
    rows, cols = np.nonzero(observed >= 0)
    q = raw.astype(np.float32, copy=True)
    q[rows, observed[rows, cols]] = 1.0
    for pid in space.groups:
        q[:, pid] = np.sort(q[:, pid], axis=2)[:, :, ::-1]
    q[rows, observed[rows, cols]] = 0.0
    needed = size - (shown > 0).sum(1)
    for _ in range(6):
        total = q.sum(1, dtype=np.float64)
        if np.max(np.abs(total - needed)) < 0.0001:
            break
        # Newton step on log-odds. Finite bounds keep very confident forecasts stable.
        variance = np.maximum(total - (q * q).sum(1, dtype=np.float64), 1e-5)
        multiplier = np.exp(np.clip((needed - total) / variance, -4, 4)).astype(np.float32)[:, None]
        q *= multiplier / (1.0 + (multiplier - 1.0) * q)
        np.clip(q, 0.0, 1.0, out=q)
    q[needed == 0] = 0.0
    bad = np.abs(q.sum(1, dtype=float) - needed) > 0.002
    for j in np.flatnonzero(bad):
        # A highly saturated row can need more than six steps.
        a = np.clip(raw[j].astype(np.float64), 1e-12, 1.0 - 1e-12)
        keep = observed[j, observed[j] >= 0]
        a[keep] = 1.0
        for pid in space.groups:
            a[pid] = np.sort(a[pid], axis=1)[:, ::-1]
        a[keep] = 0.0
        lo, hi = -45.0, 45.0
        for _ in range(56):
            z = (lo + hi) / 2.0
            p = a / (a + (1.0 - a) * np.exp(-z))
            if p.sum() > needed[j]:
                hi = z
            else:
                lo = z
        q[j] = p
    if not np.all(np.isfinite(q)) or np.max(np.abs(q.sum(1, dtype=float) - needed)) > 0.003:
        raise ValueError('Probability projection failed')
    return q


def top_names(space, prob, n):
    """Choose exactly n additional copies to maximize expected overlap.

    Equal-probability choices earn the same expected score. The resulting
    unordered list is allowed to differ from every template.
    """
    if n.min() < 0 or n.max() > prob.shape[1]:
        raise ValueError('Bad residual size')
    k = int(n.max())
    if not k:
        return np.zeros((len(n), 0), np.int32)
    # Fixed partition width makes the selected names independent of the batch.
    m = min(prob.shape[1], max(k, 256))
    order = np.argpartition(-prob, m - 1, axis=1)[:, :m]
    # Partial sorting need not keep the first of two equal thresholds. Only
    # names matter to the output and all ties have the same expected value.
    order.sort(axis=1)
    ix = np.argsort(-np.take_along_axis(prob, order, axis=1), axis=1, kind='stable')
    take = np.take_along_axis(order, ix[:, :k], axis=1)
    out = space.name[take]
    out[np.arange(k)[None, :] >= n[:, None]] = 0
    out.sort(axis=1)
    return out[:, ::-1].copy()


def mix(a, b, weight):
    """Move from empirical to learned probabilities."""
    return Distribution(
        *(
            p + (q - p) * weight[:, k : k + 1]
            for k, (p, q) in enumerate(((a.copies, b.copies), (a.family, b.family)))
        )
    )


class Predictor:
    def __init__(self, space, net, meta, bank):
        self.space = space
        self.net = net
        self.meta = meta
        self.bank = bank

    @classmethod
    def load(cls, network, bank, traits, vocab):
        space, net, meta = load(network, traits, vocab)
        inputs = dict(
            data=meta['inputs'], vocab=vocab, space=meta['space'], era=meta['options']['era']
        )
        result = cls(space, net, meta, Bank.load(bank, space, inputs))
        result.signature = dict(
            network=meta['weights'], bank=digest(Path(bank) / 'bank.json'), **inputs
        )
        return result

    def neural(self, x, shown):
        raw, cls = self.net.predict_raw(tf.nest.map_structure(tf.constant, x))
        q = coherent(self.space, tf.sigmoid(raw).numpy(), shown, x['extra'][:, 0])
        return Distribution(q, tf.nn.softmax(cls).numpy())

    def catalogue(self, x, shown, *, plain=False):
        n = len(shown)
        prob = np.zeros((n, self.space.width), np.float32)
        fam = np.zeros((n, len(self.space.labels)), np.float32)
        for j, (features, exposed) in enumerate(zip(x['extra'], shown, strict=True)):
            size, game, queue = map(int, features)
            key = tuple(exposed[: np.count_nonzero(exposed)].tolist())
            got = self.bank.summary(
                size, key, 1 if plain else min(2, game), 0 if plain else queue, plain
            )
            if got is not None:
                prob[j], fam[j] = got
        return Distribution(bound(self.space, prob, shown), fam)

    def combine(self, x, shown, calibration, mode):
        if calibration['signature'] != self.signature or mode not in MODES:
            raise ValueError('Mismatched calibration or evaluation mode')
        network = self.neural(x, shown)
        prior = self.catalogue(x, shown)
        weights = np.asarray(calibration['weights'][mode], np.float32)[labels_for(x)]
        valid = prior.family.sum(1) > 0.0
        weights[~valid] = 1.0
        return mix(prior, network, weights), network, prior, valid


def setting(x, mode):
    if mode not in MODES:
        raise ValueError('Choose public, event, or match')
    left = {**x}
    if mode != 'match':
        left['first'] = np.zeros_like(x['first'])
        left['friends'] = np.zeros_like(x['friends'])
    if mode == 'public':
        left['extra'] = x['extra'].copy()
        left['extra'][:, 2] = 0
    return left
