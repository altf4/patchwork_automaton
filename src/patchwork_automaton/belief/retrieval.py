"""Training-list candidates from public evidence, independent of private labels.

The baseline draws without replacement from a random compatible registered
training list. It weights lists by their empirical frequency times the
hypergeometric likelihood of the multiset of currently exposed cards.
"""

from collections import Counter
from functools import lru_cache
from math import lgamma
from pathlib import Path

import numpy as np

from .schema import digest, read_json


def softmax(logits):
    z = np.exp(logits - np.max(logits, axis=-1, keepdims=True))
    return z / z.sum(axis=-1, keepdims=True)


class Catalog:
    def __init__(self, decks, frequency, ncards):
        self.decks = decks
        self.frequency = frequency
        self.ncards = ncards
        self.size = decks[:, :, 1].sum(axis=1, dtype=np.int32)
        self.by_size = {int(s): np.flatnonzero(self.size == s) for s in np.unique(self.size)}
        self.logfreq = np.log(frequency.astype(np.float64))
        # Rows are card identities. This makes intersecting visible multisets cheap.
        self.copies = np.zeros((ncards, len(decks)), np.uint16)
        ii, jj = np.nonzero(decks[:, :, 0])
        self.copies[decks[ii, jj, 0], ii] = decks[ii, jj, 1]
        self.presence = (self.copies > 0).sum(1)
        self.occurs = {
            int(c): np.flatnonzero(self.copies[c]) for c in np.unique(decks[:, :, 0]) if c
        }
        self.fac = np.array([lgamma(i + 1) for i in range(int(max(self.size)) + 1)])
        freq = np.bincount(
            decks[ii, jj, 0], weights=frequency[ii] * decks[ii, jj, 1], minlength=ncards
        )
        freq[4:] += 1.0
        self.background = freq / freq.sum()

    @classmethod
    def load(cls, path, vocab_hash):
        path = Path(path)
        meta = read_json(path.with_suffix('.json'))
        if meta['vocab_sha256'] != vocab_hash or meta['sha256'] != digest(path):
            raise ValueError('Mismatched deck catalogue')
        with np.load(path) as data:
            return cls(data['decks'], data['frequency'], int(data['cards']))

    @lru_cache(maxsize=2000)
    def compatible(self, size, exposed):
        """All compatible lists with their log-likelihood adjustments."""
        if size not in self.by_size:
            return np.array([], np.int32), np.array([])
        seen = Counter(exposed)
        if not seen:
            ix = self.by_size[size]
            return ix, np.zeros(len(ix), np.float64)
        order = sorted(seen, key=lambda x: self.presence[x])
        if self.presence[order[0]] == 0:
            return np.array([], np.int32), np.array([])
        ix = self.occurs[order[0]]
        ix = ix[self.size[ix] == size]
        for c in order:
            ix = ix[self.copies[c, ix] >= seen[c]]
            if not len(ix):
                return ix, np.array([])
        like = np.zeros(len(ix))
        for c, k in seen.items():
            qty = self.copies[c, ix]
            like += self.fac[qty] - self.fac[qty - k] - self.fac[k]
        return ix, like

    def subset(self, size, exposed, limit, rng):
        """Shared stratified sample when enumerating every list is impractical.

        Importance corrections recover either empirical prior. No target card
        participates in generating proposals. Return a variable number of
        unique list indices, not repeated particles.
        """
        ix, like = self.compatible(size, exposed)
        base = self.logfreq[ix]
        if len(ix) <= limit or limit == 0:
            return ix, base, base + like
        # Cover both empirical frequencies and exposure-weighted frequencies.
        q = 0.5 * softmax(base) + 0.5 * softmax(base + like)
        cdf = q.cumsum()
        cdf[-1] = 1.0
        j, count = np.unique(
            np.searchsorted(cdf, (rng.random() + np.arange(limit)) / limit), return_counts=True
        )
        log = base[j] + np.log(count) - np.log(q[j])
        return ix[j], log, log + like[j]

    def candidates(self, size, exposed, limit, rng):
        ix, prior, random = self.subset(size, tuple(sorted(exposed)), limit, rng)
        lists = self.decks[ix]
        return ix, prior, random, subtract(lists, exposed)


def subtract(decks, exposed):
    result = decks[:, :, 1].copy()
    for cid, n in Counter(exposed).items():
        result -= (decks[:, :, 0] == cid).astype(result.dtype) * n
    if (result < 0).any():
        raise ValueError('Incompatible list')
    return result
