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

from .data import expand
from .schema import digest, read_json, save_json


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
    def train(cls, corp):
        deck, count = np.unique(corp.decks_dense[corp.splits[0]], axis=0, return_counts=True)
        return cls(deck, count, len(corp.names))

    def export(self, path, vocab_hash):
        path = Path(path)
        np.savez(path, decks=self.decks, frequency=self.frequency, cards=self.ncards)
        save_json(
            path.with_suffix('.json'),
            dict(
                unique=len(self.decks),
                games=int(self.frequency.sum()),
                vocab_sha256=vocab_hash,
                sha256=digest(path),
            ),
        )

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


def evidence(corp, frames):
    """Match a list by observed cards plus public zone counts. No access to submitted lists."""
    ev = corp.events[corp.eoffset[corp.games_for_frame[frames]] + corp.points[frames, 0]]
    size = (ev[:, 5] + ev[:, 7]).astype(np.int32)
    row, col = expand(corp.points[frames, 2])
    objs = corp.objects[corp.ooffset[frames][row] + col]
    own = corp.owners[objs[:, 1]]
    size += np.bincount(row[own], minlength=len(frames)).astype(np.int32)
    known = [[] for _ in frames]
    readable = own & (objs[:, 0] >= 4)
    for r, c in zip(row[readable], objs[readable, 0]):
        known[r].append(int(c))
    return [(int(n), tuple(sorted(k))) for n, k in zip(size, known)]


def prepare(corp, cat, split, out, limit=64, sample=0):
    frames = np.flatnonzero(
        (corp.games[corp.games_for_frame, 2] == split) & (corp.points[:, 1] > 0)
    )
    rng = np.random.default_rng(105 + split)
    if sample and sample < len(frames):
        frames = np.sort(rng.choice(frames, sample, replace=False))
    freq = Counter()
    unique = {}
    lengths = []
    # Fix the same sampling of compatible deck hypotheses for every checkpoint.
    lookups = []
    for offset in range(0, len(frames), 8192):
        for size, obs in evidence(corp, frames[offset : offset + 8192]):
            key = (size, obs)
            if key not in unique:
                unique[key] = len(unique)
                ix, _ = cat.compatible(size, obs)
                lengths.append(len(ix))
            count = lengths[unique[key]]
            freq['eligible'] += 1
            freq['unsupported'] += int(count == 0)
            freq['supported'] += int(count > 0)
            freq['enumerated'] += int(0 < count <= limit)
            freq['total_compatible'] += count
            lookups.append(unique[key])
    print('Compatible', freq, 'unique', len(unique), flush=True)
    # Use one proposal sample per observation, shared across methodologies.
    full = np.zeros(len(unique), np.int32)
    starts = np.zeros(len(unique), np.int32)
    ids = []
    priors = []
    logs = []
    total = 0
    for key, r in unique.items():
        ix, prior, log = cat.subset(*key, limit, rng)
        full[r] = len(ix)
        starts[r] = total
        total += len(ix)
        ids.append(ix.astype(np.int32))
        priors.append(prior.astype(np.float32))
        logs.append(log.astype(np.float32))
    lookup = np.array(lookups, np.int32)
    destination = Path(out)
    destination.mkdir(parents=True, exist_ok=False)
    counts = np.asarray(lengths, dtype=np.int32)[lookup]
    rows = {
        'frames': frames.astype(np.int32),
        'lengths': full[lookup],
        'start': starts[lookup],
        'counts': counts,
        'deck': np.concatenate(ids),
        'prior': np.concatenate(priors),
        'log': np.concatenate(logs),
    }
    for name, arr in rows.items():
        np.save(destination / (name + '.npy'), arr)
    save_json(
        destination / 'summary.json',
        dict(
            split=split,
            counts=dict(freq),
            unique=len(unique),
            sample=sample,
            limit=limit,
            proposals=total,
            percentiles=np.percentile(counts, [0, 10, 25, 50, 75, 90, 99, 100]).tolist(),
            pack_sha256=digest(corp.path / 'packed.json'),
            vocab_sha256=corp.receipt['vocab_sha256'],
        ),
    )


if __name__ == '__main__':
    import argparse

    from .data import Corpus

    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--pack', type=Path, required=True)
    ap.add_argument('--out', type=Path, required=True)
    ap.add_argument('--split', type=int, choices=[1, 2], default=1)
    ap.add_argument('--limit', type=int, default=64)
    ap.add_argument('--sample', type=int, default=0)
    args = ap.parse_args()
    corp = Corpus(args.pack)
    cat = Catalog.train(corp)
    print('Training decks', len(cat.size), flush=True)
    if not (args.out.parent / 'catalog.npz').exists():
        cat.export(args.out.parent / 'catalog.npz', corp.receipt['vocab_sha256'])
    prepare(corp, cat, args.split, args.out, args.limit, args.sample)
