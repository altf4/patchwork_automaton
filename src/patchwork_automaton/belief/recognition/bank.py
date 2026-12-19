"""A population prior from the training fold. No exposure, queue or stage is mandatory."""

from collections import Counter
from pathlib import Path
from functools import lru_cache
import argparse

import numpy as np

from ..retrieval import Catalog, softmax
from ..schema import digest, read_json, save_json
from .public import QUEUES
from .space import Space, unpack


class Bank:
    """Real main decks with play frequency and training-set family votes.

    A post-board main can occur with different original deck families. Its family
    tag is the modal training label, with ties broken by sorted family name.
    """

    def __init__(self, space, decks, pop, tags):
        self.space = space
        self.pop = pop
        self.tags = tags
        self.cat = cat = Catalog(decks, pop.sum(axis=(0, 1)), len(space.caps))
        physical = unpack(decks)
        self.slot = space.index(physical)
        if (self.slot[physical > 0] < 0).any() or self.slot.max() >= space.width:
            raise ValueError('Training catalogue falls outside output support')
        self.bound = cat.size.max()
        self.base = cat.frequency / cat.frequency.sum()
        self.priors = {}
        # Shrink queue -> game type -> general frequency, retaining full support.
        for stage in range(2):
            total = pop[stage].sum(0)
            fallback = total / max(1, total.sum()) if total.sum() else self.base
            broad = 0.975 * fallback + 0.025 * self.base
            for q in range(len(QUEUES)):
                observed = pop[stage, q]
                local = (
                    (0.92 * observed / observed.sum() + 0.08 * broad)
                    if q and observed.sum()
                    else broad
                )
                self.priors[stage, q] = np.log(local)
        self.lookup = {
            tuple((int(c), int(q)) for c, q in row if q): j for j, row in enumerate(decks)
        }

    @classmethod
    def learn(cls, d, space, games):
        if np.any(d.split[games] != 0):
            raise ValueError('Never add non-training lists')
        order, idx = np.unique(d.c.decks_dense[games], axis=0, return_inverse=True)
        idx = idx.ravel()
        pop = np.zeros((2, len(QUEUES), len(order)), np.int32)
        np.add.at(pop, ((d.g[games, 3] > 1).astype(np.int32), d.labels['queue'][games], idx), 1)
        fid = space.target(d)[games]
        votes = Counter(zip(idx, fid))
        tag = np.full(len(order), -1, np.int32)
        for (i, j), n in sorted(votes.items()):
            if j >= 0 and (tag[i] < 0 or n > votes[i, tag[i]]):
                tag[i] = j
        return cls(space, order, pop, tag)

    def save(self, path, inputs):
        path.mkdir(exist_ok=False, parents=True)
        file = path / 'bank.npz'
        np.savez_compressed(file, decks=self.cat.decks, pop=self.pop, tags=self.tags)
        save_json(
            path / 'bank.json',
            dict(
                inputs=inputs,
                sha256=digest(file),
                games=int(self.pop.sum()),
                unique=len(self.tags),
                first=int((self.pop[0].sum(0) > 0).sum()),
                source=digest(Path(__file__)),
            ),
        )

    @classmethod
    def load(cls, path, space, inputs):
        file = Path(path) / 'bank.npz'
        meta = read_json(file.with_suffix('.json'))
        if (
            meta['inputs'] != inputs
            or meta['sha256'] != digest(file)
            or meta['source'] != digest(Path(__file__))
        ):
            raise ValueError('Incompatible list catalogue')
        with np.load(file) as r:
            return cls(space, r['decks'], r['pop'], r['tags'])

    def votes(self, index, weights):
        tag = self.tags[index]
        p = np.bincount(tag + 1, weights=weights, minlength=len(self.space.labels) + 1)[1:]
        return (
            (p / p.sum()).astype(np.float32)
            if p.sum() > 0
            else np.full_like(p, 1 / len(p), dtype=np.float32)
        )

    def marginal(self, index, weights):
        # Flatten only active columns for common sizes. The first bin holds padding.
        if not len(index):
            raise ValueError('No candidate')
        width = int(self.cat.size[index[0]])
        slots = self.slot[index, :width]
        q = np.bincount(
            slots.ravel() + 1, weights=np.repeat(weights, width), minlength=1 + self.space.width
        )[1:]
        return q.astype(np.float32), self.votes(index, weights)

    def posterior(self, size, exposed, game, queue, *, plain=False):
        """Analytical compatibility and hypergeometric exposure model."""
        index, like = self.cat.compatible(int(size), tuple(sorted(exposed)))
        if not len(index):
            return index, np.array([], float)
        prior = self.cat.logfreq if plain else self.priors[int(game > 1), int(queue)]
        weights = softmax(prior[index] + like)
        return index, weights

    @lru_cache(maxsize=768)
    def summary(self, size, exposed, stage, queue, plain=False):
        candidates, weights = self.posterior(size, exposed, stage, queue, plain=plain)
        if len(candidates) == 0:
            return None
        return self.marginal(candidates, weights)

    def nearest(self, size, exposed):
        """Fallback templates for novel lists. Return the least incompatible candidates."""
        subset = self.cat.by_size.get(size)
        if subset is None:
            distance = np.abs(self.cat.size - size)
            subset = np.flatnonzero(distance == distance.min())
        missing = np.zeros(len(subset), np.int32)
        for name, qty in Counter(exposed).items():
            missing += np.maximum(0, qty - self.cat.copies[name, subset].astype(np.int32))
        return subset[missing == missing.min()]


def build(args):
    from .cohort import games
    from .data import Dataset

    d = Dataset()
    folder = args.fit
    options = read_json(folder / 'protocol.json')['options']
    space = Space.load(folder, d.info['vocab'])
    ids = games(d, 0, options['era'])
    bank = Bank.learn(d, space, ids)
    if options['era'] == 'all':
        import os

        with np.load(Path(os.environ['B']) / 'analysis/catalog.npz') as old:
            np.testing.assert_array_equal(old['decks'], bank.cat.decks)
            np.testing.assert_array_equal(old['frequency'], bank.cat.frequency)
    inputs = dict(
        data=d.hash, vocab=d.info['vocab'], space=digest(folder / 'space.json'), era=options['era']
    )
    bank.save(args.out, inputs)
    print(
        'Verified',
        len(ids),
        'training games,',
        len(bank.tags),
        'lists,',
        len(space.labels),
        'families',
        flush=True,
    )


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--fit', type=Path, required=True)
    p.add_argument('--out', type=Path, required=True)
    build(p.parse_args())
