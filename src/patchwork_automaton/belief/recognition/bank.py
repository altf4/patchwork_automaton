"""A population prior from the training fold. No exposure, queue or stage is mandatory."""

from collections import Counter
from pathlib import Path
from functools import lru_cache

import numpy as np

from ..retrieval import Catalog, softmax
from ..schema import digest, read_json
from .public import QUEUES
from .space import unpack


# The checkpoint records its original producer's digest.
CATALOGUE_SOURCE = '7500f79d0c6172db6890e158b3323e24f326bbfb435e2f400f5d95a4544b0518'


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
    def load(cls, path, space, inputs):
        file = Path(path) / 'bank.npz'
        meta = read_json(file.with_suffix('.json'))
        if (
            meta['inputs'] != inputs
            or meta['sha256'] != digest(file)
            or meta['source'] != CATALOGUE_SOURCE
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
