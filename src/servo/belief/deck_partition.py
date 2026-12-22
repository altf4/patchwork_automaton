"""Closed-list match inference with exact size conditioning for sideboard swaps."""

from collections import Counter
from math import comb
from pathlib import Path

import numpy as np
import tensorflow as tf

from .deck_match import FORMAT, MAX_SEEN, SwapNet
from .deck_sampling import DeckList
from .retrieval import softmax
from .schema import digest, read_json


# At most 15 cards can be in a supported sideboard. The extra dimension covers zero.
OPTIONS = np.arange(16)
CHOOSE = np.zeros((MAX_SEEN + 16, MAX_SEEN + 16), np.float64)
for _n in range(len(CHOOSE)):
    CHOOSE[_n, : _n + 1] = [comb(_n, j) for j in range(_n + 1)]


def coefficients(weights):
    """Prefix polynomial coefficients for each possible number of sideboard cards."""
    b, width, depth = weights.shape
    if depth != 16:
        raise ValueError('Sideboard counts must range from 0 through 15')
    prefix = np.zeros((b, width + 1, 16), np.float64)
    prefix[:, 0, 0] = 1
    # The last column is a sentinel for a negative remainder.
    difference = OPTIONS[None, :] - OPTIONS[:, None]
    lookup = np.where(difference < 0, 16, difference)
    padded = np.zeros((b, 17))
    for j in range(width):
        padded[:, :16] = prefix[:, j]
        prefix[:, j + 1] = np.einsum('bi,bij->bj', weights[:, j], padded[:, lookup])
    return prefix


def posterior(logits, total, known, side_length):
    """Normalize each candidate's board partition, then condition on exposed copies.

    The per-card distribution is coupled by the required sideboard length.
    The observation is modeled as a sample without replacement from the main.
    Its common denominator only depends on the public sizes and cancels.
    """
    if (
        (known < 0).any()
        or (known > total).any()
        or (side_length < 0).any()
        or (side_length > 15).any()
        or ((total - known).sum(1) < side_length).any()
    ):
        raise ValueError('Impossible partition constraints')
    main = total[:, :, None] - OPTIONS
    p = softmax(np.where(main >= 0, np.maximum(logits.astype(float), -32.0), -np.inf))
    # Keep probabilities positive for feasible counts even under extreme logits.
    p = np.where(main >= 0, np.maximum(p, 1e-12), 0)
    p /= p.sum(2, keepdims=True)
    with_evidence = p * CHOOSE[np.maximum(0, main), known[:, :, None]]
    rows = np.arange(len(p))
    normalizer = coefficients(p)[rows, -1, side_length]
    prefix = coefficients(with_evidence)
    mass = prefix[rows, -1, side_length]
    if not ((normalizer > 0) & (mass > 0) & np.isfinite(mass)).all():
        raise FloatingPointError('Zero or nonfinite evidence probability')
    return np.log(mass) - np.log(normalizer), prefix, with_evidence


def partition(prefix, weights, selected, left, rng):
    """Draw from a product of categoricals conditional on an exact sum."""
    left = left.copy()
    n, width = len(selected), weights.shape[1]
    result = np.zeros((n, width), np.int32)
    for j in reversed(range(width)):
        remaining = left[:, None] - OPTIONS
        ok = remaining >= 0
        probs = weights[selected, j] * prefix[selected[:, None], j, np.maximum(remaining, 0)]
        cdf = np.where(ok, probs, 0).cumsum(axis=1)
        if not np.all(cdf[:, -1] > 0):
            raise FloatingPointError('No valid continuation')
        cdf /= cdf[:, -1:]
        count = (cdf <= rng.random((n, 1))).sum(axis=1)
        if (count > left).any() or (probs[np.arange(n), count] <= 0).any():
            raise RuntimeError('Invalid sideboard draw')
        left -= count
        result[:, j] = count
    if left.any():
        raise RuntimeError('Incorrect sideboard size')
    return result


class MatchModel:
    """Rerank registered main and sideboard hypotheses, then sample the swaps."""

    def __init__(self, net, items, freq, generator):
        self.net, self.gen = net, generator
        self.n = generator.n
        self.items = np.asarray(items, np.int32)
        self.freq = np.asarray(freq, float)
        self.size = self.items[:, :, 1].sum(1)
        self.both = self.items[:, :, 1:].sum((1, 2))
        if (
            self.items.ndim != 3
            or self.items.shape[2] != 3
            or self.freq.shape != (len(self.items),)
            or (self.freq <= 0).any()
            or (self.items < 0).any()
            or (self.both - self.size > 15).any()
        ):
            raise ValueError('Invalid registration pool')
        a, b = np.nonzero(self.items[:, :, 0])
        self.main = np.zeros((self.n, len(items)), np.int16)
        self.total = np.zeros_like(self.main)
        card = self.items[a, b, 0]
        self.main[card, a] = self.items[a, b, 1]
        self.total[card, a] = self.items[a, b, 1:].sum(1)
        if (self.total > generator.caps[:, None]).any() or not np.array_equal(
            self.total.sum(0), self.both
        ):
            raise ValueError('Invalid registration counts')
        self._logits = tf.function(
            lambda deck, obs: self.net((deck, obs), training=False),
            input_signature=[
                tf.TensorSpec([None, None, 3], tf.int32),
                tf.TensorSpec([None, MAX_SEEN], tf.int32),
            ],
        )

    @classmethod
    def load(cls, folder, traits, vocab, generator):
        folder = Path(folder)
        meta = read_json(folder / 'pairs.json')
        if (
            meta['format'] != FORMAT
            or meta['vocab_sha256'] != vocab
            or meta['split'] != 0
            or meta['sha256'] != digest(folder / 'pairs.npz')
        ):
            raise ValueError('Invalid training registration pool')
        model = SwapNet.load(folder / 'best.npz', traits, vocab)
        with np.load(folder / 'pairs.npz') as data:
            return cls(model, data['items'], data['frequency'], generator)

    def candidates(self, first, size, known, limit, rng):
        first.validate(self.n)
        if (
            not 1 <= size <= MAX_SEEN
            or not 1 <= limit
            or known.sum() > size
            or (known < 0).any()
            or (known > self.gen.caps).any()
        ):
            raise ValueError('Invalid registration evidence or budget')
        valid = (self.size == first.size) & (self.both >= size) & (self.both <= size + 15)
        before = Counter(first.opponent)
        for card, count in before.items():
            valid &= self.main[card] >= count
        for card in np.flatnonzero(known):
            valid &= self.total[card] >= known[card]
        ix = np.flatnonzero(valid)
        log = np.log(self.freq[ix])
        for card, count in before.items():
            log += np.log(CHOOSE[self.main[card, ix], count])
        if len(ix) > limit:
            # Importance sampling favors registrations with enough likely current copies.
            proposal = log.copy()
            for card in np.flatnonzero(known):
                proposal += np.log(CHOOSE[self.total[card, ix], known[card]])
            q = softmax(proposal)
            cdf = q.cumsum()
            cdf[-1] = 1.0
            sel, multiplicity = np.unique(
                np.searchsorted(cdf, (rng.random() + np.arange(limit)) / limit),
                return_counts=True,
            )
            ix, log = ix[sel], log[sel] - np.log(q[sel]) + np.log(multiplicity)
        return self.items[ix], log

    def generate(self, first, size, known, z, budget, rng):
        """When retrieval fails, generate a game-one pool containing all observed copies.

        The current neural context guides the proposal. Previously seen cards are
        reserved in game one. Current cards may have been in the earlier sideboard.
        """
        prior = np.bincount(first.opponent, minlength=self.n).astype(np.int32)
        union = np.maximum(prior, known)
        lower = max(first.size, size, int(union.sum()))
        upper = min(first.size, size) + 15
        if lower > upper or (union > self.gen.caps).any():
            raise ValueError('Contradictory match evidence')
        ok = (self.size == first.size) & (self.both >= lower) & (self.both <= upper)
        if ok.any():
            total = rng.choice(self.both[ok], size=budget, p=self.freq[ok] / self.freq[ok].sum())
        else:
            total = np.full(budget, upper)
        contexts = np.repeat(z[None], budget, axis=0)
        fixed = np.repeat(prior[None], budget, axis=0)
        new = np.repeat(np.arange(self.n), union - prior)
        for i, n in enumerate(total):
            required = max(0, len(new) - int(n - first.size))
            if required:
                np.add.at(fixed[i], rng.choice(new, required, replace=False), 1)
        main = self.gen.main(contexts, fixed, np.full(budget, first.size), rng)
        side = np.maximum(0, known - main)
        side += self.gen.fill_side(contexts, main + side, total - first.size - side.sum(1), rng)
        row, card = np.nonzero(main + side)
        length = np.bincount(row, minlength=budget)
        col = np.arange(len(row)) - np.repeat(length.cumsum() - length, length)
        items = np.zeros((budget, max(length), 3), np.int32)
        items[row, col] = np.stack([card, main[row, card], side[row, card]], axis=1)
        return items, np.zeros(budget)

    def draw(self, first, size, known, z, draws, rng, *, limit=64):
        """Batched posterior over postboard main and sideboard, no true lists."""
        n = len(first)
        if (
            draws <= 0
            or n == 0
            or known.shape != (n, self.n)
            or len(z) != n
            or not np.issubdtype(known.dtype, np.integer)
            or len(size) != n
        ):
            raise ValueError('Wrong match observations or sample budget')
        sets, logs, fallback = [], [], np.zeros(n, bool)
        for i, earlier in enumerate(first):
            rows, log = self.candidates(earlier, size[i], known[i], limit, rng)
            if not len(rows):
                fallback[i] = True
                rows, log = self.generate(earlier, size[i], known[i], z[i], min(limit, 32), rng)
            sets.append(rows)
            logs.append(log)
        length = np.array([len(a) for a in logs])
        origin = np.repeat(np.arange(n), length)
        width = max(int(np.count_nonzero(a[:, :, 0], axis=1).max()) for a in sets)
        items = np.zeros((len(origin), width, 3), np.int32)
        start = 0
        for rows in sets:
            count = min(width, rows.shape[1])
            items[start : start + len(rows), :count] = rows[:, :count]
            start += len(rows)
        ids = items[:, :, 0]
        total = items[:, :, 1:].sum(2)
        current = known[origin[:, None], ids]
        left = total.sum(1) - size[origin]
        evidence = np.stack([entry.tokens() for entry in first])
        logits = self._logits(items, evidence[origin]).numpy()
        likelihood, prefix, p = posterior(logits, total, current, left)
        weights = np.concatenate(logs) + likelihood
        chosen = []
        start = 0
        for length_i in length:
            prob = softmax(weights[start : start + length_i])
            chosen.append(start + rng.choice(length_i, size=draws, p=prob))
            start += length_i
        chosen = np.concatenate(chosen)
        extra = partition(prefix, p, chosen, left[chosen], rng)
        rows = np.arange(len(chosen))[:, None]
        main = np.zeros((len(chosen), self.n), np.int16)
        side = np.zeros_like(main)
        main[rows, ids[chosen]] = total[chosen] - extra
        side[rows, ids[chosen]] = extra
        if (
            (main < known[origin[chosen]]).any()
            or (main.sum(1) != size[origin[chosen]]).any()
            or (side.sum(1) > 15).any()
            or (main + side > self.gen.caps).any()
        ):
            raise RuntimeError('Partition violates known cards or registration size')
        return main.reshape(n, draws, self.n), side.reshape(n, draws, self.n), fallback

    def sample(self, first, size, reserve, z, k, rng, limit=64):
        known = np.bincount(reserve, minlength=self.n).astype(np.int32)
        main, side, _ = self.draw([first], np.array([size]), known[None], z, k, rng, limit=limit)

        def pairs(row):
            return tuple((int(i), int(row[i])) for i in np.flatnonzero(row))

        return [DeckList(pairs(m), pairs(s)) for m, s in zip(main[0], side[0])]
