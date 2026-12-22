"""Opt-in catalogue sampler for ordinary hands.

It needs only the portable inference bundle, a public Position and an RNG.
For constrained hands or hidden objects, keep using the existing BeliefSampler.
"""

from collections import Counter
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import tensorflow as tf

from ..deck_sampling import DeckList
from ..network import log_masked
from ..sampler import (
    Assignment,
    BeliefSampler,
    UnsupportedPosition,
    check_position,
    ordered_library,
)
from ..schema import digest, read_json, S
from .core import BASE_HASH, PARTITION, load_weights
from .forecast import Generator
from .rank import ClosedRank, Shared


def dense(index, mass, vocab):
    n = len(index)
    r = np.arange(n)
    item = index.reshape(n, -1) + r[:, None] * vocab
    return np.bincount(item.ravel(), weights=mass.ravel(), minlength=n * vocab).reshape(n, vocab)


class RankedHands:
    def __init__(self, base, ranker, hand_scale=None):
        if hand_scale is not None and not 0 <= hand_scale <= 1:
            raise ValueError('Invalid hand adjustment weight')
        self.hand_scale = hand_scale
        self.base = base
        self.names = base.names
        self.tables = Shared(
            SimpleNamespace(model=base.model, cards=base.cards, catalog=base.catalog)
        )
        self.ranker = ranker
        self.draw = Generator(self.tables, base.cards)

    @classmethod
    def load(cls, root):
        root = Path(root)
        folder = root / 'rank'
        actual = read_json(folder / 'best.json')['inputs']
        if (
            actual['split'] != PARTITION
            or actual['encoder'] != BASE_HASH
            or digest(root / 'history.npz') != BASE_HASH
            or digest(root / 'vocab.json') != actual['vocab']
            or digest(root / 'catalog.npz') != actual['catalog']
        ):
            raise ValueError('Mismatched original encoder, vocabulary, catalogue or split')
        base = BeliefSampler.load(root, root / 'history.npz', root / 'catalog.npz')
        scale = None
        if (folder / 'selection.json').is_file():
            selection = read_json(folder / 'selection.json')
            if (
                selection['split'] != 1
                or selection['inputs'] != actual
                or selection['rank'] != digest(folder / 'best.npz')
                or selection['scale'] != selection['grid'][int(np.argmin(selection['nll']))]
            ):
                raise ValueError('Calibration is for a different model or dataset')
            scale = selection['scale']
        out = cls(base, ClosedRank(), scale)
        x = dict(
            z=tf.zeros([1, 192]),
            state=tf.zeros([1, S], tf.int32),
            index=tf.zeros([1, 1], tf.int32),
            valid=tf.ones([1, 1], tf.bool),
            pool=tf.constant(base.catalog.decks[None, :1, :, 1], tf.float32),
            prior=tf.zeros([1, 1]),
            log=tf.zeros([1, 1]),
        )
        out.ranker((x, out.tables.forward(x)))
        load_weights(folder, out.ranker, actual, 'rank')
        return out

    def _context(self, position, rng, limit, memory):
        size, exposed, _ = check_position(position, len(self.names))
        if (
            position.known_hand
            or position.known_library
            or position.hidden
            or position.events[-1, 5] < 1
        ):
            raise UnsupportedPosition(
                'This study covers nonempty ordinary hands without additional known cards'
            )
        if limit < 1:
            raise ValueError('Supply a positive candidate limit')
        z, _, _ = self.base.context(position, memory)
        deck, prior, log, left = self.base.catalog.candidates(size, exposed, limit, rng)
        if not len(deck):
            raise UnsupportedPosition('No compatible training list')
        return dict(
            z=z,
            state=tf.constant(position.events[-1:, :S], tf.int32),
            index=tf.constant(deck[None], tf.int32),
            valid=tf.ones([1, len(deck)], tf.bool),
            pool=tf.constant(left[None], tf.float32),
            prior=tf.constant(prior[None], tf.float32),
            log=tf.constant(log[None], tf.float32),
        ), exposed

    def infer(self, position, k, rng, *, mode, limit=64, memory=None):
        """Return exact first-card probabilities and k separate deck/hand/library assignments.

        The original decoder can use history, exposure or rank_only for list weights.
        Use rank to add the full hand adjustment, or scaled for the validation weight.
        Reuse an RNG seed to compare the different modes.
        first[i] is the probability of drawing the card with vocabulary index i
        first, not the probability that the whole hand contains that card.
        """
        if k < 1 or mode not in ('history', 'rank_only', 'rank', 'exposure', 'scaled'):
            raise ValueError('Choose a valid mode and world count')
        if mode == 'scaled' and self.hand_scale is None:
            raise ValueError('Need the validation selection to scale the hand adjustment')
        x, exposed = self._context(position, rng, limit, memory)
        a = self.tables.forward(x)
        if mode in ('history', 'exposure'):
            logits = x['prior'] + a['old'] if mode == 'history' else x['log']
            shift = tf.zeros_like(a['shift'])
        else:
            logits, shift = self.ranker((x, a))
            if mode == 'rank_only':
                shift = tf.zeros_like(shift)
            elif mode == 'scaled':
                shift *= self.hand_scale
        weights = tf.nn.softmax(logits)
        mass = tf.nn.softmax(log_masked(x['pool']) + a['shift'] + shift) * weights[:, :, None]
        first = dense(a['ids'].numpy(), mass.numpy(), len(self.names))[0]
        if not np.isfinite(first).all() or not np.isclose(first.sum(), 1.0, rtol=2e-5):
            raise FloatingPointError('Invalid marginal')
        h = int(position.events[-1, 5])
        n = int(position.events[-1, 7])
        hands, lists = self.draw.draw(
            x['z'],
            x['index'],
            x['pool'],
            weights,
            shift,
            x['state'][:, 5],
            rng.random((1, k, h + 1)),
            tf.constant(False),
        )
        worlds = []
        for cards, deck in zip(hands.numpy()[0], lists.numpy()[0]):
            pairs = tuple((int(i), int(q)) for i, q in self.base.catalog.decks[deck] if q)
            inv = Counter(dict(pairs))
            hand = tuple(map(int, cards))
            inv.subtract([*hand, *exposed])
            if len(hand) != h or inv.total() != n or any(q < 0 for q in inv.values()):
                raise ValueError('Invalid sampled world')
            library = ordered_library(list(inv.elements()), n, {}, rng)
            main = DeckList(pairs, list_id=int(deck))
            worlds.append(Assignment(int(deck), hand, library, {}, main))
        return first, worlds
