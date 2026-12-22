"""Draw complete main decks, hands and libraries on the ordinary-hand study's support."""

from collections import Counter
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import tensorflow as tf

from ..network import load_model
from ..retrieval import subtract
from ..sampler import (
    Assignment,
    BeliefSampler,
    UnsupportedPosition,
    check_position,
    ordered_library,
)
from ..schema import E, S, digest
from ..studies.core import BASE_HASH
from ..studies.forecast import Generator
from .api import DeckRecognizer, template


class PublicWorlds:
    """Opt-in sampler using the same decoder and complete-list law as the study."""

    def __init__(self, reader, model):
        self.reader = reader
        self.bank = reader.engine.bank
        self.base = BeliefSampler(model, self.bank.cat, reader.names)
        self.draw = Generator(
            SimpleNamespace(
                m=model,
                keys=self.base.keys,
                ids=tf.constant(self.bank.cat.decks[:, :, 0], tf.int32),
            ),
            self.base.cards,
        )

    @tf.function(
        input_signature=[tf.TensorSpec([1, None, E], tf.int32), tf.TensorSpec([None, 5], tf.int32)]
    )
    def _full_context(self, events, objects):
        """Compile the variable-length history once per decoder."""
        model = self.base.model
        states, _ = model.advance(self.base.cards, events)
        return model.position(
            self.base.cards,
            events[:, -1, :S],
            objects,
            tf.zeros([tf.shape(objects)[0]], tf.int32),
            states[:, -1, :],
        )

    def context(self, position, memory=None):
        if memory is not None:
            return self.base.context(position, memory)[0]
        return self._full_context(
            np.asarray(position.events, np.int32)[None], np.asarray(position.board, np.int32)
        )

    @classmethod
    def load(cls, root):
        root = Path(root)
        if digest(root / 'history.npz') != BASE_HASH:
            raise ValueError('Expected the frozen hand decoder')
        reader = DeckRecognizer.load(root)
        model = load_model(
            root / 'history.npz', np.load(root / 'traits.npy'), digest(root / 'vocab.json')
        )
        return cls(reader, model)

    def sample(
        self,
        position,
        n,
        rng,
        *,
        game=1,
        queue=None,
        first=None,
        mode=None,
        sampling='counts',
        memory=None,
    ):
        """Return the list forecast and complete assignments for ordinary public prefixes.

        Use BeliefSampler for an explicit known hand, known library position, or
        hidden battlefield or exile slots. Never discard a constraint to use this path.
        """
        if not isinstance(n, (int, np.integer)) or n <= 0:
            raise ValueError('Supply a positive sample count')
        _, exposed, _ = check_position(position, len(self.reader.names))
        if position.hidden or position.known_hand or position.known_library:
            raise UnsupportedPosition(
                'Use the constrained belief sampler for nonordinary positions'
            )
        result = self.reader.infer(
            position, game=game, queue=queue, first=first, mode=mode, sampling=sampling
        )
        if result._distribution is None:
            raise UnsupportedPosition('No compatible training list for this observation')
        ix, weight = result._distribution
        h, lib = map(int, np.asarray(position.events)[-1, [5, 7]])
        if h:
            pool = subtract(self.bank.cat.decks[ix], exposed)[None].astype(np.float32)
            z = self.context(position, memory)
            hands, choices = self.draw.draw(
                z,
                ix[None].astype(np.int32),
                pool,
                weight[None],
                np.zeros_like(pool),
                np.array([h], np.int32),
                rng.random((1, n, h + 1)),
                tf.constant(False),
            )
            hands = hands.numpy()[0]
            choices = choices.numpy()[0]
        else:
            hands = np.empty((n, 0), np.int32)
            choices = rng.choice(ix, n, p=weight)
        out = []
        for cards, chosen in zip(hands, choices, strict=True):
            deck = template(self.bank, chosen)
            hand = tuple(map(int, cards))
            left = Counter(dict(deck.main))
            left.subtract(exposed)
            left.subtract(hand)
            if any(q < 0 for q in left.values()) or left.total() != lib or len(hand) != h:
                raise ValueError('Sampled world violates inventory')
            library = ordered_library(list(left.elements()), lib, {}, rng)
            out.append(Assignment(int(chosen), hand, library, {}, deck))
        return result, out
