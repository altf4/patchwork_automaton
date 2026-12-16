"""Past public evidence and the learned choice of a post-sideboard partition.

The registration is a hypothesis. Training supplies the registered cards for
supervision. Live inference supplies a proposed registration from the training pool.
"""

from collections import Counter
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import tensorflow as tf

from .schema import MAX_UNIQUE, digest, read_json, save_json

MAX_ITEMS = MAX_UNIQUE + 15
MAX_SEEN = 256
FORMAT = 1
L = tf.keras.layers


@dataclass(frozen=True)
class FirstGame:
    """Game-one size and public copy counts as viewed by the same observer.

    Each tuple repeats a card ID once per confirmed copy. 'opponent' is A,
    whose hidden cards are being inferred. 'ours' is B, the observing player.
    """

    size: int
    opponent: tuple[int, ...]
    ours: tuple[int, ...]

    @classmethod
    def from_boards(cls, size, boards):
        """Retain the maximum simultaneous public count, never count a bounce twice."""
        their, our = Counter(), Counter()
        for board in boards:
            left, right = Counter(), Counter()
            for card, role in np.asarray(board)[:, :2].tolist():
                if card < 4:
                    continue
                if role in (1, 3, 5, 8):
                    left[card] += 1
                elif role in (2, 4, 6, 7):
                    right[card] += 1
            their |= left
            our |= right
        return cls(int(size), tuple(sorted(their.elements())), tuple(sorted(our.elements())))

    @classmethod
    def from_positions(cls, positions):
        """Build only from public fields of previously observed game-one positions."""
        boards, sizes = [], set()
        for position in positions:
            board = np.asarray(position.board)
            owned = np.isin(board[:, 1], [1, 3, 5, 8])
            event = position.events[-1]
            sizes.add(int(event[5]) + int(event[7]) + int(owned.sum()))
            boards.append(board)
        if len(sizes) != 1:
            raise ValueError('Missing or inconsistent first-game observations')
        return cls.from_boards(sizes.pop(), boards)

    def validate(self, n):
        if not len(self.opponent) <= self.size <= MAX_SEEN or self.size <= 0:
            raise ValueError('Inconsistent first game size')
        if len(self.ours) > MAX_SEEN or any(not 4 <= c < n for c in self.ours + self.opponent):
            raise ValueError('Invalid first game card')

    def tokens(self):
        return np.pad(np.array(self.ours, np.int32), (0, MAX_SEEN - len(self.ours)))


class SwapNet(tf.keras.Model):
    """For each identity, predict how many copies end up in the sideboard.

    Features are the proposed game-one registration and our exposed cards.
    A count-constrained joint draw imposes the exact current main-deck size.
    """

    def __init__(self, traits):
        super().__init__(name='swap_net')
        self.traits = tf.constant(traits, tf.float32)
        self.embedding = self.add_weight(
            name='identity',
            shape=(len(traits), 48),
            initializer=tf.keras.initializers.RandomNormal(stddev=0.1),
        )
        self.tokens = tf.keras.Sequential([L.Dense(80, activation='silu'), L.LayerNormalization()])
        self.matchup = tf.keras.Sequential(
            [
                L.Dense(128),
                L.LayerNormalization(),
                L.Activation('silu'),
                L.Dropout(0.1),
                L.Dense(72, activation='silu'),
            ]
        )
        self.decision = tf.keras.Sequential(
            [
                L.Dense(160, activation='silu'),
                L.Dropout(0.12),
                L.Dense(96, activation='silu'),
                L.Dense(20),
            ]
        )

    def call(self, inputs, training=False):
        registration, observed = inputs
        card, main, side = tf.unstack(registration, axis=-1)
        tokens = self.tokens(tf.concat([self.embedding, self.traits], axis=1))
        features = tf.gather(tokens, card)
        opponent = tf.gather(tokens, observed)
        evidence = tf.reduce_sum(opponent * tf.cast(observed[..., None] > 0, tf.float32), axis=1)
        length = tf.reduce_sum(tf.cast(observed > 0, tf.float32), axis=1, keepdims=True)

        def pool(weight):
            return tf.reduce_sum(features * tf.sqrt(tf.cast(weight[..., None], tf.float32)), axis=1)

        z = self.matchup(
            tf.concat(
                [pool(main) / 8, pool(side) / 4, evidence / tf.sqrt(1 + length), length / 12],
                axis=1,
            ),
            training=training,
        )
        amounts = tf.concat(
            [tf.one_hot(tf.minimum(main, 5), 6), tf.one_hot(tf.minimum(side, 5), 6)], axis=2
        )
        combined = tf.concat(
            [features, amounts, tf.repeat(z[:, None, :], tf.shape(main)[1], axis=1)], axis=2
        )
        prediction = self.decision(combined, training=training)
        counts = tf.range(16)[None, None, :]
        total = (main + side)[:, :, None]
        delta = tf.abs(side[:, :, None] - counts)
        logits = (
            prediction[..., :16]
            + prediction[..., 16:17] * tf.cast(counts == 0, tf.float32)
            + prediction[..., 17:18] * tf.cast(counts == total, tf.float32)
            + prediction[..., 18:19] * tf.cast(delta == 0, tf.float32)
            + prediction[..., 19:20] * tf.cast(delta, tf.float32) / 4
        )
        return tf.where(counts <= total, logits, -1.0e9)

    def build_for_use(self):
        self((tf.zeros([1, 2, 3], tf.int32), tf.zeros([1, 2], tf.int32)))
        return self

    def export(self, path, vocab, epoch):
        path = Path(path)
        with path.with_suffix('.tmp').open('wb') as data:
            np.savez(data, *[w.numpy() for w in self.weights])
        path.with_suffix('.tmp').replace(path)
        save_json(
            path.with_suffix('.json'),
            dict(
                format=FORMAT,
                vocab_sha256=vocab,
                epoch=epoch,
                sha256=digest(path),
                weights=len(self.weights),
            ),
        )

    @classmethod
    def load(cls, path, traits, vocab):
        path = Path(path)
        meta = read_json(path.with_suffix('.json'))
        if (
            meta['format'] != FORMAT
            or meta['vocab_sha256'] != vocab
            or meta['sha256'] != digest(path)
        ):
            raise ValueError('Incompatible swap checkpoint')
        net = cls(traits).build_for_use()
        with np.load(path) as data:
            net.set_weights([data[f'arr_{i}'] for i in range(meta['weights'])])
        return net
