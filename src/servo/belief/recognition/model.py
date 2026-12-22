"""Public set and sequence encoder with family and copy-survival heads."""

from pathlib import Path
import numpy as np
import tensorflow as tf

from ..schema import S, digest, read_json
from .public import BOARD, OUR, PAST, WINDOW, QUEUES, numeric_scale
from .space import Space

L = tf.keras.layers


def make_input(n=1):
    return {
        k: tf.zeros([n, *shape], tf.int32)
        for k, shape in dict(
            seen=[BOARD],
            ours=[OUR],
            seq=[WINDOW, 3],
            state=[S],
            extra=[3],
            first=[PAST],
            friends=[PAST],
        ).items()
    }


class DeckReader(tf.keras.Model):
    """The output vector has a coordinate for each supported card name and copy threshold."""

    def __init__(self, space, traits):
        super().__init__(name='deck_reader')
        self.scale = tf.constant(numeric_scale())
        self.traits = tf.constant(traits, tf.float32)
        self.base = tf.constant(space.odds)
        self.in_vocab = tf.constant((space.caps > 0)[:, None], tf.float32)
        self.lookup = self.add_weight(
            name='names',
            shape=(len(space.caps), 96),
            initializer=tf.keras.initializers.RandomNormal(stddev=0.13),
        )
        self.project = L.Dense(24, activation='tanh')
        self.clock = L.Dense(24, activation='silu')
        self.event = L.Dense(64, activation='silu')
        self.history = L.Dense(96, activation='silu')
        self.position = L.Dense(72, activation='silu')
        self.mix = L.Dense(320)
        self.n1 = L.LayerNormalization()
        self.hidden = L.Dense(384, activation='silu')
        self.update = L.Dense(320)
        self.drop = L.Dropout(0.16)
        self.n2 = L.LayerNormalization()
        self.labels = L.Dense(len(space.labels))
        self.out = L.Dense(space.width)

    def call(self, x, training=False):
        table = tf.concat([self.in_vocab * self.lookup, 0.35 * self.project(self.traits)], axis=-1)

        # Repeated names count. Square-root scaling prevents large boards from
        # drowning out the game context. A never-seen identity has traits only.
        def pool(tokens):
            mask = tf.cast(tokens >= 4, tf.float32)[:, :, None]
            total = tf.reduce_sum(tf.gather(table, tokens) * mask, axis=1)
            return total * tf.math.rsqrt(tf.maximum(1.0, tf.reduce_sum(mask, axis=1)))

        seen = x['seen']
        state = tf.cast(x['state'], tf.float32)
        extra = x['extra']
        freq = tf.reduce_sum(tf.cast(seen >= 4, tf.float32), axis=1, keepdims=True)
        previous = tf.reduce_sum(tf.cast(x['first'] >= 4, tf.float32), axis=1, keepdims=True)
        side = tf.concat(
            [
                state / self.scale,
                tf.math.log1p(freq),
                tf.math.log1p(previous),
                tf.cast(extra[:, 0:1] - 60, tf.float32) / 8,
                tf.one_hot(extra[:, 1], 4),
                tf.one_hot(extra[:, 2], len(QUEUES)),
            ],
            axis=1,
        )
        seq = x['seq']
        mask = tf.cast(seq[:, :, 0] >= 4, tf.float32)[:, :, None]
        when = tf.cast(seq[:, :, 2:3], tf.float32)
        turn = state[:, None, :1]
        offset = tf.linspace(-1.0, 0.0, WINDOW)[None, :, None] * tf.ones_like(when)
        timing = self.clock(
            tf.concat(
                [
                    tf.one_hot(seq[:, :, 1], 5),
                    when / 8.0,
                    (turn - when) / 8.0,
                    offset,
                    tf.cast(when <= 2, tf.float32),
                ],
                axis=2,
            )
        )
        events = self.event(tf.concat([tf.gather(table, seq[:, :, 0]), timing], axis=-1)) * mask
        recent = tf.reduce_sum(events * tf.exp(2.0 * offset), axis=1)
        history = self.history(
            tf.concat(
                [
                    tf.reduce_sum(events, axis=1)
                    * tf.math.rsqrt(tf.maximum(1.0, tf.reduce_sum(mask, axis=1))),
                    tf.reduce_max(events, axis=1),
                    recent,
                ],
                axis=1,
            )
        )
        z = self.mix(
            tf.concat(
                [
                    pool(seen),
                    pool(x['ours']),
                    pool(x['first']),
                    pool(x['friends']),
                    self.position(side),
                    history,
                ],
                axis=1,
            )
        )
        h = self.n1(z)
        latent = self.n2(h + self.update(self.drop(self.hidden(h), training=training)))
        latent = self.drop(latent, training=training)
        return self.out(latent) + self.base, self.labels(latent)

    def build_net(self):
        self(make_input())
        return self

    @tf.function(reduce_retracing=True)
    def predict_raw(self, x):
        return self(x, training=False)


def load(folder, traits, vocab):
    folder = Path(folder)
    meta = read_json(folder / 'best.json')
    if (
        meta['vocab'] != vocab
        or meta['weights'] != digest(folder / 'best.npz')
        or meta['space'] != digest(folder / 'space.json')
    ):
        raise ValueError('Wrong recognition checkpoint')
    space = Space.load(folder, vocab)
    net = DeckReader(space, traits).build_net()
    with np.load(folder / 'best.npz') as weights:
        net.set_weights([weights[f'arr_{i}'] for i in range(len(weights.files))])
    return space, net, meta
