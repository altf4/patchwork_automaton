"""Conditional generation of unordered main decks and sideboards.

One decision adds an identity and all its remaining copies in that section.
"""

from pathlib import Path

import numpy as np
import tensorflow as tf

from .schema import digest, read_json, save_json

L = tf.keras.layers
WIDTH = 128
CONTEXT = 192
MAX_COUNT = 64
DECK_FORMAT = 1


class DeckNet(tf.keras.Model):
    """Set encoder and autoregressive grouped-copy decoder, conditioned on public history."""

    def __init__(self, traits, caps, support, land_col):
        super().__init__(name='deck_net')
        self.n = len(traits)
        caps = np.asarray(caps, np.int32)
        support = np.asarray(support, bool)
        if (
            caps.shape != (self.n,)
            or support.shape != (2, self.n)
            or not 0 <= land_col < traits.shape[1]
        ):
            raise ValueError('Inconsistent card vocabulary')
        if (
            np.any(support[:, :4])
            or np.any(caps[:4])
            or np.any(caps[4:] < 1)
            or np.any(caps > MAX_COUNT)
        ):
            raise ValueError('Invalid generation pool')
        self.caps = tf.constant(caps)
        self.support = tf.constant(support)
        self.land_col = int(land_col)
        self.land = tf.constant(traits[:, land_col], tf.float32)
        self.traits = tf.constant(traits, tf.float32)
        self.identity = self.add_weight(
            name='identity',
            shape=(self.n, 96),
            initializer=tf.keras.initializers.RandomNormal(stddev=0.12),
        )
        self.project = L.Dense(32, activation='silu')
        self.token = tf.keras.Sequential([L.Dense(WIDTH, activation='silu'), L.Dense(WIDTH)])
        self.key = tf.keras.Sequential([L.Dense(WIDTH), L.LayerNormalization()])
        self.public = tf.keras.Sequential([L.Dense(96), L.LayerNormalization()])
        self.input_layer = tf.keras.Sequential(
            [L.Dense(384), L.LayerNormalization(), L.Activation('silu')]
        )
        self.middle = tf.keras.Sequential(
            [L.Dense(384, activation='silu'), L.Dropout(0.08), L.Dense(384)]
        )
        self.readout = tf.keras.Sequential(
            [L.LayerNormalization(), L.Dense(256, activation='silu')]
        )
        self.query = tf.keras.Sequential([L.Dense(WIDTH), L.LayerNormalization()])
        self.bias = self.add_weight(name='bias', shape=(self.n,), initializer='zeros')
        self.repeats = L.Dense(5)
        self.amount = tf.keras.Sequential(
            [L.Dense(192, activation='silu'), L.Dense(96, activation='silu'), L.Dense(MAX_COUNT)]
        )
        self.side_length = tf.keras.Sequential([L.Dense(128, activation='silu'), L.Dense(16)])

    def vocabulary(self):
        token = self.token(tf.concat([self.identity, self.project(self.traits)], axis=1))
        return token, self.key(token)

    def summarize(self, base, token, z):
        total = tf.reduce_sum(base, axis=1, keepdims=True)
        lands = tf.reduce_sum(base * self.land, axis=1, keepdims=True)
        summary = tf.matmul(tf.sqrt(base), token)
        return tf.concat([self.public(z), summary, total / 60.0, lands / 24.0], axis=1)

    def predict_size(self, z, main, token):
        # Neither the true sideboard nor its length participates in this prediction.
        return self.side_length(self.summarize(tf.cast(main, tf.float32), token, z))

    def decode(self, z, base, prefix, left, section, token, keys, training=False):
        """base = all confirmed main copies, or the completed main when decoding side."""
        fixed = tf.cast(base, tf.float32)
        earlier = tf.cast(prefix, tf.float32)
        info = self.summarize(fixed, token, z)
        features = tf.concat(
            [
                info,
                tf.matmul(tf.sqrt(earlier), token),
                tf.reduce_sum(earlier, axis=1, keepdims=True) / 60.0,
                tf.reduce_sum(earlier * self.land, axis=1, keepdims=True) / 24.0,
                tf.cast(left[:, None], tf.float32) / 60.0,
                tf.cast(section[:, None], tf.float32),
            ],
            axis=1,
        )
        h = self.input_layer(features)
        y = self.readout(h + self.middle(h, training=training))
        logits = tf.matmul(self.query(y), keys, transpose_b=True) / (WIDTH**0.5) + self.bias
        # The fourth copy of a known card behaves differently from an entirely new identity.
        # A dense five-way lookup avoids a very slow deterministic scatter gradient in XLA.
        buckets = tf.minimum(base, 4)
        if training:
            repeat = tf.reduce_sum(tf.one_hot(buckets, 5) * self.repeats(y)[:, None, :], axis=2)
        else:
            repeat = tf.gather(self.repeats(y), buckets, batch_dims=1)
        room = self.caps[None, :] - base
        allowed = tf.gather(self.support, section) & (prefix == 0) & (room > 0)
        return tf.where(allowed, logits + repeat, -1.0e9), y

    def copies(self, hidden, base, left, card, token, training=False):
        """Conditional quantity for the selected identity only."""
        known = tf.gather(base, card, batch_dims=1)
        count = tf.gather(self.caps, card) - known
        maximum = tf.minimum(count, left)
        embedding = (
            tf.matmul(tf.one_hot(card, self.n), token) if training else tf.gather(token, card)
        )
        qty = self.amount(
            tf.concat([hidden, embedding, tf.cast(known[:, None], tf.float32) / 4.0], axis=1)
        )
        return tf.where(tf.range(MAX_COUNT)[None, :] < maximum[:, None], qty, -1.0e9)

    def call(self, x, training=False):
        z, base, prefix, left, section, card = x
        token, keys = self.vocabulary()
        logits, hidden = self.decode(z, base, prefix, left, section, token, keys, training)
        return (
            logits,
            self.copies(hidden, base, left, card, token, training),
            self.predict_size(z, base, token),
        )

    def initialize(self):
        zero = tf.zeros([1, self.n], tf.int32)
        self(
            (
                tf.zeros([1, CONTEXT]),
                zero,
                zero,
                tf.ones([1], tf.int32),
                tf.zeros([1], tf.int32),
                tf.constant([4]),
            )
        )
        return self

    def save_checkpoint(self, path, vocab_hash, encoder_hash, epoch):
        path = Path(path)
        tmp = path.with_suffix('.tmp')
        with tmp.open('wb') as f:
            np.savez(
                f,
                *[x.numpy() for x in self.weights],
                caps=self.caps.numpy(),
                support=self.support.numpy(),
            )
        tmp.replace(path)
        save_json(
            path.with_suffix('.json'),
            dict(
                format=DECK_FORMAT,
                land_col=self.land_col,
                vocab_sha256=vocab_hash,
                encoder_sha256=encoder_hash,
                epoch=int(epoch),
                sha256=digest(path),
                weights=len(self.weights),
            ),
        )


def load_deck_net(path, traits, vocab_hash, encoder_hash):
    path = Path(path)
    meta = read_json(path.with_suffix('.json'))
    if (
        meta['format'] != DECK_FORMAT
        or meta['vocab_sha256'] != vocab_hash
        or meta['encoder_sha256'] != encoder_hash
        or meta['sha256'] != digest(path)
    ):
        raise ValueError('Deck model does not match encoder, vocabulary or digest')
    with np.load(path) as data:
        net = DeckNet(traits, data['caps'], data['support'], meta['land_col']).initialize()
        net.set_weights([data['arr_' + str(j)] for j in range(meta['weights'])])
    return net
