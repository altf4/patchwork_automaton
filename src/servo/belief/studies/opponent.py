"""Estimate the likelihood of a public action given a hypothetical hand."""

import tensorflow as tf

from ..schema import SCALE

L = tf.keras.layers


class Behavior(tf.keras.Model):
    """Permutation-equivariant conditional probability of spending a held copy."""

    def __init__(self, d):
        super().__init__(name='behavior')
        self.card = tf.concat(
            [d.cards, tf.constant(d.c.traits, tf.float32), tf.constant(d.role)], axis=-1
        )
        self.cost = tf.constant(d.cost, tf.float32)
        self.node = L.Dense(64, activation='silu')
        self.set_layer = L.Dense(64, activation='silu')
        self.context = tf.keras.Sequential(
            [L.Dense(128, activation='silu'), L.Dropout(0.12), L.Dense(64)]
        )
        self.decision = tf.keras.Sequential(
            [L.Dense(80, activation='silu'), L.Dense(32, activation='silu'), L.Dense(1)]
        )

    def call(self, x, training=False):
        ids = x['hand']
        state = tf.cast(x['state'], tf.float32)
        amount = tf.cast(ids > 0, tf.float32)
        cost = tf.gather(self.cost, ids)
        qty = tf.reduce_sum(tf.cast(ids[:, :, None] == ids[:, None, :], tf.float32), axis=2)
        turn = state[:, 0:1]
        open_lands = state[:, 11:12]
        lands = state[:, 9:10]
        card = tf.gather(self.card, ids)
        comparisons = tf.stack(
            [
                qty / 4.0,
                (lands - cost) / 4,
                (open_lands - cost) / 4,
                tf.cast(open_lands >= cost, tf.float32),
                tf.cast(open_lands + 1 >= cost, tf.float32),
                tf.cast(turn <= 4, tf.float32) + 0 * cost,
            ],
            axis=2,
        )
        tokens = self.node(tf.concat([card, comparisons], axis=2))
        pool = tf.reduce_sum(self.set_layer(tokens) * amount[:, :, None], axis=1) / 5.0
        context = self.context(
            tf.concat([x['z'], state / tf.constant(SCALE, tf.float32), pool], axis=1),
            training=training,
        )
        features = tf.concat(
            [tokens, tf.repeat(context[:, None, :], tf.shape(ids)[1], axis=1)], axis=2
        )
        return tf.squeeze(self.decision(features, training=training), axis=2)
