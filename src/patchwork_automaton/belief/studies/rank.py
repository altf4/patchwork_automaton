"""Conditional likelihoods for candidate decklists and hands."""

import tensorflow as tf

from ..network import MEMORY, D, norm
from ..schema import SCALE

L = tf.keras.layers


def list_keys(model, catalog):
    ids = tf.convert_to_tensor(catalog.decks[:, :, 0], tf.int32)
    count = tf.convert_to_tensor(catalog.decks[:, :, 1], tf.float32)
    return model.list_embeddings(model.cards(), ids, count), ids


class Shared:
    """Frozen lookup tables. No registered answers are accessible in forward()."""

    def __init__(self, inputs):
        m = inputs.model
        self.m = m
        self.keys, self.ids = list_keys(m, inputs.catalog)
        self.card = m.card_key(inputs.cards)
        self.bias = tf.squeeze(m.base_bias(inputs.cards), axis=1)
        self.freq = tf.constant(inputs.catalog.logfreq, tf.float32)
        self.size = tf.constant(inputs.catalog.size, tf.float32)
        self.background = tf.constant(inputs.catalog.background, tf.float32)
        self.slot = m.slot(tf.concat([tf.one_hot([1], 4), tf.zeros([1, D + 1 + MEMORY])], axis=1))

    def forward(self, x):
        """Original deck score and conditional per-copy shifts before any hand draw."""
        z = x['z']
        d = x['index']
        keys = tf.gather(self.keys, d)
        ids = tf.gather(self.ids, d)
        old = 20 * tf.reduce_sum(norm(self.m.list_query(z))[:, None, :] * keys, axis=-1)
        width = tf.shape(d)[1]
        pieces = tf.concat([tf.repeat(z[:, None, :], width, axis=1), keys], axis=-1)
        state = self.m.condition(pieces) + self.slot
        q = self.m.decode(tf.nn.silu(state))
        c = tf.gather(self.card, ids)
        shift = tf.squeeze(tf.matmul(c, q[:, :, :, None]), axis=-1) / 8.0 + tf.gather(
            self.bias, ids
        )
        visible = tf.gather(self.size, d[:, 0]) - tf.reduce_sum(x['pool'][:, 0, :], axis=1)
        return dict(
            old=old,
            keys=keys,
            ids=ids,
            shift=shift,
            visible=visible,
            logfreq=x.get('proposal_logfreq', tf.gather(self.freq, d)),
            card=c,
        )


class ClosedRank(tf.keras.Model):
    """Reweight compatible lists and correct the original conditional card log-odds."""

    def __init__(self):
        super().__init__(name='marginal')
        self.context = tf.keras.Sequential(
            [L.Dense(160, activation='silu'), L.Dropout(0.10), L.Dense(96, activation='silu')]
        )
        self.query = L.Dense(96, kernel_initializer='zeros')
        self.calibrate = tf.keras.Sequential(
            [L.Dense(48, activation='silu'), L.Dense(3, kernel_initializer='zeros')]
        )
        self.hand = L.Dense(64, kernel_initializer='zeros')
        self.rescale = L.Dense(1, kernel_initializer='zeros')

    def call(self, inputs, training=False):
        x, a = inputs
        exposed = a['visible'][:, None]
        public = tf.concat(
            [
                x['z'],
                tf.cast(x['state'], tf.float32) / tf.constant(SCALE, tf.float32),
                tf.math.log1p(exposed),
                tf.cast(exposed == 0, tf.float32),
            ],
            axis=1,
        )
        feat = self.context(public, training=training)
        adjustments = self.calibrate(tf.concat([feat, tf.math.log1p(exposed)], axis=-1))
        old, like, pop = tf.split(adjustments, 3, axis=1)
        rate = tf.sigmoid(0.15 + old)
        likelihood = tf.sigmoid(-0.1 + like)
        fixed = x['prior'] + rate * a['old'] + likelihood * (x['log'] - x['prior'])
        residual = tf.reduce_sum(self.query(feat)[:, None, :] * a['keys'], axis=-1)
        scores = fixed + 0.3 * tf.tanh(pop) * a['logfreq'] + residual
        # Evaluate the hand across candidate lists, without choosing the registered one.
        card_shift = self.hand(feat)
        correction = tf.reduce_sum(a['card'] * card_shift[:, None, None, :], axis=-1) / 8.0
        correction += 0.5 * tf.tanh(self.rescale(feat))[:, :, None] * a['shift']
        return tf.where(x['valid'], scores, -1e8), correction
