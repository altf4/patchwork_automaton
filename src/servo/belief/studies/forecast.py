"""Sample catalogue decks and allocate hands without replacement."""

import tensorflow as tf

from ..hands import draw_cdf
from ..network import D, MEMORY, log_masked


def slot_shift(model, features, prefix, number):
    batch = tf.shape(prefix)[0]
    return model.adjustments(
        features,
        tf.ones([batch, 1], tf.int32),
        prefix[:, None, :] / 3,
        tf.cast(number[:, None, None], tf.float32) / 7,
        tf.zeros([batch, 1, MEMORY]),
    )[:, 0, :]


class Generator:
    """Draw a single list per world, then draw within it without replacement."""

    def __init__(self, shared, cards):
        self.shared = shared
        self.cards = cards

    @tf.function(reduce_retracing=True)
    def draw(self, z, index, pools, weights, delta, sizes, u, neutral):
        m = self.shared.m
        n, k = tf.shape(u)[0], tf.shape(u)[1]
        chosen = draw_cdf(weights[:, None, :], u[:, :, 0])
        lists = tf.gather(index, chosen, batch_dims=1)
        deck = tf.reshape(lists, [-1])
        ids = tf.gather(self.shared.ids, deck)

        def select(item):
            return tf.reshape(tf.gather(item, chosen, batch_dims=1), tf.shape(ids))

        pool, adjust = select(pools), select(delta)
        cache = m.features(
            self.cards, tf.repeat(z, k, axis=0), tf.gather(self.shared.keys, deck), ids
        )
        total = n * k
        prefix = tf.zeros([total, D])
        steps = tf.reduce_max(sizes)
        samples = tf.TensorArray(tf.int32, size=steps)
        for i in tf.range(steps):
            shift = slot_shift(m, cache, prefix, tf.fill([total], i))
            pred = tf.where(neutral, pool, tf.nn.softmax(log_masked(pool) + shift + adjust))
            active = tf.repeat(sizes > i, k)
            p = tf.where(active[:, None], pred, tf.ones_like(pred))
            ix = draw_cdf(p, tf.reshape(u[:, :, i + 1], [-1]))
            card = tf.where(active, tf.gather(ids, ix, batch_dims=1), 0)
            pool -= tf.one_hot(ix, tf.shape(pool)[1]) * tf.cast(active[:, None], tf.float32)
            tf.debugging.assert_non_negative(pool)
            prefix += tf.gather(self.cards, card)
            samples = samples.write(i, card)
        return tf.reshape(tf.transpose(samples.stack()), [n, k, steps]), lists
