"""Conditional and uniform sampling for complete hidden hands."""

import tensorflow as tf

from .network import MEMORY, D, log_masked


def draw_cdf(prob, u):
    # Use a right-open interval for each positive probability. The fallback
    # for floating point roundoff is the last nonzero bucket.
    cdf = tf.cumsum(tf.cast(prob, tf.float64), axis=-1)
    cdf = cdf / cdf[..., -1:]
    return tf.reduce_sum(tf.cast(cdf <= u[..., None], tf.int32), axis=-1)


class Draw:
    def __init__(self, model):
        self.model = model

    @tf.function(reduce_retracing=True)
    def generate(
        self, z, q, keys, decks, index, neural_prior, random_prior, pools, valid, sizes, unif
    ):
        # One row of candidate lists per position. Choose a list, stick to it.
        m = self.model
        n, k = tf.shape(unif)[0], tf.shape(unif)[1]
        logits = 20.0 * tf.reduce_sum(tf.gather(keys, index) * q[:, None, :], axis=2)
        neutral = tf.nn.softmax(tf.where(valid, random_prior, -1.0e8))
        posterior = tf.nn.softmax(tf.where(valid, neural_prior + logits, -1.0e8))

        def choose(prob):
            idx = draw_cdf(prob[:, None, :], unif[:, :, 0])
            chosen = tf.reshape(tf.gather(index, idx, batch_dims=1), [-1])
            pool = tf.reshape(tf.gather(pools, idx, batch_dims=1), [-1, tf.shape(pools)[2]])
            return chosen, tf.gather(decks, chosen), pool

        d, ids, pool = choose(posterior)
        _, baseline_ids, baseline = choose(neutral)
        nc = n * k
        cards = m.cards()
        cache = m.features(cards, tf.repeat(z, k, axis=0), tf.gather(keys, d), ids)
        prefix = tf.zeros([nc, 1, D])
        kind = tf.ones([nc, 1], tf.int32)
        origin = tf.zeros([nc, 1, MEMORY])
        steps = tf.reduce_max(sizes)
        generated = tf.TensorArray(tf.int32, size=steps)
        for i in tf.range(steps):
            shift = m.adjustments(
                cache, kind, prefix / 3.0, tf.fill([nc, 1, 1], tf.cast(i, tf.float32) / 7.0), origin
            )
            pred = tf.nn.softmax(shift[:, 0] + log_masked(pool))
            u = tf.reshape(unif[:, :, i + 1], [-1])
            active = tf.repeat(sizes > i, k)

            def take(prob, inventory, candidates):
                # Inactive worlds get a harmless nonempty distribution.
                p = tf.where(active[:, None], prob, tf.ones_like(prob))
                ix = draw_cdf(p, u)
                card = tf.where(active, tf.gather(candidates, ix, batch_dims=1), 0)
                left = inventory - tf.one_hot(ix, tf.shape(inventory)[1]) * tf.cast(
                    active[:, None], tf.float32
                )
                tf.debugging.assert_non_negative(left)
                return card, left

            chosen, pool = take(pred, pool, ids)
            prior, baseline = take(baseline, baseline, baseline_ids)
            prefix += tf.gather(cards, chosen)[:, None, :]
            generated = generated.write(i, tf.stack([chosen, prior], axis=0))
        return tf.reshape(tf.transpose(generated.stack(), [1, 2, 0]), [2, n, k, steps])
