"""End-to-end follow-up: train the public encoder, decoder and four additions together.

No old activations are reused at training or inference. The original game
batches, public observations, registered-list supervision, held-out selection
rule and base loss weights are retained.
"""

import tensorflow as tf

from ..network import Belief, log_masked
from ..schema import HAND, SCALE
from .core import ROLE_NAMES
from .hand import hard_alternatives, present_logits, slot_shift
from .memory import CardAttention, HiddenSlots

L = tf.keras.layers


class Joint(tf.keras.Model):
    def __init__(self, d):
        super().__init__(name='joint')
        self.base = m = Belief(d.c.traits, recurrent=True)
        m.build_for_inference()
        self.role = tf.constant(d.role)
        self.cost = tf.constant(d.cost)
        self.kind = tf.constant(d.kind)
        self.attributes = L.Dense(48, activation='silu')
        # The two modules receive the fresh GRU's trainable card projection.
        self.attention = CardAttention(d)
        self.slots = HiddenSlots(d)
        self.local = L.Dense(80)
        self.general = L.Dense(80)
        self.read = tf.keras.Sequential(
            [
                L.Dense(64, activation='silu'),
                L.Dropout(0.12),
                L.Dense(1, kernel_initializer='zeros', use_bias=False),
            ]
        )
        self.probe = tf.keras.Sequential(
            [L.Dense(96, activation='silu'), L.Dropout(0.1), L.Dense(2 * len(ROLE_NAMES))]
        )

    def adjustment(self, cards, z, keys, ids, count, pool, public, first, training=False):
        m = self.base
        state = tf.cast(public['state'], tf.float32)
        descriptor = tf.concat([cards, m.traits, self.role], axis=1)
        attributes = tf.gather(self.attributes(descriptor), ids)
        project = m.event_card(cards)

        def window(which):
            return dict(ids=ids, state=public['state'], projection=project, **public[which])

        att = self.attention(window('attention'), attributes, training=training)
        slot = self.slots(window('slots'), attributes, training=training)
        mv = tf.cast(tf.gather(self.cost, ids), tf.float32)
        numbers = tf.stack(
            [pool / 4, (count - pool) / 4, (state[:, 9:10] - mv) / 4, (state[:, 11:12] - mv) / 4],
            axis=-1,
        )
        by_card = self.local(tf.concat([attributes, numbers, att, slot], axis=2))
        general = self.general(tf.concat([z, keys, state / tf.constant(SCALE, tf.float32)], axis=1))
        latent = tf.nn.silu(by_card + general[:, None, :])
        shift = tf.squeeze(self.read(latent, training=training), axis=-1)
        pred = tf.nn.softmax(log_masked(pool) + first + shift)
        roles = tf.gather(self.role, ids)
        available = tf.reduce_sum(roles * pool[:, :, None], axis=1)
        approximate = present_logits(pred, roles, state[:, 5])
        summary = tf.reduce_sum(latent * pred[:, :, None], axis=1)
        logits = self.probe(
            tf.concat([general, summary, available / 5, approximate / 4], axis=1), training=training
        )
        held, future = tf.split(logits, 2, axis=1)
        held = tf.where(available > 0, approximate + held, -32.0)
        return shift, held, future

    def call(self, inputs, training=False):
        x, pool, public = inputs
        m = self.base
        c, z, query, keys, hist = m(x, training=training)
        gi = x['at'][:, 0]
        ids = tf.gather(x['deck'], gi)
        key = tf.gather(keys, gi)
        count = tf.gather(x['count'], gi)
        features = m.features(c, z, key, ids)
        old = m.first(features)
        delta, held, future = self.adjustment(c, z, key, ids, count, pool, public, old, training)
        logits = log_masked(pool) + old + delta
        return dict(
            cards=c,
            query=query,
            keys=keys,
            hist=hist,
            ids=ids,
            features=features,
            delta=delta,
            held=held,
            future=future,
            logits=logits,
        )

    def objective(self, inputs, labels):
        x, pool, _ = inputs
        pred = self(inputs, training=True)
        slots = labels['slots']
        m = self.base
        gi = x['at'][:, 0]
        random = tf.random.uniform(tf.shape(slots)[:2])
        order = tf.argsort(tf.where(slots[:, :, 1] > 0, random, 2.0), axis=1)
        pos, zone, source = tf.unstack(tf.gather(slots, order, batch_dims=1), num=3, axis=2)
        active = tf.cast(zone > 0, tf.float32)
        distinct = tf.cast(zone > HAND, tf.float32)
        visible = tf.cast(zone == HAND, tf.float32)
        truth = tf.one_hot(pos, tf.shape(pool)[1]) * active[:, :, None]
        hand = tf.reduce_sum(truth * visible[:, :, None], axis=1)
        size = tf.reduce_sum(visible, axis=1)
        nonempty = tf.cast(size > 0, tf.float32)
        tokens = tf.gather(pred['cards'], pred['ids'])
        seen = tf.cumsum(truth, axis=1, exclusive=True)
        previous = tf.matmul(seen, tokens) / 3.0
        step = tf.cast(tf.range(tf.shape(zone)[1]), tf.float32)
        amount = tf.broadcast_to(step[None, :, None] / 7.0, tf.shape(zone[:, :, None]))
        ref = tf.stack([tf.broadcast_to(gi[:, None], tf.shape(source)), source], axis=2)
        origin = tf.gather_nd(pred['hist'], ref) * distinct[:, :, None]
        values = m.adjustments(pred['features'], zone, previous, amount, origin)
        adjusted = values + pred['delta'][:, None, :] * visible[:, :, None]
        ce = tf.nn.sparse_softmax_cross_entropy_with_logits(
            labels=pos, logits=log_masked(pool[:, None, :] - seen) + adjusted
        )
        conditional = tf.reduce_sum(ce * active * (1.0 + 3.0 * distinct), axis=1) / tf.maximum(
            1.0, tf.reduce_sum(active, axis=1)
        )
        first = -tf.reduce_sum(hand * tf.nn.log_softmax(pred['logits']), axis=1) / tf.maximum(
            1.0, size
        )
        retrieval = tf.nn.sparse_softmax_cross_entropy_with_logits(
            labels=gi, logits=20.0 * tf.matmul(pred['query'], pred['keys'], transpose_b=True)
        )
        # Uniform withheld hand copy. No distinguished location participates in a swap.
        positive = tf.gather(truth, tf.argmax(visible, axis=1), batch_dims=1) * nonempty[:, None]
        earlier = tf.reduce_sum(tokens * (hand - positive)[:, :, None], axis=1)
        last = slot_shift(
            m, pred['features'], earlier, tf.cast(tf.maximum(size - 1.0, 0.0), tf.int32)
        )
        difficult = nonempty * hard_alternatives(
            last + pred['delta'],
            positive,
            pool - hand,
            tf.gather(self.kind, pred['ids']),
            tf.gather(self.cost, pred['ids']),
        )
        has = tf.reduce_sum(tf.gather(self.role, pred['ids']) * hand[:, :, None], axis=1) > 0
        now = tf.nn.sigmoid_cross_entropy_with_logits(
            labels=tf.cast(has, tf.float32), logits=pred['held']
        )
        future = tf.nn.sigmoid_cross_entropy_with_logits(
            labels=labels['future'], logits=pred['future']
        )
        w = tf.constant([3.0] * 4 + [1.0] * (len(ROLE_NAMES) - 4))
        tactical = tf.reduce_sum(
            w * (now + 0.5 * future * labels['complete'][:, None]), axis=1
        ) / tf.reduce_sum(w)
        per_frame = tf.stack([conditional, first, retrieval, difficult, tactical], axis=1)
        per_game = tf.math.unsorted_segment_mean(per_frame, gi, tf.shape(x['deck'])[0])
        means = tf.reduce_mean(per_game, axis=0)
        loss = tf.reduce_sum(means * tf.constant([1.0, 0.65, 0.24, 0.20, 0.50]))
        return loss, means
