"""Hand experiments. Every variant shares a frozen history decoder and control head."""

import tensorflow as tf

from ..network import MEMORY, log_masked
from ..schema import SCALE
from .core import ROLE_NAMES

L = tf.keras.layers
ARMS = ('control', 'hard', 'attention', 'tactical', 'slots')


def slot_shift(model, features, prefix, number):
    batch = tf.shape(prefix)[0]
    return model.adjustments(
        features,
        tf.ones([batch, 1], tf.int32),
        prefix[:, None, :] / 3,
        tf.cast(number[:, None, None], tf.float32) / 7,
        tf.zeros([batch, 1, MEMORY]),
    )[:, 0, :]


def hard_alternatives(shift, positive, rest, kind, cost):
    """Rank a hand against one-copy substitutions from its own unseen inventory.

    At fixed prefix the log remaining-copy factor cancels for individual physical
    alternatives. Stratify by type and mana value. Avoid equivalent swaps.
    """
    score = tf.reduce_sum(shift * positive, axis=-1, keepdims=True)
    pick = tf.argmax(positive, axis=-1, output_type=tf.int32)
    same = kind == tf.gather(kind, pick, batch_dims=1)[:, None]
    diff = tf.abs(cost - tf.gather(cost, pick, batch_dims=1)[:, None])
    weight = tf.where(
        same & (diff == 0), 8.0, tf.where(same & (diff <= 1), 4.0, tf.where(same, 2.0, 0.25))
    )
    weight = weight * rest * (1 - positive)
    denom = tf.maximum(tf.reduce_sum(weight, axis=-1), 1e-8)
    return tf.reduce_sum(weight * tf.nn.softplus(shift - score), axis=1) / denom


def present_logits(prob, roles, size):
    mass = tf.reduce_sum(prob[:, :, None] * roles, axis=1)
    p = 1 - tf.pow(1 - tf.clip_by_value(mass, 0.0, 1.0), tf.cast(size[:, None], tf.float32))
    p = tf.clip_by_value(p, 1e-5, 1.0 - 1e-5)
    return tf.math.log(p) - tf.math.log1p(-p)


class HandDelta(tf.keras.Model):
    """Learn a per-copy change in odds at every step of the original hand decoder."""

    def __init__(self, inputs, arm):
        super().__init__(name='hand_delta')
        if arm not in ARMS:
            raise ValueError(arm)
        self.arm = arm
        self.scale = tf.constant(SCALE, dtype=tf.float32)
        self.role = tf.constant(inputs.role)
        self.kind = tf.constant(inputs.kind)
        self.cost = tf.constant(inputs.cost)
        # Frozen base embeddings and public card metadata. Gather only after projection.
        self.descriptors = tf.concat(
            [
                inputs.cards,
                tf.constant(inputs.role),
                tf.constant(inputs.c.traits, dtype=tf.float32),
            ],
            axis=-1,
        )
        self.token = L.Dense(48, activation='silu')
        self.local = L.Dense(64)
        self.global_layer = tf.keras.Sequential([L.Dense(128, activation='silu'), L.Dense(64)])
        self.delta = tf.keras.Sequential(
            [L.Dense(48, activation='silu'), L.Dense(1, kernel_initializer='zeros', use_bias=False)]
        )
        if arm in ('attention', 'slots'):
            from .memory import mechanism

            self.memory = mechanism(inputs, arm)
        if arm == 'tactical':
            self.readout = tf.keras.Sequential(
                [L.Dense(96, activation='silu'), L.Dense(2 * len(ROLE_NAMES))]
            )

    def call(self, x, training=False):
        ids = x['ids']
        pool = x['pool']
        state = tf.cast(x['state'], tf.float32)
        normalized = state / self.scale
        context = tf.concat([x['z'], x['key'], normalized], axis=-1)
        global_state = self.global_layer(context, training=training)
        attributes = self.token(tf.gather(self.descriptors, ids))
        cost = tf.cast(tf.gather(self.cost, ids), tf.float32)
        numbers = tf.stack(
            [
                pool / 4,
                (x['count'] - pool) / 4,
                tf.cast(pool > 0, tf.float32),
                x['old'],
                (state[:, 9:10] - cost) / 4,
                (state[:, 11:12] - cost) / 4,
            ],
            axis=-1,
        )
        local = [attributes, numbers]
        if self.arm in ('attention', 'slots'):
            local.append(self.memory(x, attributes, training=training))
        hidden = tf.nn.silu(self.local(tf.concat(local, axis=-1)) + global_state[:, None, :])
        delta = tf.squeeze(self.delta(hidden, training=training), axis=-1)
        if self.arm != 'tactical':
            return delta, tf.zeros([tf.shape(ids)[0], 0])
        roles = tf.gather(self.role, ids)
        n = tf.cast(pool[:, :, None], tf.float32)
        total = tf.reduce_sum(roles * n, axis=1)
        scores = tf.nn.softmax(log_masked(pool) + x['old'] + delta)
        logit = present_logits(scores, roles, state[:, 5])
        summary = tf.reduce_sum(hidden * scores[:, :, None], axis=1)
        report = self.readout(
            tf.concat([global_state, summary, total / 5, logit / 4], axis=1), training=training
        )
        held, future = tf.split(report, 2, axis=1)
        return delta, tf.concat([tf.where(total > 0, logit + held, -32.0), future], axis=1)


def features(model, cards, z, ids, qty, pool, key, public):
    ft = model.features(cards, z, key, ids)
    old = model.first(ft)
    x = {'z': z, 'ids': ids, 'count': qty, 'pool': pool, 'key': key, 'old': old, **public}
    return x, ft


def objective(base, cards, net, x, ft, y, uniforms):
    """Supervise an unordered hand using name counts and teacher-forced random prefixes."""
    hand_ix = y['hand']
    sizes = y['size']
    pool = x['pool']
    width = tf.shape(pool)[1]
    count = tf.range(tf.shape(hand_ix)[1])[None, :]
    active = count < sizes[:, None]
    pos = tf.argsort(tf.where(active, uniforms[:, 1:], 2.0), axis=1)
    order = tf.gather(hand_ix, pos, batch_dims=1)
    truth = tf.one_hot(order, width) * tf.cast(active[:, :, None], tf.float32)
    hand = tf.reduce_sum(truth, axis=1)
    target = hand / tf.cast(sizes[:, None], tf.float32)
    delta, aux = net(x, training=True)
    logits = log_masked(pool) + x['old'] + delta
    first = -tf.reduce_sum(tf.nn.log_softmax(logits) * target, axis=-1)
    # Each prefix length is equally likely for the unordered set.
    take = tf.cast(uniforms[:, 0] * tf.cast(sizes, tf.float32), tf.int32)
    prefix = tf.reduce_sum(
        truth * tf.cast(count[:, :, None] < take[:, None, None], tf.float32), axis=1
    )
    tokens = tf.gather(cards, x['ids'])
    shift = slot_shift(base, ft, tf.reduce_sum(tokens * prefix[:, :, None], axis=1), take)
    conditional = tf.nn.log_softmax(log_masked(pool - prefix) + delta + shift)
    cond = -tf.reduce_sum(conditional * (hand - prefix), axis=1) / tf.cast(sizes - take, tf.float32)
    special = tf.zeros_like(cond)
    if net.arm == 'hard':
        positive = truth[:, 0, :]
        rest = pool - hand
        earlier = tf.reduce_sum(tokens * (hand - positive)[:, :, None], axis=1)
        withheld = slot_shift(base, ft, earlier, sizes - 1)
        rank = hard_alternatives(
            withheld + delta,
            positive,
            rest,
            tf.gather(net.kind, x['ids']),
            tf.gather(net.cost, x['ids']),
        )
        special = 0.9 * rank
    if net.arm == 'tactical':
        held, future = tf.split(aux, 2, axis=1)
        roles = tf.gather(net.role, x['ids'])
        truth_role = tf.cast(tf.reduce_sum(roles * hand[:, :, None], axis=1) > 0, tf.float32)
        now = tf.nn.sigmoid_cross_entropy_with_logits(labels=truth_role, logits=held)
        later = tf.nn.sigmoid_cross_entropy_with_logits(labels=y['future'], logits=future)
        # Extra emphasis on the four named tactical groups.
        w = tf.constant([3.0] * 4 + [1.0] * (len(ROLE_NAMES) - 4))
        special = tf.reduce_sum(
            w * (now + 0.5 * later * y['complete'][:, None]), axis=1
        ) / tf.reduce_sum(w)
    parts = tf.stack([first, cond, special], axis=1)
    return tf.reduce_mean(first + cond + special), tf.reduce_mean(parts, axis=0)
