"""Two causal history experiments using only public state changes.

The attention arm uses all of the most recent 64 public changes. The memory
arm tracks anonymous arrival groups at up to 64 hand, phase and stack changes.
"""

import numpy as np
import tensorflow as tf

from ..schema import S, E, SCALE

WINDOW = 64
L = tf.keras.layers


def numpy_window(events, at, starts):
    indices = at[:, None] - np.arange(WINDOW - 1, -1, -1)
    valid = indices >= starts[:, None]
    return dict(events=events[np.maximum(indices, starts[:, None])].astype(np.int32), valid=valid)


class BoundaryIndex:
    """A sparse public clock. Never consult slot labels or future hand changes."""

    def __init__(self, data):
        events = data.c.events
        first = data.c.eoffset
        mark = np.zeros(len(events), bool)
        mark[first] = True
        mark[1:] |= events[1:, 5] != events[:-1, 5]
        for phase in (3, 11):
            mark[1:] |= (events[1:, 1] == phase) & (events[1:, 1] != events[:-1, 1])
        mark |= (events[:, S + 2] > 0) | (events[:, S + 3] > 0)
        self.where = np.flatnonzero(mark).astype(np.int32)
        self.before = np.searchsorted(self.where, first).astype(np.int32)
        self.last = np.searchsorted(self.where, data.now, side='right').astype(np.int32) - 1

    def batch(self, data, frames):
        start = self.before[data.c.games_for_frame[frames]]
        ends = self.last[frames]
        index = ends[:, None] - np.arange(WINDOW - 1, -1, -1)
        valid = index >= start[:, None]
        which = self.where[np.maximum(index, start[:, None])]
        if np.any(which > data.now[frames, None]):
            raise ValueError('Future revision in memory')
        return dict(events=data.c.events[which].astype(np.int32), valid=valid)


def event_fields(rows, valid, project):
    """State, first differences, observed opportunities and both players' cards."""
    state = tf.cast(rows[:, :, :S], tf.float32)
    prev = tf.concat([state[:, :1], state[:, :-1]], axis=1)
    first = valid & ~tf.concat([tf.zeros_like(valid[:, :1]), valid[:, :-1]], axis=1)
    change = tf.where(first[:, :, None], 0.0, state - prev)
    mana = state[:, :, 11]
    at_end = state[:, :, 1] == 11
    same_hand = change[:, :, 5] == 0
    paid = change[:, :, 11] < 0
    ownership = state[:, :, 2] > 0
    # Untapped land counts are an opportunity proxy, not a spell legality test.
    signals = tf.stack(
        [
            at_end,
            same_hand,
            paid,
            ownership,
            first,
            change[:, :, 9] > 0,
            change[:, :, 5] > 0,
            change[:, :, 5] < 0,
            change[:, :, 7] < 0,
            (rows[:, :, S + 3] > 0) & same_hand,
            (rows[:, :, S + 1] > 0) & same_hand,
            at_end & (mana > 0) & same_hand,
        ],
        axis=2,
    )
    cards = tf.gather(project, rows[:, :, S:])
    card_state = tf.reshape(cards, [tf.shape(rows)[0], WINDOW, (E - S) * 16])
    return tf.concat(
        [
            state / tf.constant(SCALE, tf.float32),
            tf.clip_by_value(change, -6.0, 6.0) / 3.0,
            tf.cast(signals, tf.float32),
            card_state,
        ],
        axis=-1,
    )


class CardAttention(L.Layer):
    """Each proposed card independently queries timing and open-mana opportunities."""

    def __init__(self, inputs):
        super().__init__()
        self.project = tf.identity(inputs.model.event_card(inputs.cards))
        self.cost = tf.constant(inputs.cost, tf.float32)
        self.history = L.Dense(80, activation='silu')
        self.queries = L.Dense(64, use_bias=False)
        self.keys = L.Dense(64, use_bias=False)
        self.values = L.Dense(32)
        self.opportunity = L.Dense(2, use_bias=False)
        self.read = L.Dense(32, activation='silu')

    def call(self, x, attributes, training=False):
        valid = x['valid']
        ev = x['events']
        fields = event_fields(ev, valid, x.get('projection', self.project))
        gap = tf.cast(ev[:, -1:, 0] - ev[:, :, 0], tf.float32)
        recency = tf.ones_like(gap) * tf.linspace(-1.0, 0.0, WINDOW)[None, :]
        state = self.history(tf.concat([fields, gap[:, :, None] / 6, recency[:, :, None]], axis=2))

        def heads(a, width):
            return tf.transpose(
                tf.reshape(a, [tf.shape(a)[0], tf.shape(a)[1], 2, width]), [0, 2, 1, 3]
            )

        q = heads(self.queries(attributes), 32)
        k = heads(self.keys(state), 32)
        scores = tf.matmul(q, k, transpose_b=True) / tf.sqrt(32.0)
        mv = tf.gather(self.cost, x['ids'])[:, :, None]
        available = tf.cast(ev[:, None, :, 11], tf.float32)
        known = mv <= available
        end = ev[:, None, :, 1] == 11
        spell = ev[:, None, :, S + 3] >= 4
        flags = tf.stack(
            [
                known,
                known & end,
                known & spell,
                tf.equal(x['ids'][:, :, None], ev[:, None, :, S]),
                tf.equal(x['ids'][:, :, None], ev[:, None, :, S + 2]),
            ],
            axis=-1,
        )
        bias = self.opportunity(tf.cast(flags, tf.float32))
        scores += tf.transpose(bias, [0, 3, 1, 2])
        att = tf.nn.softmax(tf.where(valid[:, None, None, :], scores, -1e8))
        gathered = tf.matmul(att, heads(self.values(state), 16))
        joint = tf.reshape(
            tf.transpose(gathered, [0, 2, 1, 3]), [tf.shape(mv)[0], tf.shape(mv)[1], 32]
        )
        opportunities = tf.reduce_sum(tf.cast(flags & valid[:, None, :, None], tf.float32), axis=2)
        return self.read(tf.concat([joint, tf.math.log1p(opportunities)], axis=-1))


def carry(origin, update, gate):
    """Final state of each birth propagated through every subsequent event.

    At a later time t, the same vector is updated as g_t * h + (1-g_t) * u_t.
    The suffix formulation is exact and shares work between anonymous arrivals.
    """
    survivor = tf.exp(tf.cumsum(tf.math.log(gate), axis=1, exclusive=True, reverse=True))
    later = tf.cumsum(survivor * (1 - gate) * update, axis=1, exclusive=True, reverse=True)
    return survivor * origin + later


def live_slots(hand, valid):
    """Groups born simultaneously are exchangeable. Discard all at an empty hand."""
    size = tf.where(valid, hand, 0.0)
    prev = tf.concat([tf.zeros_like(size[:, :1]), size[:, :-1]], axis=1)
    births = tf.nn.relu(size - prev)
    after_reset = tf.cumsum(tf.cast(valid & (size == 0), tf.int32), axis=1, reverse=True) == 0
    active = (births > 0) & after_reset & valid
    depletion = tf.minimum(1.0, tf.maximum(1.0, size) / tf.maximum(1.0, prev))
    return active, births, tf.math.log(depletion)


class HiddenSlots(L.Layer):
    """Soft identities for old cards, draws and returns, with a learned survival hazard."""

    def __init__(self, inputs):
        super().__init__()
        self.project = tf.identity(inputs.model.event_card(inputs.cards))
        self.event = L.Dense(80, activation='silu')
        self.initial = L.Dense(48, activation='tanh')
        self.write = L.Dense(48, activation='tanh')
        self.gate = L.Dense(48)
        self.survive = L.Dense(8, activation='tanh')
        self.departs = L.Dense(8, activation='tanh')
        self.query = L.Dense(48)
        self.identity = L.Dense(48)
        self.content = L.Dense(24, activation='silu')

    def call(self, x, attributes, training=False):
        ev, valid = x['events'], x['valid']
        now = tf.cast(x['state'][:, 0:1], tf.float32)
        age = tf.maximum(0.0, now - tf.cast(ev[:, :, 0], tf.float32))
        obs = self.event(event_fields(ev, valid, x.get('projection', self.project)))
        hidden = carry(
            self.initial(obs), self.write(obs), 0.65 + 0.349 * tf.sigmoid(self.gate(obs) + 2.0)
        )
        active, births, loss = live_slots(tf.cast(ev[:, :, 5], tf.float32), valid)
        # Departure speed varies with arrival and public events. No observed ID
        # determines which old copy left. The rate multiplier is in [0.1,1.9].
        hazards = tf.concat([loss[:, :, None], loss[:, :, None] * self.departs(obs)], axis=-1)
        cumulative = tf.cumsum(hazards, axis=1, reverse=True, exclusive=True)
        survival = cumulative[:, :, 0] + 0.9 * tf.reduce_mean(
            self.survive(obs) * cumulative[:, :, 1:], axis=2
        )
        log_mass = tf.math.log(tf.maximum(births, 1.0)) + survival
        log_weights = tf.nn.log_softmax(tf.where(active, log_mass, -1e8))
        latent = tf.concat(
            [hidden, tf.math.log1p(age[:, :, None]), survival[:, :, None], births[:, :, None] / 7],
            axis=2,
        )
        q = self.query(latent)
        affinity = tf.matmul(self.identity(attributes), q, transpose_b=True) / tf.sqrt(48.0)
        logits = affinity + log_weights[:, None, :]
        by_id = tf.nn.softmax(logits)
        weighted_state = tf.matmul(by_id, self.content(latent))
        average = tf.reduce_logsumexp(logits, axis=-1, keepdims=True)
        expected_age = tf.matmul(by_id, tf.math.log1p(age[:, :, None]))
        return tf.concat([weighted_state, average, expected_age], axis=2)


def mechanism(inputs, arm):
    if arm == 'attention':
        return CardAttention(inputs)
    if arm == 'slots':
        return HiddenSlots(inputs)
    raise ValueError('No history module for ' + arm)
