"""Closed-list inference for matched comparisons. Public inputs and candidate lists only."""

from pathlib import Path

import tensorflow as tf

from ..hands import draw_cdf
from ..network import D, log_masked
from .core import load_weights
from .hand import ARMS, HandDelta, slot_shift
from .host import Host
from .panels import slice_panel
from .rank import ClosedRank, Shared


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


def public_inputs(d, hosts, panel, which):
    f = panel.frames[which]
    x = slice_panel(panel, which)
    x.update(z=d.public.context[f], state=hosts['control'].public(f)['state'])
    more = {arm: host.public(f) for arm, host in hosts.items() if arm != 'control'}
    return tf.nest.map_structure(tf.constant, (x, more))


def predict_one(net):
    @tf.function(reduce_retracing=True)
    def predict(x):
        return net(x, training=False)

    return predict


class Forecast:
    """All trainable layers are built before loading the selected epoch."""

    def __init__(self, d, panel, root=Path('fit'), rank_root=None, ranking_only=False):
        self.shared = Shared(d)
        self.qty = tf.constant(d.catalog.decks[:, :, 1], tf.float32)
        self.generate = Generator(self.shared, d.cards)
        clocks = ('control',) if ranking_only else ('control', 'attention', 'slots')
        self.hosts = {arm: Host(d, arm) for arm in clocks}
        x, more = public_inputs(d, self.hosts, panel, panel.eligible[:2])
        a = self.shared.forward(x)
        self.rank = ClosedRank()
        self.rank((x, a))
        self.receipts = {
            'rank': load_weights(rank_root or root / 'rank', self.rank, d.meta, 'rank')
        }
        self.predict = {}
        self.nets = {}
        if ranking_only:
            return
        for arm in ARMS:
            net = HandDelta(d, arm)
            net(self.adapter_input(x, a, more.get(arm, {})))
            self.receipts[arm] = load_weights(root / arm, net, d.meta, arm)
            self.nets[arm] = net
            self.predict[arm] = predict_one(net)

    def adapter_input(self, x, a, public):
        # Skip padded candidates before repeating 64-event histories for each list.
        keep = x['valid']
        rows = tf.where(keep)[:, 0]
        return dict(
            ids=tf.boolean_mask(a['ids'], keep),
            old=tf.boolean_mask(a['shift'], keep),
            key=tf.boolean_mask(a['keys'], keep),
            count=tf.gather(self.qty, tf.boolean_mask(x['index'], keep)),
            pool=tf.boolean_mask(x['pool'], keep),
            **{
                key: tf.gather(t, rows)
                for key, t in dict(
                    z=x['z'], state=x['state'], **{k: v for k, v in public.items() if k != 'state'}
                ).items()
            },
        )

    def forward(self, x, more):
        a = self.shared.forward(x)
        valid = x['valid']
        zeros = tf.zeros_like(a['shift'])
        base = tf.nn.softmax(tf.where(valid, x['prior'] + a['old'], -1e8))
        neutral = tf.nn.softmax(tf.where(valid, x['log'], -1e8))
        score, correction = self.rank((x, a))
        new = tf.nn.softmax(score)
        # Fixed interpolation at the untrained ranker's initialization.
        initial = (
            x['prior'] + tf.sigmoid(0.15) * a['old'] + tf.sigmoid(-0.1) * (x['log'] - x['prior'])
        )
        initial = tf.nn.softmax(tf.where(valid, initial, -1e8))
        preds = {
            'history': (base, zeros),
            'random': (neutral, zeros),
            'rank': (new, correction),
            'rank_only': (new, zeros),
            'rank_initial': (initial, zeros),
        }
        if not self.predict:
            return a, preds, None
        at = tf.cast(tf.where(valid), tf.int32)
        basic = self.adapter_input(x, a, {})
        for arm in self.predict:
            obs = self.adapter_input(x, a, more[arm]) if arm in more else basic
            delta, aux = self.predict[arm](obs)
            preds[arm] = base, tf.scatter_nd(at, delta, tf.shape(zeros))
            if arm == 'tactical':
                role = tf.math.unsorted_segment_sum(
                    tf.sigmoid(aux) * tf.boolean_mask(base, valid)[:, None],
                    at[:, 0],
                    tf.shape(valid)[0],
                )
        return a, preds, role

    @staticmethod
    def marginal(x, a, weight, delta, neutral=False):
        if neutral:
            p = x['pool'] / tf.reduce_sum(x['pool'], axis=2, keepdims=True)
        else:
            p = tf.nn.softmax(log_masked(x['pool']) + a['shift'] + delta)
        return p * weight[:, :, None]
