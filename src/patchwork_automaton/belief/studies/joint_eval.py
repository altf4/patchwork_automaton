"""Evaluate the fresh model and isolate the contributions of its two decoders."""

from types import SimpleNamespace

import numpy as np
import tensorflow as tf

from ..blind import PublicInference
from ..schema import E, S
from .core import load_weights
from .forecast import Forecast, Generator, public_inputs
from .host import Host
from .joint import Joint
from .memory import WINDOW
from .rank import Shared, ClosedRank


def build(d):
    model = Joint(d)
    x = dict(
        events=tf.zeros([1, 1, E], tf.int32),
        objects=tf.zeros([0, 5], tf.int32),
        owner=tf.zeros([0], tf.int32),
        at=tf.zeros([1, 2], tf.int32),
        deck=tf.constant([[4, 5]]),
        count=tf.ones([1, 2]),
    )
    window = dict(events=tf.zeros([1, WINDOW, E], tf.int32), valid=tf.ones([1, WINDOW], tf.bool))
    public = dict(state=tf.zeros([1, S], tf.int32), attention=window, slots=window)
    model((x, x['count'], public))
    return model


class JointForecast(Forecast):
    save_arm = 'joint'

    def __init__(self, d, panel, joint_root, rank_root):
        self.net = build(d)
        self.receipts = {'joint': load_weights(joint_root, self.net, d.meta, 'joint')}
        self.hosts = {arm: Host(d, arm) for arm in ('control', 'attention', 'slots')}
        self.initial = Shared(d)
        x, _ = public_inputs(d, self.hosts, panel, panel.eligible[:2])
        self.rank = ClosedRank()
        self.rank((x, self.initial.forward(x)))
        self.receipts['rank'] = load_weights(rank_root, self.rank, d.meta, 'rank')
        self.cards = self.net.base.cards()
        self.shared = Shared(
            SimpleNamespace(model=self.net.base, cards=self.cards, catalog=d.catalog)
        )
        self.qty = tf.constant(d.catalog.decks[:, :, 1], tf.float32)
        self.generate = Generator(self.shared, self.cards)
        self.context = np.zeros((len(panel.frames), 192), np.float32)
        self.context[panel.eligible] = PublicInference(self.net.base).encode(
            d.c, panel.ix, panel.split
        )[0]
        print('Encoded', len(panel.ix), 'fresh public contexts', flush=True)

    def use_public_context(self, x, where):
        return {**x, 'original_z': x['z'], 'z': tf.constant(self.context[where])}

    @tf.function(reduce_retracing=True)
    def predict_adjustment(self, obs, public):
        return self.net.adjustment(
            self.cards,
            obs['z'],
            obs['key'],
            obs['ids'],
            obs['count'],
            obs['pool'],
            public,
            obs['old'],
        )

    def forward(self, x, more):
        a = self.shared.forward(x)
        valid = x['valid']
        at = tf.cast(tf.where(valid), tf.int32)
        obs = self.adapter_input(x, a, {})
        public = {'state': obs['state']}
        for k in ('attention', 'slots'):
            public[k] = {
                key: tf.gather(t, at[:, 0]) for key, t in more[k].items() if key != 'state'
            }
        delta, held, later = self.predict_adjustment(obs, public)
        shift = tf.scatter_nd(at, delta, tf.shape(a['shift']))
        joint = tf.nn.softmax(tf.where(valid, x['prior'] + a['old'], -1e8))
        old_x = {**x, 'z': x['original_z']}
        old = self.initial.forward(old_x)
        base = tf.nn.softmax(tf.where(valid, x['prior'] + old['old'], -1e8))
        score, _ = self.rank((old_x, old))
        new = tf.nn.softmax(score)
        role = tf.math.unsorted_segment_sum(
            tf.sigmoid(tf.concat([held, later], axis=1)) * tf.boolean_mask(joint, valid)[:, None],
            at[:, 0],
            tf.shape(x['valid'])[0],
        )
        return (
            a,
            {'joint': (joint, shift), 'joint_hand': (base, shift), 'joint_rank': (new, shift)},
            role,
        )
