"""Learn the posterior and hand residual by marginalizing whole alternate lists."""

import argparse
from pathlib import Path
import time

import numpy as np
import tensorflow as tf

from ..blind import BACKGROUND, list_keys
from ..network import MEMORY, D, log_masked, norm
from ..schema import MAX_SLOTS, S, SCALE
from ..train import configure
from .core import Inputs, Trial
from .panels import get_panel, slice_panel, selected
from .proposals import training_folds

L = tf.keras.layers
DECK_DRAWS = 4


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


def blind_loss(inputs, net, batch, labels, training):
    a = inputs.forward(batch)
    scores, delta = net((batch, a), training=training)
    weights = tf.nn.softmax(scores)
    hand = tf.nn.softmax(log_masked(batch['pool']) + a['shift'] + delta)
    remaining = batch['pool'] / tf.reduce_sum(batch['pool'], axis=2, keepdims=True)
    # The following labels are used only after both distributions are computed.
    truth = labels['names']
    left = labels['unseen']
    actual = tf.concat([truth, left], axis=1)
    same = tf.cast(a['ids'][:, :, :, None] == actual[:, None, None, :], tf.float32)
    pair = tf.stack([hand, remaining], axis=2)
    per_list = tf.matmul(pair, same)
    marginal = tf.reduce_sum(per_list * weights[:, :, None, None], axis=1)
    score_hand = marginal[:, 0, :MAX_SLOTS]
    score_list = marginal[:, 1, MAX_SLOTS:]
    ok = truth > 0
    hp = (1 - BACKGROUND) * score_hand + BACKGROUND * tf.gather(inputs.background, truth)
    lp = (1 - BACKGROUND) * score_list + BACKGROUND * tf.gather(inputs.background, left)
    hand_loss = -tf.reduce_sum(tf.math.log(tf.where(ok, hp, 1.0)), axis=1) / tf.reduce_sum(
        tf.cast(ok, tf.float32), axis=1
    )
    list_loss = -tf.reduce_mean(tf.math.log(lp), axis=1)
    shift = tf.reduce_sum(weights[:, :, None] * hand * tf.square(delta), axis=(1, 2))
    return tf.stack(
        [hand_loss + 0.45 * list_loss + 0.015 * shift, hand_loss, list_loss, shift], axis=1
    )


def opposite_frequencies(c, catalog, fold):
    by_key = {list_.tobytes(): i for i, list_ in enumerate(catalog.decks)}
    count = []
    for k in (0, 1):
        indices = [by_key[deck.tobytes()] for deck in c.decks_dense[fold == 1 - k]]
        count.append(np.bincount(indices, minlength=len(catalog.decks)))
    np.testing.assert_array_equal(count[0] + count[1], catalog.frequency)
    return np.stack(count)


class Batches:
    """Precompute training targets separately from proposals. No true list is appended."""

    def __init__(self, inputs):
        self.d = d = inputs
        c = d.c
        # Candidate selection, importance corrections and the optional popularity
        # feature must ALL use the other fold. The frozen encoder is shared.
        self.fold = training_folds(c)
        self.population = opposite_frequencies(c, d.catalog, self.fold)
        self.hands = d.truth(np.arange(len(c.points), dtype=np.int32))
        c.prepare()
        self.left = c.pools.cumsum(1, dtype=np.int16)
        del c.pools, c.answers

    def public(self, panel, indexes):
        frames = panel.frames[indexes]
        x = slice_panel(panel, indexes)
        if panel.split == 0:
            fold = self.fold[self.d.c.games_for_frame[frames]]
            count = self.population[fold[:, None], x['index']]
            if np.any(count <= 0):
                raise ValueError('A proposal was unavailable in its source fold')
            x['proposal_logfreq'] = np.log(count).astype(np.float32)
        x.update(
            z=self.d.public.context[frames],
            state=self.d.c.events[self.d.now[frames], :S].astype(np.int32),
        )
        return x

    def batch(self, panel, indexes, rng):
        x = self.public(panel, indexes)
        frames = panel.frames[indexes]
        c = self.d.c
        qty = self.left[frames]
        draw = rng.random((len(frames), DECK_DRAWS)) * qty[:, -1:]
        pos = (draw[:, :, None] >= qty[:, None, :]).sum(2)
        y = dict(
            names=self.hands[frames],
            unseen=c.decks_dense[c.games_for_frame[frames, None], pos, 0].astype(np.int32),
        )
        return tf.nest.map_structure(tf.constant, (x, y))


def run(args):
    configure(args.seed)
    start = time.monotonic()
    data = Inputs()
    train = get_panel(data, 0)
    validation = get_panel(data, 1)
    rows = Batches(data)
    tables = Shared(data)
    v = selected(data, validation, 14757)
    t = train.eligible
    if args.smoke:
        t, v = t[: args.batch * 20], v[:512]
    print('READY', len(t), len(v), round(time.monotonic() - start, 1), flush=True)
    net = ClosedRank()
    batch = args.batch
    seed = args.seed
    sample, labels = rows.batch(train, t[:batch], np.random.default_rng(seed))
    blind_loss(tables, net, sample, labels, False)
    opt = tf.keras.optimizers.Adam(args.lr, global_clipnorm=1.0)
    opt.build(net.trainable_weights)

    @tf.function(jit_compile=True)
    def step(x, y):
        with tf.GradientTape() as tape:
            metrics = tf.reduce_mean(blind_loss(tables, net, x, y, True), axis=0)
            objective = metrics[0]
        grad = tape.gradient(objective, net.trainable_weights)
        opt.apply_gradients(zip(grad, net.trainable_weights))
        return metrics

    @tf.function(jit_compile=True)
    def evaluate(x, y):
        return blind_loss(tables, net, x, y, False)

    def validate():
        results = []
        rng = np.random.default_rng(2813)
        for j in range(0, len(v), 256):
            sel = v[j : j + 256]
            x, y = rows.batch(validation, np.resize(sel, 256), rng)
            results.append(evaluate(x, y).numpy()[: len(sel)])
        return stats(np.concatenate(results))

    def stats(a):
        return dict(
            zip(
                ('objective', 'hand_nll', 'deck_nll', 'penalty'),
                np.mean(a, axis=0, dtype=np.float64).tolist(),
            )
        )

    options = dict(
        batch=batch,
        lr=args.lr,
        epochs=args.epochs,
        smoke=args.smoke,
        train=len(t),
        validation=len(v),
        proposals=train.info['limit'],
        folds=train.info['folds'],
        supported_panel='opposite match fold, including popularity feature',
        deck_samples=DECK_DRAWS,
    )
    trial = Trial(
        args.out, data, 'rank', net, seed, options, 'lowest closed-list validation hand NLL'
    )
    trial.rows.append(dict(epoch=0, validation=validate()))
    print('initial', trial.rows[-1], flush=True)
    rng = np.random.default_rng(seed)
    sampling = np.random.default_rng(seed + 19)
    for e in range(1, args.epochs + 1):
        if e == 4:
            opt.learning_rate.assign(args.lr / 2)
        order = rng.permutation(t)
        logs = []
        begin = time.monotonic()
        for i, j in enumerate(range(0, len(order), batch), 1):
            sel = order[j : j + batch]
            if len(sel) < batch:
                sel = np.concatenate([sel, order[: batch - len(sel)]])
            x, y = rows.batch(train, sel, sampling)
            value = step(x, y).numpy()
            if not np.isfinite(value).all():
                raise ValueError('Nonfinite rank loss')
            logs.append(value)
            if i in (1, 30) or i % 500 == 0:
                print(
                    'step',
                    e,
                    i,
                    'loss',
                    value,
                    'sec',
                    round(time.monotonic() - begin, 1),
                    flush=True,
                )
        current = validate()
        trial.epoch(net, e, current['hand_nll'], stats(logs), current)
    trial.finish(net, lambda _: validate()['hand_nll'])


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--batch', type=int, default=512)
    parser.add_argument('--epochs', type=int, default=5)
    parser.add_argument('--lr', type=float, default=0.0008)
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--smoke', action='store_true')
    run(parser.parse_args())
