"""Learn which copies a player spends between two public boundaries.

The recording seat's actual hand teaches the behavior model at training
time. Hidden-list inference supplies a particle's own hypothetical hand.
"""

import argparse
from pathlib import Path
import time

import numpy as np
import tensorflow as tf

from ..schema import SCALE, S
from ..train import configure
from . import transitions
from .core import Inputs, Trial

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


def targets(hand, spent):
    """Fraction spent for exchangeable copies. Incompatible rows are flagged."""
    shown = (hand[:, :, None] == spent[:, None, :]) & (spent[:, None, :] > 0)
    d = (hand[:, :, None] == hand[:, None, :]).sum(2)
    n = shown.sum(2)
    valid = (shown.any(1) | (spent == 0)).all(1) & (n <= d).all(1)
    return (n / d).astype(np.float32), valid


def metrics(logits, labels, ids):
    """Per-hand mean copy scores. The squared loss integrates over identical copies."""
    available = tf.cast(ids > 0, tf.float32)
    weight = available / tf.reduce_sum(available, axis=1, keepdims=True)
    nll = tf.nn.sigmoid_cross_entropy_with_logits(labels=labels, logits=logits)
    pred = tf.nn.sigmoid(logits)
    brier = pred**2 + labels * (1.0 - 2.0 * pred)
    q_none = tf.exp(tf.reduce_sum(available * tf.math.log_sigmoid(-logits), axis=1))
    none = tf.cast(tf.reduce_sum(labels, axis=1) == 0, tf.float32)
    parts = [tf.reduce_sum(item * weight, axis=1) for item in (nll, brier, pred, labels)]
    parts.append(tf.square(q_none - none))
    return tf.stack(parts, axis=1)


def group_index(state, types, cost, hand):
    phase = (state[:, 1:2] == 3).astype(np.int32)
    active = state[:, 2:3].astype(np.int32)
    return (((phase * 2 + active) * 6 + types[hand]) * 9 + np.minimum(cost[hand], 8)) * 2 + (
        state[:, 11:12] >= cost[hand]
    )


class Training:
    def __init__(self, data, links):
        self.data = data
        self.mode, self.spent = links
        self.hand = data.truth(np.arange(len(data.c.points), dtype=np.int32))
        self.group = None
        self.dropped = {}

    def split(self, k):
        frames = np.flatnonzero((self.mode == transitions.ACT) & (self.data.split == k))
        checks = []
        for i in range(0, len(frames), 8192):
            j = frames[i : i + 8192]
            checks.append(targets(self.hand[j - 1], self.spent[j])[1])
        keep = np.concatenate(checks)
        self.dropped[str(k)] = int((~keep).sum())
        return frames[keep]

    def batch(self, end):
        d = self.data
        f = end - 1
        x = dict(
            hand=self.hand[f],
            z=d.public.context[f],
            state=d.c.events[d.now[f], :S].astype(np.int32),
        )
        y, good = targets(x['hand'], self.spent[end])
        if not good.all():
            raise ValueError('Invalid privileged supervision')
        return x, y

    def bins(self, x):
        return group_index(x['state'], self.data.kind, self.data.cost, x['hand'])

    def fit_reference(self, training):
        # Smoothed training frequency by phase, active player, card type, cost and open lands.
        seen = np.zeros(512)
        used = np.zeros_like(seen)
        for i in range(0, len(training), 8192):
            x, y = self.batch(training[i : i + 8192])
            index = self.bins(x)
            ok = x['hand'] > 0
            seen += np.bincount(index[ok], minlength=len(seen))
            used += np.bincount(index[ok], weights=y[ok], minlength=len(seen))
        self.group = np.log((used + 1) / (seen - used + 1)).astype(np.float32)


def summarize(rows):
    means = np.mean(np.concatenate(rows), axis=0, dtype=np.float64)
    return dict(
        zip(('nll', 'brier', 'pred_spent', 'observed_spent', 'no_spend_brier'), means.tolist())
    )


def run(args):
    configure(args.seed)
    d = Inputs()
    folder = args.links
    started = time.monotonic()
    links = transitions.load(d, folder) if folder.exists() else transitions.prepare(d, folder)
    source = Training(d, links)
    train, validation = source.split(0), source.split(1)
    if args.smoke:
        train, validation = train[: args.batch * 10], validation[: args.batch * 2]
    source.fit_reference(train)
    print(
        'prepared',
        len(train),
        len(validation),
        'incompatible',
        source.dropped,
        round(time.monotonic() - started, 2),
        flush=True,
    )
    model = Behavior(d)
    model(source.batch(train[:8])[0])
    opt = tf.keras.optimizers.Adam(args.lr, global_clipnorm=1.0)
    opt.build(model.trainable_weights)

    @tf.function(jit_compile=True)
    def step(x, y):
        with tf.GradientTape() as tape:
            logit = model(x, training=True)
            report = metrics(logit, y, x['hand'])
            loss = tf.reduce_mean(report[:, 0])
        grad = tape.gradient(loss, model.trainable_weights)
        opt.apply_gradients(zip(grad, model.trainable_weights))
        return tf.reduce_mean(report, axis=0)

    @tf.function(jit_compile=True)
    def score(x, y, ref):
        return metrics(model(x), y, x['hand']), metrics(ref, y, x['hand'])

    def validate():
        chunks = []
        ref = []
        for start in range(0, len(validation), args.batch):
            rows = validation[start : start + args.batch]
            x, y = source.batch(np.resize(rows, args.batch))
            a, b = score(x, y, source.group[source.bins(x)])
            chunks.append(a.numpy()[: len(rows)])
            ref.append(b.numpy()[: len(rows)])
        return summarize(chunks), summarize(ref)

    options = dict(
        lr=args.lr,
        batch=args.batch,
        epochs=args.epochs,
        train=len(train),
        validation=len(validation),
        dropped=source.dropped,
        smoke=args.smoke,
    )
    trial = Trial(
        args.out,
        d,
        'opponent',
        model,
        args.seed,
        options,
        'lowest validation held-copy spend binary cross-entropy',
    )
    np.save(args.out / 'reference.npy', source.group)
    rng = np.random.default_rng(args.seed)
    for epoch in range(1, args.epochs + 1):
        if epoch == 5:
            opt.learning_rate.assign(args.lr / 2)
        order = rng.permutation(train)
        training = []
        for i, start in enumerate(range(0, len(train), args.batch), 1):
            rows = order[start : start + args.batch]
            if len(rows) < args.batch:
                rows = np.concatenate([rows, order[: args.batch - len(rows)]])
            pred = step(*source.batch(rows)).numpy()
            if not np.isfinite(pred).all():
                raise ValueError('Invalid behavior loss')
            training.append(pred[None])
            if i == 1 or i % 300 == 0:
                print('step', epoch, i, pred, round(time.monotonic() - started, 1), flush=True)
        report, ref = validate()
        trial.epoch(
            model, epoch, report['nll'], summarize(training), dict(learned=report, reference=ref)
        )
    trial.finish(model, lambda _: validate()[0]['nll'])


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--out', type=Path, required=True)
    p.add_argument('--links', type=Path, default=Path('links'))
    p.add_argument('--epochs', type=int, default=7)
    p.add_argument('--seed', type=int, default=42)
    p.add_argument('--batch', type=int, default=2048)
    p.add_argument('--lr', type=float, default=0.001)
    p.add_argument('--smoke', action='store_true')
    run(p.parse_args())
