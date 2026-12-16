"""Train all hand-side mechanisms end to end under the original full-game protocol."""

import argparse
from pathlib import Path
import time
from itertools import islice

import numpy as np
import tensorflow as tf

from ..learner import DeviceData, SPEC, marginal_stats
from ..network import Belief
from ..schema import HAND, S
from ..train import configure
from .core import Trial, Inputs
from .host import HORIZON
from .joint import Joint
from .memory import BoundaryIndex, WINDOW


class Device(DeviceData):
    def __init__(self, d):
        super().__init__(d.c)
        self.initialize()
        b = BoundaryIndex(d)
        self.clock = tf.constant(b.where)
        self.start = tf.constant(b.before)
        self.last = tf.constant(b.last)
        self.now = tf.constant(d.now)
        self.role = tf.constant(d.role)

    def windows(self, b):
        games = tf.gather(b['g'], b['gi'])
        current = tf.gather(self.now, b['f'])
        off = tf.range(WINDOW - 1, -1, -1)[None, :]

        def window(when, first, sparse):
            pos = when[:, None] - off
            prior = tf.maximum(pos, first[:, None])
            take = tf.gather(self.clock, prior) if sparse else prior
            return dict(
                events=tf.cast(tf.gather(self.events, take), tf.int32), valid=pos >= first[:, None]
            )

        public = dict(
            state=tf.cast(tf.gather(self.events, current)[:, :S], tf.int32),
            attention=window(current, tf.gather(self.eoffset, games), False),
            slots=window(tf.gather(self.last, b['f']), tf.gather(self.start, games), True),
        )
        return public

    def future(self, b, slots):
        games = tf.gather(b['g'], b['gi'])
        end = tf.gather(self.eoffset, games) + tf.gather(self.lengths, games) - 1
        current = tf.gather(self.now, b['f'])
        j = tf.minimum(current[:, None] + tf.range(1, HORIZON + 1)[None, :], end[:, None])
        shown = tf.cast(tf.gather(tf.gather(self.events, j), [S, S + 2], axis=2), tf.int32)
        return dict(
            slots=slots,
            complete=tf.cast(current + HORIZON <= end, tf.float32),
            future=tf.reduce_max(tf.gather(self.role, shown), axis=(1, 2)),
        )


def run(args):
    configure(args.seed)
    d = Inputs()
    d.c.prepare()
    device = Device(d)
    tf.keras.utils.set_random_seed(args.seed)
    rng = np.random.default_rng(args.seed)
    model = Joint(d)
    first = next(d.c.batches(0, args.batch))
    x, pool, _ = device.select(first)
    inputs = (x, pool, device.windows(first))
    initial = model(inputs)
    # The hand adjustment starts at zero. Its initial predictions must exactly
    # reproduce the concurrently initialized public base model.
    tf.debugging.assert_equal(initial['delta'], tf.zeros_like(pool))
    if not isinstance(model.base, Belief):
        raise TypeError('Expected original architecture')
    opt = tf.keras.optimizers.Adam(args.lr)
    opt.build(model.trainable_variables)

    @tf.function(input_signature=[SPEC])
    def step(b):
        x, pool, answer = device.select(b)
        public = device.windows(b)
        labels = device.future(b, answer)
        with tf.GradientTape() as tape:
            loss, components = model.objective((x, pool, public), labels)
        grad = tape.gradient(loss, model.trainable_variables)
        disconnected = [v.path for g, v in zip(grad, model.trainable_variables) if g is None]
        if disconnected:
            raise ValueError(disconnected)
        clipped, norm = tf.clip_by_global_norm(grad, 1.0)
        tf.debugging.assert_all_finite(norm, 'Gradient norm')
        opt.apply_gradients(zip(clipped, model.trainable_variables))
        return tf.concat([tf.stack([loss, norm]), components], axis=0)

    @tf.function(input_signature=[SPEC])
    def predict(b):
        x, pool, answer = device.select(b)
        pred = model((x, pool, device.windows(b)))
        active = tf.cast(answer[:, :, 1] == HAND, tf.float32)
        actual = tf.reduce_sum(
            tf.one_hot(answer[:, :, 0], tf.shape(pool)[1]) * active[:, :, None], axis=1
        )
        return marginal_stats(tf.nn.softmax(pred['logits']), actual)

    def validation():
        items = []
        for b in islice(d.c.batches(1, args.batch), 4 if args.smoke else None):
            sizes = d.c.points[b['f'], 1]
            values = predict(b).numpy()
            items.append(np.column_stack([values, sizes]))
        rows = np.concatenate(items)
        if not np.isfinite(rows).all():
            raise ValueError('Validation failed')
        full = rows[rows[:, 4] > 0, :4]
        report = dict(zip(('nll', 'sample', 'top', 'brier'), full.mean(0, dtype=float).tolist()))
        report['frames'] = len(full)
        single = rows[rows[:, 4] == 1, 0]
        if len(single):
            report['single_nll'] = float(single.mean())
        return report

    options = dict(
        batch=args.batch,
        epochs=args.epochs,
        lr=args.lr,
        patience=3,
        smoke=args.smoke,
        original_params=model.base.count_params(),
        games=len(d.c.splits[0]),
        data='full games',
        initialization='fresh, no pretrained features',
        loss=[1, 0.65, 0.24, 0.2, 0.5],
    )
    trial = Trial(
        args.out,
        d,
        'joint',
        model,
        args.seed,
        options,
        'lowest supplied-list validation first-card NLL',
    )
    plateau = 0
    for epoch in range(1, args.epochs + 1):
        start = time.monotonic()
        values, weights = [], []
        for j, b in enumerate(
            islice(d.c.batches(0, args.batch, rng), 8 if args.smoke else None), 1
        ):
            val = step(b).numpy()
            if not np.isfinite(val).all():
                raise FloatingPointError('Invalid objective')
            values.append(val)
            weights.append(len(b['g']))
            if j in (1, 20, 80) or j % 200 == 0:
                print(
                    'joint',
                    epoch,
                    j,
                    'loss',
                    np.round(val, 4),
                    'seconds',
                    round(time.monotonic() - start, 2),
                    flush=True,
                )
        if not args.smoke and sum(weights) != len(d.c.splits[0]):
            raise ValueError('Missing training games')
        metrics = np.average(values, axis=0, weights=weights)
        train = dict(
            zip(
                ('loss', 'grad', 'conditional', 'first', 'retrieval', 'difficult', 'tactical'),
                metrics.tolist(),
            )
        )
        train['lr'] = float(opt.learning_rate.numpy())
        train['steps'] = len(values)
        val = validation()
        plateau = 0 if val['nll'] < trial.best else plateau + 1
        trial.epoch(model, epoch, val['nll'], train, val)
        if plateau >= 3:
            break
        if plateau == 1 or epoch in (6, 9):
            opt.learning_rate.assign(opt.learning_rate * 0.5)
    trial.finish(model, lambda _: validation()['nll'])


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--out', type=Path, required=True)
    p.add_argument('--batch', type=int, default=192)
    p.add_argument('--epochs', type=int, default=10)
    p.add_argument('--lr', type=float, default=0.001)
    p.add_argument('--seed', type=int, default=42)
    p.add_argument('--smoke', action='store_true')
    run(p.parse_args())
