"""Controlled full-corpus fitting of hidden-hand adjustments."""

import argparse
import time
from pathlib import Path

import numpy as np
import tensorflow as tf

from ..learner import marginal_stats
from ..network import log_masked
from ..schema import MAX_SLOTS
from ..train import configure
from .core import Inputs, Trial
from .hand import ARMS, HandDelta, features, objective
from .host import Host


def fit(data, device, args, arm):
    tf.keras.utils.set_random_seed(args.seed)
    rng = np.random.default_rng(args.seed)
    noise = np.random.default_rng(args.seed + 13)
    base, cards = data.model, data.cards
    net = HandDelta(data, arm)
    batch = args.batch
    train = data.eligible(0)
    val = data.eligible(1)
    if args.smoke:
        train, val = train[: batch * 24], val[: batch * 4]
    opt = tf.keras.optimizers.Adam(args.lr, global_clipnorm=1.0)

    def compute(raw):
        keys = base.list_embeddings(cards, raw['ids'], raw['count'])
        return features(
            base, cards, raw['z'], raw['ids'], raw['count'], raw['pool'], keys, raw['public']
        )

    x, y = device.batch(tf.constant(train[:batch]))
    net(compute(x)[0])
    opt.build(net.trainable_weights)

    @tf.function(jit_compile=not args.eager_graph)
    def update(raw, labels, u):
        obs, ft = compute(raw)
        with tf.GradientTape() as tape:
            loss, parts = objective(base, cards, net, obs, ft, labels, u)
        grad = tape.gradient(loss, net.trainable_weights)
        if any(t is None for t in grad):
            raise ValueError('Disconnected training objective')
        norm = tf.linalg.global_norm(grad)
        opt.apply_gradients(zip(grad, net.trainable_weights))
        return tf.concat([tf.stack([loss, norm]), parts], axis=0)

    @tf.function(jit_compile=not args.eager_graph)
    def predict(raw, labels):
        obs, _ = compute(raw)
        delta, aux = net(obs)
        p = tf.nn.softmax(log_masked(raw['pool']) + obs['old'] + delta)
        active = tf.range(MAX_SLOTS)[None, :] < labels['size'][:, None]
        true = tf.reduce_sum(
            tf.one_hot(labels['hand'], tf.shape(p)[1]) * tf.cast(active[:, :, None], tf.float32),
            axis=1,
        )
        metrics = marginal_stats(p, true)
        if arm == 'tactical':
            held = tf.reduce_sum(tf.gather(net.role, raw['ids']) * true[:, :, None], axis=1) > 0
            held_head, future_head = tf.split(aux, 2, axis=1)
            h = tf.reduce_mean(
                tf.square(tf.sigmoid(held_head[:, :4]) - tf.cast(held[:, :4], tf.float32)), axis=1
            )
            next_brier = tf.reduce_mean(
                tf.square(tf.sigmoid(future_head[:, :4]) - labels['future'][:, :4]), axis=1
            )
            metrics = tf.concat(
                [
                    metrics,
                    h[:, None],
                    (next_brier * labels['complete'])[:, None],
                    labels['complete'][:, None],
                ],
                axis=1,
            )
        return metrics

    def validate():
        pieces = []
        for start in range(0, len(val), batch):
            sub = val[start : start + batch]
            x, y = device.batch(tf.convert_to_tensor(np.resize(sub, batch)))
            pieces.append(predict(x, y).numpy()[: len(sub)])
        metrics = np.concatenate(pieces)
        if not np.isfinite(metrics).all():
            raise ValueError('Invalid hand predictions')
        means = metrics.mean(0, dtype=np.float64)
        result = dict(zip(['nll', 'sample', 'top', 'brier'], means[:4].tolist()))
        result['single_nll'] = float(metrics[data.c.points[val, 1] == 1, 0].mean())
        if arm == 'tactical':
            result['held_brier'] = float(means[4])
            result['future_brier'] = float(means[5] / max(means[6], 1e-6))
        return result

    options = dict(
        epochs=args.epochs,
        batch=batch,
        lr=args.lr,
        train_frames=len(train),
        val_frames=len(val),
        smoke=args.smoke,
        compiled=not args.eager_graph,
        schedule='multiply by 0.5 after epoch 4',
        scope='frozen epoch 7, full conditional hand reweighting',
        batching='host',
    )
    trial = Trial(
        args.out / arm,
        data,
        arm,
        net,
        args.seed,
        options,
        'lowest supplied-list validation first-card NLL after at least one update',
    )
    trial.rows.append(dict(epoch=0, validation=validate()))
    print('initial', trial.rows[-1], flush=True)
    for epoch in range(1, args.epochs + 1):
        start = time.monotonic()
        if epoch == 5:
            opt.learning_rate.assign(args.lr / 2)
        order = rng.permutation(train)
        rows = []
        for i, j in enumerate(range(0, len(order), batch), 1):
            sub = order[j : j + batch]
            # Same short tail rotates through the training population each epoch.
            if len(sub) != batch:
                sub = np.concatenate([sub, order[: batch - len(sub)]])
            x, y = device.batch(tf.convert_to_tensor(sub))
            u = noise.random((batch, MAX_SLOTS + 1), dtype=np.float32)
            values = update(x, y, tf.constant(u)).numpy()
            if not np.isfinite(values).all():
                raise FloatingPointError('Non-finite update')
            rows.append(values)
            if i == 1 or i % 300 == 0:
                print(
                    arm,
                    epoch,
                    'step',
                    i,
                    'loss',
                    np.round(values, 5),
                    'seconds',
                    round(time.monotonic() - start, 2),
                    flush=True,
                )
        training = dict(
            zip(
                ('objective', 'gradient', 'first', 'conditional', 'extra'),
                np.mean(rows, 0, dtype=np.float64).tolist(),
            )
        )
        report = validate()
        trial.epoch(net, epoch, report['nll'], training, report)
    trial.finish(net, lambda _: validate()['nll'])


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--arm', choices=ARMS, required=True)
    p.add_argument('--out', type=Path, required=True)
    p.add_argument('--seed', type=int, default=42)
    p.add_argument('--batch', type=int, default=1536)
    p.add_argument('--epochs', type=int, default=6)
    p.add_argument('--lr', type=float, default=0.001)
    p.add_argument('--smoke', action='store_true')
    p.add_argument('--eager-graph', action='store_true')
    args = p.parse_args()
    configure(args.seed)
    begin = time.monotonic()
    inputs = Inputs(verify=True)
    inputs.c.prepare()
    device = Host(inputs, args.arm)
    print(
        'READY',
        round(time.monotonic() - begin),
        tf.config.experimental.get_memory_info('GPU:0'),
        flush=True,
    )
    fit(inputs, device, args, args.arm)
