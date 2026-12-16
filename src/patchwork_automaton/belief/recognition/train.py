"""Fit the public deck reader on one match-disjoint split. The test set is never scored here."""

import argparse
from pathlib import Path
import time

import numpy as np
import tensorflow as tf

from ..schema import S, digest, save_json
from ..train import configure
from .cohort import boundaries, games, stratified
from .data import Dataset, files
from .model import DeckReader, load
from .public import BOARD
from .space import Space, unpack


class Batches:
    def __init__(self, d, space, train, val):
        self.seen = tf.constant(d.p.public[:, :BOARD])
        self.state = tf.constant(d.c.events[d.at, :S])
        self.ours = tf.constant(d.our)
        self.seq = tf.constant(d.seq)
        self.past = tf.constant(d.earlier)
        self.game = tf.constant(d.game)
        self.extra = tf.constant(
            np.stack([d.p.size, np.minimum(3, d.g[d.game, 3]), d.labels['queue'][d.game]], axis=1),
            tf.int32,
        )
        self.family = tf.constant(space.target(d))
        self.offset = tf.constant(space.offset)
        self.caps = tf.constant(space.caps)
        # Supervision is looked up separately only after computing the forecast.
        rows = np.concatenate([train, val])
        self.width = 256
        all_y = np.full((len(d.g), self.width), -1, np.int16)
        if space.width > 32767:
            raise ValueError('Need wider target indices')
        for start in range(0, len(rows), 4096):
            ids = rows[start : start + 4096]
            all_y[ids] = space.index(unpack(d.c.decks_dense[ids], self.width))
        self.deck = tf.constant(all_y)

    def inputs(self, f, training):
        game = tf.gather(self.game, f)
        earlier = tf.cast(tf.gather(self.past, game), tf.int32)
        extra = tf.gather(self.extra, f)
        if training:
            # Train both with and without optional event and game-one information.
            earlier *= tf.cast(tf.random.uniform([tf.shape(f)[0], 1, 1]) >= 0.35, tf.int32)
            queue = extra[:, 2:] * tf.cast(tf.random.uniform([tf.shape(f)[0], 1]) >= 0.30, tf.int32)
            extra = tf.concat([extra[:, :2], queue], axis=1)
        return dict(
            seen=tf.cast(tf.gather(self.seen, f), tf.int32),
            ours=tf.cast(tf.gather(self.ours, f), tf.int32),
            seq=tf.cast(tf.gather(self.seq, f), tf.int32),
            state=tf.cast(tf.gather(self.state, f), tf.int32),
            extra=extra,
            first=earlier[:, 0],
            friends=earlier[:, 1],
        )

    def target(self, f, x):
        g = tf.gather(self.game, f)
        ids = x['seen']
        # Distinct anonymous thresholds for duplicate counts in a sorted public bag.
        k = tf.ones_like(ids)
        for i in (1, 2, 4, 8, 16, 32):
            earlier = tf.pad(ids[:, :-i], [[0, 0], [i, 0]], constant_values=-1)
            k += tf.where(earlier == ids, tf.pad(k[:, :-i], [[0, 0], [i, 0]]), 0)
        known = tf.where(
            (ids >= 4) & (k <= tf.gather(self.caps, ids)), tf.gather(self.offset, ids) + k - 1, -1
        )
        return (
            tf.cast(tf.gather(self.deck, g), tf.int32),
            tf.gather(self.family, g),
            x['extra'][:, 0] - tf.reduce_sum(tf.cast((ids >= 4) & (known < 0), tf.int32), axis=1),
            known,
        )


def gather(values, indices):
    return tf.where(indices >= 0, tf.gather(values, tf.maximum(indices, 0), batch_dims=1), 0.0)


def loss(prediction, truth):
    logit, cls = prediction
    deck, labels, size, known = truth
    available = tf.cast(
        tf.maximum(1, size - tf.reduce_sum(tf.cast(known >= 0, tf.int32), 1)), tf.float32
    )
    # Independent logistic terms for "at least k". Omit copies already confirmed in public.
    c = tf.reduce_sum(tf.nn.softplus(logit), 1) - tf.reduce_sum(gather(logit, deck), 1)
    c -= tf.reduce_sum(tf.where(known >= 0, tf.nn.softplus(-gather(logit, known)), 0.0), 1)
    c /= available
    family = tf.nn.sparse_softmax_cross_entropy_with_logits(
        labels=tf.maximum(labels, 0), logits=cls
    )
    family = tf.where(labels >= 0, family, 0.0)
    q = tf.sigmoid(logit)
    brier = (
        tf.cast(size, tf.float32) + tf.reduce_sum(q * q, 1) - 2 * tf.reduce_sum(gather(q, deck), 1)
    )
    brier -= tf.reduce_sum(tf.where(known >= 0, tf.square(1.0 - gather(q, known)), 0.0), 1)
    brier /= available
    hit = tf.cast(tf.argmax(cls, 1, output_type=tf.int32) == labels, tf.float32)
    objective = c + 0.28 * family + 0.65 * brier
    return tf.reduce_mean(tf.stack([objective, c, brier, family, hit], axis=1), axis=0)


def fit(args):
    configure(42)
    start = time.monotonic()
    d = Dataset(verify=not args.smoke)
    tr = games(d, 0, args.era)
    va = games(d, 1, args.era)
    batches = boundaries(d, va)
    if args.smoke:
        tr = tr[:4096]
        batches = batches[:3072]
    folder = args.out
    folder.mkdir(parents=True, exist_ok=False)
    space = Space.learn(d, tr, cards_only=args.cards_only)
    vocab = d.info['vocab']
    space.save(folder, vocab)
    net = DeckReader(space, d.c.traits).build_net()
    data = Batches(d, space, tr, va)
    optim = tf.keras.optimizers.Adam(learning_rate=args.lr, global_clipnorm=1.0)
    options = dict(
        batch=args.batch,
        epochs=args.epochs,
        era=args.era,
        seed=42,
        lr=args.lr,
        cap=args.cap,
        smoke=args.smoke,
        selection='min validation count Brier + 0.02 * family cross entropy',
    )
    if args.cards_only:
        options.update(cards_only=True, selection='min validation count Brier')
    protocol = dict(
        inputs=d.hash,
        vocab=vocab,
        training_games=len(tr),
        validation_games=len(va),
        validation_positions=len(batches),
        copy_thresholds=space.width,
        families=len(space.labels),
        params=int(net.count_params()),
        sources=files(),
        options=options,
        device=tf.config.experimental.get_device_details(
            tf.config.list_physical_devices('GPU')[0]
        ).get('device_name'),
        tf=tf.__version__,
        numpy=np.__version__,
    )
    save_json(folder / 'protocol.json', protocol)
    print(
        'START',
        len(tr),
        len(batches),
        space.width,
        len(space.labels),
        net.count_params(),
        flush=True,
    )

    @tf.function(reduce_retracing=True)
    def update(f):
        x = data.inputs(f, True)
        with tf.GradientTape() as tape:
            prediction = net(x, training=True)
            metrics = loss(prediction, data.target(f, x))
            objective = metrics[0]
        grads = tape.gradient(objective, net.trainable_weights)
        optim.apply_gradients(zip(grads, net.trainable_weights))
        return metrics

    @tf.function(reduce_retracing=True)
    def evaluate(f):
        x = data.inputs(f, False)
        return loss(net(x, training=False), data.target(f, x))

    def run(frames, func):
        sums = np.zeros(5)
        for i in range(0, len(frames), args.batch):
            f = frames[i : i + args.batch]
            sums += func(tf.constant(f, tf.int32)).numpy() * len(f)
        return dict(
            zip(
                ('loss', 'copy_ce', 'count_brier', 'family_ce', 'family_hit'),
                (sums / len(frames)).tolist(),
            )
        )

    def validate():
        a = run(batches, evaluate)
        return a, a['count_brier'] + 0.02 * a['family_ce']

    rows = []
    rng = np.random.default_rng(42)
    best = float('inf')
    optimal = 0
    for epoch in range(1, args.epochs + 1):
        if epoch == max(4, int(args.epochs * 0.68)) or epoch == max(5, int(args.epochs * 0.88)):
            optim.learning_rate.assign(optim.learning_rate / 3)
        f = stratified(d.c, tr, args.cap, rng)
        stats = run(f, update)
        valid, score = validate()
        if not np.isfinite(score):
            raise FloatingPointError('Non-finite validation')
        row = dict(
            epoch=epoch,
            seconds=time.monotonic() - start,
            positions=len(f),
            lr=float(optim.learning_rate.numpy()),
            train=stats,
            validation=valid,
            score=score,
        )
        rows.append(row)
        save_json(folder / 'epochs.json', rows)
        if score < best:
            best, optimal = score, epoch
            path = folder / 'best.npz'
            with (folder / 'weights.part').open('wb') as f:
                np.savez(f, *net.get_weights())
            (folder / 'weights.part').replace(path)
            save_json(
                folder / 'best.json',
                dict(
                    epoch=epoch,
                    inputs=d.hash,
                    weights=digest(path),
                    space=digest(folder / 'space.json'),
                    vocab=vocab,
                    options=options,
                ),
            )
        print(
            'EPOCH',
            epoch,
            's',
            round(row['seconds'], 1),
            'loss',
            round(stats['loss'], 5),
            'val',
            round(score, 6),
            'counts',
            round(valid['count_brier'], 5),
            'family',
            round(valid['family_hit'], 5),
            'selected',
            optimal,
            flush=True,
        )
        if epoch - optimal >= 5:
            break
    _, copy, meta = load(folder, d.c.traits, vocab)
    net.set_weights(copy.get_weights())
    reload, check = validate()
    np.testing.assert_allclose(check, best, atol=1e-7, rtol=1e-6)
    save_json(
        folder / 'result.json',
        dict(
            validation=best,
            reloaded=check,
            epoch=optimal,
            weights=meta['weights'],
            seconds=time.monotonic() - start,
            peak_bytes=tf.config.experimental.get_memory_info('GPU:0')['peak'],
        ),
    )
    print('CHECKED', optimal, best, flush=True)


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--out', type=Path, required=True)
    p.add_argument('--batch', type=int, default=1536)
    p.add_argument('--epochs', type=int, default=16)
    p.add_argument('--lr', type=float, default=0.002)
    p.add_argument('--cap', type=int, default=6)
    p.add_argument('--era', choices=['all', 'before'], default='all')
    p.add_argument('--smoke', action='store_true')
    p.add_argument(
        '--cards-only',
        action='store_true',
        help='Entirely remove auxiliary family labels, loss and checkpoint criterion',
    )
    fit(p.parse_args())
