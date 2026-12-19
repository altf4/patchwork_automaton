"""Fit 3 bounded coefficients per evidence bucket on match-disjoint validation data."""

import argparse
from pathlib import Path

import numpy as np
import tensorflow as tf

from .data import Corpus
from .deck_data import PublicData
from .deck_eval import counts, one_per_match
from .deck_network import load_deck_net
from .deck_posterior import factors, first_probabilities, public_bins
from .deck_sampling import DeckGenerator
from .network import load_model
from .retrieval import Catalog
from .schema import MAX_UNIQUE, digest, save_json
from .train import configure


def calibrate(args):
    configure(42)
    c = Corpus(args.pack, verify=False)
    vf = c.receipt['vocab_sha256']
    public = PublicData(args.features, c)
    cat = Catalog.load(args.catalog, vf)
    encoder = load_model(args.encoder, c.traits, vf)
    if digest(args.encoder) != public.info['encoder_sha256']:
        raise ValueError('Different public encoder')
    gen = DeckGenerator(load_deck_net(args.model, c.traits, vf, digest(args.encoder)))
    keys = encoder.list_embeddings(
        encoder.cards(),
        tf.constant(cat.decks[:, :, 0], tf.int32),
        tf.constant(cat.decks[:, :, 1], tf.float32),
    ).numpy()
    frames = one_per_match(c, public, 1, args.matches)
    n = len(frames)
    if args.limit < 1:
        raise ValueError('Finite calibration budget required')
    rng = np.random.default_rng(761)
    prior = np.full((n, args.limit), -1.0e9, np.float32)
    features = np.zeros((n, args.limit, 3), np.float32)
    forecast = np.zeros((n, args.limit, MAX_UNIQUE), np.float32)
    labels = np.zeros((n, MAX_UNIQUE), np.float32)
    group = public_bins(np.count_nonzero(public.public[frames], axis=1))
    for start in range(0, n, 512):
        batch = frames[start : start + 512]
        z = public.context[batch]
        obs = public.public[batch]
        size = public.size[batch]
        fixed = counts(obs, cat.ncards)
        p = first_probabilities(gen, z, fixed, size)
        q = tf.math.l2_normalize(encoder.list_query(tf.constant(z)), axis=1, epsilon=1.0e-6).numpy()
        for j, f in enumerate(batch):
            row = start + j
            ix, log, weighted = cat.subset(
                int(size[j]), tuple(sorted(int(v) for v in obs[j] if v)), args.limit, rng
            )
            if not len(ix):
                continue
            old = 20.0 * (keys[ix] @ q[j])
            prior[row, : len(ix)] = log
            features[row, : len(ix)] = factors(cat.decks[ix], fixed[j], log, weighted, old, p[j])
            # Only the objective is evaluated on the registered residual multiset.
            truth = c.decks_dense[c.games_for_frame[f]]
            target = truth[:, 0]
            visible = fixed[j, target]
            left = size[j] - visible.sum()
            labels[row] = (truth[:, 1] - visible) / left
            forecast[row, : len(ix)] = (
                cat.copies[target[None, :], ix[:, None]].astype(np.int32) - visible
            ) / left
    active = labels.sum(1) > 0
    if (forecast < 0).any() or (labels < 0).any():
        raise ValueError('Broken copy accounting')

    def tensor(x):
        return tf.constant(x[active], tf.float32)

    bias, x, card, y = map(tensor, (prior, features, forecast, labels))
    partition = tf.one_hot(group[active], 5)
    weight = partition / tf.maximum(1.0, tf.reduce_sum(partition, axis=0, keepdims=True))
    initial = np.tile(np.array([0.5, 0.5, 0.5], np.float32), (5, 1))
    theta = tf.Variable(initial)
    opt = tf.keras.optimizers.Adam(learning_rate=0.08)
    opt.build([theta])

    @tf.function
    def loss(par):
        logits = bias + tf.reduce_sum(x * tf.matmul(partition, par)[:, None, :], axis=2)
        prob = tf.matmul(tf.nn.softmax(logits)[:, None, :], card)[:, 0, :]
        logloss = -tf.reduce_sum(
            y * tf.math.log(0.99 * prob + 0.01 / float(cat.ncards - 4)), axis=1
        )
        return tf.reduce_sum(logloss[:, None] * weight, axis=0)

    @tf.function
    def step():
        with tf.GradientTape() as tape:
            per = loss(theta)
            objective = tf.reduce_sum(per) + 0.0001 * tf.reduce_sum(tf.square(theta))
        grad = tape.gradient(objective, theta)
        opt.apply_gradients([(grad, theta)])
        theta.assign(tf.clip_by_value(theta, 0.0, 4.0))
        return per

    scores = {}
    for name, values in [('old', [0.0, 1.0, 0.0]), ('prior', [1.0, 0.0, 0.0])]:
        scores[name] = loss(tf.constant(np.tile(values, (5, 1)), tf.float32)).numpy().tolist()
    for _ in range(120):
        step()
    scores['combined'] = loss(theta).numpy().tolist()
    if not np.isfinite(theta.numpy()).all():
        raise FloatingPointError('Unstable calibration')
    info = dict(
        split=1,
        positions=int(n),
        eligible=int(active.sum()),
        support=np.bincount(group[active], minlength=5).tolist(),
        checkpoint=digest(args.model),
        catalog=digest(args.catalog),
        encoder=digest(args.encoder),
        limit=args.limit,
        factors=['exposure log likelihood', 'legacy score', '10 times deck affinity'],
        coefficients=theta.numpy().tolist(),
        nll=scores,
        source=digest(Path(__file__)),
    )
    if args.out.exists():
        raise FileExistsError(args.out)
    save_json(args.out, info)
    print(info, flush=True)


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    for field in ('pack', 'features', 'model', 'encoder', 'catalog', 'out'):
        p.add_argument('--' + field, type=Path, required=True)
    p.add_argument('--matches', type=int, default=0)
    p.add_argument('--limit', type=int, default=256)
    calibrate(p.parse_args())
