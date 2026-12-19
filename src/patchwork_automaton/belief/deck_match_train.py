"""Train sideboarding on game-one to later-game pairs, grouped by recording."""

import argparse
import time
from collections import Counter
from pathlib import Path

import numpy as np
import tensorflow as tf

from .data import Corpus
from .deck_data import PublicData, sideboards
from .deck_match import FirstGame, FORMAT, MAX_ITEMS, SwapNet
from .schema import digest, save_json
from .train import configure


def paired_games(c, split):
    """A capture contains just one recording seat. Never join seats by match ID."""
    rows = c.splits[split]
    first = {int(c.games[g, 0]): int(g) for g in rows if c.games[g, 3] == 1}
    return np.asarray(
        [
            (first[int(c.games[g, 0])], int(g))
            for g in rows
            if c.games[g, 3] > 1 and int(c.games[g, 0]) in first
        ],
        np.int32,
    )


def previous(c, public, g):
    """All supported PUBLIC boards of the finished first game, nothing from the next."""
    frames = range(c.foffset[g], c.foffset[g] + c.games[g, 5])
    if c.games[g, 3] != 1 or not len(frames):
        raise ValueError('Expected a preceding first game')
    if not np.all(public.size[frames] == public.size[frames[0]]):
        raise ValueError('Inconsistent game-one size')
    boards = (c.objects[c.ooffset[f] : c.ooffset[f] + c.points[f, 2]] for f in frames)
    obs = FirstGame.from_boards(public.size[frames[0]], boards)
    obs.validate(len(c.names))
    return obs


def registration(row, extras):
    main = Counter({int(card): int(n) for card, n in row if n})
    side = Counter(int(card) for card in extras if card)
    return main, side


def prepare(c, public, side, valid, split):
    if split not in (0, 1):
        raise ValueError('Training or validation games only')
    pairs = paired_games(c, split)
    first, order = np.unique(pairs[:, 0], return_inverse=True)
    inputs = np.zeros((len(first), MAX_ITEMS, 3), np.int32)
    observations = []
    for i, g in enumerate(first):
        obs = previous(c, public, g)
        observations.append(obs.tokens())
        main, extra = registration(c.decks_dense[g], side[g])
        if not valid[g] or sum(main.values()) != obs.size or Counter(obs.opponent) - main:
            raise ValueError('Invalid first-game record')
        rows = [(card, main[card], extra[card]) for card in sorted(main + extra)]
        inputs[i, : len(rows)] = rows
    targets = np.zeros((len(pairs), MAX_ITEMS), np.int32)
    for i, (_, g) in enumerate(pairs):
        main, extra = registration(c.decks_dense[g], side[g])
        items = inputs[order[i]]
        if not valid[g] or main + extra != Counter({card: m + e for card, m, e in items if card}):
            raise ValueError('Changed registration across games')
        targets[i] = [extra[card] for card in items[:, 0]]
    return inputs, (inputs[order], np.stack(observations)[order], targets)


def train(args):
    configure(args.seed)
    started = time.monotonic()
    rng = np.random.default_rng(args.seed)
    out = args.out
    out.mkdir(parents=True, exist_ok=False)
    c = Corpus(args.pack, verify=False)
    public = PublicData(args.features, c, verify=False)
    side, valid = sideboards(args.side, c)
    vocab = c.receipt['vocab_sha256']
    first, train_rows = prepare(c, public, side, valid, 0)
    _, val_rows = prepare(c, public, side, valid, 1)
    items, freq = np.unique(first, axis=0, return_counts=True)
    path = out / 'pairs.npz'
    np.savez_compressed(path, items=items.astype(np.int16), frequency=freq)
    save_json(
        path.with_suffix('.json'),
        dict(
            format=FORMAT,
            vocab_sha256=vocab,
            sha256=digest(path),
            split=0,
            recordings=len(first),
            unique=len(items),
        ),
    )
    net = SwapNet(c.traits).build_for_use()
    opt = tf.keras.optimizers.Adam(args.lr)
    protocol = dict(
        seed=args.seed,
        batch=args.batch,
        epochs=args.epochs,
        lr=args.lr,
        training=len(train_rows[0]),
        validation=len(val_rows[0]),
        unique=len(items),
        recordings=len(first),
        params=net.count_params(),
        pack=digest(args.pack / 'packed.json'),
        side=digest(args.side),
        features=digest(args.features / 'features.json'),
        source={p.name: digest(p) for p in Path(__file__).parent.glob('deck_match*.py')},
        selection='validation mean per-registration cross entropy per identity',
    )
    print(protocol, flush=True)
    save_json(out / 'protocol.json', protocol)

    def metric(net, deck, obs, truth, training=False):
        logits = net((deck, obs), training=training)
        loss = tf.nn.sparse_softmax_cross_entropy_with_logits(labels=truth, logits=logits)
        weight = tf.cast(deck[:, :, 0] != 0, tf.float32)
        return tf.reduce_sum(loss * weight, axis=1) / tf.reduce_sum(weight, axis=1)

    @tf.function(reduce_retracing=True)
    def step(deck, obs, truth):
        with tf.GradientTape() as tape:
            loss = tf.reduce_mean(metric(net, deck, obs, truth, True))
        grad = tape.gradient(loss, net.trainable_weights)
        opt.apply_gradients(zip(grad, net.trainable_weights))
        return loss

    @tf.function(reduce_retracing=True)
    def val(deck, obs, truth):
        return metric(net, deck, obs, truth)

    def score(fn):
        return float(
            np.concatenate(
                [
                    fn(*(v[i : i + args.batch] for v in val_rows)).numpy()
                    for i in range(0, len(val_rows[0]), args.batch)
                ]
            ).mean()
        )

    start = score(val)
    best, epoch, log = np.inf, None, []
    for e in range(1, args.epochs + 1):
        order = rng.permutation(len(train_rows[0]))
        total = 0.0
        for j in range(0, len(order), args.batch):
            rows = order[j : j + args.batch]
            deck, obs, truth = (v[rows] for v in train_rows)
            # Blank the earlier matchup evidence for some games, as at inference
            # with an uninformative first game.
            obs[rng.random(len(rows)) < 0.1] = 0
            total += float(step(deck, obs, truth)) * len(rows)
        loss = score(val)
        if not np.isfinite(loss):
            raise FloatingPointError('Non-finite validation loss')
        if loss < best:
            best, epoch = loss, e
            net.export(out / 'best.npz', vocab, e)
        log.append(
            dict(
                epoch=e,
                train=total / len(order),
                validation=loss,
                seconds=time.monotonic() - started,
            )
        )
        save_json(out / 'epochs.json', dict(initial=start, epochs=log))
        print(log[-1], flush=True)
    restored = SwapNet.load(out / 'best.npz', c.traits, vocab)
    np.testing.assert_allclose(score(lambda *a: metric(restored, *a)), best, atol=1e-5)
    result = dict(
        selected=epoch,
        validation=best,
        checkpoint=digest(out / 'best.npz'),
        initial=start,
        seconds=time.monotonic() - started,
    )
    save_json(out / 'result.json', result)
    print(result, flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('pack', 'features', 'side', 'out'):
        parser.add_argument('--' + name, type=Path, required=True)
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--lr', type=float, default=0.001)
    parser.add_argument('--epochs', type=int, default=14)
    parser.add_argument('--batch', type=int, default=256)
    train(parser.parse_args())
