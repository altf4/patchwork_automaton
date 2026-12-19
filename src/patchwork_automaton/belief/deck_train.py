"""Train deck completion on the fixed belief partition and select on unseen main copies."""

import argparse
import time
from pathlib import Path

import numpy as np
import tensorflow as tf

from .data import Corpus
from .deck_data import PublicData, sideboards
from .deck_network import DeckNet, bags, load_deck_net, section_limits
from .schema import digest, save_json
from .train import configure


def random_prefix(ids, counts, u, cut):
    """A size-biased random permutation, stopped before a complete section.

    u and cut are uniform variates. A fifth of prefixes are forced empty.
    Partial identities (known copies) have already been removed from counts.
    """
    score = tf.where(
        counts > 0,
        -tf.math.log(tf.maximum(u, 1.0e-12)) / tf.cast(tf.maximum(counts, 1), tf.float32),
        1.0e9,
    )
    order = tf.argsort(score, axis=1)
    n = tf.reduce_sum(tf.cast(counts > 0, tf.int32), axis=1)
    take = tf.cast(tf.cast(n, tf.float32) * tf.maximum(0.0, (cut - 0.2) / 0.8), tf.int32)
    take = tf.minimum(take, tf.maximum(n - 1, 0))
    card = tf.gather(ids, order, batch_dims=1)
    qty = tf.gather(counts, order, batch_dims=1)
    prefix = tf.where(tf.range(tf.shape(ids)[1])[None, :] < take[:, None], qty, 0)
    return card, prefix, tf.gather(card, take, batch_dims=1), tf.gather(qty, take, batch_dims=1)


class Examples:
    def __init__(self, c, public, side, valid):
        self.n = len(c.names)
        self.context = tf.constant(public.context)
        self.public = tf.constant(public.public, tf.int32)
        self.size = tf.constant(public.size, tf.int32)
        self.games = tf.constant(c.games_for_frame, tf.int32)
        self.registered = tf.constant(c.decks_dense, tf.int32)
        self.side = tf.constant(side, tf.int32)
        self.valid = tf.constant(valid)
        size = c.decks_dense[:, :, 1].sum(1)
        if not np.array_equal(size[c.games_for_frame], public.size):
            raise ValueError('Public size disagrees with registration')

    def public_rows(self, f):
        ids = tf.gather(self.public, f)
        return tf.gather(self.context, f), bags(ids, tf.ones_like(ids), self.n)

    def answers(self, f):
        g = tf.gather(self.games, f)
        deck = tf.gather(self.registered, g)
        extra = tf.gather(self.side, g)
        main = bags(deck[:, :, 0], deck[:, :, 1], self.n)
        side = bags(extra, tf.ones_like(extra), self.n)
        return main, side, tf.gather(self.valid, g), deck[:, :, 0], extra

    def train_batch(self, f, seed):
        z, exposed = self.public_rows(f)
        main, extra, valid, ids, side = self.answers(f)
        random = tf.random.stateless_uniform([tf.shape(f)[0], ids.shape[1] + 2], seed)
        is_side = (random[:, 0] < 0.26) & valid
        base = tf.where(is_side[:, None], main, exposed)
        target = tf.where(is_side[:, None], extra, main - exposed)
        # Sideboard registration is a sorted array of individual copies.
        unique = tf.where(side != tf.pad(side[:, :-1], [[0, 0], [1, 0]]), side, 0)
        col = tf.where(
            is_side[:, None], tf.pad(unique, [[0, 0], [0, ids.shape[1] - side.shape[1]]]), ids
        )
        counts = tf.gather(target, col, batch_dims=1)
        cards, taken, choice, amount = random_prefix(col, counts, random[:, 2:], random[:, 1])
        prefix = bags(cards, taken, self.n)
        remainder = target - prefix
        left = tf.reduce_sum(remainder, axis=1)
        x = (z, base, prefix, left, tf.cast(is_side, tf.int32), choice)
        return x, remainder, amount, tf.reduce_sum(extra, axis=1)


def steps(data, model, optimizer, compiled=False):
    @tf.function(
        jit_compile=compiled,
        input_signature=[tf.TensorSpec([None], tf.int32), tf.TensorSpec([2], tf.int32)],
    )
    def train(f, seed):
        x, remainder, amount, side_size = data.train_batch(f, seed)
        left, section = x[3:5]
        with tf.GradientTape() as tape:
            card, count, length = model(x, training=True)
            label = tf.cast(remainder, tf.float32) / tf.cast(
                tf.maximum(left[:, None], 1), tf.float32
            )
            identity = -tf.reduce_sum(label * tf.nn.log_softmax(card), axis=1)
            quantity = tf.nn.sparse_softmax_cross_entropy_with_logits(
                labels=tf.maximum(amount - 1, 0), logits=count
            )
            side = tf.nn.sparse_softmax_cross_entropy_with_logits(labels=side_size, logits=length)
            active = tf.cast(left > 0, tf.float32)
            n = tf.maximum(1.0, tf.reduce_sum(active))
            l1 = tf.reduce_sum(identity * active) / n
            l2 = tf.reduce_sum(quantity * active) / n
            l3 = tf.reduce_sum(side * tf.cast(section, tf.float32)) / tf.maximum(
                1.0, tf.cast(tf.reduce_sum(section), tf.float32)
            )
            loss = l1 + 0.65 * l2 + 0.18 * l3
        grads = tape.gradient(loss, model.trainable_variables)
        if any(g is None for g in grads):
            raise ValueError('Missing deck gradient')
        grads, norm = tf.clip_by_global_norm(grads, 1.0)
        tf.debugging.assert_all_finite(norm, 'Nonfinite gradients')
        optimizer.apply_gradients(zip(grads, model.trainable_variables))
        return tf.stack([loss, l1, l2, l3, norm])

    @tf.function(jit_compile=compiled, input_signature=[tf.TensorSpec([None], tf.int32)])
    def validate(f):
        z, exposed = data.public_rows(f)
        # Public size is computed from hand, library and board counts separately.
        # Only the size, never the labelled main deck, enters the forecast.
        main, extra, valid, _, _ = data.answers(f)
        total = tf.gather(data.size, f)
        remain = total - tf.reduce_sum(exposed, axis=1)
        token, keys = model.vocabulary()
        logits, _ = model.decode(
            z, exposed, tf.zeros_like(exposed), remain, tf.zeros_like(f), token, keys
        )
        prob = tf.nn.softmax(logits)
        truth = main - exposed
        tf.debugging.assert_non_negative(truth)
        weight = tf.cast(truth, tf.float32) / tf.cast(tf.maximum(remain[:, None], 1), tf.float32)
        prob_score = 0.99 * prob + 0.01 / float(data.n - 4)
        nll = -tf.reduce_sum(weight * tf.math.log(prob_score), axis=1)
        hit = tf.reduce_sum(tf.where(truth > 0, prob, 0.0), axis=1)
        top = tf.cast(tf.gather(truth, tf.argmax(prob, axis=1), batch_dims=1) > 0, tf.float32)
        length = tf.nn.sparse_softmax_cross_entropy_with_logits(
            labels=tf.reduce_sum(extra, axis=1), logits=model.predict_size(z, main, token)
        )
        return tf.stack([nll, hit, top, tf.where(valid, length, 0.0)], 1)

    return train, validate


def run(args):
    configure(args.seed)
    started = time.monotonic()
    c = Corpus(args.pack, verify=False)
    public = PublicData(args.features, c)
    side, valid = sideboards(args.side, c)
    tr = c.splits[0]
    fields = c.vocab['features']
    cap, support = section_limits(
        c.decks_dense[tr], side[tr], valid[tr], c.traits, fields.index('basic')
    )
    model = DeckNet(c.traits, cap, support, fields.index('type.land')).initialize()
    opt = tf.keras.optimizers.Adam(args.lr)
    with tf.device('/GPU:0'):
        data = Examples(c, public, side, valid)
    opt.build(model.trainable_variables)
    train, evaluate = steps(data, model, opt, args.compiled)
    split = c.games[c.games_for_frame, 2]
    training = np.flatnonzero(split == 0).astype(np.int32)
    validation = np.flatnonzero(
        (split == 1) & (public.size > np.count_nonzero(public.public, axis=1))
    ).astype(np.int32)
    if args.smoke:
        training = training[:8192]
        validation = validation[:4096]

    def metrics():
        r = np.concatenate(
            [
                evaluate(validation[j : j + args.batch]).numpy()
                for j in range(0, len(validation), args.batch)
            ]
        )
        return dict(
            zip(
                ('unknown_nll', 'sample_hit', 'top_hit', 'side_length_nll_supplied_main'),
                r.mean(axis=0, dtype=np.float64).tolist(),
            )
        )

    out = args.out
    out.mkdir(exist_ok=False, parents=True)
    protocol = dict(
        seed=args.seed,
        epochs=args.epochs,
        lr=args.lr,
        batch=args.batch,
        smoke=args.smoke,
        compiled=args.compiled,
        selection='lowest validation unknown_nll before any generated card',
        smoothing='1 percent uniform over physical identities for log score only',
        params=model.count_params(),
        training_frames=len(training),
        validation_frames=len(validation),
        training_games=len(tr),
        train_valid_sideboards=int(valid[tr].sum()),
        generation_support=support.sum(axis=1).tolist(),
        exceptions={c.names[i]: int(cap[i]) for i in np.flatnonzero(cap > 4)},
        split_sha256=c.receipt['split_sha256'],
        side_sha256=digest(args.side),
        feature_sha256=digest(args.features / 'features.json'),
        features=public.info,
        tensorflow=tf.__version__,
        numpy=np.__version__,
        device=tf.config.experimental.get_device_details(
            tf.config.list_physical_devices('GPU')[0]
        ).get('device_name'),
        code={p.name: digest(p) for p in sorted(Path(__file__).parent.glob('*.py'))},
    )
    save_json(out / 'protocol.json', protocol)
    print(
        'START',
        model.count_params(),
        'params',
        len(training),
        'training',
        len(validation),
        'validation',
        'excess copies',
        protocol['exceptions'],
        flush=True,
    )
    rows = []
    best = np.inf
    best_epoch = 0
    rng = np.random.default_rng(args.seed)
    for epoch in range(args.epochs + 1):
        start = time.monotonic()
        losses = []
        if epoch:
            rng.shuffle(training)
            for i, j in enumerate(range(0, len(training), args.batch)):
                batch = training[j : j + args.batch]
                loss = train(batch, tf.constant([args.seed + epoch, i])).numpy()
                if not np.isfinite(loss).all() or loss[0] > 1000:
                    raise FloatingPointError(f'Unexpected loss {loss}')
                losses.append(loss)
                if (i + 1) % 500 == 0 or (epoch == 1 and i in (0, 9, 49, 199)):
                    print(
                        'epoch',
                        epoch,
                        'step',
                        i + 1,
                        'objective',
                        np.round(np.mean(losses[-100:], 0), 4),
                        's',
                        round(time.monotonic() - start, 2),
                        flush=True,
                    )
        report = metrics()
        row = dict(
            epoch=epoch,
            seconds=time.monotonic() - start,
            train=np.mean(losses, 0, dtype=float).tolist() if losses else None,
            validation=report,
        )
        rows.append(row)
        if report['unknown_nll'] < best:
            best = report['unknown_nll']
            best_epoch = epoch
            model.save_checkpoint(
                out / 'best.npz', c.receipt['vocab_sha256'], public.info['encoder_sha256'], epoch
            )
        if epoch:
            model.save_checkpoint(
                out / f'epoch{epoch:02d}.npz',
                c.receipt['vocab_sha256'],
                public.info['encoder_sha256'],
                epoch,
            )
        save_json(out / 'epochs.json', dict(epochs=rows))
        print('EPOCH', row, flush=True)
    restored = load_deck_net(
        out / 'best.npz', c.traits, c.receipt['vocab_sha256'], public.info['encoder_sha256']
    )
    model.set_weights(restored.get_weights())
    check = metrics()
    np.testing.assert_allclose(check['unknown_nll'], best, atol=1.0e-6)
    summary = dict(
        selected=best_epoch,
        seconds=time.monotonic() - started,
        validation=check,
        checkpoint_sha256=digest(out / 'best.npz'),
    )
    save_json(out / 'result.json', summary)
    print('COMPLETE', summary, flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    for field in ('pack', 'features', 'side', 'out'):
        parser.add_argument('--' + field, type=Path, required=True)
    parser.add_argument('--batch', type=int, default=1024)
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--lr', type=float, default=0.001)
    parser.add_argument('--epochs', type=int, default=10)
    parser.add_argument('--compiled', action='store_true')
    parser.add_argument('--smoke', action='store_true')
    run(parser.parse_args())
