"""Train the joint observer from scratch on disjoint matches. No test scoring."""

import argparse
from pathlib import Path
import time
import numpy as np
import tensorflow as tf

from ..data import expand
from ..learner import DeviceData, SPEC, marginal_stats
from ..recognition.cohort import boundaries
from ..recognition.data import Dataset
from ..recognition.space import Space
from ..recognition.train import Batches, loss
from ..schema import MAX_SLOTS, MAX_UNIQUE, digest, read_json, save_json
from ..train import configure
from .model import JointBelief, load, public_inputs

NAMES = (
    'loss',
    'deck_loss',
    'copy_ce',
    'count_brier',
    'family_ce',
    'family_hit',
    'slot_ce',
    'first_ce',
)
MARGINAL = ('nll', 'sample_hit', 'top_hit', 'brier')


class PrefixSchedule:
    """Cycle within contiguous time strata, covering even the longest games."""

    def __init__(self, c, train, cap, rng):
        if cap < 1:
            raise ValueError('Need a positive prefix budget')
        n = c.games[train, 5].astype(np.int32)
        bins = np.minimum(n, cap)
        r, k = expand(bins)
        starts = k * n[r] // bins[r]
        self.length = (k + 1) * n[r] // bins[r] - starts
        self.beg = np.cumsum(self.length, dtype=np.int32) - self.length
        rows, col = expand(self.length)
        frames = c.foffset[train[r[rows]]] + starts[rows] + col
        self.draws = frames[np.lexsort((rng.random(len(rows)), rows))]

    def select(self, epoch):
        return self.draws[self.beg + (epoch - 1) % self.length]


def selected_batches(c, game, frames, batch, rng=None):
    keep = np.zeros(len(c.points), bool)
    keep[frames] = True
    for b in c.batches(None, batch, rng, only=game):
        pick = keep[b['f']]
        if not pick.any():
            continue
        f = b['f'][pick]
        r, col = expand(c.points[f, 2])
        yield {
            **b,
            'f': f,
            'gi': b['gi'][pick],
            'oi': r,
            'o': c.ooffset[f][r] + col,
            'slots': np.int32(c.points[f, 3].max()),
        }


def prepare(c, train, val):
    # Materialize supervised targets only for fitting and model selection.
    c.pools = np.zeros((len(c.points), MAX_UNIQUE), np.int16)
    c.answers = np.zeros((len(c.points), MAX_SLOTS, 3), np.int16)
    games = np.concatenate([train, val])
    r, col = expand(c.games[games, 5])
    frames = c.foffset[games][r] + col
    for ix in range(0, len(frames), 32768):
        f = frames[ix : ix + 32768]
        c.pools[f], c.answers[f] = c.pools_and_targets(f)


def steps(model, device, clue, optim):
    def forward(b, training):
        x, pool, slots = device.select(b)
        side = clue.inputs(b['f'], training)
        out, z, hist, c = model(public_inputs(x, side), training=training)
        deck = loss(out, clue.target(b['f'], side))
        hidden, logits, hand = model.hidden_loss(
            c, z, hist, b['gi'], x['deck'], x['count'], pool, slots, training
        )
        objective = deck[0] + hidden[0] + 0.65 * hidden[1]
        return objective, tf.concat([[objective], deck, hidden], axis=0), logits, hand, pool

    @tf.function(input_signature=[SPEC])
    def update(b):
        with tf.GradientTape() as tape:
            objective, metrics, _, _, _ = forward(b, True)
        grads = tape.gradient(objective, model.trainable_weights)
        if any(g is None for g in grads):
            raise ValueError('Disconnected weights')
        clipped, gnorm = tf.clip_by_global_norm(grads, 1.0)
        tf.debugging.assert_all_finite(gnorm, 'Nonfinite gradient')
        optim.apply_gradients(zip(clipped, model.trainable_weights))
        return metrics

    @tf.function(input_signature=[SPEC])
    def evaluate(b):
        _, metrics, logits, hand, pool = forward(b, False)
        uniform = pool / tf.maximum(1.0, tf.reduce_sum(pool, axis=1, keepdims=True))
        result = tf.concat(
            [marginal_stats(tf.nn.softmax(logits), hand), marginal_stats(uniform, hand)], axis=1
        )
        return metrics, tf.boolean_mask(result, tf.reduce_sum(hand, axis=1) > 0)

    def audit(b):
        with tf.GradientTape(persistent=True) as tape:
            _, v, _, _, _ = forward(b, False)
            deck = v[1]
            hidden = v[6] + 0.65 * v[7]
        groups = dict(
            embedding=[model.identity],
            gru=model.gru1.trainable_weights,
            fusion=model.mix.trainable_weights,
            copy=model.copy_head.trainable_weights,
            slot=model.decode.trainable_weights,
        )
        result = {}
        for task, objective in [('deck', deck), ('hidden', hidden)]:
            result[task] = {
                k: float(tf.linalg.global_norm(tape.gradient(objective, g)))
                for k, g in groups.items()
            }
            assert all(result[task][k] > 0 for k in ('embedding', 'gru', 'fusion'))
        assert result['deck']['slot'] == result['hidden']['copy'] == 0
        assert result['deck']['copy'] > 0 and result['hidden']['slot'] > 0
        return result

    return update, evaluate, audit


def summarize(stats):
    return dict(
        zip(
            NAMES, np.average([x for x, n in stats], axis=0, weights=[n for x, n in stats]).tolist()
        )
    )


def validate(batches, step):
    stats = []
    first = []
    for b in batches:
        values, rows = step(b)
        stats.append((values.numpy(), len(b['f'])))
        first.append(rows.numpy())
    report = summarize(stats)
    metrics = np.concatenate(first)
    report['hands'] = len(metrics)
    for j, k in enumerate(('conditional', 'uniform')):
        report[k] = dict(zip(MARGINAL, metrics[:, 4 * j : 4 * j + 4].mean(0, dtype=float).tolist()))
    score = report['count_brier'] + 0.02 * report['family_ce'] + report['conditional']['nll']
    if not np.isfinite(score):
        raise ValueError('Invalid validation result')
    return report, score


def source_hashes():
    root = Path(__file__).resolve().parent.parent
    paths = [
        root / p
        for p in (
            'schema.py',
            'data.py',
            'network.py',
            'learner.py',
            'train.py',
            'recognition/cohort.py',
            'recognition/train.py',
            'recognition/space.py',
            'recognition/data.py',
            'recognition/public.py',
            'shared/model.py',
            'shared/train.py',
        )
    ]
    return {str(p.relative_to(root)): digest(p) for p in paths}


def fit(args, *, decisions=None, initial=None):
    configure(42)
    start = time.monotonic()
    d = Dataset(args.features, verify=not args.smoke) if decisions is None else decisions
    c = d.c
    tr, va = c.splits[:2]
    if args.smoke:
        tr, va = tr[:4096], va[:1024]
    val = boundaries(d, va) if decisions is None else d.validation(va)
    special = np.flatnonzero(c.points[:, 3] > c.points[:, 1]).astype(np.int32)
    special = special[np.isin(d.game[special], tr)]
    folder = args.out
    folder.mkdir(parents=True, exist_ok=False)
    vocab = d.info['vocab']
    if initial is None:
        space = Space.learn(d, tr)
    else:
        space, model, parent = load(initial, c.traits, vocab)
        if (
            parent['options']['smoke']
            or read_json(initial / 'protocol.json')['partition'] != d.info['partition']
        ):
            raise ValueError('Wrong source fit or partition')
    space.save(folder, vocab)
    print('VERIFIED', len(tr), len(va), len(val), 'special', len(special), flush=True)
    prepare(c, tr, va)
    with tf.device('/GPU:0'):
        device = DeviceData(c).initialize()
        clue = Batches(d, space, tr, va)
    if initial is None:
        model = JointBelief(space, c.traits).build_for_inference()
    optimizer = tf.keras.optimizers.Adam(args.lr)
    update, evaluate, audit = steps(model, device, clue, optimizer)
    rng = np.random.default_rng(42)
    schedule = PrefixSchedule(c, tr, args.cap, rng)
    validation = list(selected_batches(c, va, val, args.batch))
    assert sum(len(b['f']) for b in validation) == len(val)
    probe = next(selected_batches(c, tr, c.foffset[tr], args.batch))
    gradients = audit(probe)
    options = dict(
        era='all',
        seed=42,
        initialization='scratch' if initial is None else parent['weights'],
        sampling='cycle shuffled prefixes in each time stratum, include every special slot each epoch',
        epochs=args.epochs,
        lr=args.lr,
        batch=args.batch,
        cap=args.cap,
        smoke=args.smoke,
        patience=5,
        selection='min validation count Brier + 0.02 * family CE + supplied-list first hand NLL',
        optimizer='Adam, global clip 1',
        tf32=False,
        deterministic=True,
        objective='unconfirmed copy CE + .65 count Brier + .28 family CE + slot CE + .65 hand marginal CE',
    )
    protocol = dict(
        inputs=d.hash,
        pack=d.info['pack'],
        vocab=vocab,
        partition=d.info['partition'],
        training_games=len(tr),
        training_positions=int(c.games[tr, 5].sum()),
        special_positions=len(special),
        validation_games=len(va),
        validation_positions=len(val),
        copy_thresholds=space.width,
        families=len(space.labels),
        params=int(model.count_params()),
        sources=source_hashes(),
        options=options,
        gradient_check=gradients,
        tf=tf.__version__,
        numpy=np.__version__,
        device=tf.config.experimental.get_device_details(
            tf.config.list_physical_devices('GPU')[0]
        ).get('device_name'),
    )
    if decisions is not None:
        options['catalogue_data'] = parent['inputs']
        protocol['decision_data'] = d.info
        protocol['sources']['shared/decisions.py'] = digest(
            Path(__file__).with_name('decisions.py')
        )
        protocol['before'], _ = validate(validation, evaluate)
    save_json(folder / 'protocol.json', protocol)
    print('START', model.count_params(), space.width, gradients, flush=True)
    best = float('inf')
    best_epoch = 0
    rows = []
    covered = np.zeros(len(c.points), bool)
    for epoch in range(1, args.epochs + 1):
        if epoch in (max(4, int(args.epochs * 0.68)), max(5, int(args.epochs * 0.88))):
            optimizer.learning_rate.assign(optimizer.learning_rate / 3.0)
        f = np.union1d(schedule.select(epoch), special)
        assert len(np.unique(d.game[f])) == len(tr) and np.all(d.split[d.game[f]] == 0)
        covered[f] = True
        stats = []
        before = time.monotonic()
        for i, b in enumerate(selected_batches(c, tr, f, args.batch, rng), 1):
            v = update(b).numpy()
            if not np.isfinite(v).all():
                raise FloatingPointError(v)
            stats.append((v, len(b['f'])))
            if i % 250 == 0 or (epoch == 1 and i in (1, 10, 50)):
                print(
                    'step',
                    epoch,
                    i,
                    'seconds',
                    round(time.monotonic() - before, 1),
                    'loss',
                    round(float(v[0]), 4),
                    flush=True,
                )
        trained = time.monotonic()
        assert sum(n for _, n in stats) == len(f)
        valid, score = validate(validation, evaluate)
        row = dict(
            epoch=epoch,
            positions=len(f),
            covered=int(covered.sum()),
            updates=int(optimizer.iterations.numpy()),
            lr=float(optimizer.learning_rate.numpy()),
            train=summarize(stats),
            validation=valid,
            score=score,
            seconds=time.monotonic() - start,
            train_seconds=trained - before,
            eval_seconds=time.monotonic() - trained,
        )
        rows.append(row)
        save_json(folder / 'epochs.json', rows)
        if score < best:
            best, best_epoch = score, epoch
            model.save_epoch(folder, protocol, epoch)
        print(
            'EPOCH',
            epoch,
            's',
            round(row['seconds'], 1),
            'loss',
            round(row['train']['loss'], 5),
            'counts',
            round(valid['count_brier'], 6),
            'family',
            round(valid['family_hit'], 5),
            'hand',
            round(valid['conditional']['nll'], 6),
            'score',
            round(score, 6),
            'selected',
            best_epoch,
            flush=True,
        )
        if (
            epoch - best_epoch >= options['patience']
            and covered.sum() == protocol['training_positions']
        ):
            break
    _, restored, meta = load(folder, c.traits, vocab)
    model.set_weights(restored.get_weights())
    _, reloaded = validate(validation, evaluate)
    np.testing.assert_allclose(reloaded, best, rtol=1e-6, atol=1e-7)
    save_json(
        folder / 'result.json',
        dict(
            epoch=best_epoch,
            validation=best,
            reloaded=reloaded,
            weights=meta['weights'],
            epochs=len(rows),
            covered=int(covered.sum()),
            seconds=time.monotonic() - start,
            peak_bytes=tf.config.experimental.get_memory_info('GPU:0')['peak'],
        ),
    )
    print('CHECKED', best_epoch, best, flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--features', required=True, type=Path)
    parser.add_argument('--out', required=True, type=Path)
    parser.add_argument('--epochs', type=int, default=16)
    parser.add_argument('--lr', type=float, default=0.0015)
    parser.add_argument('--batch', type=int, default=192)
    parser.add_argument('--cap', type=int, default=6)
    parser.add_argument('--smoke', action='store_true')
    fit(parser.parse_args())
