"""Single-seed recurrent and history-free experiments on match-disjoint data."""

import argparse
import time
from pathlib import Path

import numpy as np
import tensorflow as tf

from .data import Corpus
from .learner import DeviceData, make_steps
from .metrics import groups
from .network import Belief, load_model
from .schema import digest, save_json


def validation(corpus, validate, batch, split=1):
    values = []
    frames = []
    means = []
    for b in corpus.batches(split, batch):
        result, losses, _, _ = validate(b)
        values.append(result.numpy())
        frames.append(b['f'])
        means.append((losses.numpy(), len(b['g'])))
    ix = np.concatenate(frames)
    scores = np.concatenate(values)
    if not np.isfinite(scores).all():
        raise FloatingPointError('Invalid validation predictions')
    assert len(np.unique(ix)) == len(ix) == corpus.games[corpus.splits[split], 5].sum()
    report = groups(corpus, ix, scores)
    report['losses'] = np.average(
        np.array([x for x, n in means]), axis=0, weights=[n for x, n in means]
    ).tolist()
    return report, ix, scores


def train(corpus, device, args, recurrent):
    name = 'history' if recurrent else 'snapshot'
    path = args.out / name
    path.mkdir(parents=True, exist_ok=False)
    tf.keras.utils.set_random_seed(args.seed)
    rng = np.random.default_rng(args.seed)
    model = Belief(corpus.traits, recurrent)
    model.build_for_inference()
    vocab_hash = corpus.receipt['vocab_sha256']
    optimizer = tf.keras.optimizers.Adam(args.lr)
    opt_step, eval_step = make_steps(device, model, optimizer)
    params = dict(
        seed=args.seed,
        model=name,
        params=model.count_params(),
        max_epochs=args.epochs,
        patience=args.patience,
        batch=args.batch,
        lr=args.lr,
        device=tf.config.experimental.get_device_details(
            tf.config.list_physical_devices('GPU')[0]
        ).get('device_name'),
        tensorflow=tf.__version__,
        numpy=np.__version__,
        optimizer='Adam',
        clip_norm=1.0,
        tf32=False,
        deterministic_ops=True,
        validation='first-card marginal nll on all eligible nonempty hands',
        split_sha256=corpus.receipt['split_sha256'],
        vocab_sha256=vocab_hash,
        pack_sha256=digest(args.pack / 'packed.json'),
        code={f.name: digest(f) for f in sorted(Path(__file__).parent.glob('*.py'))},
    )
    save_json(path / 'protocol.json', params)
    print('START', name, params['params'], 'parameters', flush=True)
    t = time.monotonic()
    best = float('inf')
    best_epoch = 0
    rows = []
    plateau = 0
    for epoch in range(args.epochs + 1):
        start = time.monotonic()
        train_metrics = []
        if epoch:
            for step, b in enumerate(corpus.batches(0, args.batch, rng), 1):
                loss = opt_step(b).numpy()
                if not np.isfinite(loss).all():
                    raise FloatingPointError(f'Nonfinite loss {loss}')
                train_metrics.append((loss, len(b['g'])))
                if step % 200 == 0 or (step in (1, 20, 80) and epoch == 1):
                    print(
                        name,
                        'epoch',
                        epoch,
                        'step',
                        step,
                        'losses',
                        np.round(loss, 4),
                        'elapsed',
                        round(time.monotonic() - start, 2),
                        flush=True,
                    )
        after = time.monotonic()
        report, _, _ = validation(corpus, eval_step, args.batch)
        average = (
            np.average(
                [x for x, n in train_metrics], axis=0, weights=[n for x, n in train_metrics]
            ).tolist()
            if train_metrics
            else None
        )
        row = dict(
            epoch=epoch,
            updates=int(optimizer.iterations.numpy()),
            lr=float(optimizer.learning_rate.numpy()),
            train=average,
            validation=report,
            train_seconds=after - start,
            eval_seconds=time.monotonic() - after,
            memory=tf.config.experimental.get_memory_info('GPU:0'),
        )
        rows.append(row)
        model.export(path / f'epoch{epoch:02}.npz', vocab_hash, epoch)
        save_json(path / 'epochs.json', rows)
        target = report['hand']['model']['nll']
        if target < best:
            best = target
            best_epoch = epoch
            plateau = 0
            model.export(path / 'best.npz', vocab_hash, epoch)
        else:
            plateau += 1
        print(
            'EPOCH',
            name,
            epoch,
            'train',
            average,
            'VAL',
            report['hand'],
            'LAST',
            report['single'],
            'time',
            round(time.monotonic() - start, 1),
            'peak_gpu',
            row['memory']['peak'],
            flush=True,
        )
        if plateau >= args.patience:
            break
        if plateau == 1 or epoch in (6, 9):
            optimizer.learning_rate.assign(optimizer.learning_rate * 0.5)
    restored = load_model(path / 'best.npz', corpus.traits, vocab_hash)
    check = make_steps(device, restored, optimizer)[1]
    report, _, _ = validation(corpus, check, args.batch)
    np.testing.assert_allclose(report['hand']['model']['nll'], best, atol=1.0e-6)
    result = dict(
        best_epoch=best_epoch,
        validation=report,
        best_sha256=digest(path / 'best.npz'),
        seconds=time.monotonic() - t,
        epochs=len(rows) - 1,
    )
    save_json(path / 'result.json', result)
    print('COMPLETE', name, best_epoch, best, 'seconds', round(result['seconds']), flush=True)


def configure(seed):
    if not tf.config.list_physical_devices('GPU'):
        raise RuntimeError('A GPU is required for this experiment')
    tf.keras.utils.set_random_seed(seed)
    tf.config.experimental.enable_op_determinism()
    tf.config.experimental.enable_tensor_float_32_execution(False)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--pack', type=Path, required=True)
    ap.add_argument('--out', type=Path, required=True)
    ap.add_argument('--model', choices=['both', 'history', 'snapshot'], default='both')
    ap.add_argument('--epochs', type=int, default=10)
    ap.add_argument('--patience', type=int, default=3)
    ap.add_argument('--lr', type=float, default=0.001)
    ap.add_argument('--seed', type=int, default=42)
    ap.add_argument('--batch', type=int, default=128)
    args = ap.parse_args()
    configure(args.seed)
    corpus = Corpus(args.pack)
    print('VERIFIED', args.pack, len(corpus.games), len(corpus.points), flush=True)
    corpus.prepare()
    with tf.device('/GPU:0'):
        device = DeviceData(corpus).initialize()
    print('READY', tf.config.experimental.get_memory_info('GPU:0'), flush=True)
    if args.model in ('history', 'both'):
        train(corpus, device, args, True)
    if args.model in ('snapshot', 'both'):
        train(corpus, device, args, False)


if __name__ == '__main__':
    main()
