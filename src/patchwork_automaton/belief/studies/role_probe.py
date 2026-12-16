"""Secondary tactical control. A logistic readout of the frozen public representation."""

import argparse
from pathlib import Path
import time

import numpy as np
import tensorflow as tf

from ..schema import SCALE, S, digest, save_json, read_json
from ..train import configure
from .core import Inputs, Trial, ROLE_NAMES, TASKS
from .scoring import role_labels


def features(d, frames):
    current = d.c.events[d.now[frames], :S] / np.array(SCALE, np.float32)
    return np.column_stack([d.public.context[frames], current]).astype(np.float32)


def labels(d, frames):
    if (d.split[frames] == 2).any():
        raise ValueError('Test labels excluded')
    rows = []
    for j in range(0, len(frames), 4096):
        f = frames[j : j + 4096]
        rows.append(np.column_stack(role_labels(d, f, d.truth(f))).astype(np.float32))
    return np.concatenate(rows)


def run(args):
    started = time.monotonic()
    configure(42)
    d = Inputs()
    tr, va = d.eligible(0), d.eligible(1)
    training, validation = labels(d, tr), labels(d, va)
    tf.keras.utils.set_random_seed(42)
    width = len(ROLE_NAMES)
    focus = len(TASKS)
    model = tf.keras.Sequential([tf.keras.layers.Dense(2 * width, kernel_initializer='zeros')])
    model(features(d, tr[:8]))
    opt = tf.keras.optimizers.Adam(0.005, global_clipnorm=1.0)
    opt.build(model.trainable_weights)
    weight = tf.constant([3.0] * focus + [1.0] * (width - focus))

    @tf.function(jit_compile=True)
    def step(x, y):
        with tf.GradientTape() as tape:
            logits = model(x)
            ce = tf.nn.sigmoid_cross_entropy_with_logits(labels=y[:, :-1], logits=logits)
            now, later = tf.split(ce, 2, axis=1)
            loss = tf.reduce_mean(
                weight * (now + 0.5 * later * y[:, -1:])
            ) + 1.0e-5 * tf.reduce_sum(model.trainable_weights[0] ** 2)
        grads = tape.gradient(loss, model.trainable_weights)
        opt.apply_gradients(zip(grads, model.trainable_weights))
        return loss

    def forecast(f):
        out = []
        for i in range(0, len(f), args.batch):
            x = features(d, f[i : i + args.batch])
            out.append(tf.sigmoid(model(x)).numpy())
        return np.concatenate(out)

    def evaluate():
        y = validation
        p = forecast(va)
        err = (p - y[:, :-1]) ** 2
        h = float(err[:, :focus].mean(dtype=float))
        t = float(err[y[:, -1] > 0, width : width + focus].mean(dtype=float))
        return dict(held_brier=h, future_brier=t, weighted=h + 0.5 * t)

    options = dict(
        smoke=False,
        train_frames=len(tr),
        val_frames=len(va),
        batch=args.batch,
        epochs=args.epochs,
        lr=0.005,
        weight_decay=1.0e-5,
        hidden_lists=True,
        features='public z + current state only, no candidate deck',
    )
    trial = Trial(
        args.out,
        d,
        'probe',
        model,
        42,
        options,
        'lowest validation held Brier + 0.5 future Brier on the four named groups',
    )
    rng = np.random.default_rng(42)
    for epoch in range(1, args.epochs + 1):
        ix = rng.permutation(len(tr))
        losses = []
        for start in range(0, len(ix), args.batch):
            j = ix[start : start + args.batch]
            losses.append(float(step(features(d, tr[j]), training[j]).numpy()))
        metrics = evaluate()
        trial.epoch(model, epoch, metrics['weighted'], dict(loss=float(np.mean(losses))), metrics)
    trial.finish(model, lambda _: evaluate()['weighted'])
    args.predictions.mkdir(parents=True, exist_ok=False)
    summary = dict(inputs=d.meta, weights=digest(args.out / 'best.npz'), split=2, panels={})
    for panel in ('primary', 'one', 'full'):
        parent = args.forecasts / panel
        if read_json(parent / 'receipt.json')['split'] != 2:
            raise ValueError('Use the matching test frames')
        frames = np.load(parent / 'frames.npy')
        if np.any(d.split[frames] != 2):
            raise ValueError('Wrong partition')
        now, later = np.split(forecast(frames), 2, axis=1)
        dest = args.predictions / (panel + '.npz')
        np.savez(dest, p_current=now, p_future=later)
        summary['panels'][panel] = dict(frames=digest(parent / 'frames.npy'), file=digest(dest))
    save_json(args.predictions / 'receipt.json', summary)
    print('DONE PROBE', round(time.monotonic() - started, 2), flush=True)


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--forecasts', type=Path, default=Path('test'))
    p.add_argument('--out', type=Path, required=True)
    p.add_argument('--predictions', type=Path, required=True)
    p.add_argument('--epochs', type=int, default=6)
    p.add_argument('--batch', type=int, default=4096)
    run(p.parse_args())
