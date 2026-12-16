"""Fit separate convex pools for card counts and families on validation alone."""

import argparse
import time
from pathlib import Path

import numpy as np
import tensorflow as tf

from ..schema import digest, save_json
from .answers import Answers
from .cohort import boundaries, games
from .data import Dataset, files
from .posterior import BINS, MODES, Predictor, labels_for, setting


def optimum(terms):
    # Brier score along a line is quadratic. Blend by the exact minimizer on [0,1].
    a, b = np.moveaxis(terms, -1, 0)
    return np.clip(np.divide(-a, 2 * b, out=np.zeros_like(b), where=b > 1e-12), 0.0, 1.0)


def calibrate(args):
    start = time.monotonic()
    tf.keras.utils.set_random_seed(42)
    d = Dataset()
    reader = Predictor.load(args.fit, args.bank, d.c.traits, d.info['vocab'])
    target = reader.space.target(d)
    group = games(d, 1, reader.signature['era'])
    positions = boundaries(d, group)
    rng = np.random.default_rng(720)
    f = np.sort(rng.choice(positions, args.smoke, replace=False)) if args.smoke else positions
    if (d.split[d.game[f]] != 1).any():
        raise ValueError('Validation only')
    k = (len(BINS) + 1) * 3
    terms = np.zeros((len(MODES), k, 2, 2))
    counts = np.zeros((len(MODES), k), np.int32)
    print('Calibrating', len(f), flush=True)
    for low in range(0, len(f), args.batch):
        selected = f[low : low + args.batch]
        x = d.inputs(selected)
        shown = d.p.public[selected]
        answers = Answers(d, selected, reader.space, target, history=False)
        for j, mode in enumerate(MODES):
            observed = setting(x, mode)
            net = reader.neural(observed, shown)
            base = reader.catalogue(observed, shown)
            group = labels_for(observed)
            mask = base.family.sum(1) > 0
            coeff = answers.mixture(base, net)
            coeff[answers.family < 0, 1, :] = 0.0
            np.add.at(terms[j], group[mask], coeff[mask])
            np.add.at(counts[j], group[mask], 1)
        if low % (args.batch * 48) == 0:
            print(
                'VAL', low + len(selected), len(f), round(time.monotonic() - start, 1), flush=True
            )
    weights = {}
    for i, mode in enumerate(MODES):
        part = terms[i].reshape(3, -1, 2, 2)
        total = part.sum(1)
        # Stabilize sparse exposure bins with 150 observations from the same stage.
        avg = total / np.maximum(1, counts[i].reshape(3, -1).sum(1))[:, None, None]
        denom = counts[i].sum()
        avg = np.where((total[:, :, 1] > 0)[:, :, None], avg, total.sum(0) / max(1, denom))
        mixed = part + 150 * avg[:, None, :, :]
        chosen = optimum(mixed.reshape(-1, 2, 2))
        weights[mode] = chosen.tolist()
        print(mode, 'first-game network weights', np.round(chosen[:6, 0], 3).tolist(), flush=True)
    save_json(
        args.out,
        dict(
            signature=reader.signature,
            split=1,
            smoke=args.smoke,
            length=len(f),
            counts=counts.tolist(),
            weights=weights,
            bins=list(BINS),
            terms=terms.tolist(),
            seconds=time.monotonic() - start,
            sources=files(),
            source=digest(Path(__file__)),
        ),
    )
    print('FINISHED', round(time.monotonic() - start, 1), flush=True)


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--fit', type=Path, required=True)
    p.add_argument('--bank', type=Path, required=True)
    p.add_argument('--out', type=Path, required=True)
    p.add_argument('--batch', type=int, default=192)
    p.add_argument('--smoke', type=int, default=0)
    calibrate(p.parse_args())
