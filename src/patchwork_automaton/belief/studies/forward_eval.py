"""Assess the earlier-prefix forward filter, tuning only on validation matches."""

import argparse
from collections import defaultdict
from pathlib import Path
import time

import numpy as np
import tensorflow as tf

from ..schema import MAX_SLOTS, S, read_json, save_json
from ..train import configure
from . import transitions
from .core import Inputs, load_weights, source_hashes
from .filter_eval import DEPTH, STRENGTHS, verified
from .forward_filter import Opening, advance, proposals
from .opponent import Behavior
from .particle import Likelihood
from .rank import Shared
from .scoring import empirical


def run(args):
    if args.smoke:
        if args.split != 1:
            raise ValueError('Smoke checks use validation only')
        tf.keras.utils.set_random_seed(42)
        tf.config.experimental.enable_tensor_float_32_execution(False)
    else:
        configure(42)
    start = time.monotonic()
    d = Inputs()
    links = transitions.load(d, Path('links'))
    folder = Path('fit/opponent')
    net = Behavior(d)
    net(
        dict(
            hand=tf.ones([1, MAX_SLOTS], tf.int32),
            z=tf.zeros([1, 192]),
            state=tf.ones([1, S], tf.int32),
        )
    )
    meta = load_weights(folder, net, d.meta, 'opponent')
    likelihood = Likelihood(net, d, np.load(folder / 'reference.npy'))
    opening = Opening(d, Shared(d))
    args.out.mkdir(parents=True, exist_ok=False)
    report = dict(
        inputs=d.meta,
        weights=meta['sha256'],
        split=args.split,
        groups={},
        sources=source_hashes(),
        seed=441,
        depth=DEPTH,
        smoke=args.smoke,
        criterion='lowest primary validation count score among positive strengths',
    )
    chosen = None
    if args.split == 2:
        frozen = read_json(args.selection)
        if (
            frozen['inputs'] != d.meta
            or frozen['split'] != 1
            or frozen['weights'] != meta['sha256']
            or frozen['smoke']
        ):
            raise ValueError('Require complete validation first')
        for k in ('forward_eval.py', 'forward_filter.py', 'particle.py'):
            if report['sources'][k] != frozen['sources'][k]:
                raise ValueError('Filter changed after validation')
        chosen = frozen['strength']
    for group in ('primary', 'one'):
        f, base = verified(d, args.forecasts / group, args.split)
        decks = np.load(args.forecasts / group / 'lists.npy')
        if args.smoke:
            f = f[:96]
        rng = np.random.default_rng(441)
        measure = defaultdict(lambda: defaultdict(list))
        if chosen is None:
            grid = [0.0, 0.5] if args.smoke else [0.0, *STRENGTHS]
        else:
            grid = [0.0, chosen]
        batch = 32 if args.smoke else 128
        for j in range(0, len(f), batch):
            cut = slice(j, j + batch)
            frames = f[cut]
            a = proposals(d, links, opening, frames, decks[cut], rng, DEPTH)
            for t in grid:
                samples, stats = advance(a, likelihood, t, base[cut])
                result = empirical(samples, d.truth(frames), d.role)
                for key, val in {**stats, **result}.items():
                    measure[t][key].append(val)
            if j == 0 or (j // batch + 1) % 16 == 0:
                print(
                    'FORWARD',
                    group,
                    j + len(frames),
                    len(f),
                    round(time.monotonic() - start, 1),
                    flush=True,
                )
        final = {t: {k: np.concatenate(v) for k, v in rows.items()} for t, rows in measure.items()}
        if chosen is None:
            chosen = min(grid[1:], key=lambda t: float(final[t]['count_score'].mean()))
            report['grid'] = [
                dict(strength=t, **{k: float(v.mean()) for k, v in final[t].items()}) for t in grid
            ]
            for row in report['grid']:
                print(
                    'VALIDATE',
                    row['strength'],
                    row['matched'],
                    row['count_score'],
                    row['intermediate'],
                    flush=True,
                )
        out = args.out / group
        out.mkdir()
        report['groups'][group] = dict(positions=len(f))
        for arm, t in [('forward_prior', 0.0), ('forward', chosen)]:
            np.savez(out / (arm + '.npz'), **final[t])
            row = report['groups'][group][arm] = {k: float(v.mean()) for k, v in final[t].items()}
            print(
                'RESULT',
                group,
                arm,
                t,
                row['matched'],
                row['count_score'],
                row['intermediate'],
                flush=True,
            )
    report.update(strength=chosen, seconds=time.monotonic() - start)
    save_json(args.out / 'receipt.json', report)


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--out', type=Path, required=True)
    p.add_argument('--forecasts', type=Path, required=True)
    p.add_argument('--split', type=int, choices=[1, 2], required=True)
    p.add_argument('--selection', type=Path)
    p.add_argument('--smoke', action='store_true')
    run(p.parse_args())
