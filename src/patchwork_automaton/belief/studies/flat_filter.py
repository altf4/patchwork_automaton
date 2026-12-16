"""Ablation: condition the same deck posterior on behavior with the hand decoder removed."""

import argparse
from pathlib import Path
import time

import numpy as np
import tensorflow as tf

from ..schema import S, MAX_SLOTS, digest, read_json, save_json
from ..train import configure
from . import transitions
from .benchmark import DRAW_SEED, DRAWS
from .core import Inputs, load_weights, source_hashes
from .filter_eval import paths, verified, score, STRENGTHS
from .forecast import Generator
from .opponent import Behavior
from .panels import get_panel, slice_panel
from .particle import Likelihood, resample
from .rank import Shared


def prior(d, panel, frames, expected, tables, draw):
    index = np.searchsorted(panel.frames, frames)
    np.testing.assert_array_equal(panel.frames[index], frames)
    u = np.random.default_rng(DRAW_SEED)
    sizes = d.c.events[d.now[frames], 5]
    width = int(sizes.max())
    hand = np.zeros((len(frames), DRAWS, MAX_SLOTS), np.int16)
    for i in range(0, len(frames), 128):
        cut = slice(i, i + 128)
        x = slice_panel(panel, index[cut])
        x['z'] = d.public.context[frames[cut]]
        x = tf.nest.map_structure(tf.constant, x)
        a = tables.forward(x)
        w = tf.nn.softmax(tf.where(x['valid'], x['prior'] + a['old'], -1e8))
        h, lists = draw.draw(
            x['z'],
            x['index'],
            x['pool'],
            w,
            tf.zeros_like(a['shift']),
            sizes[cut].astype(np.int32),
            u.random((len(frames[cut]), DRAWS, width + 1)),
            tf.constant(True),
        )
        np.testing.assert_array_equal(lists.numpy(), expected[cut])
        hand[cut, :, : h.shape[-1]] = h.numpy()
    return hand


def run(args):
    started = time.monotonic()
    configure(42)
    d = Inputs()
    panel = get_panel(d, args.split)
    links = transitions.load(d, args.links)
    root = args.fit / 'opponent'
    ref = np.load(root / 'reference.npy')
    net = Behavior(d)
    net(
        dict(
            hand=tf.ones([1, MAX_SLOTS], tf.int32),
            z=tf.zeros([1, 192]),
            state=tf.ones([1, S], tf.int32),
        )
    )
    meta = load_weights(root, net, d.meta, 'opponent')
    likelihood = Likelihood(net, d, ref)
    tables = Shared(d)
    draw = Generator(tables, d.cards)
    report = dict(
        inputs=d.meta, split=args.split, sources=source_hashes(), opponent=meta['sha256'], groups={}
    )
    strength = None
    if args.split == 2:
        frozen = read_json(args.selection)
        required = ['flat_filter.py', 'particle.py', 'filter_eval.py']
        if (
            frozen['inputs'] != d.meta
            or frozen['split'] != 1
            or frozen['opponent'] != meta['sha256']
            or any(frozen['sources'][key] != report['sources'][key] for key in required)
        ):
            raise ValueError('Stale selection')
        report['selection'] = digest(args.selection)
        strength = frozen['strength']
    args.out.mkdir(parents=True, exist_ok=False)
    for group in ('primary', 'one'):
        folder = args.forecasts / group
        f, _ = verified(d, folder, args.split)
        out = args.out / group
        out.mkdir()
        proposed = prior(d, panel, f, np.load(folder / 'lists.npy'), tables, draw)
        log, mode, spends = paths(d, links, f, proposed, likelihood)
        active = mode == transitions.ACT
        uniform = np.random.default_rng(366).random(mode.shape)

        def evaluate(t, kind=0):
            ix, stats = resample(log[:, :, :, kind], active, t, uniform)
            outcome = score(d, f, proposed, ix, stats)
            return outcome, {k: float(v.mean()) for k, v in outcome.items()}

        if strength is None:
            grid = []
            for t in STRENGTHS:
                _, vals = evaluate(t)
                grid.append(dict(strength=t, **vals))
                print('TUNE', t, vals['count_score'], vals['matched'], flush=True)
            report['grid'] = grid
            strength = min(grid, key=lambda row: row['count_score'])['strength']
        report['groups'][group] = {}
        for name, t, kind in [
            ('uniform', 0.0, 0),
            ('uniform_filter', strength, 0),
            ('uniform_frequency', strength, 1),
        ]:
            values, summary = evaluate(t, kind)
            report['groups'][group][name] = summary
            np.savez(out / (name + '.npz'), **values)
            print(
                'RESULT',
                group,
                name,
                t,
                summary['count_score'],
                summary['matched'],
                summary['ancestry'],
                flush=True,
            )
    report.update(seconds=time.monotonic() - started, strength=strength)
    save_json(args.out / 'receipt.json', report)


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--split', type=int, choices=[1, 2], required=True)
    p.add_argument('--out', type=Path, required=True)
    p.add_argument('--forecasts', type=Path, required=True)
    p.add_argument('--links', type=Path, default=Path('links'))
    p.add_argument('--fit', type=Path, default=Path('fit'))
    p.add_argument('--selection', type=Path)
    run(p.parse_args())
