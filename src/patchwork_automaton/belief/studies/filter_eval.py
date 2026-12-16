"""Score sequential updates on the same 64 worlds per query as the frozen model."""

import argparse
from collections import defaultdict
from pathlib import Path
import time

import numpy as np
import tensorflow as tf

from ..schema import digest, read_json, save_json, MAX_SLOTS, S
from ..train import configure
from . import transitions
from .core import Inputs, load_weights, source_hashes
from .opponent import Behavior, Training, metrics, summarize
from .particle import Likelihood, trajectories, resample
from .scoring import empirical

DEPTH = 12
STRENGTHS = [0.0625, 0.125, 0.25, 0.5, 1.0]


def verified(d, folder, split):
    meta = read_json(folder / 'receipt.json')
    if meta['split'] != split or meta['inputs'] != d.meta or meta['smoke'] or meta['draws'] != 64:
        raise ValueError('Mismatched panel')
    if any(digest(folder / key) != value for key, value in meta['files'].items()):
        raise ValueError('Stale predictions')
    return np.load(folder / 'frames.npy'), np.load(folder / 'history.npy', mmap_mode='r')


def behavior_evaluation(d, links, net, prior, split):
    """Privileged diagnostic only. Particle likelihoods never see these labels."""
    t = Training(d, links)
    ix = t.split(split)
    learned, baseline = [], []

    @tf.function(reduce_retracing=True)
    def predict(x, lab, reference):
        return metrics(net(x), lab, x['hand']), metrics(reference, lab, x['hand'])

    for j in range(0, len(ix), 2048):
        x, lab = t.batch(ix[j : j + 2048])
        a, b = predict(x, lab, prior[t.bins(x)])
        learned.append(a.numpy())
        baseline.append(b.numpy())
    return dict(
        positions=len(ix),
        skipped=t.dropped,
        learned=summarize(learned),
        reference=summarize(baseline),
    )


def paths(d, links, frames, proposed, model, batch=128):
    rng = np.random.default_rng(622)
    results = []
    started = time.monotonic()
    for i in range(0, len(frames), batch):
        cut = slice(i, i + batch)
        results.append(trajectories(d, links, frames[cut], proposed[cut], model, rng, DEPTH))
        if i == 0 or (i // batch + 1) % 32 == 0:
            print(
                'FILTER',
                i + len(frames[cut]),
                len(frames),
                round(time.monotonic() - started, 2),
                flush=True,
            )
    return [np.concatenate(items) for items in zip(*results)]


def score(d, frames, proposed, indices, stats):
    rows = defaultdict(list)
    for start in range(0, len(frames), 256):
        cut = slice(start, start + 256)
        hand = np.take_along_axis(proposed[cut], indices[cut, :, None], axis=1)
        for key, value in empirical(hand, d.truth(frames[cut]), d.role).items():
            rows[key].append(value)
    return {**{key: np.concatenate(values) for key, values in rows.items()}, **stats}


def run(args):
    started = time.monotonic()
    configure(42)
    d = Inputs()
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
    args.out.mkdir(parents=True, exist_ok=False)
    test = args.split == 2
    fixed = None
    if test:
        fixed = read_json(args.selection)
        if (
            fixed['inputs'] != d.meta
            or fixed['split'] != 1
            or fixed['weights'] != meta['sha256']
            or fixed['source'] != digest(Path(__file__))
            or fixed['particle'] != digest(Path(__file__).with_name('particle.py'))
        ):
            raise ValueError('Test requires locked validation tuning')
    if args.groups[0] != 'primary':
        raise ValueError('Require primary group first')
    protocol = dict(
        inputs=d.meta,
        split=args.split,
        weights=meta['sha256'],
        source=digest(Path(__file__)),
        particle=digest(Path(__file__).with_name('particle.py')),
        sources=source_hashes(),
        depth=DEPTH,
        proposal_seed=622,
        resample_seed=366,
        reference=digest(root / 'reference.npy'),
        criterion='minimum primary validation count score among positive strengths',
        groups={},
    )
    protocol['behavior'] = behavior_evaluation(d, links, net, ref, args.split)
    print('BEHAVIOR', protocol['behavior'], flush=True)
    for group in args.groups:
        folder = args.forecasts / group
        f, proposed = verified(d, folder, args.split)
        out = args.out / group
        out.mkdir()
        log, mode, spends = paths(d, links, f, proposed, likelihood)
        np.savez(out / 'paths.npz', log=log, mode=mode, spends=spends)
        active = mode == transitions.ACT
        uniform = np.random.default_rng(366).random(mode.shape)
        under = active.any(1)
        history = np.load(folder / 'history.npz')
        original = np.tile(np.arange(proposed.shape[1]), (len(f), 1))

        def evaluate(strength, kind=0):
            ix, stats = resample(log[:, :, :, kind], active, strength, uniform)
            if np.any(ix[~under] != original[~under]):
                raise ValueError('Unexpected changes where no update was possible')
            stats.update(
                exposed=spends.sum(1), steps=active.sum(1), draws=(mode == transitions.DRAW).sum(1)
            )
            outcomes = score(d, f, proposed, ix, stats)
            np.testing.assert_array_equal(outcomes['matched'][~under], history['matched'][~under])
            return outcomes, ix

        report = dict(
            positions=len(f),
            updated=int(under.sum()),
            spend=int(spends.any(1).sum()),
            control={key: float(history[key].mean()) for key in ('matched', 'count_score')},
        )
        if fixed is None:
            rows = []
            for strength in STRENGTHS:
                values, _ = evaluate(strength)
                row = dict(
                    strength=strength,
                    **{
                        key: float(values[key].mean())
                        for key in (
                            'matched',
                            'count_score',
                            'role_brier',
                            'min_ess',
                            'ancestry',
                            'intermediate',
                        )
                    },
                )
                rows.append(row)
                print('TUNE', row, flush=True)
            fixed = dict(
                protocol,
                grid=rows,
                strength=min(rows, key=lambda row: row['count_score'])['strength'],
            )
            save_json(args.out / 'selection.json', fixed)
        for name, strength, kind in [
            ('particle', fixed['strength'], 0),
            ('untempered', 1.0, 0),
            ('frequency', fixed['strength'], 1),
        ]:
            values, ix = evaluate(strength, kind)
            report[name] = {k: float(v.mean()) for k, v in values.items()}
            np.savez(out / (name + '.npz'), **values)
            if name == 'particle':
                np.save(out / 'parents.npy', ix)
            print(
                'RESULT',
                group,
                name,
                'strength',
                strength,
                'coverage',
                under.mean(),
                'matched',
                report[name]['matched'],
                'score',
                report[name]['count_score'],
                flush=True,
            )
        protocol['groups'][group] = report
    protocol['strength'] = fixed['strength']
    protocol['seconds'] = time.monotonic() - started
    save_json(args.out / 'receipt.json', protocol)
    print('FINISH', round(protocol['seconds'], 2), flush=True)


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--split', type=int, choices=[1, 2], required=True)
    p.add_argument('--out', type=Path, required=True)
    p.add_argument('--forecasts', type=Path, required=True)
    p.add_argument('--groups', nargs='+', default=['primary', 'one'])
    p.add_argument('--links', type=Path, default=Path('links'))
    p.add_argument('--fit', type=Path, default=Path('fit'))
    p.add_argument('--selection', type=Path)
    run(p.parse_args())
