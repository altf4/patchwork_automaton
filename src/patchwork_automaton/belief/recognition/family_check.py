"""Follow-up only. Test soft public family evidence with one unchanged decoder."""

import argparse
from collections import defaultdict
from pathlib import Path
import os
import time

import numpy as np
import tensorflow as tf

from ..schema import digest, read_json, save_json
from ..studies.benchmark import DRAWS, DRAW_SEED
from ..studies.ranked_hands import RankedHands
from ..studies.scoring import paired
from .answers import exposed_names
from .conditioning import evidence, law, validate
from .data import Dataset, files
from .hands import STATS, partitions, select_lists, simulate
from .posterior import Predictor, labels_for, setting
from .report import write
from .worlds import distribution, panel, validate_selection


def predict(d, f, net, choices, reference, u):
    draws = defaultdict(list)
    for low in range(0, len(f), 128):
        subset = f[low : low + 128]
        shown = d.p.public[subset]
        x = d.inputs(subset)
        parts = labels_for(x)
        for mode in ('match', 'event', 'public'):
            y = setting(x, mode)
            groups = labels_for(y)
            model = net.neural(y, shown)
            base = net.catalogue(y, shown)
            for i, feat in enumerate(y['extra']):
                row = evidence(net.bank, feat, shown[i], model, base, i)
                prior = row[0], row[1], row[2][0]
                coins = u[low + i, :, 0]

                def draw(label, dist):
                    draws[label].append(select_lists(*dist, coins))

                draw(mode, distribution(prior, reference[mode]))
                draw('soft_' + mode, law(row, choices[mode]['soft'][groups[i]]))
                if mode == 'match':
                    for strategy in ('copy_only', 'family_only'):
                        draw(strategy, law(row, choices[mode][strategy][groups[i]]))
                if mode == 'event':
                    # Keep every coefficient fixed. Only erase the game-one input.
                    draw('soft_erase', law(row, choices['match']['soft'][parts[i]]))
                    draw('match_erase', distribution(prior, reference['match']))
    return {k: np.asarray(v, np.int32) for k, v in draws.items()}


def groupby(d, f):
    yield from partitions(d, f)
    observed = []
    for low in range(0, len(f), 96):
        mask = exposed_names(d, f[low : low + 96])
        observed.append(np.stack([mask.any(1), mask[:, ~d.land].any(1)], 1))
    any_card, nonland = np.concatenate(observed).T
    game1 = d.g[d.game[f], 3] == 1
    turns = d.c.events[d.at[f], 0]
    for prefix, mask in [
        ('ever_none', ~any_card),
        ('ever_lands', any_card & ~nonland),
        ('ever_nonland', nonland),
    ]:
        for start, scope in [('', turns >= 0), ('first_', game1)]:
            ix = mask & scope
            if ix.any():
                yield start + prefix, 'all', ix
    for i in range(1, 14):
        ix = np.minimum(turns, 13) == i
        if ix.any():
            yield 'by_turn', str(i) if i < 13 else '13+', ix


def summarize(d, f, stats, out):
    scores = []
    intervals = []
    pairs = [
        ('soft_match', arm)
        for arm in (
            'match',
            'copy_only',
            'family_only',
            'soft_event',
            'soft_erase',
            'rank',
            'history',
        )
    ]
    pairs += [
        ('match', 'match_erase'),
        ('soft_event', 'event'),
        ('soft_public', 'public'),
        ('copy_only', 'match'),
        ('family_only', 'match'),
        ('given_history', 'history'),
    ]
    whole = np.sum(stats['given_history']['matched'] - stats['history']['matched'])
    groups = d.g[d.game[f], 1]
    for context, turn, ix in groupby(d, f):
        base = stats['history']['matched'][ix].mean()
        gap = stats['given_history']['matched'][ix].mean() - base
        key = dict(context=context, turn=turn, n=int(ix.sum()), share=float(gap * ix.sum() / whole))
        for arm, row in stats.items():
            values = {k: float(v[ix].mean()) for k, v in row.items()}
            scores.append(
                dict(
                    **key,
                    arm=arm,
                    **values,
                    closed=(values['matched'] - base) / gap if gap > 1e-5 else None,
                )
            )
            if context == turn == 'all':
                print(
                    arm,
                    round(values['matched'] * 100, 4),
                    round(values['count_score'], 6),
                    flush=True,
                )
        for a, b in pairs:
            for metric in ('matched', 'count_score', 'role_brier'):
                delta = stats[a][metric][ix] - stats[b][metric][ix]
                intervals.append(
                    dict(**key, arm=a, base=b, metric=metric, **paired(delta, groups[ix]))
                )
    write(out / 'scores.csv', scores)
    write(out / 'intervals.csv', intervals)


def run(args):
    import csv

    t = time.monotonic()
    tf.keras.utils.set_random_seed(42)
    tf.config.experimental.enable_op_determinism()
    tf.config.experimental.enable_tensor_float_32_execution(False)
    d = Dataset()
    w = Path(os.environ['W'])
    root, f = panel(d, 2)
    net = Predictor.load(args.fit, args.bank, d.c.traits, d.info['vocab'])
    choices = validate(read_json(args.selection), net.signature)
    reference = validate_selection(read_json(args.worlds), net.signature)
    prior = read_json(args.previous / 'receipt.json')
    if (
        not prior['verified']
        or prior['frames'] != digest(root / 'frames.npy')
        or prior['signature'] != net.signature
        or net.meta['inputs'] != d.hash
        or prior['seed'] != DRAW_SEED
        or prior['draws'] != DRAWS
        or len(f) != 12000
    ):
        raise ValueError('Earlier study mismatch')
    old = RankedHands.load(w / 'trajectory_v1/weighted-hands')
    np.testing.assert_array_equal(net.bank.cat.decks, old.base.catalog.decks)
    args.out.mkdir(exist_ok=False, parents=True)
    uniform = np.random.default_rng(DRAW_SEED).random(
        (len(f), DRAWS, int(d.c.points[f, 1].max()) + 1)
    )
    draws = predict(d, f, net, choices, reference, uniform)
    print('PROPOSED', round(time.monotonic() - t, 1), flush=True)
    stats = {}
    for arm, index in draws.items():
        stats[arm] = simulate(d, f, old, old.draw, uniform, indices=index)
        print('DRAW', arm, round(time.monotonic() - t, 1), flush=True)
    for arm in prior['old']:
        path = (w / 'test-oracle' if arm.startswith('given') else root) / (arm + '.npz')
        if digest(path) != prior['old'][arm]:
            raise ValueError('Old arrays changed')
        with np.load(path) as src:
            stats[arm] = {k: src[k] for k in STATS}
    for name in ('soft', 'match'):
        a, b = ('soft_match', 'soft_erase') if name == 'soft' else ('match', 'match_erase')
        first = d.g[d.game[f], 3] == 1
        for k in STATS:
            np.testing.assert_array_equal(stats[a][k][first], stats[b][k][first])
    with (args.previous / 'scores.csv').open() as stream:
        for row in csv.DictReader(stream):
            arm = row['arm']
            if row['turn'] == row['context'] == 'all' and arm in stats:
                for k in STATS:
                    np.testing.assert_allclose(
                        stats[arm][k].mean(), float(row[k]), rtol=1e-7, atol=1e-8
                    )
    summarize(d, f, stats, args.out)
    save_json(
        args.out / 'receipt.json',
        dict(
            exploratory=True,
            signature=net.signature,
            selection=digest(args.selection),
            worlds=digest(args.worlds),
            previous=digest(args.previous / 'receipt.json'),
            sources=files(),
            frames=digest(root / 'frames.npy'),
            draws=DRAWS,
            seed=DRAW_SEED,
            count=len(f),
            seconds=time.monotonic() - t,
            arms=list(stats),
        ),
    )
    print('DONE', round(time.monotonic() - t, 2), flush=True)


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--fit', type=Path, default=Path('fit'))
    p.add_argument('--bank', type=Path, default=Path('lists'))
    p.add_argument('--selection', type=Path, default=Path('conditioning.json'))
    p.add_argument('--worlds', type=Path, default=Path('worlds.json'))
    p.add_argument('--previous', type=Path, default=Path('transfer'))
    p.add_argument('--out', type=Path, default=Path('exploratory'))
    run(p.parse_args())
