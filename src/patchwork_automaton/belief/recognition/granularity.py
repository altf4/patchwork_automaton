"""How informative is the supplied family label, compared with a broad style?"""

from collections import Counter
import csv
import os
from pathlib import Path
import time

import numpy as np
import tensorflow as tf
from ..schema import digest, read_json, save_json
from ..studies.benchmark import DRAW_SEED, DRAWS
from ..studies.ranked_hands import RankedHands
from ..studies.scoring import paired
from .data import Dataset
from .hands import STATS, partitions, select_lists, simulate, supplied_family
from .posterior import Predictor
from .report import write
from .worlds import panel


def styles(d, bank):
    train = np.flatnonzero(d.split == 0)
    lists, idx = np.unique(d.c.decks_dense[train], axis=0, return_inverse=True)
    np.testing.assert_array_equal(lists, bank.cat.decks)
    label = d.labels['macro'][train]
    tag = np.full(len(lists), -1, np.int32)
    votes = Counter(zip(idx.ravel(), label, strict=True))
    for (i, j), v in sorted(votes.items()):
        if j >= 0 and (tag[i] < 0 or votes[i, tag[i]] < v):
            tag[i] = j
    return tag


def run(dest):
    t = time.monotonic()
    tf.keras.utils.set_random_seed(42)
    tf.config.experimental.enable_op_determinism()
    tf.config.experimental.enable_tensor_float_32_execution(False)
    d = Dataset()
    w = Path(os.environ['W'])
    source, f = panel(d, 2)
    parent = read_json(Path('transfer/receipt.json'))
    engine = Predictor.load(Path('fit'), Path('lists'), d.c.traits, d.info['vocab'])
    if (
        not parent['verified']
        or parent['frames'] != digest(source / 'frames.npy')
        or parent['signature'] != engine.signature
        or parent['draws'] != DRAWS
    ):
        raise ValueError('Earlier hand study changed')
    bank = engine.bank
    old = RankedHands.load(w / 'trajectory_v1/weighted-hands')
    np.testing.assert_array_equal(bank.cat.decks, old.base.catalog.decks)
    coins = np.random.default_rng(DRAW_SEED).random(
        (len(f), DRAWS, int(d.c.points[f, 1].max()) + 1)
    )
    family = engine.space.target(d)[d.game[f]]
    style = d.labels['macro'][d.game[f]]
    broad = styles(d, bank)
    feat = d.inputs(f)['extra']
    methods = {'prior': None, 'given_style': (broad, style), 'given_family': (bank.tags, family)}
    draws = {k: np.empty((len(f), DRAWS), np.int32) for k in methods}
    support = {k: np.empty((len(f), 3), float) for k in methods}
    for i, (extra, shown) in enumerate(zip(feat, d.p.public[f], strict=True)):
        size, game, q = map(int, extra)
        ix, weight = bank.posterior(size, shown[shown > 0].tolist(), game, q)
        for arm, info in methods.items():
            ok = (
                np.ones(len(ix), bool)
                if info is None
                else (info[1][i] >= 0) & (info[0][ix] == info[1][i])
            )
            keep = ok if ok.any() else np.ones(len(ix), bool)
            p = weight[keep] / weight[keep].sum()
            support[arm][i] = [ok.sum(), 1 / (p @ p), p.max()]
            draws[arm][i] = select_lists(ix[keep], weight[keep], coins[i, :, 0])
    np.testing.assert_array_equal(draws['given_family'], supplied_family(d, f, engine, coins)[0])
    stats = {k: simulate(d, f, old, old.draw, coins, indices=ix) for k, ix in draws.items()}
    with Path('transfer/scores.csv').open() as stream:
        for r in csv.DictReader(stream):
            if r['context'] == r['turn'] == 'all' and r['arm'] in stats:
                for k in STATS:
                    np.testing.assert_allclose(stats[r['arm']][k].mean(), float(r[k]), atol=1e-7)
    with np.load(w / 'test-oracle/given_history.npz') as base:
        ref = base['matched']
    for arm, path in [
        ('history', source / 'history.npz'),
        ('random', source / 'random.npz'),
        ('given_uniform', w / 'test-oracle/given_uniform.npz'),
    ]:
        if arm != 'given_uniform' and read_json(source / 'receipt.json')['files'][
            path.name
        ] != digest(path):
            raise ValueError('Changed control')
        with np.load(path) as a:
            stats[arm] = {k: a[k] for k in STATS}
    groups = d.g[d.game[f], 1]
    rows = []
    for context, turn, sub in partitions(d, f):
        given = ref[sub].mean()
        prior = stats['prior']['matched'][sub].mean()
        for arm, values in stats.items():
            tags = {}
            if arm in support:
                count, ess, maxp = support[arm][sub].T
                tags = dict(
                    available=float((count > 0).mean()),
                    one_possible=float((count == 1).mean()),
                    median_candidates=float(np.median(count)),
                    median_effective=float(np.median(ess)),
                    top_weight=float(maxp.mean()),
                )
            score = {k: float(v[sub].mean()) for k, v in values.items()}
            interval = paired(values['matched'][sub] - stats['prior']['matched'][sub], groups[sub])
            rows.append(
                dict(
                    context=context,
                    turn=turn,
                    n=int(sub.sum()),
                    arm=arm,
                    **score,
                    **tags,
                    **interval,
                    share_vs_prior=float((score['matched'] - prior) / (given - prior))
                    if given - prior > 1e-5
                    else None,
                )
            )
            if context == turn == 'all':
                print(arm, round(score['matched'] * 100, 4), tags, flush=True)
    dest.mkdir(exist_ok=False, parents=True)
    write(dest / 'scores.csv', rows)
    save_json(
        dest / 'receipt.json',
        dict(
            diagnostic=True,
            inputs=engine.signature,
            positions=len(f),
            styles=len(np.unique(broad[broad >= 0])),
            families=len(engine.space.labels),
            previous=digest(Path('transfer/receipt.json')),
            source=digest(Path(__file__)),
            seconds=time.monotonic() - t,
        ),
    )


if __name__ == '__main__':
    run(Path('granularity'))
