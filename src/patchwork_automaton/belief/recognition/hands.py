"""Supply different deck hypotheses to one unchanged hand decoder on matched positions."""

from collections import defaultdict
import argparse
from pathlib import Path
import os
import time
from types import SimpleNamespace

import numpy as np
import tensorflow as tf

from ..deck_sampling import pairs
from ..schema import MAX_UNIQUE, digest, read_json, save_json
from ..studies.benchmark import DRAWS, DRAW_SEED
from ..studies.core import Inputs, named_roles
from ..studies.forecast import Generator
from ..studies.ranked_hands import RankedHands
from ..studies.scoring import empirical, paired
from .answers import histogram
from .data import Dataset, files
from .posterior import MODES, Predictor, setting, top_names
from .report import list_ids, write
from .templates import best
from .worlds import distribution, panel, ranked, validate_selection

STATS = ('matched', 'count_score', 'any_hit', 'exact', 'cards', 'diversity', 'role_brier')


def select_lists(index, weights, coins):
    cdf = weights.cumsum(dtype=float)
    if not len(cdf) or cdf[-1] <= 0 or np.any(weights < 0):
        raise ValueError('Empty or invalid catalogue')
    return index[np.searchsorted(cdf / cdf[-1], coins, side='right')]


def proposals(d, f, engine, cal, strength, uniform):
    """Freeze all non-privileged list decisions before looking up the answers."""
    bank = engine.bank
    draws = defaultdict(list)
    points = defaultdict(list)
    for low in range(0, len(f), 128):
        subset = f[low : low + 128]
        x = d.inputs(subset)
        shown = d.p.public[subset]
        need = d.p.size[subset] - (shown > 0).sum(1)
        for mode in MODES:
            y = setting(x, mode)
            q, net, base, compatible = engine.combine(y, shown, cal, mode)
            if not compatible.all():
                raise ValueError('Primary panel expects supported positions')
            point = top_names(engine.space, q.copies, need)
            total = histogram(point, len(d.c.names)) + histogram(shown, len(d.c.names))
            for i, features in enumerate(y['extra']):
                s = shown[i]
                coins = uniform[low + i, :, 0]
                pick = ranked(bank, features, s, net.copies[i], base.copies[i])
                index, p = distribution(pick, strength[mode])
                draws[mode].append(select_lists(index, p, coins))
                if mode == 'event':
                    size, game, queue = map(int, features)
                    available, weight = bank.posterior(size, s[s > 0].tolist(), game, queue)
                    draws['prior'].append(select_lists(available, weight, coins))
                if mode in ('event', 'match'):
                    points[mode + '_point'].append(pairs(total[i]))
                if mode == 'match':
                    anchor, valid, repaired = best(bank, features, s, q.copies[i])
                    if not valid:
                        raise ValueError('Missing compatible anchor')
                    draws['match_anchor'].append(np.full(DRAWS, anchor, np.int32))
                    points['match_repaired'].append(repaired.main)
    return {k: np.asarray(a, np.int32) for k, a in draws.items()}, points


def pack(rows):
    width = max(MAX_UNIQUE, max(map(len, rows)))
    deck = np.zeros((len(rows), width, 2), np.int32)
    for j, row in enumerate(rows):
        deck[j, : len(row)] = row
    return deck


def draw_tables(old, decks):
    ids = tf.constant(decks[:, :, 0], tf.int32)
    m = old.base.model
    keys = m.list_embeddings(old.base.cards, ids, tf.constant(decks[:, :, 1], tf.float32))
    return Generator(SimpleNamespace(m=m, ids=ids, keys=keys), old.base.cards)


def simulate(d, f, old, gen, uniform, *, indices=None, decks=None, neutral=False):
    """Catalogue indices are already sampled with the first random number in each world."""
    if (indices is None) == (decks is None):
        raise ValueError('Supply a point list or sampled catalogue indices')
    output = defaultdict(list)
    role = named_roles(d.c)
    control = indices is None
    if control:
        gen = draw_tables(old, decks)
        indices = np.arange(len(f), dtype=np.int32)[:, None]
    else:
        decks = old.base.catalog.decks
    for low in range(0, len(f), 128):
        sl = slice(low, low + 128)
        sub = f[sl]
        z = d.p.context[sub]
        ix = indices[sl]
        lists = decks[ix]
        counts = histogram(d.p.public[sub], len(d.c.names))
        visible = counts[np.arange(len(sub))[:, None, None], lists[:, :, :, 0]]
        pool = (lists[:, :, :, 1] - visible).astype(np.float32)
        size = d.c.points[sub, 1].astype(np.int32)
        remaining = d.p.size[sub] - (d.p.public[sub] > 0).sum(axis=1)
        if (
            np.any(pool < 0)
            or np.any(pool.sum(2) != remaining[:, None])
            or np.any(lists[:, :, :, 1].sum(2) != d.p.size[sub, None])
        ):
            raise ValueError('Invalid inferred deck')
        u = uniform[sl].copy()
        if not control:
            # Consume the already-drawn list for world j exactly once.
            u[:, :, 0] = (np.arange(DRAWS) + 0.5) / DRAWS
        hand, selected = gen.draw(
            z,
            ix,
            pool,
            np.ones(ix.shape, np.float32),
            np.zeros_like(pool),
            size,
            u,
            tf.constant(neutral),
        )
        if not control:
            np.testing.assert_array_equal(selected.numpy().reshape(ix.shape), ix)
        labels = Inputs.truth(d, sub)
        scores = empirical(hand.numpy(), labels, role)
        for k in STATS:
            output[k].append(scores[k])
    return {k: np.concatenate(v) for k, v in output.items()}


def supplied_family(d, f, engine, uniform):
    """Privileged diagnostic. Assume a correct automatic game-one tag but no list."""
    bank = engine.bank
    target = engine.space.target(d)[d.game[f]]
    extra = d.inputs(f)['extra']
    ids = np.empty((len(f), DRAWS), np.int32)
    available = np.zeros(len(f), bool)
    for i, (feature, exposure) in enumerate(zip(extra, d.p.public[f], strict=True)):
        size, game, queue = map(int, feature)
        index, p = bank.posterior(size, exposure[exposure > 0].tolist(), game, queue)
        ok = (target[i] >= 0) & (bank.tags[index] == target[i])
        if ok.any():
            index, p = index[ok], p[ok]
            available[i] = True
        ids[i] = select_lists(index, p, uniform[i, :, 0])
    return ids, available


def partitions(d, f):
    g = d.game[f]
    first = d.g[g, 3] == 1
    earlier = (~first) & (d.earlier[g, 0] > 0).any(1)
    t = d.c.events[d.at[f], 0]
    _, known, _ = list_ids(d, f, 'all')
    hand = d.c.points[f, 1]
    shown = d.p.public[f]
    count = np.count_nonzero(shown, axis=1)
    spells = ((shown > 0) & ~d.land[shown]).any(1)
    for label, group in [
        ('all', t >= 0),
        ('first', first),
        ('later', ~first),
        ('with_game1', earlier),
        ('new', ~known),
        ('first_new', first & ~known),
        ('one_card', hand == 1),
        ('no_board', count == 0),
        ('lands', (count > 0) & ~spells),
        ('nonland', spells),
        ('first_no_board', first & (count == 0)),
        ('first_lands', first & (count > 0) & ~spells),
        ('first_nonland', first & spells),
    ]:
        for bucket, mask in [
            ('all', t >= 0),
            ('1-3', t <= 3),
            ('4-6', (t >= 4) & (t <= 6)),
            ('7+', t >= 7),
        ]:
            include = group & mask
            if include.any():
                yield label, bucket, include


def aggregate(d, f, stats, path):
    rows, contrasts = [], []
    for context, turn, ix in partitions(d, f):
        common = dict(context=context, turn=turn, n=int(ix.sum()))
        group = d.g[d.game[f[ix]], 1]
        blind = stats['history']['matched'][ix].mean()
        gap = stats['given_history']['matched'][ix].mean() - blind
        total = np.sum(stats['given_history']['matched'] - stats['history']['matched'])
        common.update(share=float(gap * ix.sum() / total) if abs(total) > 1e-8 else None)
        for arm, table in stats.items():
            value = {k: float(table[k][ix].mean()) for k in STATS}
            rows.append(
                dict(
                    **common,
                    arm=arm,
                    **value,
                    closed=(value['matched'] - blind) / gap if gap > 1e-5 else None,
                )
            )
            if context == turn == 'all':
                print(
                    arm,
                    round(value['matched'] * 100, 3),
                    round(value['count_score'], 5),
                    flush=True,
                )
            for base in ('history', 'rank', 'prior', 'event', 'match', 'given_history'):
                if arm == base:
                    continue
                for metric in ('matched', 'count_score', 'role_brier'):
                    delta = (table[metric] - stats[base][metric])[ix]
                    contrasts.append(
                        dict(**common, arm=arm, base=base, metric=metric, **paired(delta, group))
                    )
    write(path / 'scores.csv', rows)
    write(path / 'intervals.csv', contrasts)


def run(args):
    t = time.monotonic()
    tf.keras.utils.set_random_seed(42)
    tf.config.experimental.enable_op_determinism()
    tf.config.experimental.enable_tensor_float_32_execution(False)
    w = Path(os.environ['W'])
    d = Dataset()
    path = args.out
    path.mkdir(exist_ok=False, parents=True)
    engine = Predictor.load(args.fit, args.bank, d.c.traits, d.info['vocab'])
    cal = read_json(args.calibration)
    weights = read_json(args.worlds)
    strength = (
        validate_selection(weights, engine.signature) if not args.smoke else weights['strength']
    )
    old = RankedHands.load(w / 'trajectory_v1/weighted-hands')
    np.testing.assert_array_equal(engine.bank.cat.decks, old.base.catalog.decks)
    folder, f = panel(d, 1 if args.smoke else 2)
    rec = read_json(folder / 'receipt.json')
    if (
        engine.meta['inputs'] != d.hash
        or rec['inputs']['pack'] != digest(d.c.path / 'packed.json')
        or rec['draw_seed'] != DRAW_SEED
        or rec['draws'] != DRAWS
        or rec['files']['frames.npy'] != digest(folder / 'frames.npy')
    ):
        raise ValueError('Mismatched primary study')
    if not args.smoke:
        if len(f) != 12000 or cal['split'] != 1 or cal['smoke']:
            raise ValueError('Expected original test positions and frozen models')
        np.testing.assert_array_equal(f, np.load(w / 'test-oracle/frames.npy'))
    if args.smoke:
        f = f[: args.smoke]
    uniform = np.random.default_rng(DRAW_SEED).random(
        (len(f), DRAWS, int(d.c.points[f, 1].max()) + 1)
    )
    print('START', len(f), flush=True)
    draws, points = proposals(d, f, engine, cal, strength, uniform)
    print('PROPOSED', round(time.monotonic() - t, 1), flush=True)
    stats = {}
    for arm, index in draws.items():
        stats[arm] = simulate(d, f, old, old.draw, uniform, indices=index)
        print('DRAW', arm, round(time.monotonic() - t, 1), flush=True)
    for arm, mains in points.items():
        stats[arm] = simulate(d, f, old, None, uniform, decks=pack(mains))
        print('FIXED', arm, round(time.monotonic() - t, 1), flush=True)
    family_index, available = supplied_family(d, f, engine, uniform)
    stats['given_family'] = simulate(d, f, old, old.draw, uniform, indices=family_index)
    for key in STATS:
        np.testing.assert_array_equal(
            stats['given_family'][key][~available], stats['prior'][key][~available]
        )
    print('PRIVILEGED FAMILY SUPPORT', int(available.sum()), flush=True)
    hashes = {}
    for arm in ('history', 'rank', 'given_uniform', 'given_history'):
        if arm.startswith('given'):
            table = simulate(
                d,
                f,
                old,
                None,
                uniform,
                decks=d.c.decks_dense[d.game[f]],
                neutral=arm == 'given_uniform',
            )
            if args.smoke:
                stats[arm] = table
                continue
            data = w / 'test-oracle' / (arm + '.npz')
        else:
            data = folder / (arm + '.npz')
            if rec['files'][data.name] != digest(data):
                raise ValueError('Mismatched baseline')
        hashes[arm] = digest(data)
        with np.load(data) as orig:
            stats[arm] = {k: orig[k][: len(f)] for k in STATS}
        if arm.startswith('given'):
            for name, result in stats[arm].items():
                np.testing.assert_allclose(result, table[name], rtol=1e-6, atol=1e-7)
            print('REPRODUCED', arm, flush=True)
    aggregate(d, f, stats, path)
    save_json(
        path / 'receipt.json',
        dict(
            signature=engine.signature,
            selection=digest(args.calibration),
            worlds=digest(args.worlds),
            sources=files(),
            old=hashes,
            draws=DRAWS,
            seed=DRAW_SEED,
            frames=digest(folder / 'frames.npy'),
            positions=len(f),
            smoke=args.smoke,
            verified=not args.smoke,
            family_support=int(available.sum()),
            seconds=time.monotonic() - t,
        ),
    )
    print('DONE', round(time.monotonic() - t, 1), flush=True)


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--fit', type=Path, default=Path('fit'))
    p.add_argument('--bank', type=Path, default=Path('lists'))
    p.add_argument('--calibration', type=Path, default=Path('selection.json'))
    p.add_argument('--worlds', type=Path, default=Path('worlds.json'))
    p.add_argument('--out', type=Path, default=Path('transfer'))
    p.add_argument('--smoke', type=int, default=0)
    run(p.parse_args())
