"""Aggregate recognition by game progress, evidence and held-out registration status."""

import argparse
import csv
from pathlib import Path

import numpy as np

from ..schema import digest, read_json, save_json
from ..studies.scoring import paired
from .cohort import boundaries, games, progress
from .data import Dataset
from .public import QUEUES


def write(path, rows):
    if not rows:
        raise ValueError('No observations')
    with Path(path).open('w', newline='') as out:
        writer = csv.DictWriter(out, list(dict.fromkeys(k for r in rows for k in r)))
        writer.writeheader()
        writer.writerows(rows)


def interval(sample):
    arr = np.asarray(sample, dtype=float)
    ok = np.isfinite(arr)
    return float(arr[ok].mean()) if ok.any() else None


def list_ids(d, f, era):
    train = games(d, 0, era)
    a = d.c.decks_dense
    unique = {r.tobytes() for r in a[train]}
    # Both the corpus and bank store sorted (name, count) pairs with zero padding.
    g, inverse = np.unique(d.game[f], return_inverse=True)
    keys = [r.tobytes() for r in a[g]]
    index = {v: j for j, v in enumerate(dict.fromkeys(keys))}
    ids = np.array([index[k] for k in keys])[inverse]
    known = np.array([k in unique for k in keys])[inverse]
    return ids, known, len(unique)


def same_games(game, turn, allowed, last):
    ix = allowed & (turn >= 1) & (turn <= last)
    code = game[ix].astype(np.int64) * (last + 1) + turn[ix]
    if len(np.unique(code)) != len(code):
        raise ValueError('Duplicate turn in the same game')
    represented = np.bincount(game[ix], minlength=int(game.max()) + 1) == last
    return ix & represented[game]


def slices(d, f, supported, known):
    g = d.game[f]
    first = d.g[g, 3] == 1
    after = ~first
    previous = after & (d.earlier[g, 0] > 0).any(1)
    turn = progress(d, f)
    shown = d.p.public[f]
    visible = (shown != 0).sum(1)
    nonland = ((shown > 0) & ~d.land[shown]).any(1)
    fixed = same_games(g, turn, first & supported, 5)
    for context, mask in [
        ('first', first & supported),
        ('first_all', first),
        ('same5', fixed),
        ('seen_list', first & supported & known),
        ('new_list', first & supported & ~known),
        ('new_list_all', first & ~known),
        ('later', after & supported),
        ('later_all', after),
        ('with_game1', previous & supported),
        ('unsupported', first & ~supported),
    ]:
        if not mask.any():
            continue
        yield context, 'all', 'all', mask
        for t in range(1, 9):
            ix = mask & (np.minimum(turn, 8) == t)
            if ix.any():
                yield context, 'turn', str(t) if t < 8 else '8+', ix
        if context in ('first', 'first_all', 'new_list', 'later', 'with_game1'):
            for i, tag in enumerate(('0', '1', '2', '3-5', '6-9', '10+')):
                ix = mask & (np.searchsorted([1, 2, 3, 6, 10], visible, side='right') == i)
                if ix.any():
                    yield context, 'shown', tag, ix
        if context in ('first', 'first_all', 'new_list'):
            for stage, label in [
                (visible == 0, 'none'),
                ((visible > 0) & ~nonland, 'lands'),
                (nonland, 'nonland'),
            ]:
                ix = mask & (turn == 1) & stage
                if ix.any():
                    yield context, 'turn1', label, ix
            for q, label in enumerate(QUEUES):
                ix = mask & (d.labels['queue'][g] == q)
                if ix.any():
                    yield context, 'queue', label, ix


def per_list(arr, ids):
    index = np.unique(ids, return_inverse=True)[1]
    count = np.bincount(index)
    return float(np.mean(np.bincount(index, weights=arr) / count))


def aggregate(d, folder, tag, expect_split=2):
    info = read_json(folder / 'receipt.json')
    if info['split'] != expect_split or info['signature']['data'] != d.hash:
        raise ValueError('Unexpected split or input hashes')
    for name, sha in info['hashes'].items():
        if digest(folder / name) != sha:
            raise ValueError('Changed panel')
    f = np.load(folder / 'frames.npy')
    allowed = np.load(folder / 'supported.npy')
    era = info['signature']['era']
    if expect_split == 2:
        np.testing.assert_array_equal(f, boundaries(d, games(d, 2, era)))
    g = d.game[f]
    group = d.g[g, 1]
    ids, known, nbank = list_ids(d, f, era)
    if (~allowed & known).any():
        raise ValueError('Exact training registration missing from shortlist')
    labelled = d.labels['family'][g] >= 0
    exposed = (d.p.public[f] > 0).sum(1)
    data = {}
    for arm in info['arms']:
        with np.load(folder / (arm + '.npz')) as record:
            data[arm] = {k: record[k] for k in record.files}
        for k, v in data[arm].items():
            if len(v) != len(f):
                raise ValueError('Array length')
            if k.startswith('family_') or k == 'confidence':
                v[~labelled] = np.nan
        ok = (
            allowed
            if arm in ('prior', 'no_queue_prior', 'rank', 'rank_top', 'anchor')
            else np.ones(len(f), bool)
        )
        for metric in ('recovered', 'missed', 'exact', 'count_score'):
            if metric in data[arm] and not np.array_equal(np.isfinite(data[arm][metric]), ok):
                raise ValueError(f'Coverage mismatch in {arm} {metric}')
    score, intervals, reliability = [], [], []
    comparisons = [
        ('event', 'rank'),
        ('public', 'rank'),
        ('event', 'prior'),
        ('event', 'public'),
        ('prior', 'no_queue_prior'),
        ('network', 'prior'),
        ('event', 'network'),
        ('match', 'event'),
        ('event', 'rank_top'),
        ('repair', 'anchor'),
        ('repair', 'match'),
        ('anchor', 'rank_top'),
        ('prior', 'rank'),
    ]
    for context, axis, level, ix in slices(d, f, allowed, known):
        common = dict(
            panel=tag,
            context=context,
            axis=axis,
            level=level,
            positions=int(ix.sum()),
            games=len(np.unique(g[ix])),
            matches=len(np.unique(group[ix])),
            lists=len(np.unique(ids[ix])),
            available=float(allowed[ix].mean()),
            in_training=float(known[ix].mean()),
            shown=interval(exposed[ix]),
            unconfirmed=interval(d.p.size[f[ix]] - exposed[ix]),
        )
        have = {}
        for arm, vals in data.items():
            if not np.isfinite(vals['recovered'][ix]).all():
                continue
            have[arm] = {k: v[ix] for k, v in vals.items()}
            rec = have[arm]['recovered']
            info_row = {k: interval(v) for k, v in have[arm].items()}
            score.append(dict(**common, arm=arm, equal_list=per_list(rec, ids[ix]), **info_row))
            if (
                'confidence' not in vals
                or axis not in ('all', 'turn')
                or context not in ('first', 'first_all', 'new_list', 'later', 'with_game1')
            ):
                continue
            for low, high in [
                (0, 0.25),
                (0.25, 0.5),
                (0.5, 0.75),
                (0.75, 0.9),
                (0.9, 0.99),
                (0.99, 1.001),
            ]:
                p = vals['confidence']
                sub = ix & (p >= low) & (p < high)
                if sub.any():
                    reliability.append(
                        dict(
                            panel=tag,
                            context=context,
                            axis=axis,
                            level=level,
                            arm=arm,
                            lower=low,
                            upper=min(1, high),
                            positions=int(sub.sum()),
                            confidence=interval(p[sub]),
                            accuracy=interval(vals['family_hit'][sub]),
                            recovered=interval(vals['recovered'][sub]),
                            exact=interval(vals['exact'][sub]),
                        )
                    )
        for arm, base in comparisons:
            if arm not in have or base not in have:
                continue
            if arm == 'match' and context not in ('with_game1', 'later', 'later_all'):
                continue
            for k in (
                'recovered',
                'count_score',
                'family_hit',
                'novel_recall',
                'exact',
                'within_three',
                'draw',
            ):
                if k not in have[arm] or k not in have[base]:
                    continue
                diff = have[arm][k] - have[base][k]
                keep = np.isfinite(diff)
                if keep.sum() < 2:
                    continue
                intervals.append(
                    dict(
                        panel=tag,
                        context=context,
                        axis=axis,
                        level=level,
                        arm=arm,
                        base=base,
                        metric=k,
                        n=int(keep.sum()),
                        **paired(diff[keep], group[ix][keep]),
                    )
                )
    meta = dict(
        panel=tag,
        benchmark=digest(folder / 'receipt.json'),
        eligible=len(f),
        available=int(allowed.sum()),
        registrations=nbank,
        era=era,
        game_one=int((d.g[g, 3] == 1).sum()),
        included_labels=int(labelled.sum()) if 'family_hit' in data['event'] else 0,
    )
    print(tag, meta, flush=True)
    return score, intervals, reliability, meta


def report(args):
    d = Dataset()
    scores, comparisons, reliability, meta = [], [], [], []
    for path in args.input:
        s, c, r, m = aggregate(d, path, path.name, args.split)
        scores.extend(s)
        comparisons.extend(c)
        reliability.extend(r)
        meta.append(m)
    args.out.mkdir(exist_ok=False, parents=True)
    write(args.out / 'curves.csv', scores)
    write(args.out / 'paired.csv', comparisons)
    if reliability:
        write(args.out / 'confidence.csv', reliability)
    save_json(args.out / 'summary.json', dict(source=digest(Path(__file__)), panels=meta))


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--input', type=Path, nargs='+', required=True)
    p.add_argument('--out', type=Path, required=True)
    p.add_argument('--split', type=int, choices=(1, 2), default=2)
    report(p.parse_args())
