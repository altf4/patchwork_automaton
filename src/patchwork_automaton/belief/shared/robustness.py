"""Estimate sensitivity to repeated decks and contributors using paired forecasts."""

from pathlib import Path
import csv
import os

import numpy as np

from ..recognition.data import Dataset
from ..recognition.report import list_ids, write
from ..recognition.worlds import panel
from ..schema import digest, read_json, save_json
from ..studies.scoring import paired


def contributor_groups(d):
    """Return anonymous grouping integers for uncertainty estimates only."""
    keys = {}
    for name, h in d.info['audit'].items():
        source = Path(os.environ['I']) / 'volunteer-audit' / name
        if digest(source) != h:
            raise ValueError('Changed cohort')
        with source.open() as stream:
            for row in csv.DictReader(stream, delimiter='\t'):
                if keys.setdefault(int(row['i']), row['pilot']) != row['pilot']:
                    raise ValueError('Inconsistent contributor')
    return np.unique([keys[int(i)] for i in d.g[:, 0]], return_inverse=True)[1]


def compare(d, source, f, stats, comparisons):
    g = d.game[f]
    lists, known, _ = list_ids(d, f, 'all')
    matches = d.g[g, 1]
    new = ~np.isin(source[g], source[d.c.splits[0]])
    records = []
    for a, b, k in comparisons:
        x = stats[a][k].astype(float)
        y = stats[b][k].astype(float)
        for section, mask in [
            ('all', g >= 0),
            ('known_list', known),
            ('novel_list', ~known),
            ('novel_contributor', new),
        ]:
            valid = mask & np.isfinite(x) & np.isfinite(y)
            if valid.sum() < 20:
                continue
            for unit, group in [('match', matches), ('main', lists), ('contributor', source[g])]:
                ix = np.unique(group[valid], return_inverse=True)[1]
                n = np.bincount(ix)
                old = np.bincount(ix, weights=y[valid]) / n
                joint = np.bincount(ix, weights=x[valid]) / n
                change = paired(x[valid] - y[valid], ix, indexed=True)
                records.append(
                    dict(
                        arm=a,
                        reference=b,
                        metric=k,
                        section=section,
                        n=int(valid.sum()),
                        unit=unit,
                        mean=float(x[valid].mean()),
                        previous=float(y[valid].mean()),
                        equal_mean=float(joint.mean()),
                        equal_previous=float(old.mean()),
                        equal_delta=float((joint - old).mean()),
                        **change,
                    )
                )
    return records


def run():
    previous = Path(os.environ['O'])
    d = Dataset(previous / 'features')
    source = contributor_groups(d)
    hand = read_json('hands/receipt.json')
    main = read_json('decks/receipt.json')
    if main['signature'] != hand['signature'] or main['signature']['data'] != d.hash:
        raise ValueError('Expected the same trained observer')
    root, f = panel(d, 2)
    if digest(root / 'frames.npy') != hand['frames']:
        raise ValueError('Different hands')
    with np.load('hands/private.npz') as raw:
        np.testing.assert_array_equal(f, raw['frames'])
        scores = {
            arm: {k: raw[arm + '_' + k] for k in ('matched', 'count_score')} for arm in hand['arms']
        }
    rows = compare(
        d,
        source,
        f,
        scores,
        [
            (a, b, k)
            for a, b in (
                ('joint', 'separate'),
                ('joint', 'history'),
                ('given_joint', 'joint'),
                ('given_joint', 'given_history'),
                ('given_joint', 'joint_inventory'),
            )
            for k in ('matched', 'count_score')
        ],
    )
    file = previous / 'test/frames.npy'
    if digest(file) != main['frames']:
        raise ValueError('Different boundaries')
    f = np.load(file)
    scores = {}
    for arm, path in [
        ('joint_match', Path('decks/private_joint_match.npz')),
        ('separate_match', previous / 'test/match.npz'),
    ]:
        with np.load(path) as data:
            scores[arm] = {k: data[k] for k in ('recovered', 'count_score', 'exact')}
    rows.extend(
        compare(
            d,
            source,
            f,
            scores,
            [('joint_match', 'separate_match', k) for k in ('recovered', 'count_score', 'exact')],
        )
    )
    write('sensitivity.csv', rows)
    save_json(
        'sensitivity.json',
        dict(
            hands=digest('hands/receipt.json'),
            decks=digest('decks/receipt.json'),
            source=digest(Path(__file__)),
            rows=len(rows),
        ),
    )
    for row in rows:
        if (
            row['section'] == 'all'
            and row['arm'] == 'joint'
            and row['reference'] == 'separate'
            and row['metric'] == 'matched'
        ):
            print(
                row['unit'],
                row['clusters'],
                row['delta'],
                row['low'],
                row['high'],
                row['equal_delta'],
            )


if __name__ == '__main__':
    run()
