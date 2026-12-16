"""Aggregate paired scores without exporting per-match, per-hand or per-deck data."""

import argparse
import csv
from pathlib import Path
from statistics import NormalDist

import numpy as np

from ..schema import digest, read_json, save_json
from .core import Inputs, TASKS, source_hashes
from .hand import ARMS
from .scoring import paired

PRINCIPAL = ('hard', 'rank', 'attention', 'tactical', 'particle', 'slots')
ENDPOINTS = ('matched', 'count_score')
Z = NormalDist().inv_cdf(1.0 - 0.05 / (2 * len(PRINCIPAL) * len(ENDPOINTS)))
ARM_PAIRS = [
    *((a, 'control') for a in ARMS if a != 'control'),
    ('rank', 'rank_initial'),
    ('rank', 'rank_only'),
    ('rank_only', 'rank_initial'),
    ('particle', 'frequency'),
    ('untempered', 'particle'),
    ('uniform_filter', 'uniform'),
    ('uniform_frequency', 'uniform'),
    ('uniform_filter', 'uniform_frequency'),
    ('forward', 'forward_prior'),
    ('forward', 'particle'),
    ('closest_256', 'closest_64'),
    ('given_history', 'given_uniform'),
    ('every_rank', 'every_history'),
    ('every_rank_only', 'every_history'),
    ('every_rank', 'wide_rank'),
    ('every_rank', 'rank'),
    ('every_rank_only', 'rank_only'),
    ('closest_64', 'rank'),
    ('closest_256', 'wide_rank'),
    ('every_rank_only', 'wide_rank_only'),
    ('wide_rank', 'wide_history'),
    ('wide_rank_only', 'wide_history'),
    ('wide_rank', 'rank'),
    ('wide_rank_only', 'rank_only'),
    ('wide_rank', 'wide_rank_only'),
    ('joint_rank', 'rank_only'),
    ('joint_rank', 'joint_hand'),
    ('joint_hand', 'joint'),
]


def write_csv(path, rows):
    fields = list(dict.fromkeys(key for row in rows for key in row))
    with path.open('w', newline='') as out:
        writer = csv.DictWriter(out, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def read_npz(path):
    with np.load(path, allow_pickle=False) as dat:
        return dict(dat)


def inspect_forecasts(d, folder, split):
    meta = read_json(folder / 'receipt.json')
    if meta['inputs'] != d.meta or meta['split'] != split or meta.get('smoke', False):
        raise ValueError('Inconsistent frozen inputs')
    for name, expected in meta.get('files', {}).items():
        if digest(folder / name) != expected:
            raise ValueError('Prediction checksum mismatch')
    f = np.load(folder / 'frames.npy')
    if len(np.unique(f)) != len(f) or np.any(d.split[f] != split) or meta['positions'] != len(f):
        raise ValueError('Invalid evaluation population')
    return f, {key: read_npz(folder / (key + '.npz')) for key in meta['means']}


def groups(d, frames, panel, predictions):
    c = d.c
    game = c.games_for_frame[frames]
    match = c.games[game, 1]
    flags = c.points[frames, 4]
    hand = c.points[frames, 1]
    turn = c.events[d.now[frames], 0]
    public = np.count_nonzero(d.public.public[frames], axis=1)
    masks = dict(
        all=np.ones(len(game), bool),
        early=turn <= 3,
        middle=(turn >= 4) & (turn <= 6),
        late=turn >= 7,
        no_exposed=public == 0,
        exposed=public > 0,
    )
    if panel != 'one':
        masks.update(one=hand == 1, multiple=hand > 1)
    masks.update(
        fresh=(hand == 1) & ((flags & 1) != 0), held_count=(hand == 1) & ((flags & 2) != 0)
    )
    if panel == 'one':
        # A recurring singleton is a weaker public condition than a fixed hand
        # size throughout two turns. The latter may have no examples at all.
        times = frames[:, None] + np.arange(-4, 1)
        times = np.maximum(times, 0)
        states = c.events[d.now[times]]
        # Main, end, main, end, main (or the reverse parity).
        aligned = (states[:, :, 1] == states[:, -1:, 1]) == (np.arange(5)[None, :] % 2 == 0)
        complete = (
            aligned.all(1)
            & (c.games_for_frame[times[:, 0]] == game)
            & (states[:, 0, 0] + 2 == turn)
        )
        since_empty = np.cumsum(c.events[:, 5] == 0, dtype=np.int32)
        same_span = since_empty[d.now[frames]] == since_empty[d.now[times[:, 0]]]
        again = complete & same_span & (states[:, 0, 5] == 1)
        # Post-prediction, label-only check. A repeated name need not be the same copy.
        names = d.truth(frames)[:, 0]
        occurrences = d.truth(times.ravel()).reshape(len(frames), 5, -1)
        still = (occurrences == names[:, None, None]).any(2).all(1)
        masks.update(
            single_again=again,
            single_again_same_name=again & still,
            single_again_changed=again & ~still,
            span_two_turns=complete & same_span,
        )
    if panel == 'primary' and len(np.unique(match)) != len(frames):
        raise ValueError('Expected one primary position per match')
    if panel != 'known':
        available = {row.tobytes() for row in d.catalog.decks}
        games, idx = np.unique(game, return_inverse=True)
        seen = np.array([deck.tobytes() in available for deck in c.decks_dense[games]])[idx]
        masks.update(registered=seen, novel=~seen)
        if 'support' in predictions['history']:
            exact = predictions['history']['support'] > 0
            masks.update(actual_candidate=exact, missing_candidate=~exact)
    if 'particle' in predictions:
        used = predictions['particle']['steps'] > 0
        spent = predictions['particle']['exposed'] > 0
        masks.update(update=used, no_update=~used, spent=spent, no_spend=used & ~spent)
    if panel == 'known':
        masks.update(comparable=predictions['history']['comparable'] > 0)
    return match, masks


def compare(panel, values, match, masks):
    absolute = []
    pairs = []
    for group, mask in masks.items():
        n = int(mask.sum())
        if n < 2:
            continue
        distinct, code = np.unique(match[mask], return_inverse=True)
        if len(distinct) < 2:
            continue
        info = dict(panel=panel, group=group, positions=n, matches=len(distinct))
        scores = {}
        selected = {}
        for arm, data in values.items():
            selected[arm] = {
                key: v[mask].astype(float, copy=False)
                for key, v in data.items()
                if not key.startswith('swap') or group == 'comparable'
            }
            scores[arm] = {key: float(v.mean()) for key, v in selected[arm].items()}
            if not np.isfinite(list(scores[arm].values())).all():
                raise ValueError(arm)
            absolute.append(dict(**info, arm=arm, **scores[arm]))
        for arm, ref in [(k, 'history') for k in values if k != 'history'] + ARM_PAIRS:
            if arm not in values or ref not in values:
                continue
            keys = (set(selected[arm]) & set(selected[ref])) - {
                'support',
                'comparable',
                'steps',
                'draws',
                'exposed',
                'min_ess',
                'ancestry',
                'intermediate',
            }
            for key in sorted(keys):
                delta = selected[arm][key] - selected[ref][key]
                out = paired(delta, code, indexed=True)
                row = dict(
                    **info,
                    arm=arm,
                    reference=ref,
                    metric=key,
                    score=scores[arm][key],
                    baseline=scores[ref][key],
                    **out,
                )
                if (
                    panel == 'primary'
                    and group == 'all'
                    and ref == 'history'
                    and arm in PRINCIPAL
                    and key in ENDPOINTS
                ):
                    row.update(
                        simultaneous_low=out['delta'] - Z * out['se'],
                        simultaneous_high=out['delta'] + Z * out['se'],
                    )
                pairs.append(row)
    return absolute, pairs


def run(args):
    d = Inputs()
    out = args.out
    out.mkdir(parents=True, exist_ok=False)
    all_rows = []
    all_pairs = []
    report = dict(
        source=source_hashes(),
        inputs=d.meta,
        arms=PRINCIPAL,
        endpoints=ENDPOINTS,
        simultaneous_z=Z,
        populations={},
        roles=TASKS,
    )
    for panel in args.panels:
        source = args.forecasts / panel if panel != 'known' else args.known
        frames, values = inspect_forecasts(d, source, 2)
        if args.joint and panel != 'known':
            j, novel = inspect_forecasts(d, args.joint / panel, 2)
            np.testing.assert_array_equal(j, frames)
            values.update(novel)
        if args.complete and panel == 'primary':
            j, more = inspect_forecasts(d, args.complete, 2)
            np.testing.assert_array_equal(j, frames)
            values.update({'every_' + key: v for key, v in more.items()})
        if args.oracle and panel == 'primary':
            j, more = inspect_forecasts(d, args.oracle, 2)
            np.testing.assert_array_equal(j, frames)
            values.update(more)
        if args.wide and panel in ('primary', 'full'):
            j, more = inspect_forecasts(d, args.wide / panel, 2)
            np.testing.assert_array_equal(j, frames)
            if panel == 'full':
                np.testing.assert_allclose(
                    more['history']['nll'].mean(), 3.8349382999629316, atol=3e-5
                )
            values.update({'wide_' + key: v for key, v in more.items()})
        if panel in ('primary', 'one'):
            paths = [
                (args.filter, ('particle', 'frequency', 'untempered')),
                (args.flat, ('uniform', 'uniform_filter', 'uniform_frequency')),
            ]
            if args.forward:
                paths.append((args.forward, ('forward_prior', 'forward')))
            for directory, arms in paths:
                meta = read_json(directory / 'receipt.json')
                if (
                    meta['split'] != 2
                    or meta['inputs'] != d.meta
                    or (
                        directory != args.flat and meta['groups'][panel]['positions'] != len(frames)
                    )
                ):
                    raise ValueError('Filter inputs changed')
                for key in arms:
                    result = read_npz(directory / panel / (key + '.npz'))
                    for field, val in meta['groups'][panel][key].items():
                        np.testing.assert_allclose(result[field].mean(), val, atol=1e-9)
                    values[key] = result
            np.testing.assert_array_equal(
                values['particle']['matched'][values['particle']['steps'] == 0],
                values['history']['matched'][values['particle']['steps'] == 0],
            )
        if panel == 'primary':
            # Prior published results. Allow a single changed draw from floating-point rounding.
            if len(frames) != 12000:
                raise ValueError('Unexpected sample')
            for key, expected in [
                ('history', 0.16641553147734786),
                ('random', 0.13990214482060184),
            ]:
                np.testing.assert_allclose(
                    values[key]['matched'].mean(), expected, atol=2.0 / (12000 * 64)
                )
        if panel == 'full':
            np.testing.assert_allclose(
                values['history']['nll'].mean(), 3.931842892551309, atol=3e-5
            )
            np.testing.assert_allclose(
                values['history']['hit'].mean(), 0.1976512063592026, atol=2e-6
            )
        if panel == 'known':
            np.testing.assert_allclose(
                values['history']['nll'].mean(), 2.7971205218195574, atol=3e-5
            )
        match, masks = groups(d, frames, panel, values)
        report['populations'][panel] = dict(
            positions=len(frames),
            matches=len(np.unique(match)),
            group_counts={k: int(v.sum()) for k, v in masks.items()},
            hands=float(d.c.points[frames, 1].mean()),
            source=digest(source / 'receipt.json'),
        )
        absolute, pairs = compare(panel, values, match, masks)
        all_rows.extend(absolute)
        all_pairs.extend(pairs)
        print('SUMMARY', panel, report['populations'][panel], flush=True)
        if panel == 'primary':
            for row in pairs:
                if 'simultaneous_low' in row:
                    print(
                        row['arm'],
                        row['metric'],
                        *[
                            round(row[key], 7)
                            for key in (
                                'score',
                                'delta',
                                'low',
                                'high',
                                'simultaneous_low',
                                'simultaneous_high',
                            )
                        ],
                        flush=True,
                    )
    primary = [row for row in all_pairs if 'simultaneous_low' in row]
    if 'primary' in args.panels and len(primary) != len(PRINCIPAL) * len(ENDPOINTS):
        raise ValueError('Missing primary contrasts')
    write_csv(out / 'scores.csv', all_rows)
    write_csv(out / 'paired.csv', all_pairs)
    write_csv(out / 'primary.csv', primary)
    save_json(out / 'summary.json', report)


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--out', type=Path, required=True)
    p.add_argument('--panels', nargs='+', default=['primary', 'one', 'full', 'known'])
    p.add_argument('--forecasts', type=Path, default=Path('test'))
    p.add_argument('--known', type=Path, default=Path('test-known'))
    p.add_argument('--filter', type=Path, default=Path('test-filter'))
    p.add_argument('--flat', type=Path, default=Path('test-flat'))
    p.add_argument('--complete', type=Path)
    p.add_argument('--wide', type=Path)
    p.add_argument('--oracle', type=Path)
    p.add_argument('--forward', type=Path)
    p.add_argument('--joint', type=Path)
    run(p.parse_args())
