"""Score full mains, excluded known copies, evolution by turn and exact-list transfer."""

import argparse
from collections import defaultdict
import os
from pathlib import Path
import time

import numpy as np

from ..recognition.answers import Answers
from ..recognition.cohort import boundaries, progress
from ..recognition.data import Dataset
from ..recognition.posterior import MODES, setting
from ..recognition.report import interval, list_ids, same_games, write
from ..recognition.templates import best
from ..schema import digest, read_json, save_json
from ..studies.scoring import paired
from ..train import configure
from .calibrate import checked
from .predict import JointPredictor, frame_inputs


def references(previous, d, f):
    folder = previous / 'test'
    receipt = read_json(folder / 'receipt.json')
    if receipt['signature']['data'] != d.hash or receipt['split'] != 2 or receipt['smoke']:
        raise ValueError('Incompatible reference data')
    for name, h in receipt['hashes'].items():
        if digest(folder / name) != h:
            raise ValueError('Previous scores changed')
    np.testing.assert_array_equal(f, np.load(folder / 'frames.npy'))
    stats = {}
    for key in ('network', 'event', 'public', 'match', 'prior', 'repair'):
        with np.load(folder / (key + '.npz')) as a:
            stats['prior' if key == 'prior' else 'separate_' + key] = {k: a[k] for k in a.files}
    return stats, np.load(folder / 'supported.npy')


def score_batch(d, f, net, cal, target):
    x = frame_inputs(d, f)
    shown = d.p.public[f]
    distributions = {}
    for mode in MODES:
        y = setting(x, mode)
        a = net.read(y, shown)
        distributions['joint_' + mode] = a.consensus(y, cal[mode][0])
        if mode == 'event':
            distributions['joint_network'] = a.neural
        if mode == 'match':
            valid = a.compatible
    # The fallback is evaluated separately. Freeze every point estimate first.
    repaired = np.zeros((len(f), len(d.c.names)), np.int16)
    for j, extra in enumerate(x['extra']):
        _, ok, deck = best(net.bank, extra, shown[j], distributions['joint_match'].copies[j])
        if ok != valid[j]:
            raise ValueError('Different compatibility')
        for name, count in deck.main:
            repaired[j, name] = count
    ans = Answers(d, f, net.space, target)
    values = {k: ans.evaluate(v) for k, v in distributions.items()}
    if np.any(repaired < ans.known) or np.any(repaired.sum(1) != ans.size):
        raise ValueError('Repaired list lost a known copy')
    values['joint_repair'] = ans.score_counts(repaired - ans.known)
    return values, valid


def masks(d, f, valid):
    g = d.game[f]
    _, seen, _ = list_ids(d, f, 'all')
    first = d.g[g, 3] == 1
    turns = progress(d, f)
    same = same_games(g, turns, first, 5)
    for name, subset in [
        ('all', turns > 0),
        ('first', first),
        ('later', ~first),
        ('with_game1', (~first) & (d.earlier[g, 0] > 0).any(1)),
        ('known', seen),
        ('unseen', ~seen),
        ('first_unseen', first & ~seen),
        ('compatible', valid),
        ('unsupported', ~valid),
        ('through_five', same),
    ]:
        yield name, 'all', subset
        for turn in range(1, 11):
            mask = subset & (np.minimum(10, turns) == turn)
            if mask.any():
                yield name, str(turn) if turn < 10 else '10+', mask


def summarize(d, f, stats, valid, folder):
    rows, contrasts = [], []
    group = d.g[d.game[f], 1]
    for scope, turn, mask in masks(d, f, valid):
        if not mask.any():
            continue
        common = dict(
            group=scope, turn=turn, n=int(mask.sum()), matches=len(np.unique(group[mask]))
        )
        for arm, values in stats.items():
            ix = mask & np.isfinite(values['recovered'])
            if ix.any():
                rows.append(
                    dict(
                        **common,
                        arm=arm,
                        scored=int(ix.sum()),
                        **{k: interval(v[ix]) for k, v in values.items()},
                    )
                )
        for a, b in [
            *[('joint_' + k, 'separate_' + k) for k in (*MODES, 'network', 'repair')],
            ('joint_match', 'joint_event'),
            ('joint_match', 'joint_public'),
            ('joint_match', 'prior'),
            ('joint_event', 'joint_network'),
        ]:
            for metric in ('recovered', 'exact', 'count_score', 'family_hit', 'novel_recall'):
                if metric not in stats[a] or metric not in stats[b]:
                    continue
                diff = stats[a][metric] - stats[b][metric]
                ix = mask & np.isfinite(diff)
                if ix.any():
                    contrasts.append(
                        dict(
                            **common,
                            arm=a,
                            reference=b,
                            metric=metric,
                            scored=int(ix.sum()),
                            **paired(diff[ix], group[ix]),
                        )
                    )
    write(folder / 'scores.csv', rows)
    write(folder / 'paired.csv', contrasts)
    for row in rows:
        if row['turn'] == 'all' and row['group'] == 'all':
            print(
                row['arm'],
                row['scored'],
                round(row['recovered'], 6),
                round(row['exact'], 6),
                row.get('count_score'),
                flush=True,
            )


def run(args):
    configure(42)
    t = time.monotonic()
    d = Dataset(args.previous / 'features')
    net = JointPredictor.load(args.fit, args.bank, d.c.traits, d.info['vocab'])
    cal = checked(args.calibration, net.signature)
    f = boundaries(d, d.c.splits[2])
    if not np.all(d.split[d.game[f]] == 2) or net.signature['data'] != d.hash:
        raise ValueError('Expected the frozen test panel')
    stats, valid = references(args.previous, d, f)
    out = args.out
    out.mkdir(parents=True, exist_ok=False)
    target = net.space.target(d)
    parts = defaultdict(lambda: defaultdict(list))
    for lo in range(0, len(f), args.batch):
        s = slice(lo, lo + args.batch)
        batch, ok = score_batch(d, f[s], net, cal, target)
        np.testing.assert_array_equal(ok, valid[s])
        for arm, row in batch.items():
            for key, value in row.items():
                parts[arm][key].append(value)
        if (lo // args.batch) % 32 == 0:
            print('MAINS', lo + len(f[s]), len(f), round(time.monotonic() - t, 1), flush=True)
    for arm, values in parts.items():
        stats[arm] = {k: np.concatenate(v) for k, v in values.items()}
        np.savez(out / ('private_' + arm + '.npz'), **stats[arm])
    summarize(d, f, stats, valid, out)
    save_json(
        out / 'receipt.json',
        dict(
            signature=net.signature,
            split=2,
            positions=len(f),
            supported=int(valid.sum()),
            frames=digest(args.previous / 'test/frames.npy'),
            matches=len(np.unique(d.g[d.game[f], 1])),
            calibration=digest(args.calibration),
            source=digest(Path(__file__)),
            previous=digest(args.previous / 'test/receipt.json'),
            seconds=time.monotonic() - t,
        ),
    )
    print('DONE', round(time.monotonic() - t, 1))


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--previous', type=Path, default=Path(os.environ.get('O', '.')))
    p.add_argument('--fit', type=Path, default=Path('fit'))
    p.add_argument('--bank', type=Path, default=Path('lists'))
    p.add_argument('--calibration', type=Path, default=Path('calibration.json'))
    p.add_argument('--out', type=Path, default=Path('decks'))
    p.add_argument('--batch', type=int, default=160)
    run(p.parse_args())
