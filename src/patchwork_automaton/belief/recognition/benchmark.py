"""Paired recognition checks at each opposing end step. Local output stays on the training host."""

from collections import defaultdict
from pathlib import Path
import argparse
import time

import numpy as np
import tensorflow as tf

from ..schema import digest, read_json, save_json
from .cohort import boundaries, games, progress
from .data import Dataset, files
from .answers import Answers, hits
from .baseline import Reference
from .posterior import Predictor, setting
from .templates import best


def endpoints(d, frames, engine, calibration, targets, reference, with_templates):
    full = d.inputs(frames)
    shown = d.p.public[frames]
    forecasts = {}
    for mode in ('public', 'event', 'match'):
        x = setting(full, mode)
        combined, neural, prior, valid = engine.combine(x, shown, calibration, mode)
        forecasts[mode] = combined
        if mode == 'public':
            forecasts['no_queue_prior'] = prior
        if mode == 'event':
            forecasts['network'] = neural
            forecasts['prior'] = prior
    if reference is not None:
        ranked, chosen, ok, _, _ = reference.batch(frames)
        np.testing.assert_array_equal(valid, ok)
        forecasts['rank'] = ranked
    # Commit all forecasts before constructing per-prediction labels.
    bank = engine.bank
    n = len(frames)
    if with_templates:
        edits = np.zeros((n, len(d.c.names)), np.int16)
        anchors = np.zeros(n, np.int32)
        for j in range(n):
            ix, supported, deck = best(
                bank, full['extra'][j], shown[j], forecasts['match'].copies[j]
            )
            if supported != valid[j]:
                raise ValueError('Compatibility differs')
            anchors[j] = ix
            for card, q in deck.main:
                edits[j, card] = q
    ans = Answers(d, frames, engine.space, targets)
    results = {}
    for name, distribution in forecasts.items():
        values = ans.evaluate(distribution)
        if name in ('no_queue_prior', 'prior', 'rank'):
            # For distributions over complete lists the sum of threshold
            # probabilities over true residual cards is expected sample overlap.
            values['draw'] = hits(distribution.copies, ans.tokens) / ans.count
            for k in values:
                values[k][~valid] = np.nan
        results[name] = values
    if reference is not None:
        pred = bank.cat.copies[:, chosen].T.astype(np.int32) - ans.known
        rows = ans.score_counts(pred)
        for k in rows:
            rows[k][~valid] = np.nan
        results['rank_top'] = rows
    if with_templates:
        base = bank.cat.copies[:, anchors].T.astype(np.int32) - ans.known
        rows = ans.score_counts(base)
        for k in rows:
            rows[k][~valid] = np.nan
        results['anchor'] = rows
        if (edits < ans.known).any() or np.any(edits.sum(1) != ans.size):
            raise ValueError('Violation of public copies or size')
        results['repair'] = ans.score_counts(edits - ans.known)
    return results, valid


def save(dest, data):
    np.savez(dest, **{k: np.concatenate(x) for k, x in data.items()})


def run(args):
    tf.keras.utils.set_random_seed(42)
    start = time.monotonic()
    d = Dataset()
    cal = read_json(args.calibration)
    engine = Predictor.load(args.fit, args.bank, d.c.traits, d.info['vocab'])
    if engine.meta['inputs'] != d.hash or cal['split'] != 1 or engine.meta['options']['smoke']:
        raise ValueError('Incorrect calibration')
    if args.split == 2 and (cal['smoke'] or args.smoke or args.skip_templates):
        raise ValueError('Use complete trained models for test')
    era = engine.signature['era']
    reference = Reference(d, engine.bank, args.split) if era == 'all' else None
    gameset = games(d, args.split, era)
    f = boundaries(d, gameset)
    if args.smoke:
        f = np.sort(np.random.default_rng(91).choice(f, args.smoke, replace=False))
    if not np.all(d.split[d.game[f]] == args.split):
        raise ValueError('Split error')
    output = args.out
    output.mkdir(exist_ok=False, parents=True)
    targets = engine.space.target(d)
    vectors = defaultdict(lambda: defaultdict(list))
    ok = []
    for i in range(0, len(f), args.batch):
        ix = f[i : i + args.batch]
        group, valid = endpoints(d, ix, engine, cal, targets, reference, not args.skip_templates)
        ok.append(valid)
        for arm, values in group.items():
            for k, v in values.items():
                vectors[arm][k].append(v)
        if not i or (i // args.batch + 1) % 32 == 0:
            print('SCORE', i + len(ix), len(f), round(time.monotonic() - start, 2), flush=True)
    valid = np.concatenate(ok)
    subset = (d.g[d.game[f], 3] == 1) & valid
    turn = progress(d, f)
    for arm, values in vectors.items():
        save(output / arm, values)
        hit = np.concatenate(values['recovered'])
        score = np.concatenate(values['count_score']) if 'count_score' in values else None
        m = [100 * hit[subset & (turn == j)].mean() for j in range(1, 6)]
        print(
            arm,
            'G1',
            ' '.join(f'{n:.2f}' for n in m),
            'brier',
            round(score[subset].mean(), 5) if score is not None else '-',
            flush=True,
        )
    np.save(output / 'frames.npy', f)
    np.save(output / 'supported.npy', valid)
    save_json(
        output / 'receipt.json',
        dict(
            signature=engine.signature,
            calibration=digest(args.calibration),
            sources=files(),
            old=reference.rank_hash if reference else None,
            split=args.split,
            smoke=args.smoke,
            positions=len(f),
            supported=int(valid.sum()),
            matches=len(np.unique(d.g[d.game[f], 1])),
            arms=sorted(vectors),
            seconds=time.monotonic() - start,
            hashes={p.name: digest(p) for p in sorted(output.glob('*.np*'))},
        ),
    )
    print('DONE', len(f), int(valid.sum()), round(time.monotonic() - start, 1), flush=True)


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--fit', type=Path, required=True)
    p.add_argument('--bank', type=Path, required=True)
    p.add_argument('--calibration', type=Path, required=True)
    p.add_argument('--out', type=Path, required=True)
    p.add_argument('--split', type=int, required=True, choices=[1, 2])
    p.add_argument('--smoke', type=int, default=0)
    p.add_argument('--batch', type=int, default=160)
    p.add_argument('--skip-templates', action='store_true')
    run(p.parse_args())
