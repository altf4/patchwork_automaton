"""Replay each December test day with training-fold registrations from prior days only."""

from collections import defaultdict
from datetime import date
import argparse
import gc
from pathlib import Path
import time

import numpy as np
import tensorflow as tf

from patchwork_automaton.belief.schema import digest, read_json, save_json
from patchwork_automaton.belief.recognition.answers import Answers
from patchwork_automaton.belief.recognition.bank import Bank
from patchwork_automaton.belief.recognition.cohort import CUTOFF, games, boundaries, progress
from patchwork_automaton.belief.recognition.data import Dataset
from patchwork_automaton.belief.recognition.posterior import (
    Distribution,
    Predictor,
    labels_for,
    setting,
)
from patchwork_automaton.belief.recognition.public import QUEUES
from patchwork_automaton.belief.recognition.report import list_ids, per_list, write
from patchwork_automaton.belief.recognition.space import Space
from patchwork_automaton.belief.studies.scoring import paired

HALF_LIFE_DAYS = 14
METRICS = ('recovered', 'exact', 'within_three', 'missed', 'count_score', 'novel_recall')


def eligible(d):
    # If a match crosses midnight it enters only after its last recorded day.
    group = d.g[:, 1]
    day = d.labels['day']
    last = np.zeros(int(group.max()) + 1, np.int32)
    np.maximum.at(last, group, day)
    train = games(d, 0, 'all')
    dates = last[group[train]]
    np.testing.assert_array_equal(train[dates < CUTOFF], games(d, 0, 'before'))
    if np.intersect1d(group[train], group[d.split != 0]).size:
        raise ValueError('Split contamination')
    return train, dates


def fresh(d, ids, orig, day=None, recent=False):
    """Fit frequencies only. Do not read any family targets."""
    if np.any(d.split[ids] != 0):
        raise ValueError('Training only')
    if day is not None and np.any(d.labels['day'][ids] >= day):
        raise ValueError('Same-day observation')
    space = Space.learn(d, ids, cards_only=True)
    if np.any(orig.caps > space.caps):
        raise ValueError('A newer catalogue must retain old support')
    decks, inverse = np.unique(d.c.decks_dense[ids], axis=0, return_inverse=True)
    tags = np.full(len(decks), -1, np.int32)
    pop = np.zeros((2, len(QUEUES), len(decks)), float)
    val = np.exp2((d.labels['day'][ids] - day) / HALF_LIFE_DAYS) if recent else 1.0
    np.add.at(
        pop, ((d.g[ids, 3] > 1).astype(np.int32), d.labels['queue'][ids], inverse.ravel()), val
    )
    mapping = space.offset[orig.name] + orig.k - 1
    np.testing.assert_array_equal(space.name[mapping], orig.name)
    np.testing.assert_array_equal(space.k[mapping], orig.k)
    return space, Bank(space, decks, pop, tags), mapping


def evaluate(d, net, cal, frames, bank, space, mapping):
    """Keep learned parameters, blended weights and card logits exactly frozen."""
    version = Predictor(space, None, None, bank)
    weight = np.asarray(cal['weights']['event'], np.float32)
    dummy = np.full(len(d.g), -1, np.int32)
    result = defaultdict(list)
    for low in range(0, len(frames), 128):
        piece = frames[low : low + 128]
        x = setting(d.inputs(piece), 'event')
        shown = d.p.public[piece]
        pred = net.neural(x, shown)
        base = version.catalogue(x, shown)
        valid = base.family.sum(1) > 0.0
        w = weight[labels_for(x), 0:1].copy()
        w[~valid] = 1.0
        lifted = np.zeros_like(base.copies)
        lifted[:, mapping] = pred.copies
        estimate = base.copies + (lifted - base.copies) * w
        needed = d.p.size[piece] - np.count_nonzero(shown, axis=1)
        np.testing.assert_allclose(estimate.sum(1, dtype=float), needed, atol=0.004, rtol=1e-6)
        answer = Answers(d, piece, space, dummy)
        record = answer.evaluate(Distribution(estimate, base.family))
        for key in METRICS:
            result[key].append(record[key])
        result['available'].append(valid.astype(float))
    return {k: np.concatenate(v) for k, v in result.items()}


def predict(d, engine, cal, f, train, dates, day, model):
    start = time.monotonic()
    if model in ('frozen', 'mixed_lists'):
        by_day = [(None, np.arange(len(f)))]
    else:
        by_day = [(int(k), np.flatnonzero(day == k)) for k in np.unique(day)]
    out = {}
    receipt = []
    for cutoff, ix in by_day:
        end = CUTOFF if model == 'frozen' else cutoff
        group = train if model == 'mixed_lists' else train[dates < end]
        space, bank, mapping = fresh(d, group, engine.space, end, model == 'recent')
        forecast = evaluate(d, engine, cal, f[ix], bank, space, mapping)
        for metric, arr in forecast.items():
            if metric not in out:
                out[metric] = np.zeros(len(f))
            out[metric][ix] = arr
        receipt.append(
            dict(
                date=date.fromordinal(cutoff).isoformat() if cutoff else model,
                max_input=date.fromordinal(int(d.labels['day'][group].max())).isoformat(),
                n=len(ix),
                training_games=len(group),
                unique_training_mains=len(bank.tags),
                supported=int(forecast['available'].sum()),
            )
        )
        bank.summary.cache_clear()
        bank.cat.compatible.cache_clear()
        del bank, space
        gc.collect()
    if sum(r['n'] for r in receipt) != len(f):
        raise ValueError('Coverage')
    print(model, len(f), round(time.monotonic() - start, 1), flush=True)
    return out, receipt


def summarize(d, f, values, out):
    group = d.g[d.game[f], 1]
    turns = progress(d, f)
    ids, old = list_ids(d, f, 'before')[:2]
    day = d.labels['day'][d.game[f]]
    scores = []
    deltas = []
    for context, sel in [
        ('first', turns >= 1),
        ('older_list', old),
        ('new_list', ~old),
        ('week1', day < CUTOFF + 7),
        ('week2', day >= CUTOFF + 7),
    ]:
        for t in range(9):
            sub = sel & (turns >= 1 if not t else np.minimum(turns, 8) == t)
            if not sub.any():
                continue
            key = dict(
                context=context,
                turn='all' if t == 0 else '8+' if t == 8 else str(t),
                positions=int(sub.sum()),
                matches=len(np.unique(group[sub])),
                exact_mains=len(np.unique(ids[sub])),
            )
            for name, table in values.items():
                score = {k: float(np.nanmean(v[sub])) for k, v in table.items()}
                scores.append(
                    dict(
                        **key,
                        model=name,
                        **score,
                        equal_list=per_list(table['recovered'][sub], ids[sub]),
                    )
                )
                if context == 'first' and t in (1, 3, 5):
                    print(
                        name,
                        t,
                        round(100 * score['recovered'], 2),
                        round(score['exact'] * 100, 2),
                        round(100 * score['available'], 1),
                    )
                for base in ('frozen', 'daily', 'mixed_lists'):
                    if name == base:
                        continue
                    for metric in ('recovered', 'count_score', 'exact', 'available'):
                        delta = (table[metric] - values[base][metric])[sub]
                        deltas.append(
                            dict(
                                **key,
                                model=name,
                                base=base,
                                metric=metric,
                                **paired(delta, group[sub]),
                            )
                        )
    write(out / 'scores.csv', scores)
    write(out / 'intervals.csv', deltas)


def run(args):
    tf.keras.utils.set_random_seed(42)
    d = Dataset()
    panel = Path('december-counts' if args.strict else 'december')
    key = 'strict' if args.strict else 'earlier'
    receipt = read_json(panel / 'receipt.json')
    training = Path(key)
    engine = Predictor.load(
        training, Path('strict-lists' if args.strict else 'past-lists'), d.c.traits, d.info['vocab']
    )
    cal = read_json(Path('strict-selection.json' if args.strict else 'past-selection.json'))
    if (
        receipt['signature'] != engine.signature
        or engine.signature['era'] != 'before'
        or cal['signature'] != engine.signature
        or engine.signature['data'] != d.hash
        or cal['split'] != 1
        or cal['smoke']
        or bool(engine.meta['options'].get('cards_only')) != args.strict
    ):
        raise ValueError('Wrong checkpoint or calibration')
    f = boundaries(d, games(d, 2, 'before'))
    np.testing.assert_array_equal(np.load(panel / 'frames.npy'), f)
    first = d.g[d.game[f], 3] == 1
    f = f[first]
    day = d.labels['day'][d.game[f]]
    train, dates = eligible(d)
    values = {}
    logs = {}
    for model in ('frozen', 'daily', 'recent', 'mixed_lists'):
        values[model], logs[model] = predict(d, engine, cal, f, train, dates, day, model)
        if model == 'frozen':
            if digest(panel / 'event.npz') != receipt['hashes']['event.npz']:
                raise ValueError('Changed benchmark')
            with np.load(panel / 'event.npz') as prior:
                for metric in METRICS:
                    np.testing.assert_allclose(
                        prior[metric][first],
                        values[model][metric],
                        rtol=1e-6,
                        atol=1e-6,
                        equal_nan=True,
                    )
            np.testing.assert_array_equal(
                np.load(panel / 'supported.npy')[first], values[model]['available']
            )
            print('FROZEN REPRODUCED', flush=True)
    args.out.mkdir(exist_ok=False, parents=True)
    summarize(d, f, values, args.out)
    save_json(
        args.out / 'receipt.json',
        dict(
            exploratory=True,
            source=digest(Path(__file__)),
            checkpoint=engine.signature,
            benchmark=digest(panel / 'receipt.json'),
            half_life=HALF_LIFE_DAYS,
            fit=key,
            tables=logs,
        ),
    )


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--strict', action='store_true')
    p.add_argument('--out', type=Path, default=Path('asof'))
    run(p.parse_args())
