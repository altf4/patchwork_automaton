"""Paired CPU timing for the portable current-game ranker, strictly on public prefixes."""

import argparse
from pathlib import Path
from time import perf_counter

import numpy as np
import tensorflow as tf

from ..data import Corpus
from ..sampler import PublicMemory, Position
from ..schema import digest, save_json
from .ranked_hands import RankedHands


def percentiles(values):
    return dict(zip(('p25', 'p50', 'p75', 'p95'), np.percentile(values, [25, 50, 75, 95]).tolist()))


def run(args):
    if tf.config.list_physical_devices('GPU'):
        raise ValueError('Use CUDA_VISIBLE_DEVICES=-1 to keep CPU timings comparable')
    tf.keras.utils.set_random_seed(42)
    engine = RankedHands.load(args.bundle)
    c = Corpus(args.pack)
    f = np.load(args.frames)
    if np.any(c.games[c.games_for_frame[f], 2] != 2):
        raise ValueError('Expected held-out frames')
    rng = np.random.default_rng(603)
    rows = rng.choice(f, args.positions + 5, replace=False)
    cases = [
        ('history', 64),
        ('exposure', 64),
        ('rank_only', 64),
        ('rank', 64),
        ('scaled', 64),
        ('rank_only', 256),
    ]
    measured = {f'{name}_{limit}': [] for name, limit in cases}
    memory_ms = []
    lengths = []
    started = perf_counter()
    for j, frame in enumerate(rows):
        start = c.eoffset[c.games_for_frame[frame]]
        events = c.events[start : start + c.points[frame, 0] + 1].astype(np.int32)
        a = c.ooffset[frame]
        board = c.objects[a : a + c.points[frame, 2]].astype(np.int32)
        pos = Position(events, board)
        clock = PublicMemory(engine.base)
        t = perf_counter()
        clock.update(events)
        if j >= 5:
            memory_ms.append(1000 * (perf_counter() - t))
            lengths.append(len(events))
        lists = None
        for i in rng.permutation(len(cases)):
            name, limit = cases[i]
            draws = np.random.default_rng(811 + j)
            begin = perf_counter()
            mass, worlds = engine.infer(pos, 64, draws, mode=name, limit=limit, memory=clock)
            elapsed = 1000 * (perf_counter() - begin)
            if j >= 5:
                measured[f'{name}_{limit}'].append(elapsed)
            if name in ('rank_only', 'scaled', 'rank') and limit == 64:
                chosen = tuple(w.list_id for w in worlds)
                if lists is not None and lists != chosen:
                    raise ValueError('Hand adjustment changed which deck was drawn')
                lists = chosen
            if len(worlds) != 64 or not np.isclose(mass.sum(), 1.0, atol=1e-5):
                raise ValueError('Invalid assignments')
        if j % 25 == 0:
            print('Timed', j, 'elapsed', round(perf_counter() - started, 1), flush=True)
    report = dict(
        positions=len(lengths),
        worlds=64,
        warmup=5,
        scale=engine.hand_scale,
        validated_draws=len(lengths) * 64 * len(cases),
        same_ranked_decks=True,
        scope='public GRU state populated, includes board, catalogue, hands, library and inventory checks',
        history_events=percentiles(lengths),
        rebuild_all_ms=percentiles(memory_ms),
        model_hash=digest(args.bundle / 'rank/best.npz'),
        source=digest(Path(__file__)),
        milliseconds={k: percentiles(v) for k, v in measured.items()},
        paired_extra_ms={
            k: percentiles(np.subtract(v, measured['history_64'])) for k, v in measured.items()
        },
    )
    save_json(args.out, report)
    print('TIMING', {k: round(v['p50'], 2) for k, v in report['milliseconds'].items()}, flush=True)


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--bundle', type=Path, required=True)
    p.add_argument('--pack', type=Path, required=True)
    p.add_argument('--frames', type=Path, default=Path('test/primary/frames.npy'))
    p.add_argument('--positions', type=int, default=128)
    p.add_argument('--out', type=Path, required=True)
    run(p.parse_args())
