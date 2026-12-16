"""Check portable causal observations and sampled-world inventories on the training host."""

from collections import Counter
from pathlib import Path
import argparse
import time

import numpy as np
import tensorflow as tf

from ..deck_match import FirstGame
from ..sampler import Position, UnsupportedPosition, check_position
from ..schema import digest, save_json
from .answers import histogram
from .api import make_main
from .conditioning import evidence, law
from .data import Dataset, files
from .posterior import labels_for, top_names
from .public import QUEUES, encode
from .sample import PublicWorlds
from .worlds import distribution, panel, ranked


def board(c, f):
    return c.objects[c.ooffset[f] : c.ooffset[f] + c.points[f, 2]]


def reconstruct(d, frame, lookup):
    c = d.c
    g = d.game[frame]
    start = c.eoffset[g]
    end = d.at[frame] + 1
    position = Position(c.events[start:end], board(c, frame))
    game = int(c.games[g, 3])
    queue = QUEUES[d.labels['queue'][g]]
    history = None
    if game > 1 and d.g[g, 0] in lookup:
        prev = lookup[d.g[g, 0]]
        if d.g[prev, 1] != d.g[g, 1] or d.g[prev, 3] != 1:
            raise ValueError('Wrong earlier recording')
        records = range(c.foffset[prev], c.foffset[prev] + c.games[prev, 5])
        history = FirstGame.from_boards(d.p.size[c.foffset[prev]], [board(c, i) for i in records])
    return position, dict(game=game, queue=queue, first=history)


def run(args):
    tf.keras.utils.set_random_seed(42)
    d = Dataset()
    tool = PublicWorlds.load(args.root)
    engine = tool.reader.engine
    if d.hash != engine.signature['data'] or tuple(d.c.names) != tool.reader.names:
        raise ValueError('Different vocabulary or projection')
    rng = np.random.default_rng(4332)
    _, frames = panel(d, 2)
    before = d.g[d.game[frames], 3] == 1
    queries = np.concatenate(
        [
            rng.choice(frames[before], 112, replace=False),
            rng.choice(frames[~before], 112, replace=False),
        ]
    )
    positions = np.load(args.panel / 'frames.npy')
    valid = np.load(args.panel / 'supported.npy')
    hand = d.c.points[positions, 1]
    # This pack excludes positions with no supervised hidden slots. Do not
    # manufacture observational empty-hand cases when the corpus has none.
    extra = rng.choice(
        positions[(hand > 0) & valid & ~np.isin(positions, queries)], 32, replace=False
    )
    absent = rng.choice(positions[~valid], 32, replace=False)
    f = np.r_[queries, extra, absent]
    mask = np.arange(len(f)) < len(queries) + len(extra)
    look = {d.g[g, 0]: g for g in np.flatnonzero(d.g[:, 3] == 1)}
    full = d.inputs(f)
    shown = d.p.public[f]
    q, neural, base, available = engine.combine(full, shown, tool.reader.calibration, 'match')
    np.testing.assert_array_equal(mask, available)
    point = top_names(engine.space, q.copies, d.p.size[f] - (shown > 0).sum(1))
    expected = histogram(shown, len(d.c.names))
    bins = labels_for(full)
    seen = Counter(corpus_empty_hands=int((hand == 0).sum()))
    latency = []
    max_error = 0.0
    list_error = 0.0
    z_error = 0.0
    for i, frame in enumerate(f):
        pos, kw = reconstruct(d, frame, look)
        n = len(d.c.names)
        size, exposed, _ = check_position(pos, n)
        x = encode(pos, n, size, exposed, **kw)
        for field in full:
            np.testing.assert_array_equal(x[field][0], full[field][i])
        for card, num in Counter(exposed).items():
            if num != expected[i, card]:
                raise ValueError('Bad exposed copy count')
        seen['prefixes'] += 1
        seen['earlier'] += int(kw['first'] is not None)
        if not available[i]:
            result = tool.reader.infer(pos, **kw, mode='match')
            if result.closest is not None:
                raise ValueError('Unsupported list presented as registered')
            try:
                result.sample(1, rng)
            except UnsupportedPosition:
                seen['fallbacks'] += 1
            else:
                raise ValueError('No valid joint draw')
        else:
            h = int(pos.events[-1, 5])
            seen['empty_hand'] += int(h == 0)
            z = tool.context(pos)
            z_error = max(z_error, float(np.max(abs(z.numpy()[0] - d.p.context[frame]))))
            for kind in ('counts', 'soft'):
                start = time.monotonic()
                result, worlds = tool.sample(pos, 64, rng, mode='match', sampling=kind, **kw)
                elapsed = (time.monotonic() - start) * 1000
                if i > 5 and h > 0:
                    latency.append(elapsed)
                if kind == 'counts':
                    raw = ranked(
                        engine.bank, full['extra'][i], shown[i], neural.copies[i], base.copies[i]
                    )
                    ix, p = distribution(raw, tool.reader.strength['match'])
                else:
                    raw = evidence(engine.bank, full['extra'][i], shown[i], neural, base, i)
                    ix, p = law(raw, tool.reader.conditioning['match']['soft'][bins[i]])
                actual_ix, w = result._distribution
                np.testing.assert_array_equal(ix, actual_ix)
                list_error = max(list_error, float(np.max(np.abs(p - w))))
                for world in worlds:
                    if (
                        len(world.hand) != h
                        or len(world.library) != pos.events[-1, 7]
                        or Counter([*world.library, *world.hand, *exposed])
                        != Counter(dict(world.deck.main))
                    ):
                        raise ValueError('World inventory changed')
                    seen[kind + '_worlds'] += 1
        if result.consensus != make_main(exposed, point[i], size):
            raise ValueError('Portable consensus changed')
        if any(result.at_least(cid, num) != 1.0 for cid, num in Counter(exposed).items()):
            raise ValueError('Lost confirmed card')
        for deck in (result.consensus, result.repaired):
            if sum(dict(deck.main).values()) != size or Counter(exposed) - Counter(dict(deck.main)):
                raise ValueError('Invalid main')
        max_error = max(max_error, float(np.max(abs(result._prob - q.copies[i]))))
    # An ordinary empty hand is excluded from this pack. Test the zero path
    # with a synthetic valid inventory instead of counting it as a scored example.
    pos, kw = reconstruct(d, int(f[0]), look)
    events = pos.events.copy()
    events[-1, 7] += events[-1, 5]
    events[-1, 5] = 0
    empty_position = Position(events, pos.board)
    _, completed = tool.sample(empty_position, 8, rng, mode='match', sampling='soft', **kw)
    if not all(not a.hand and len(a.library) == events[-1, 7] for a in completed):
        raise ValueError('Invalid empty hand handling')
    seen['synthetic_empty_worlds'] = len(completed)
    bad = Position(pos.events, pos.board, known_hand=(4,))
    try:
        tool.sample(bad, 1, rng, mode='match', **kw)
    except UnsupportedPosition:
        seen['private_abstention'] += 1
    else:
        raise ValueError('Discarded an explicit private constraint')
    if max(max_error, list_error, z_error) > 0.0001:
        raise ValueError((max_error, list_error, z_error))
    record = dict(
        counts=dict(seen),
        max_copy_delta=max_error,
        max_weight_delta=list_error,
        max_context_delta=z_error,
        cpu=not bool(tf.config.list_physical_devices('GPU')),
        median_ms=float(np.median(latency)),
        p95_ms=float(np.percentile(latency, 95)),
        confidence_model=digest(args.root / 'worlds.json'),
        sources=files(),
        signature=engine.signature,
    )
    save_json(args.out, record)
    print(
        'VERIFIED',
        seen,
        'max',
        max_error,
        list_error,
        z_error,
        'ms',
        record['median_ms'],
        flush=True,
    )


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--root', type=Path, default=Path('.'))
    p.add_argument('--panel', type=Path, default=Path('test'))
    p.add_argument('--out', type=Path, default=Path('audit.json'))
    run(p.parse_args())
