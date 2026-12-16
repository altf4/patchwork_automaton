"""Sample complete catalogue mains. The consensus list is a separate point decision."""

import argparse
import os
from pathlib import Path
import time

import numpy as np

from ..retrieval import softmax
from ..schema import digest, save_json
from .templates import propose

LIMIT = 256
GRID = (0.0, 0.025, 0.05, 0.1, 0.2, 0.4, 0.8, 1.6)


def ranked(bank, features, shown, neural, empirical, *, offset=0.5):
    """Soft evidence relative to the same queue prior, without extra unearned votes for popular cards."""
    size, game, queue = map(int, features)
    exposed = shown[shown > 0].tolist()
    index, p, valid = propose(bank, size, exposed, game, queue, limit=LIMIT, offset=offset)
    if not valid:
        return None
    slot = bank.slot[index, :size]
    if (slot < 0).any():
        raise ValueError('Unknown template copy')
    advantage = (neural - empirical)[slot].sum(axis=1, dtype=float)
    return index, np.log(p), advantage


def distribution(proposals, strength):
    if proposals is None:
        raise ValueError('No compatible complete list')
    index, log, advantage = proposals
    return index, softmax(log + strength * advantage)


def validate_selection(selection, signature):
    if (
        selection['signature'] != signature
        or selection['split'] != 1
        or selection['smoke']
        or selection['limit'] != LIMIT
        or list(GRID) != selection['grid']
        or selection['source'] != digest(Path(__file__))
    ):
        raise ValueError('Wrong world calibration')
    for k in ('public', 'event', 'match'):
        if selection['strength'][k] != GRID[int(np.argmin(selection['scores'][k]))]:
            raise ValueError('Wrong selection')
    return selection['strength']


def grid_scores(bank, proposals, actual, size, remaining):
    """Exact Brier of the categorical ensemble, including all supported copy thresholds."""
    index, log, advantage = proposals
    slots = bank.slot[index, :size]
    prob = softmax(log[None, :] + np.asarray(GRID)[:, None] * advantage[None, :])
    # A template always satisfies known copies. They therefore contribute zero error.
    real = actual[actual >= 0]
    target = np.zeros(bank.space.width, bool)
    target[real] = True
    hits = target[slots].sum(1)
    coord = slots.ravel()
    squares = []
    for p in prob:
        q = np.bincount(coord, weights=np.repeat(p, size))
        squares.append(np.einsum('i,i->', q, q))
    return (size + np.asarray(squares) - 2 * (prob @ hits)) / remaining


def panel(d, split):
    folder = Path(os.environ['W']) / ('verified-val' if split == 1 else 'test') / 'primary'
    f = np.load(folder / 'frames.npy')
    if (
        not len(f)
        or not np.all(d.split[d.game[f]] == split)
        or len(np.unique(d.g[d.game[f], 1])) != len(f)
    ):
        raise ValueError('Expected one primary position per match')
    return folder, f


def run(args):
    from .space import unpack
    from .data import Dataset
    from .posterior import MODES, Predictor, setting

    t = time.monotonic()
    d = Dataset()
    engine = Predictor.load(args.fit, args.bank, d.c.traits, d.info['vocab'])
    folder, f = panel(d, 1)
    if args.smoke:
        f = f[: args.smoke]
    if engine.signature['era'] != 'all' or engine.meta['inputs'] != d.hash:
        raise ValueError('Original panel requires the ordinary training split')
    scores, strength = {}, {}
    for mode in MODES:
        rows = []
        for low in range(0, len(f), 128):
            k = f[low : low + 128]
            x = setting(d.inputs(k), mode)
            shown = d.p.public[k]
            net = engine.neural(x, shown)
            base = engine.catalogue(x, shown)
            proposals = [
                ranked(engine.bank, e, s, n, b)
                for e, s, n, b in zip(x['extra'], shown, net.copies, base.copies, strict=True)
            ]
            true = engine.space.index(unpack(d.c.decks_dense[d.game[k]]))
            for i, entry in enumerate(proposals):
                size = int(x['extra'][i, 0])
                if entry is None:
                    raise ValueError('Original panel requires compatible templates')
                rows.append(
                    grid_scores(
                        engine.bank, entry, true[i], size, size - int(np.count_nonzero(shown[i]))
                    )
                )
        scores[mode] = np.mean(rows, axis=0).tolist()
        strength[mode] = GRID[int(np.argmin(scores[mode]))]
        print(
            mode,
            'selected',
            strength[mode],
            'Brier',
            np.round(scores[mode], 5),
            's',
            round(time.monotonic() - t, 2),
            flush=True,
        )
    save_json(
        args.out,
        dict(
            signature=engine.signature,
            grid=list(GRID),
            scores=scores,
            strength=strength,
            limit=LIMIT,
            split=1,
            smoke=args.smoke,
            positions=len(f),
            panel=digest(folder / 'frames.npy'),
            source=digest(Path(__file__)),
            seconds=time.monotonic() - t,
        ),
    )


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--fit', type=Path, default=Path('fit'))
    p.add_argument('--bank', type=Path, default=Path('lists'))
    p.add_argument('--out', type=Path, default=Path('worlds.json'))
    p.add_argument('--smoke', type=int, default=0)
    run(p.parse_args())
