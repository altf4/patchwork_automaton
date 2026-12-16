"""Exploratory check of a soft family likelihood on complete deck hypotheses."""

from itertools import product
import argparse
from pathlib import Path
import time

import numpy as np

from ..retrieval import softmax
from ..schema import digest, save_json
from .posterior import BINS, MODES, Predictor, labels_for, setting
from .space import unpack
from .worlds import LIMIT, panel, ranked

# Fixed before scoring any family-conditioned public hand predictions.
GRID = np.asarray(list(product((0, 0.05, 0.10, 0.20, 0.40, 0.80), (0, 0.25, 0.5, 0.75, 1.0))))
GROUPS = 3 * (len(BINS) + 1)


def evidence(bank, features, shown, net, base, row):
    proposal = ranked(bank, features, shown, net.copies[row], base.copies[row])
    if proposal is None:
        raise ValueError('No compatible lists')
    ix, log, residual = proposal
    family = bank.tags[ix]
    # Adjust relative odds, leaving an unlabelled candidate neutral.
    eps = 1.0e-7
    p = net.family[row, family].astype(float)
    q = base.family[row, family].astype(float)
    ratio = np.where(family >= 0, np.clip(np.log(p + eps) - np.log(q + eps), -5.0, 5.0), 0.0)
    return ix, log, np.stack([residual, ratio])


def law(info, weights):
    ix, log, features = info
    delta = np.asarray(weights) @ features
    return ix, softmax(log + delta)


def losses(bank, entry, actual, size, remaining):
    """Brier losses under a grid of posterior corrections, evaluated on validation only."""
    ix, weights = law(entry, GRID)
    if len(ix) == 1:
        weights = weights[:1]
    slots = bank.slot[ix, :size]
    true = np.zeros(bank.space.width, bool)
    true[actual[actual >= 0]] = True
    credit = true[slots].sum(1)
    flat = slots.ravel()
    norm = []
    for row in weights:
        q = np.bincount(flat, weights=np.repeat(row, size))
        norm.append(np.einsum('i,i->', q, q))
    scores = (size + np.asarray(norm) - 2 * (weights @ credit)) / remaining
    return np.broadcast_to(scores, (len(GRID),))


def choose(sums, counts):
    """Use 150 pseudo-positions from the same stage to stabilize sparse evidence bins."""
    k = 1 + len(BINS)
    total = sums.reshape(3, k, -1).sum(1)
    n = counts.reshape(3, k).sum(1)
    default = total.sum(0) / n.sum()
    avg = np.where(n[:, None] > 0, total / np.maximum(n[:, None], 1), default)
    shrink = sums + 150 * np.repeat(avg, k, axis=0)
    return {
        'soft': GRID[shrink.argmin(1)].tolist(),
        'copy_only': GRID[np.where(GRID[None, :, 1] == 0, shrink, np.inf).argmin(1)].tolist(),
        'family_only': GRID[np.where(GRID[None, :, 0] == 0, shrink, np.inf).argmin(1)].tolist(),
    }


def validate(record, signature):
    if (
        record['signature'] != signature
        or record['split'] != 1
        or record['source'] != digest(Path(__file__))
        or record['limit'] != LIMIT
        or record['grid'] != GRID.tolist()
        or record['bins'] != list(BINS)
    ):
        raise ValueError('Inconsistent family correction')
    for mode in MODES:
        row = record['settings'][mode]
        if choose(np.asarray(row['sums']), np.asarray(row['counts'])) != row['chosen']:
            raise ValueError('Expected validation selections')
    return {mode: record['settings'][mode]['chosen'] for mode in MODES}


def run(args):
    from .data import Dataset

    d = Dataset()
    reader = Predictor.load(args.fit, args.bank, d.c.traits, d.info['vocab'])
    if reader.signature['data'] != d.hash or reader.signature['era'] != 'all':
        raise ValueError('Mixed dataset versions')
    root, f = panel(d, 1)
    start = time.monotonic()
    settings = {}
    for mode in MODES:
        sums = np.zeros((GROUPS, len(GRID)))
        counts = np.zeros(GROUPS, np.int64)
        for start_row in range(0, len(f), 128):
            batch = f[start_row : start_row + 128]
            x = setting(d.inputs(batch), mode)
            shown = d.p.public[batch]
            net = reader.neural(x, shown)
            base = reader.catalogue(x, shown)
            parts = labels_for(x)
            proposals = [
                evidence(reader.bank, features, s, net, base, j)
                for j, (features, s) in enumerate(zip(x['extra'], shown, strict=True))
            ]
            target = reader.space.index(unpack(d.c.decks_dense[d.game[batch]]))
            for j, item in enumerate(proposals):
                size = int(x['extra'][j, 0])
                score = losses(
                    reader.bank, item, target[j], size, size - int(np.count_nonzero(shown[j]))
                )
                sums[parts[j]] += score
                counts[parts[j]] += 1
        chosen = choose(sums, counts)
        settings[mode] = dict(sums=sums.tolist(), counts=counts.tolist(), chosen=chosen)
        print(
            'FIT',
            mode,
            'n',
            counts.sum(),
            'game1',
            chosen['soft'][:6],
            'prior',
            round(sums[:, 0].sum() / counts.sum(), 5),
            'val minimum before shrinkage',
            round(sums.min(1).sum() / counts.sum(), 5),
            's',
            round(time.monotonic() - start, 1),
            flush=True,
        )
    save_json(
        args.out,
        dict(
            source=digest(Path(__file__)),
            signature=reader.signature,
            split=1,
            grid=GRID.tolist(),
            limit=LIMIT,
            settings=settings,
            bins=list(BINS),
            frames=digest(root / 'frames.npy'),
            positions=len(f),
            seconds=time.monotonic() - start,
        ),
    )


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--fit', type=Path, default=Path('fit'))
    p.add_argument('--bank', type=Path, default=Path('lists'))
    p.add_argument('--out', type=Path, default=Path('conditioning.json'))
    run(p.parse_args())
