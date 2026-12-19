"""Training-only reference rates for the auxiliary tactical objectives."""

import argparse
from pathlib import Path
import time

import numpy as np

from ..schema import save_json, digest, S
from .core import Inputs, ROLE_NAMES
from .scoring import role_labels


def groups(state):
    turn = np.searchsorted([2, 4, 6, 10], state[:, 0])
    size = np.searchsorted([1, 3, 5], state[:, 5])
    phase = (state[:, 1] == 11).astype(int)
    open_lands = np.searchsorted([0, 1, 2, 4], state[:, 11])
    return (((turn * 4 + size) * 2 + phase) * 2 + state[:, 2]) * 5 + open_lands


def fit(d):
    f = d.eligible(0)
    n = 5 * 4 * 2 * 2 * 5
    counts = np.zeros((n, 2), dtype=np.int64)
    totals = np.zeros((n, 2, len(ROLE_NAMES)), dtype=np.float64)
    for start in range(0, len(f), 4096):
        frames = f[start : start + 4096]
        group = groups(d.c.events[d.now[frames], :S])
        current, future, complete = role_labels(d, frames, d.truth(frames))
        counts[:, 0] += np.bincount(group, minlength=n)
        counts[:, 1] += np.bincount(group[complete], minlength=n)
        np.add.at(totals[:, 0], group, current)
        np.add.at(totals[:, 1], group[complete], future[complete])
    global_rate = totals.sum(0) / counts.sum(0)[:, None]
    smoothed = (totals + 100 * global_rate[None]) / (counts[:, :, None] + 100)
    return counts, global_rate, smoothed


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--out', type=Path, required=True)
    args = p.parse_args()
    args.out.mkdir(parents=True, exist_ok=False)
    t = time.monotonic()
    d = Inputs()
    counts, prior, by_group = fit(d)
    dest = args.out / 'rates.npz'
    np.savez(dest, counts=counts, prior=prior, by_group=by_group)
    receipt = dict(
        inputs=d.meta,
        positions=counts.sum(0).tolist(),
        training=prior.tolist(),
        source=digest(Path(__file__)),
        hash=digest(dest),
        groups=['turn', 'hand size', 'phase', 'active', 'open lands'],
        shrinkage=100,
        seconds=time.monotonic() - t,
    )
    save_json(args.out / 'receipt.json', receipt)
    print('Probes', receipt['positions'], 'seconds', round(receipt['seconds'], 2), flush=True)


if __name__ == '__main__':
    main()
