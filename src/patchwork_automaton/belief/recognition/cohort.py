"""Evaluation boundaries, clocks and earlier-only training partitions."""

from datetime import date
import numpy as np

from ..data import expand

CUTOFF = date(2026, 12, 1).toordinal()


def games(d, split, era):
    """Earlier-only fits never use December examples or the earlier belief weights."""
    eligible = d.split == split
    if era == 'before':
        day = d.labels['day']
        group = d.g[:, 1]
        # Purge any rare matches whose two recordings straddle midnight at the cutoff.
        limit = (
            np.zeros(group.max() + 1, np.int32)
            if split != 2
            else np.full(group.max() + 1, CUTOFF, np.int32)
        )
        if split == 2:
            np.minimum.at(limit, group, day)
            eligible &= limit[group] >= CUTOFF
        else:
            np.maximum.at(limit, group, day)
            eligible &= limit[group] < CUTOFF
    elif era != 'all':
        raise ValueError('Choose all or before')
    return np.flatnonzero(eligible).astype(np.int32)


def progress(d, f):
    e = d.c.events[d.at[f], :3]
    return (e[:, 0].astype(np.int32) + 1) // 2


def boundaries(d, games):
    """The first supported end step of each target turn. Never substitute a later turn."""
    c = d.c
    mask = np.zeros(len(c.games), bool)
    mask[games] = True
    f = np.flatnonzero(mask[d.game]).astype(np.int32)
    e = c.events[d.at[f], :3]
    f = f[(e[:, 0] >= 1) & (e[:, 1] == 11) & (e[:, 2] == 1)]
    order = progress(d, f)
    keep = (
        np.r_[True, (d.game[f][1:] != d.game[f][:-1]) | (order[1:] != order[:-1])]
        if len(f)
        else np.empty(0, bool)
    )
    return f[keep]


def stratified(c, game_ids, cap, rng):
    """Cover the whole game including both active players, with a cap on long games."""
    lengths = c.games[game_ids, 5]
    n = np.minimum(cap, lengths)
    row, col = expand(n)
    chosen = ((col + rng.random(len(col))) * lengths[row] / n[row]).astype(np.int32)
    return rng.permutation(c.foffset[game_ids[row]] + chosen).astype(np.int32)
