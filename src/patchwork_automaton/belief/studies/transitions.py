"""Public, chronological links between supported decision points.

For a spending interval every public hand decrease must lead to another
exposed copy and the library must remain constant. A draw-only interval
transfers cards from library to hand. Other intervals break a chain.
"""

from pathlib import Path

import numpy as np

from ..schema import MAX_SLOTS, digest, read_json, save_json

STOP = 0
ACT = 1
DRAW = 2


def difference(before, after):
    """Compute multiset additions, with a flag for any other change."""
    n = len(after)
    width = max(
        1, int(np.count_nonzero(after, axis=1).max()), int(np.count_nonzero(before, axis=1).max())
    )
    a, b = before[:, :width], after[:, :width]
    prior = (b[:, :, None] == a[:, None, :]).sum(2)
    col = np.arange(width)[None, :]
    start = np.maximum.accumulate(
        np.where(np.column_stack([np.ones(n, bool), np.diff(b, axis=1) != 0]), col, 0), axis=1
    )
    new = (col - start >= prior) & (b > 0)
    count = new.sum(1)
    good = (count <= MAX_SLOTS) & (
        count == np.count_nonzero(b, axis=1) - np.count_nonzero(a, axis=1)
    )
    rr, cc = np.nonzero(new & good[:, None])
    pos = np.arange(len(rr)) - np.repeat(np.cumsum(count * good) - count * good, count * good)
    out = np.zeros((n, MAX_SLOTS), np.int16)
    out[rr, pos] = b[rr, cc]
    return good, out


def observable_links(events, now, game, public, sizes):
    """The extractor is intentionally independent of all private labels and flags."""
    n = len(now)
    mode = np.zeros(n, np.int8)
    spent = np.zeros((n, MAX_SLOTS), np.int16)
    delta_hand = np.diff(events[:, 5])
    delta_library = np.diff(events[:, 7])
    bad_a = np.cumsum(np.r_[False, (delta_hand > 0) | (delta_library != 0)], dtype=np.int32)
    bad_d = np.cumsum(
        np.r_[False, (delta_hand < 0) | (delta_hand != -delta_library)], dtype=np.int32
    )
    count = np.count_nonzero(public, axis=1)
    state = events[now, :9]
    ordinary = (sizes == count + state[:, 5] + state[:, 7]) & (state[:, 5] > 0)
    for start in range(1, n, 8192):
        j = np.arange(start, min(n, start + 8192))
        i = j - 1
        a, b = state[i], state[j]
        successive = ((a[:, 1] == 3) & (b[:, 1] == 11) & (b[:, 0] == a[:, 0])) | (
            (a[:, 1] == 11) & (b[:, 1] == 3) & (b[:, 0] == a[:, 0] + 1)
        )
        valid = (
            successive & (game[i] == game[j]) & (sizes[i] == sizes[j]) & ordinary[i] & ordinary[j]
        )
        unchanged = (public[i] == public[j]).all(1)
        pure = valid & (bad_d[now[j]] == bad_d[now[i]]) & (b[:, 5] > a[:, 5]) & unchanged
        mode[j[pure]] = DRAW
        spend = valid & (bad_a[now[j]] == bad_a[now[i]])
        mode[j[spend & unchanged]] = ACT
        where = j[spend & ~unchanged & (b[:, 5] < a[:, 5])]
        if len(where):
            good, add = difference(public[where - 1], public[where])
            where = where[good]
            spent[where] = add[good]
            mode[where] = ACT
            if not np.array_equal(
                np.count_nonzero(spent[where], axis=1), state[where - 1, 5] - state[where, 5]
            ):
                raise ValueError('Unbalanced spend transition')
    return mode, spent


def prepare(d, out):
    out = Path(out)
    out.mkdir(parents=True, exist_ok=False)
    mode, spent = observable_links(
        d.c.events, d.now, d.c.games_for_frame, d.public.public, d.public.size
    )
    for name, x in [('mode', mode), ('spent', spent)]:
        np.save(out / (name + '.npy'), x)
    counts = {}
    used = np.count_nonzero(spent, axis=1)
    for split in (0, 1, 2):
        valid = d.split == split
        counts[str(split)] = dict(
            frames=int(valid.sum()),
            acts=int(((mode == ACT) & valid).sum()),
            no_spend=int(((mode == ACT) & valid & (used == 0)).sum()),
            draw=int(((mode == DRAW) & valid).sum()),
        )
    meta = dict(
        inputs=d.meta,
        counts=counts,
        source=digest(Path(__file__)),
        mode=digest(out / 'mode.npy'),
        spent=digest(out / 'spent.npy'),
    )
    save_json(out / 'summary.json', meta)
    print('transitions', counts, flush=True)
    return mode, spent


def load(d, out):
    out = Path(out)
    meta = read_json(out / 'summary.json')
    if (
        meta['inputs'] != d.meta
        or meta['source'] != digest(Path(__file__))
        or any(digest(out / (k + '.npy')) != meta[k] for k in ('mode', 'spent'))
    ):
        raise ValueError('Mismatched observation clock')
    return tuple(np.load(out / (k + '.npy'), mmap_mode='r') for k in ('mode', 'spent'))


def chains(frames, mode, depth=12):
    """Return link *endpoints*, right aligned. Zero is an invalid, inactive link."""
    pos = frames.copy()
    links = np.zeros((len(frames), depth), np.int32)
    for j in reversed(range(depth)):
        ok = (pos > 0) & (mode[pos] != STOP)
        links[:, j] = np.where(ok, pos, 0)
        pos = np.where(ok, pos - 1, 0)
    return links
