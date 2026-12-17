"""Extract causal inputs and keep all supervisory answers separate on the training host."""

from collections import Counter
from datetime import date
from pathlib import Path
import argparse
import csv
import os
import time

import numpy as np

from ..data import Corpus, expand
from ..deck_data import PublicData, inventories
from ..schema import S, digest, read_json, save_json
from ..studies.core import PARTITION, BASE_HASH
from .public import BOARD, OUR, PAST, VERSION, WINDOW, bag, queue_id, stream


def paths():
    return (
        Path(os.environ['B']) / 'pack',
        Path(os.environ['D']) / 'features',
        Path(os.environ['I']) / 'volunteer-audit',
    )


def files():
    return {file.name: digest(file) for file in sorted(Path(__file__).parent.glob('*.py'))}


def metadata(c, audit):
    """Only the public queue is a predictor. Date is for time-split checks.
    The labels are the existing full-deck classifier's game-one family and broad style.
    """
    archive = {}
    sources = {}
    for name in ('participation.tsv', 'validation-participation.tsv'):
        source = audit / name
        sources[name] = digest(source)
        with source.open(newline='') as f:
            rows = csv.reader(f, delimiter='\t')
            head = next(rows)
            keys = [
                head.index(k) for k in ('i', 'part', 'date', 'queue', 'first', 'family', 'macro')
            ]
            for row in rows:
                cap, part, day, queue, first, family, macro = [row[i] for i in keys]
                info = (
                    int(part),
                    date.fromisoformat(day).toordinal(),
                    queue_id(queue),
                    int(first),
                    family,
                    macro,
                )
                if archive.setdefault(int(cap), info) != info:
                    raise ValueError('Inconsistent recording annotations')
    raw = [archive[int(index)] for index in c.games[:, 0]]
    split, days, queue, first, family, macro = zip(*raw)
    np.testing.assert_array_equal(split, c.games[:, 2] > 0)
    if len(archive) != c.receipt['captures'] or np.any(np.asarray(first) > c.games[:, 3]):
        raise ValueError('Unexpected recording inventory')

    def ids(rows):
        names, integer = np.unique(rows, return_inverse=True)
        return names, integer.astype(np.int32)

    families, fid = ids(family)
    macros, mid = ids(macro)
    # Some recordings begin after sideboarding. No game-one label in those cases.
    fid[np.asarray(first) != 1] = -1
    mid[np.asarray(first) != 1] = -1
    return dict(
        day=np.asarray(days, np.int32),
        queue=np.asarray(queue, np.int32),
        family=fid,
        macro=mid,
        families=families,
        macros=macros,
    ), sources


def own_side(c, indices):
    board = np.zeros((len(indices), 96), np.int16)
    r, z = expand(c.points[indices, 2])
    cards = c.objects[c.ooffset[indices][r] + z]
    keep = np.isin(cards[:, 1], (2, 4, 6, 7, 12)) & (cards[:, 0] >= 4)
    board[r[keep], z[keep]] = cards[keep, 0]
    board.sort(axis=1)
    return board[:, ::-1]


def prepare(folder):
    start = time.monotonic()
    pack, public, audit = paths()
    c = Corpus(pack)
    p = PublicData(public, c)
    if c.receipt['split_sha256'] != PARTITION or p.info['encoder_sha256'] != BASE_HASH:
        raise ValueError('Use the frozen split and public inventory')
    meta, source = metadata(c, audit)
    folder.mkdir(parents=True, exist_ok=False)
    np.savez(folder / 'labels.npz', **meta)
    n = len(c.points)

    def allocate(name, shape):
        return np.lib.format.open_memmap(
            folder / (name + '.npy'), mode='w+', dtype=np.int16, shape=shape
        )

    seq = allocate('sequence', (n, WINDOW, 3))
    own = allocate('own', (n, OUR))
    past = allocate('earlier', (len(c.games), 2, PAST))
    past[:] = 0
    print('Read and verified', len(c.games), 'seat-games', len(c.points), 'positions', flush=True)
    for low in range(0, len(c.games), 2048):
        up = min(len(c.games), low + 2048)
        f0 = c.foffset[low]
        f1 = c.foffset[up] if up < len(c.games) else n
        f = np.arange(f0, f1, dtype=np.int32)
        g = c.games_for_frame[f]
        initial = c.eoffset[low]
        last = c.eoffset[up] if up < len(c.games) else len(c.events)
        starts = c.eoffset[g] - initial
        seq[f0:f1] = stream(c.events[initial:last], starts + c.points[f, 0], starts)
        own[f0:f1] = own_side(c, f)[:, :OUR]
        size, exposure = inventories(c, f)
        np.testing.assert_array_equal(size, p.size[f])
        np.testing.assert_array_equal(exposure, p.public[f])
        if low % 32768 == 0:
            print('PUBLIC', up, round(time.monotonic() - start, 1), flush=True)
    history = {}
    for gi, (capture, group, split, num, _, _, _) in enumerate(c.games):
        if num == 1:
            if capture in history:
                raise ValueError('Multiple first games for one recording')
            history[capture] = gi
    for gi, (capture, group, split, num, _, _, _) in enumerate(c.games):
        if num <= 1 or capture not in history:
            continue
        game = history[capture]
        if tuple(c.games[game, :3]) != (capture, group, split):
            raise ValueError('Earlier game must be from the same recording and match')
        if not np.any(past[game]):
            first = c.foffset[game]
            end = first + c.games[game, 5]
            a, b = Counter(), Counter()
            for i in range(first, end):
                a |= Counter(map(int, p.public[i][p.public[i] > 0]))
                rows = c.objects[c.ooffset[i] : c.ooffset[i] + c.points[i, 2]]
                b |= Counter(
                    int(cid) for cid, role, *_ in rows if role in (2, 4, 6, 7) and cid >= 4
                )
            past[game] = [bag(a.elements(), PAST), bag(b.elements(), PAST)]
        past[gi] = past[game]
    # Earlier features on a first game are always empty, even on the training split.
    past[c.games[:, 3] == 1] = 0
    for a in (seq, own, past):
        a.flush()
    record = dict(
        version=VERSION,
        pack=digest(pack / 'packed.json'),
        features=digest(public / 'features.json'),
        partition=PARTITION,
        vocab=c.receipt['vocab_sha256'],
        audit=source,
        sources=files(),
        hashes={p.name: digest(p) for p in sorted(folder.glob('*.np*'))},
        frames=n,
        games=len(c.games),
        paired=int(np.any(past[:, 0, :], axis=1).sum()),
        seconds=time.monotonic() - start,
    )
    save_json(folder / 'prepared.json', record)
    print(
        'FINISHED',
        n,
        'paired',
        record['paired'],
        'seconds',
        round(record['seconds'], 1),
        flush=True,
    )


class Dataset:
    def __init__(self, root=Path('features'), verify=False):
        self.folder = root
        pack, public, _ = paths()
        self.info = info = read_json(root / 'prepared.json')
        if (
            info['version'] != VERSION
            or info['pack'] != digest(pack / 'packed.json')
            or info['features'] != digest(public / 'features.json')
            or info['partition'] != PARTITION
        ):
            raise ValueError('Unexpected data version')
        for module in ('public.py', 'data.py'):
            valid = {digest(Path(__file__).with_name(module))}
            if module == 'public.py' and info['version'] == 1:
                valid.add('d3f955b242b1fc59d0a96232c42018389cd0abc31bd576c73f5b6b1e95e4a9f4')
            if module == 'data.py' and info['version'] == 1:
                valid.add('cea2ec1ebcf25b2f13675c477f15b64ff8573b40a4a244f52c973c802231401d')
            if info['sources'][module] not in valid:
                raise ValueError('Rebuild after changing the feature projection')
        if verify:
            for filename, h in info['hashes'].items():
                if digest(root / filename) != h:
                    raise ValueError('Corrupted cache')
        self.c = c = Corpus(pack, verify=verify)
        self.p = PublicData(public, c, verify=verify)
        self.game = c.games_for_frame
        self.at = c.eoffset[self.game] + c.points[:, 0]
        self.seq = np.load(root / 'sequence.npy', mmap_mode='r')
        self.our = np.load(root / 'own.npy', mmap_mode='r')
        self.earlier = np.load(root / 'earlier.npy', mmap_mode='r')
        with np.load(root / 'labels.npz') as raw:
            self.labels = {k: v for k, v in raw.items()}
        self.g = c.games
        self.split = self.g[:, 2]
        self.land = c.traits[:, c.vocab['features'].index('type.land')] > 0
        self.hash = digest(root / 'prepared.json')

    def inputs(self, f, queue=True, earlier=True):
        g = self.game[f]
        memory = (
            self.earlier[g].astype(np.int32) if earlier else np.zeros((len(f), 2, PAST), np.int32)
        )
        extra = np.stack(
            [
                self.p.size[f],
                np.minimum(3, self.g[g, 3]),
                self.labels['queue'][g] if queue else np.zeros(len(g)),
            ],
            axis=1,
        )
        return dict(
            seen=self.p.public[f, :BOARD].astype(np.int32),
            ours=self.our[f].astype(np.int32),
            seq=self.seq[f].astype(np.int32),
            state=self.c.events[self.at[f], :S].astype(np.int32),
            extra=extra.astype(np.int32),
            first=memory[:, 0],
            friends=memory[:, 1],
        )


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', type=Path, default=Path('features'))
    prepare(parser.parse_args().out)
