"""Join optional per-game sideboard labels to the frozen, match-disjoint belief pack."""

import argparse
import gzip
import time
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from hashlib import sha256
from pathlib import Path

import numpy as np
import orjson

from .data import Corpus
from .pack import SPLITS, inventory
from .schema import digest, save_json

MAX_SIDE = 15


def _read(row):
    index, path, checksum = row
    raw = path.read_bytes()
    if sha256(raw).hexdigest() != checksum:
        raise ValueError(f'Changed capture {index}')
    doc = orjson.loads(gzip.decompress(raw))
    return {
        int(registration['game']): registration['deck'] for registration in doc.get('decks', ())
    }


def collect(root, pack, out, workers):
    c = Corpus(pack)
    ids = {int(k): v for k, v in c.vocab['ids'].items()}
    files = inventory(root)
    groups = {}
    for g, (index, match, split, *_) in enumerate(c.games):
        if tuple(files[index][:3]) != (index, match, split):
            raise ValueError('Archive ordering or partition changed')
        groups.setdefault(int(index), []).append(g)
    counts = {s: Counter() for s in SPLITS}
    labels = np.zeros((len(c.games), MAX_SIDE), np.int16)
    valid = np.zeros(len(c.games), bool)
    tasks = ((i, root / 'raw' / files[i][3], files[i][4]) for i in groups)
    start = time.monotonic()
    # Workers return the short deck records only. No message stream or user ID is exported.
    with ProcessPoolExecutor(workers) as pool:
        for j, (index, registration) in enumerate(
            zip(groups, pool.map(_read, tasks, chunksize=96), strict=True), 1
        ):
            for g in groups[index]:
                row = registration[int(c.games[g, 3])]
                stats = counts[SPLITS[c.games[g, 2]]]
                main = Counter(ids.get(v, 1) for v in row['mainDeck'])
                if dict(main) != {int(card): int(n) for card, n in c.decks_dense[g] if n}:
                    raise ValueError(f'Different main deck at game {g}')
                stats['checked_main'] += 1
                if row.get('commanders') or row.get('wishboard') or row.get('companionGRPId'):
                    stats['other_section'] += 1
                if not isinstance(row.get('sideboard'), list):
                    stats['side_missing'] += 1
                    continue
                side = sorted(ids.get(v, 1) for v in row['sideboard'])
                if len(side) > MAX_SIDE or any(i < 4 for i in side):
                    stats['side_invalid'] += 1
                    continue
                labels[g, : len(side)] = side
                valid[g] = True
                stats['side_valid'] += 1
                stats['side_cards'] += len(side)
                stats[f'length_{len(side)}'] += 1
            if j % 25000 == 0:
                print(
                    'verified captures',
                    j,
                    'of',
                    len(groups),
                    round(time.monotonic() - start, 1),
                    'seconds',
                    flush=True,
                )
    with out.open('xb') as file:
        np.savez_compressed(file, labels=labels, valid=valid)
    result = dict(
        counts=counts,
        games=len(c.games),
        captures=len(groups),
        seconds=time.monotonic() - start,
        pack_sha256=digest(pack / 'packed.json'),
        sha256=digest(out),
        source_sha256=digest(Path(__file__)),
    )
    save_json(out.with_suffix('.json'), result)
    print(result, flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', type=Path, required=True)
    parser.add_argument('--pack', type=Path, required=True)
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--workers', type=int, default=12)
    args = parser.parse_args()
    collect(args.root, args.pack, args.out, args.workers)
