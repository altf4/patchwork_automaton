"""Pack the frozen raw corpus into game-major, ragged public sequences and labels."""

import argparse
import gzip
import hashlib
import multiprocessing
import time
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import orjson

from .schema import (
    DECISION_FORMAT,
    FORMAT,
    E,
    F,
    catalogue,
    digest,
    group_bucket,
    read_json,
    save_json,
)
from .timeline import extract

WIDTHS = {'games': 7, 'events': E, 'points': F, 'decks': 2, 'objects': 5, 'slots': 3}
FIELDS = tuple(WIDTHS)
SPLITS = ('train', 'validation', 'test')
DECISIONS = False


def sample_decisions(game, seed, cap=16):
    """Bound the per-game label budget without truncating long games.

    Randomize within public decision types and round-robin across types, so
    priority churn cannot crowd out the one available block or response.
    """
    if len(game.points) <= cap:
        return
    rng = np.random.default_rng(seed)
    groups = defaultdict(list)
    objects, slots = [], []
    oi = si = 0
    for i, (event, _, n, m, flags) in enumerate(game.points):
        phase = game.events[event][1]
        category = 'response' if flags & 4 else (phase if phase in (3, 5, 6, 10, 11) else 0)
        groups[(category, bool(flags & 8))].append(i)
        objects.append(game.objects[oi : oi + n])
        slots.append(game.slots[si : si + m])
        oi += n
        si += m
    for group in groups.values():
        rng.shuffle(group)
    chosen = []
    while len(chosen) < cap:
        for group in groups.values():
            if group and len(chosen) < cap:
                chosen.append(group.pop())
    chosen.sort()
    game.points = [game.points[i] for i in chosen]
    game.objects = [o for i in chosen for o in objects[i]]
    game.slots = [o for i in chosen for o in slots[i]]
    del game.events[game.points[-1][0] + 1 :]


def inventory(root):
    names = (root / 'raw-files.txt').read_text().splitlines()
    source = read_json(root / 'snapshot.json')
    assert (
        len(names) == source['captures']
        and digest(root / 'raw-files.txt') == source['filenames_sha256']
    )
    groups = {}
    rows = []
    check = hashlib.sha256()
    part = np.load(root / 'native/capture_partitions.npy')
    with (
        gzip.open(root / 'native/captures.jsonl.gz') as cf,
        gzip.open(root / 'native/capture_groups.jsonl.gz') as gf,
    ):
        for i, (line, group) in enumerate(zip(cf, gf, strict=True)):
            c, g = orjson.loads(line), orjson.loads(group)
            assert i == c['index'] == g['capture'] and names[i] == c['file']
            key = g['group']
            split = group_bucket(key, part[i])
            assert (g['partition'] == 'validation') == bool(part[i])
            assert groups.setdefault(key, (i, split))[1] == split
            check.update((c['sha256'] + '  ' + c['file'] + '\n').encode())
            rows.append((i, groups[key][0], split, c['file'], c['sha256'], tuple(c['match_ids'])))
    assert len(rows) == len(names) == len(part)
    assert check.hexdigest() == source['sha256sum_lines_sha256']
    return rows


def capture(r):
    raw = (ROOT / 'raw' / r[3]).read_bytes()
    if hashlib.sha256(raw).hexdigest() != r[4]:
        raise ValueError(f'Raw capture has changed at {r[0]}')
    return orjson.loads(gzip.decompress(raw))


def run_shard(task):
    name, rows = task
    start = time.monotonic()
    dst = OUT / (name + '.npz')
    if dst.exists() and dst.with_suffix('.json').exists():
        stats = read_json(dst.with_suffix('.json'))
        if stats['sha256'] == digest(dst):
            return stats
    counters = [Counter() for _ in SPLITS]
    data = {k: [] for k in FIELDS}
    for r in rows:
        index, group, split = r[:3]
        stats = counters[split]
        stats['captures'] += 1
        doc = capture(r)
        try:
            seat, games, _ = extract(doc, r[5], IDS, stats, decisions=DECISIONS)
        except Exception as exc:
            raise RuntimeError(f'Error in capture {index}') from exc
        if seat is None:
            stats['no_seat'] += 1
            continue
        if index in EXCLUDED:
            stats['excluded_duplicate'] += 1
            continue
        if games:
            stats['with_points'] += 1
        for game in games:
            if DECISIONS:
                sample_decisions(game, [42, index, game.game])
                for event, _, _, _, flags in game.points:
                    stats[f'phase_{game.events[event][1]}'] += 1
                    stats['responses'] += int(bool(flags & 4))
                    stats['followups'] += int(bool(flags & 8))
            data['games'].append(
                (index, group, split, game.game, len(game.events), len(game.points), len(game.deck))
            )
            stats['retained_hand'] += sum(x[1] == 1 for x in game.slots)
            stats['retained_face'] += sum(x[1] == 2 for x in game.slots)
            stats['retained_exile'] += sum(x[1] == 3 for x in game.slots)
            stats['retained_single'] += sum(x[1] == 1 for x in game.points)
            for key in ('events', 'points', 'objects', 'slots'):
                data[key].extend(getattr(game, key))
            data['decks'].extend(game.deck)
    arrays = {
        key: np.array(data[key], dtype=np.int32 if key == 'games' else np.int16).reshape(-1, width)
        for key, width in WIDTHS.items()
    }
    sizes = {key: len(a) for key, a in arrays.items()}
    assert arrays['games'][:, 4:].sum(0).tolist() == [
        sizes['events'],
        sizes['points'],
        sizes['decks'],
    ]
    assert arrays['points'][:, 2:4].sum(0).tolist() == [sizes['objects'], sizes['slots']]
    with dst.with_suffix('.part').open('wb') as f:
        np.savez(f, **arrays)
    dst.with_suffix('.part').replace(dst)
    stats = dict(
        name=name,
        captures=len(rows),
        splits=dict(zip(SPLITS, counters)),
        sizes=sizes,
        seconds=round(time.monotonic() - start, 2),
        sha256=digest(dst),
    )
    save_json(dst.with_suffix('.json'), stats)
    return stats


def compare_pair(rows):
    a, b = rows
    stats = Counter()
    docs = [capture(row) for row in rows]
    seats = []
    for doc in docs:
        from .timeline import blocks, room

        seats.append(
            next(
                (
                    q[1]
                    for kind, d in blocks(doc['log'])
                    if d
                    and kind == 'MatchGameRoomStateChangedEvent'
                    and (q := room(d, doc['playerId']))
                ),
                None,
            )
        )
    if set(seats) != {1, 2}:
        return {'same_seat': 1}
    stats['pairs'] += 1
    views = [{}, {}]
    for doc, row, view in zip(docs, rows, views):
        extract(doc, row[5], IDS, Counter(), target=seats[0], comparison=view, decisions=DECISIONS)
    left, right = views
    shared = left.keys() & right.keys()
    stats['with_overlap'] += bool(shared)
    stats['states'] += len(shared)
    for key in shared:
        x, y = left[key], right[key]
        stats['exact'] += x == y
        stats['public_counts'] += x[0] == y[0]
        stats['board'] += x[1] == y[1]
        stats['areas'] += x[2] == y[2]
        if x != y:
            for ix in range(len(x[0])):
                if x[0][ix] != y[0][ix]:
                    stats['field_' + str(ix)] += 1
        if x[0][1] in (3, 11):
            stats['main_or_end'] += 1
            stats['main_or_end_match'] += x == y

    # Deduplication removes messages seen by only one player with no public change.
    def sequence(view):
        s = []
        for val in view.values():
            if not s or s[-1] != val:
                s.append(val)
        return s

    u, v = map(sequence, views)
    n = min(len(u), len(v))
    stats['nonempty_same_prefix'] += n > 0 and u[:n] == v[:n]
    stats['both_nonempty'] += n > 0

    def prefixes(view):
        pos = {}
        prev = None
        for (game, sid), entries in view.items():
            if game != prev:
                accumulator = hashlib.sha256()
                prev, current = game, None
            if current != entries:
                accumulator.update(orjson.dumps(entries))
                current = entries
            pos[game, sid] = accumulator.digest()
        return pos

    left_prefix, right_prefix = prefixes(left), prefixes(right)
    stats['exact_history'] += sum(left_prefix[k] == right_prefix[k] for k in shared)
    return stats


def consolidate(path, shards):
    counts = {k: sum(sh['sizes'][k] for sh in shards) for k in FIELDS}
    totals = {k: dict(sum((Counter(sh['splits'][k]) for sh in shards), Counter())) for k in SPLITS}
    print('Merging', counts, flush=True)
    output = {
        k: np.lib.format.open_memmap(
            path / (k + '.npy'),
            mode='w+',
            dtype=np.int32 if k == 'games' else np.int16,
            shape=(counts[k], WIDTHS[k]),
        )
        for k in FIELDS
    }
    cursor = Counter()
    for sh in shards:
        with np.load(path / (sh['name'] + '.npz')) as pack:
            for k, arr in output.items():
                size = sh['sizes'][k]
                arr[cursor[k] : cursor[k] + size] = pack[k]
                cursor[k] += size
    for arr in output.values():
        arr.flush()
    assert cursor == counts
    games = output['games']
    for part, s in enumerate(SPLITS):
        idx = games[:, 2] == part
        totals[s]['retained_games'] = int(idx.sum())
        totals[s]['matches'] = int(len(np.unique(games[idx, 1])))
        totals[s]['retained_points'] = int(games[idx, 5].sum())
        totals[s]['events'] = int(games[idx, 4].sum())
    return dict(
        counts=counts, totals=totals, hashes={k: digest(path / (k + '.npy')) for k in FIELDS}
    )


def main():
    global IDS, ROOT, OUT, EXCLUDED
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--source', type=Path, required=True)
    p.add_argument('--out', type=Path, required=True)
    p.add_argument('--catalogue', type=Path, default=Path('card-features.csv'))
    p.add_argument('--limit', type=int, default=0)
    p.add_argument('--workers', type=int, default=14)
    p.add_argument('--chunk', type=int, default=256)
    p.add_argument('--pairs', type=int, default=0)
    p.add_argument('--decisions', action='store_true', help='Pack the extended decision schema')
    args = p.parse_args()
    global DECISIONS
    DECISIONS = args.decisions
    ROOT, OUT = args.source, args.out
    OUT.mkdir(parents=True, exist_ok=True)
    clock = time.monotonic()
    traits = ROOT / 'rustmage-ed9af17267/feature-refresh/rustmage-card-traits.json'
    if (OUT / 'packed.json').exists():
        raise FileExistsError('This pack is already complete')
    IDS = catalogue(args.catalogue, traits, OUT)
    print('Catalogue ready', len(IDS), 'Arena IDs', flush=True)
    rows = inventory(ROOT)
    print('Verified input ledger and match split', len(rows), flush=True)
    # Always derive exclusions directly from per-match seat identity, including any
    # future corpus changes. Multiple games from one recording stay together.
    groups = defaultdict(list)
    for r in rows:
        groups[r[1]].append(r)
    EXCLUDED = set()
    pairs = []
    for group in groups.values():
        if len(group) > 1:
            seen = set()
            for r in group:
                doc = capture(r)
                if doc['playerId'] in seen:
                    EXCLUDED.add(r[0])
                seen.add(doc['playerId'])
            if len(seen) == 2 and len(group) == 2 and not group[0][2]:
                pairs.append(group)
    if args.limit:
        rows = rows[: args.limit]
    protocol = dict(
        version=DECISION_FORMAT if args.decisions else FORMAT,
        raw=read_json(ROOT / 'snapshot.json'),
        captures=len(rows),
        excluded=sorted(EXCLUDED),
        split_sha256=digest(ROOT / 'native/capture_partitions.npy'),
        sources={
            k: digest(Path(__file__).with_name(k + '.py')) for k in ('schema', 'pack', 'timeline')
        },
        vocab_sha256=digest(OUT / 'vocab.json'),
        chunk=args.chunk,
        training_pairs=len(pairs),
    )
    if (OUT / 'protocol.json').exists() and read_json(OUT / 'protocol.json') != protocol:
        raise ValueError('Existing pack has a different protocol')
    save_json(OUT / 'protocol.json', protocol)
    print(
        'Duplicate captures excluded',
        protocol['excluded'],
        'training pairs',
        len(pairs),
        flush=True,
    )
    with ProcessPoolExecutor(
        max_workers=args.workers, mp_context=multiprocessing.get_context('fork')
    ) as pool:
        if args.pairs:
            c = sum((Counter(s) for s in pool.map(compare_pair, pairs[: args.pairs])), Counter())
            print('Paired reconstruction:', dict(c), flush=True)
            save_json(OUT / 'paired.json', c)
        pieces = [
            (f'part-{i:06}', rows[i : i + args.chunk]) for i in range(0, len(rows), args.chunk)
        ]
        shards = []
        for j, receipt in enumerate(pool.map(run_shard, pieces)):
            shards.append(receipt)
            if j % 8 == 0 or j + 1 == len(pieces):
                print(
                    'shards',
                    j + 1,
                    '/',
                    len(pieces),
                    'games',
                    sum(x['sizes']['games'] for x in shards),
                    'frames',
                    sum(x['sizes']['points'] for x in shards),
                    'seconds',
                    round(time.monotonic() - clock, 1),
                    flush=True,
                )
    details = consolidate(OUT, shards)
    result = dict(**protocol, **details, seconds=time.monotonic() - clock)
    save_json(OUT / 'packed.json', result)
    print('PACKED', orjson.dumps(result).decode(), flush=True)


if __name__ == '__main__':
    main()
