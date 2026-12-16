"""Build cross-fitted deck proposals with entire matches kept in the same fold.

A prefix is only matched against registrations in the opposite training fold.
The predictor sees the list budget, public counts and the observed cards.
"""

import argparse
from pathlib import Path
import time

import numpy as np

from ..data import Corpus
from ..deck_data import PublicData
from ..retrieval import Catalog
from ..schema import digest, save_json


def training_folds(c):
    rows = c.splits[0]
    matches, gid = np.unique(c.games[rows, 1], return_inverse=True)
    shuffled = np.random.default_rng(42).permutation(len(matches)) % 2
    fold = np.full(len(c.games), -1, np.int8)
    fold[rows] = shuffled[gid]
    if len(np.intersect1d(c.games[fold == 0, 1], c.games[fold == 1, 1])):
        raise ValueError('Match spans two proposal folds')
    return fold


def build(args):
    start = time.monotonic()
    args.out.mkdir(parents=True, exist_ok=False)
    c = Corpus(args.pack)
    pub = PublicData(args.features, c)
    cat = Catalog.load(args.catalog, c.receipt['vocab_sha256'])
    fold = training_folds(c)
    all_rows = c.games_for_frame
    frames = np.flatnonzero((fold[all_rows] >= 0) & (c.points[:, 1] > 0)).astype(np.int32)
    key_to_id = {d.tobytes(): j for j, d in enumerate(cat.decks)}
    registrations = np.array([key_to_id[d.tobytes()] for d in c.decks_dense[c.splits[0]]])
    full = np.bincount(registrations, minlength=len(cat.decks))
    np.testing.assert_array_equal(full, cat.frequency)
    print('loaded', len(frames), 'time', round(time.monotonic() - start), flush=True)
    rng = np.random.default_rng(48177)
    lengths = np.zeros(len(frames), np.int32)
    offsets = np.zeros_like(lengths)
    counts = np.zeros_like(lengths)
    arrays = {name: [] for name in ('deck', 'prior', 'log')}
    pointer = 0
    report = []
    for k in (0, 1):
        freq = np.bincount(registrations[fold[c.splits[0]] != k], minlength=len(cat.decks))
        usable = np.flatnonzero(freq)
        proposals = Catalog(cat.decks[usable], freq[usable], len(c.names))
        idxs = np.flatnonzero(fold[all_rows[frames]] == k)
        cache = {}
        cache_card, cache_log, cache_prior = [], [], []
        for i, j in enumerate(idxs):
            f = frames[j]
            known = pub.public[f]
            ids = tuple(int(t) for t in known[: np.count_nonzero(known)][::-1])
            key = (int(pub.size[f]), ids)
            if key not in cache:
                candidates, prior, log = proposals.subset(*key, args.limit, rng)
                n = len(candidates)
                cache[key] = (pointer, n, len(proposals.compatible(*key)[0]))
                if n:
                    cache_card.append(usable[candidates].astype(np.int32))
                    cache_log.append(log.astype(np.float32))
                    cache_prior.append(prior.astype(np.float32))
                    pointer += n
            offsets[j], lengths[j], counts[j] = cache[key]
            if (i + 1) % 250000 == 0:
                print(
                    'fold',
                    k,
                    i + 1,
                    'unique',
                    len(cache),
                    'seconds',
                    round(time.monotonic() - start),
                    flush=True,
                )
        for name, items in zip(
            ('deck', 'prior', 'log'), (cache_card, cache_prior, cache_log), strict=True
        ):
            arrays[name].append(np.concatenate(items))
        report.append(
            dict(
                fold=k,
                frames=len(idxs),
                hypotheses=int(len(usable)),
                unique=len(cache),
                count=int(freq.sum()),
                supported=int(np.count_nonzero(lengths[idxs])),
            )
        )
        proposals.compatible.cache_clear()
        del proposals, cache, cache_card, cache_log, cache_prior
    rows = {name: np.concatenate(arr) for name, arr in arrays.items()}
    rows.update(frames=frames, lengths=lengths, start=offsets, counts=counts, fold=fold)
    for name, arr in rows.items():
        np.save(args.out / (name + '.npy'), arr)
    result = dict(
        split=0,
        limit=args.limit,
        proposals=pointer,
        folds=report,
        pack_sha256=digest(args.pack / 'packed.json'),
        features_sha256=digest(args.features / 'features.json'),
        catalog=digest(args.catalog),
        source=digest(Path(__file__)),
        seconds=time.monotonic() - start,
        hashes={p.stem: digest(p) for p in args.out.glob('*.npy')},
    )
    save_json(args.out / 'summary.json', result)
    print('DONE', report, round(result['seconds']), flush=True)


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    for key in ('pack', 'features', 'catalog', 'out'):
        p.add_argument('--' + key, required=True, type=Path)
    p.add_argument('--limit', type=int, default=24)
    build(p.parse_args())
