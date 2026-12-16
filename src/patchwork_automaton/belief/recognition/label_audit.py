"""Audit the sensitivity of auxiliary family labels to the reference frequency table."""

from collections import Counter
from pathlib import Path
import argparse
import csv
import os
import sys
import numpy as np

from ..schema import digest, save_json
from .cohort import games
from .data import Dataset


def classify(pool, source, boards, subset):
    origin = pool.load(pool.ED.parent / 'references.json.gz')
    update = pool.load(pool.ED / 'reference-update.json.gz')
    ref = origin['references'] + update['references']
    for r in ref:
        r['board'] = pool.november.canonical(r['main'])
        r['board_key'] = tuple(sorted(r['board'].items()))
    anchors = [r['board'] for r in ref]
    freq = len(subset), Counter(n for i in subset for n in boards[i])
    lands, colors = pool.ci.card_facts(origin, update['extraCardData'])
    published = np.array([r['kind'] != 'Reviewed' for r in ref])
    masks = {
        m: np.array([r['macro'] == m for r in ref]) for m in (*pool.november.MACROS, 'Unresolved')
    }
    result = []
    for low in range(0, len(boards), 512):
        cos, edits = pool.november.similarities(boards[low : low + 512], anchors, lands, freq)
        for j, (similarity, changed) in enumerate(zip(cos, edits, strict=True)):
            i = low + j
            row = source[i].copy()
            pool.ci.assign(
                row,
                boards[i],
                dict(cosine=similarity, edits=changed),
                ref,
                update,
                published,
                masks,
                colors,
            )
            family, _ = pool.signatures.review(row['family'], row['macro'], boards[i])
            result.append(family)
    return np.asarray(result)


def run(out):
    root = Path(os.environ['I'])
    sys.path.insert(0, str(root / 'expanded-pool'))
    import build_pool as pool

    d = Dataset()
    source = pool.load(pool.WORK / 'boards.json')
    classified = pool.load(pool.WORK / 'classified.json')
    idx = {r['id']: i for i, r in enumerate(source)}
    boards = [Counter(r['main']) for r in source]
    original = np.asarray([r['family'] for r in classified])
    if [r['id'] for r in source] != [r['id'] for r in classified]:
        raise ValueError('Different registration order')
    first = {}
    for part in ('participation.tsv', 'validation-participation.tsv'):
        with (root / 'volunteer-audit' / part).open() as stream:
            for row in csv.DictReader(stream, delimiter='\t'):
                if int(row['first']) == 1:
                    first[int(row['i'])] = idx[row['deck']]
    labelled = d.labels['family'] >= 0
    code = np.asarray([first.get(int(c), -1) for c in d.g[:, 0]])
    np.testing.assert_array_equal(code >= 0, labelled)
    np.testing.assert_array_equal(
        original[code[labelled]], d.labels['families'][d.labels['family'][labelled]]
    )
    print('Crosswalk verified', int(labelled.sum()), len(source), flush=True)
    np.testing.assert_array_equal(classify(pool, source, boards, range(len(boards))), original)
    result = {}
    for era in ('all', 'before'):
        tr = games(d, 0, era)
        subset = np.unique(code[tr][labelled[tr]])
        updated = classify(pool, source, boards, subset)
        diff = updated != original
        changes = []
        for split in range(3):
            g = games(d, split, era)
            valid = code[g][labelled[g]]
            changes.append(
                dict(
                    labelled=len(valid),
                    different=int(diff[valid].sum()),
                    unique=len(np.unique(valid)),
                    distinct_changed=int(diff[np.unique(valid)].sum()),
                )
            )
        result[era] = dict(frequency_decks=len(subset), splits=changes)
        print(era, result[era], flush=True)
    save_json(
        out,
        dict(
            original_frequency_decks=len(source),
            verified=True,
            study=result,
            inputs=d.hash,
            source=digest(Path(__file__)),
            original=digest(pool.WORK / 'classified.json'),
            labeller=digest(Path(pool.__file__)),
            reference=digest(pool.ED / 'reference-update.json.gz'),
        ),
    )


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--out', type=Path, default=Path('labels.json'))
    run(p.parse_args().out)
