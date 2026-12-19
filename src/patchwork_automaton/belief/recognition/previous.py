"""Isolate the value of true deck knowledge in the completed blind-hand study."""

from pathlib import Path
import argparse
import csv
import os
import numpy as np

from ..data import Corpus
from ..schema import digest, read_json, save_json
from ..studies.scoring import paired


def run(dest):
    w = Path(os.environ['W'])
    c = Corpus(Path(os.environ['B']) / 'pack')
    test = w / 'test/primary'
    oracle = w / 'test-oracle'
    record = read_json(test / 'receipt.json')
    check = read_json(oracle / 'receipt.json')
    frames = np.load(test / 'frames.npy')
    np.testing.assert_array_equal(frames, np.load(oracle / 'frames.npy'))
    group = c.games_for_frame[frames]
    match = c.games[group, 1]
    if not (
        len(frames) == len(np.unique(match)) == 12000
        and np.all(c.games[group, 2] == 2)
        and record['inputs'] == check['inputs']
        and record['inputs']['pack'] == digest(c.path / 'packed.json')
    ):
        raise ValueError('Expected same 12000 test matches')
    counts = c.events[c.eoffset[group] + c.points[frames, 0], 0]
    arms = ('history', 'rank', 'given_uniform', 'given_history')
    vectors = {}
    sources = {}
    for arm in arms:
        path = (oracle if arm.startswith('given') else test) / (arm + '.npz')
        sources[arm] = digest(path)
        with np.load(path) as f:
            vectors[arm] = f['matched']
        if arm.startswith('given'):
            np.testing.assert_allclose(vectors[arm].mean(), check['means'][arm]['matched'])
        elif record['files'][path.name] != sources[arm]:
            raise ValueError('Old scores changed')
    all_rows = np.ones(len(frames), bool)
    subsets = [
        ('all', all_rows),
        ('1-3', counts <= 3),
        ('4-6', (counts >= 4) & (counts <= 6)),
        ('7+', counts >= 7),
        *[(str(i), counts == i) for i in range(1, 13)],
        ('13+', counts >= 13),
    ]
    rows = []
    for bucket, ix in subsets:
        v = {k: a[ix] for k, a in vectors.items()}
        diff = paired(v['given_history'] - v['history'], match[ix])
        data = {k: float(a.mean()) for k, a in v.items()}
        rows.append(
            dict(
                turn=bucket,
                n=int(ix.sum()),
                **data,
                ratio=data['given_history'] / data['history'],
                share=float(
                    (diff['delta'] * ix.sum())
                    / np.sum(vectors['given_history'] - vectors['history'])
                ),
                **diff,
            )
        )
    dest.mkdir(exist_ok=False, parents=True)
    with (dest / 'privileged.csv').open('w', newline='') as out:
        writer = csv.DictWriter(out, list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    save_json(
        dest / 'check.json',
        dict(
            inputs=record['inputs'],
            sha256=sources,
            source=digest(Path(__file__)),
            positions=len(match),
            matches=len(np.unique(match)),
        ),
    )
    print('Prior paired diagnostics reconstructed')


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--out', type=Path, default=Path('previous'))
    run(p.parse_args().out)
