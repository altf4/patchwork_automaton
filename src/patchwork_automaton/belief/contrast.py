"""Matched test comparisons, including unseen submitted main decks.

Use the submitted list solely for the post-hoc 'seen before' slice. Scores are
frozen before this program is run. No private information is sent to a model.
"""

import argparse
from pathlib import Path

import numpy as np

from .data import Corpus
from .metrics import bootstrap, compare
from .schema import read_json, save_json


def paired(corp, frames, history, snapshot, intervals=False):
    np.testing.assert_allclose(history[:, 4:], snapshot[:, 4:], atol=1.0e-6)
    if not len(frames):
        return dict(positions=0)
    h = compare(history)
    s = compare(snapshot)
    pair = np.column_stack((history[:, :4], snapshot[:, :4]))
    advantage = compare(pair)
    out = dict(
        positions=len(frames),
        history=h['model'],
        snapshot=s['model'],
        random=h['random'],
        history_bits_over_random=h['nll_gain_bits'],
        snapshot_bits_over_random=s['nll_gain_bits'],
        history_bits_over_snapshot=advantage['nll_gain_bits'],
        sample_gain=h['model']['sample_hit'] - s['model']['sample_hit'],
        top_gain=h['model']['top_hit'] - s['model']['top_hit'],
    )
    matches, g = np.unique(corp.games[corp.games_for_frame[frames], 1], return_inverse=True)
    weights = 1.0 / np.bincount(g)[g]
    means = np.average(np.column_stack([history[:, :4], snapshot]), weights=weights, axis=0)
    out['matches'] = len(matches)
    out['match_balanced'] = {
        arm: dict(nll=nll, sample_hit=sample, top_hit=top, brier=brier)
        for arm, (nll, sample, top, brier) in zip(
            ['history', 'snapshot', 'random'], means.reshape(3, 4).tolist()
        )
    }
    if intervals:
        ci = bootstrap(corp, frames, pair)
        out['intervals_vs_snapshot'] = {
            label: ci['intervals'][name]
            for label, name in [
                ('bits', 'bits'),
                ('sample_hit', 'sample_advantage'),
                ('top_hit', 'top_advantage_vs_mode'),
            ]
        }
    return out


def compare_results(corp, directory, prefix, registered):
    def load(arm):
        path = directory / (prefix + arm) / 'best.npz'
        receipt = read_json(path.with_suffix('.json'))
        if receipt.get('split', receipt.get('panel', {}).get('split')) != 2:
            raise ValueError('Expected test data')
        with np.load(path) as arr:
            return arr['frames'], arr['scores']

    frames, h = load('history')
    control, s = load('snapshot')
    np.testing.assert_array_equal(frames, control)
    assert np.all(corp.games[corp.games_for_frame[frames], 2] == 2)
    n = corp.points[frames, 1]
    from_empty = (corp.points[frames, 4] & 1) > 0
    seen = registered[corp.games_for_frame[frames]]
    t = corp.events[corp.eoffset[corp.games_for_frame[frames]] + corp.points[frames, 0], 0]
    filters = dict(
        hand=n > 0,
        single=n == 1,
        from_empty=(n == 1) & from_empty,
        other_single=(n == 1) & ~from_empty,
        seen=(n > 0) & seen,
        novel=(n > 0) & ~seen,
        novel_single=(n == 1) & ~seen,
        early=(n > 0) & (t <= 3),
        late=(n > 0) & (t >= 7),
    )
    for k in range(2, 8):
        filters['size_' + str(k)] = n == k
    filters['size_8plus'] = n >= 8
    return {
        name: paired(
            corp,
            frames[mask],
            h[mask],
            s[mask],
            name in ('hand', 'single', 'novel', 'from_empty', 'other_single'),
        )
        for name, mask in filters.items()
    }


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--pack', type=Path, required=True)
    p.add_argument('--analysis', type=Path, required=True)
    args = p.parse_args()
    corp = Corpus(args.pack, verify=False)
    train = {d.tobytes() for d in corp.decks_dense[corp.splits[0]]}
    seen = np.zeros(len(corp.games), bool)
    seen[corp.splits[2]] = [d.tobytes() in train for d in corp.decks_dense[corp.splits[2]]]
    out = dict(test_games=len(corp.splits[2]), exact_list_previously_seen=int(seen.sum()))
    for name, prefix in [('hidden', 'test_'), ('provided', 'probes_')]:
        out[name] = compare_results(corp, args.analysis, prefix, seen)
        print(name, out[name]['hand'], flush=True)
    save_json(args.analysis / 'contrast.json', out)


if __name__ == '__main__':
    main()
