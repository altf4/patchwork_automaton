"""Secondary sensitivity to repeated exact lists among independent test matches."""

import argparse
from pathlib import Path

import numpy as np

from patchwork_automaton.belief.schema import digest, read_json, save_json
from patchwork_automaton.belief.studies.core import Inputs
from patchwork_automaton.belief.studies.scoring import paired
from patchwork_automaton.belief.studies.summaries import (
    PRINCIPAL,
    inspect_forecasts,
    read_npz,
    write_csv,
)


def sensitivity(destination, extra):
    # Only score files are used as predictions. Private list membership is
    # consulted once, after fixing predictions, solely to define reporting groups.
    d = Inputs()
    folder = Path('test/primary')
    f, predictions = inspect_forecasts(d, folder, 2)
    for more in [Path('weight-test/primary'), *extra]:
        g, new = inspect_forecasts(d, more, 2)
        np.testing.assert_array_equal(f, g)
        predictions.update(new)
    particle = read_npz(Path('test-filter/primary/particle.npz'))
    for field, value in read_json('test-filter/receipt.json')['groups']['primary'][
        'particle'
    ].items():
        np.testing.assert_allclose(particle[field].mean(), value, atol=1e-10)
    predictions['particle'] = particle
    game = d.c.games_for_frame[f]
    match = d.c.games[game, 1]
    if len(f) != 12000 or len(np.unique(match)) != len(f):
        raise ValueError('Each primary match must occur exactly once')
    registrations = d.c.decks_dense[game]
    decks, index, counts = np.unique(registrations, axis=0, return_inverse=True, return_counts=True)
    frequency = {
        deck.tobytes(): int(count)
        for deck, count in zip(d.catalog.decks, d.catalog.frequency, strict=True)
    }
    freq = np.array([frequency.get(r.tobytes(), 0) for r in decks])[index]
    if (freq == 0).sum() != 1589:
        raise ValueError('Unexpected novel-list count')
    groups = {
        'all': np.ones(len(index), bool),
        'unseen': freq == 0,
        '1-9': (freq >= 1) & (freq < 10),
        '10-99': (freq >= 10) & (freq < 100),
        '100-999': (freq >= 100) & (freq < 1000),
        '1000+': freq >= 1000,
    }
    rows = []
    for name, mask in groups.items():
        unique, code, qty = np.unique(index[mask], return_counts=True, return_inverse=True)
        if len(unique) < 2:
            continue
        for arm in (
            'random',
            'control',
            *PRINCIPAL,
            'rank_only',
            'scaled',
            'exposure',
            'joint',
            'joint_hand',
            'joint_rank',
        ):
            if arm not in predictions:
                continue
            for field in ('matched', 'count_score'):
                score = predictions[arm][field][mask].astype(float)
                reference = predictions['history'][field][mask].astype(float)
                for weighting in ('match', 'list'):
                    if weighting == 'list':
                        v = np.bincount(code, score) / qty
                        ref = np.bincount(code, reference) / qty
                        clusters = np.arange(len(qty))
                    else:
                        v, ref = score, reference
                        clusters = code
                    stats = paired(v - ref, clusters, indexed=True)
                    rows.append(
                        dict(
                            group=name,
                            weighting=weighting,
                            matches=int(mask.sum()),
                            lists=len(qty),
                            arm=arm,
                            metric=field,
                            score=v.mean(),
                            baseline=ref.mean(),
                            **stats,
                        )
                    )
    destination.mkdir(parents=True, exist_ok=False)
    write_csv(destination / 'sensitivity.csv', rows)
    save_json(
        destination / 'receipt.json',
        dict(
            inputs=d.meta,
            unique=len(counts),
            singleton_lists=int((counts == 1).sum()),
            max_repeats=int(counts.max()),
            n=len(f),
            effective_lists=float(len(f) ** 2 / (counts @ counts)),
            source=digest(Path(__file__)),
            groups={
                name: dict(matches=int(mask.sum()), lists=int(len(np.unique(index[mask]))))
                for name, mask in groups.items()
            },
            grouping='Exact opponent main list. Frequency bands count its occurrences in training seat-games.',
        ),
    )
    print(
        'Exact mains', len(counts), 'appearing once', int((counts == 1).sum()), 'max', counts.max()
    )
    for record in rows:
        if record['group'] == 'all' and record['arm'] == 'rank':
            print(
                record['weighting'],
                record['metric'],
                *[round(record[k], 6) for k in ('score', 'baseline', 'delta', 'low', 'high')],
            )


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--out', type=Path, required=True)
    p.add_argument('--extra', type=Path, nargs='*', default=[])
    args = p.parse_args()
    sensitivity(args.out, args.extra)
