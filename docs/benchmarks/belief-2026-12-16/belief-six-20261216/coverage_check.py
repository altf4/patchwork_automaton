"""Retrospective feasibility checks on fixed list panels, after all hand predictions."""

from pathlib import Path
import argparse

import numpy as np
from patchwork_automaton.belief.schema import digest, read_json, save_json
from patchwork_automaton.belief.studies.core import Inputs
from patchwork_automaton.belief.studies.panels import get_panel, selected
from patchwork_automaton.belief.studies.summaries import read_npz


def run(dest):
    d = Inputs()
    panel = get_panel(d, 2)
    positions = selected(d, panel)
    frames = panel.frames[positions]
    for folder in ['test-oracle', 'all-catalog', 'test/primary', 'wide/primary']:
        np.testing.assert_array_equal(frames, np.load(Path(folder) / 'frames.npy'))
        meta = read_json(Path(folder) / 'receipt.json')
        if meta['inputs'] != d.meta or meta['split'] != 2:
            raise ValueError('Not the fixed test population')
    c = d.c
    cat = d.catalog
    lists = {r.tobytes(): j for j, r in enumerate(cat.decks)}
    held = d.truth(frames)
    game = c.games_for_frame[frames]
    if len(np.unique(c.games[game, 1])) != len(frames):
        raise ValueError('Need one position per match')
    actual = np.array([lists.get(x.tobytes(), -1) for x in c.decks_dense[game]])
    available = []
    # Count lists which could explain both the known cards and the entire true hand.
    # This uses private labels, so the result is never a proposal or a model input.
    for i, f in enumerate(frames):
        exposed = d.public.public[f]
        revealed = tuple(int(x) for x in exposed if x)
        size = int(d.public.size[f])
        inside = tuple(sorted(revealed + tuple(int(x) for x in held[i] if x)))
        compatible = cat.compatible(size, inside)[0]
        if (actual[i] >= 0) != (actual[i] in compatible):
            raise ValueError('The registered list must contain its own hand')
        available.append(len(compatible))
    counts = np.asarray(available)
    if np.any(counts > panel.counts[positions]):
        raise ValueError('More candidates after conditioning')
    results = {}
    for budget in ['64', '256', 'all']:
        if budget == 'all':
            exact = actual >= 0
            possible = counts > 0
        else:
            r = read_npz(Path('test-oracle') / ('closest_' + budget + '.npz'))
            exact = r['exact_candidate'].astype(bool)
            possible = r['any_can_hold_all'].astype(bool)
        if (exact & ~possible).any() or (possible & (counts == 0)).any():
            raise ValueError('Invalid full-hand support')
        results[budget] = dict(
            exact=int(exact.sum()),
            possible=int(possible.sum()),
            possible_without_exact=int((possible & ~exact).sum()),
            possible_novel=int((possible & (actual < 0)).sum()),
            fraction=float(possible.mean()),
        )
    report = dict(
        inputs=d.meta,
        positions=len(frames),
        novel=int((actual < 0).sum()),
        budgets=results,
        observations=digest(Path('test/primary/frames.npy')),
        source=digest(Path(__file__)),
        stage='post-hoc feasibility only, private hand and main used in scoring',
    )
    save_json(dest, report)
    print('Coverage', results)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', type=Path, required=True)
    run(parser.parse_args().out)
