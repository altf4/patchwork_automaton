"""Offline follow-up. Is the last particle resampling step costing probability quality?"""

import argparse
from pathlib import Path

import numpy as np

from patchwork_automaton.belief.hands import multiset_hits
from patchwork_automaton.belief.schema import digest, read_json, save_json
from patchwork_automaton.belief.studies.core import Inputs, TASKS
from patchwork_automaton.belief.studies.filter_eval import verified
from patchwork_automaton.belief.studies.scoring import paired
from patchwork_automaton.belief.studies.summaries import read_npz, write_csv
from patchwork_automaton.belief.studies.transitions import ACT

GRID = (0.0, 1 / 64, 1 / 32, 1 / 16, 1 / 8, 1 / 4, 1 / 2, 1.0)


def evaluator(samples, truth, roles):
    """Index copy thresholds once and apply many weight sets to the same particles."""
    n, k, width = samples.shape
    h = (truth > 0).sum(1)
    if np.any((samples > 0).sum(2) != h[:, None]) or np.any(h == 0):
        raise ValueError('Wrong number of copies')
    hits = multiset_hits(samples, truth) / h[:, None]
    order = np.tril(samples[:, :, :, None] == samples[:, :, None, :]).sum(-1)
    i, j, c = np.nonzero(samples)
    stride = len(roles) * (width + 1)
    keys = i * stride + samples[i, j, c].astype(np.int64) * (width + 1) + order[i, j, c]
    ids, seg = np.unique(keys, return_inverse=True)
    role = roles[samples, : len(TASKS)].max(2)
    target = roles[truth, : len(TASKS)].max(1)

    def score(logits):
        if logits.shape != (n, k):
            raise ValueError('Incorrect particle axis')
        w = np.exp(logits - logits.max(axis=1, keepdims=True))
        w /= w.sum(1, keepdims=True)
        matched = (w * hits).sum(1)
        p = np.bincount(seg, weights=w[i, j])
        norm = np.bincount(ids // stride, weights=p**2, minlength=n)
        probs = np.einsum('nkr,nk->nr', role, w)
        return dict(
            matched=matched,
            count_score=1 - 2 * matched + norm / h,
            role_brier=((probs - target) ** 2).mean(1),
            ess=1 / (w**2).sum(1),
        )

    return score


def measure(d, split, panel, modes):
    parent = Path('val-filter' if split == 1 else 'test-filter')
    forecast = Path('verified-val' if split == 1 else 'test') / panel
    receipt = read_json(parent / 'receipt.json')
    meta = receipt['groups'][panel]
    if (
        receipt['split'] != split
        or d.meta != receipt['inputs']
        or meta['particle']['intermediate'] != 0
    ):
        raise ValueError('A prior resampling or input mismatch would invalidate the contrast')
    frames, proposal = verified(d, forecast, split)
    if not np.all(d.split[frames] == split):
        raise ValueError('Wrong split')
    history = read_npz(forecast / 'history.npz')
    sir = read_npz(parent / panel / 'particle.npz')
    traces = read_npz(parent / panel / 'paths.npz')
    ll = traces['log'].sum(1, dtype=float)
    active = (traces['mode'] == ACT).any(1)
    if not np.isfinite(ll).all() or (ll[~active] != 0).any():
        raise ValueError('Invalid likelihood')
    for field in ('matched', 'count_score', 'role_brier'):
        np.testing.assert_allclose(sir[field].mean(), meta['particle'][field], atol=1e-10)
    out = {k: [] for k in modes}
    for a in range(0, len(frames), 256):
        chunk = slice(a, a + 256)
        evaluate = evaluator(proposal[chunk], d.truth(frames[chunk]), d.role)
        learned, coarse = np.moveaxis(ll[chunk], -1, 0)
        for name, (strength, ratio) in modes.items():
            scores = evaluate(strength * (learned - coarse if ratio else learned))
            if not strength:
                for key in ('matched', 'count_score', 'role_brier'):
                    np.testing.assert_allclose(scores[key], history[key][chunk], atol=1e-11)
            out[name].append(scores)
    values = {
        k: {field: np.concatenate([item[field] for item in records]) for field in records[0]}
        for k, records in out.items()
    }
    values.update(history=history, particle=sir)
    match = d.c.games[d.c.games_for_frame[frames], 1]
    return values, match, active, receipt['strength'], digest(parent / panel / 'paths.npz')


def main(out):
    d = Inputs()
    out.mkdir(exist_ok=False, parents=True)
    modes = {
        f'{name}_{s}': (s, ratio) for name, ratio in [('raw', False), ('ratio', True)] for s in GRID
    }
    val, _, _, fixed, source = measure(d, 1, 'primary', modes)
    rows = [
        dict(
            kind=name.split('_')[0],
            strength=s,
            **{field: float(values.mean()) for field, values in val[name].items()},
        )
        for name, (s, _) in modes.items()
    ]
    write_csv(out / 'grid.csv', rows)
    choice = {
        kind: min((r for r in rows if r['kind'] == kind), key=lambda r: r['count_score'])[
            'strength'
        ]
        for kind in ('raw', 'ratio')
    }
    selection = dict(
        chosen=choice,
        source=digest(Path(__file__)),
        val_paths=source,
        inputs=d.meta,
        fixed=fixed,
        criterion='validation count Brier, including zero',
    )
    save_json(out / 'selection.json', selection)
    print('Selected on validation', choice, flush=True)
    test_modes = dict(
        no_update=(0.0, False),
        fixed=(fixed, False),
        raw=(choice['raw'], False),
        ratio=(choice['ratio'], True),
    )
    result = []
    receipts = {}
    for panel in ('primary', 'one'):
        scores, match, active, strength, sha = measure(d, 2, panel, test_modes)
        if strength != fixed:
            raise ValueError('Strength changed')
        receipts[panel] = sha
        for group, mask in [('all', np.ones(len(match), bool)), ('updated', active)]:
            for arm, ref in [
                ('fixed', 'particle'),
                ('fixed', 'history'),
                ('raw', 'history'),
                ('ratio', 'history'),
                ('ratio', 'raw'),
            ]:
                for field in ('count_score', 'matched', 'role_brier'):
                    est, base = (scores[key][field][mask] for key in (arm, ref))
                    result.append(
                        dict(
                            panel=panel,
                            group=group,
                            positions=len(est),
                            arm=arm,
                            reference=ref,
                            metric=field,
                            score=float(est.mean()),
                            baseline=float(base.mean()),
                            **paired(est - base, match[mask]),
                        )
                    )
    save_json(
        out / 'receipt.json', dict(selection=digest(out / 'selection.json'), test_paths=receipts)
    )
    write_csv(out / 'weighted.csv', result)
    for r in result:
        if r['panel'] == 'primary' and r['group'] == 'all' and r['metric'] == 'count_score':
            print(
                r['arm'],
                r['reference'],
                *[round(r[k], 7) for k in ('score', 'baseline', 'delta', 'low', 'high')],
            )


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', type=Path, required=True)
    main(parser.parse_args().out)
