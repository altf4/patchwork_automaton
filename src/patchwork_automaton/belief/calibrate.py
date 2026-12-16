"""Last-card calibration, with the true deck hidden and no other hand cards."""

import argparse
from pathlib import Path

import numpy as np

from .blind import Panel, PublicInference, score
from .data import Corpus
from .hands import ROLES
from .metrics import bootstrap, compare
from .network import load_model
from .retrieval import Catalog
from .schema import digest, read_json, save_json
from .train import configure


def bins(p, truth):
    groups = np.searchsorted([0.05, 0.10, 0.15, 0.20, 0.30, 0.50, 0.75], p, side='right')
    out = []
    for i in np.unique(groups):
        sel = groups == i
        out.append(
            dict(
                count=int(sel.sum()),
                mean=float(p[sel].mean()),
                actual=float(truth[sel].mean()),
                bucket=int(i),
            )
        )
    return out


def reliability(confidence, top, p, y, roles):
    info = dict(
        top_confidence=float(confidence.mean()),
        top_accuracy=float(top.mean()),
        confidence_bins=bins(confidence, top),
    )
    info['ece'] = sum(
        abs(x['mean'] - x['actual']) * x['count'] for x in info['confidence_bins']
    ) / len(top)
    for j, role in enumerate(roles):
        guess, truth = p[:, j], y[:, j]
        info[role] = dict(
            brier=float(((guess - truth) ** 2).mean()),
            actual=float(truth.mean()),
            positives=int(truth.sum()),
            mean=float(guess.mean()),
            bins=bins(guess, truth),
        )
    return info


def calibrate(c, catalog, panel, model):
    single = c.points[panel.ix, 1] == 1
    panel.eligible = panel.eligible[single]
    panel.ix = panel.ix[single]
    roles = dict(ROLES, land=[])
    masks = [np.isin(c.names, names) for names in ROLES.values()]
    masks.append(c.traits[:, c.vocab['features'].index('type.land')] > 0.0)

    def compress(p):
        return np.column_stack([p.max(1), *[p[:, mask].sum(1) for mask in masks]])

    seen, neural, base = [], [], []

    def consume(frames, pp, rr):
        seen.append(frames)
        neural.append(compress(pp))
        base.append(compress(rr))

    _, scores = score(c, catalog, panel, PublicInference(model), observe=consume)
    frames = np.concatenate(seen)
    np.testing.assert_array_equal(frames, panel.ix)
    ids = c.slots[c.qoffset[frames], 0]
    targets = np.asarray(masks, dtype=float).T[ids]
    pp, rr = np.concatenate(neural), np.concatenate(base)
    out = {}
    empty = (c.points[frames, 4] & 1) > 0
    for name, mask in [('all', np.ones_like(empty)), ('from_empty', empty), ('other', ~empty)]:
        s = scores[mask]
        comp = compare(s)
        comp['intervals'] = bootstrap(c, frames[mask], s)
        for key, value, hits in [('model', pp, s[:, 2]), ('random', rr, s[:, 6])]:
            comp[key].update(
                reliability(value[mask, 0], hits, value[mask, 1:], targets[mask], roles)
            )
        out[name] = comp
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--pack', type=Path, required=True)
    ap.add_argument('--model', type=Path, required=True)
    ap.add_argument('--panel', type=Path, required=True)
    ap.add_argument('--reference', type=Path, required=True)
    ap.add_argument('--out', type=Path, required=True)
    args = ap.parse_args()
    configure(42)
    corp = Corpus(args.pack, verify=False)
    identity = corp.receipt['vocab_sha256']
    cat = Catalog.load(args.panel.parent / 'catalog.npz', identity)
    panel = Panel(args.panel, corp, cat)
    checkpoint = args.model / 'best.npz'
    reference = read_json(args.reference)
    sha = digest(checkpoint)
    if sha != reference['checkpoint_sha256'] or reference['panel'] != panel.info:
        raise ValueError('Wrong calibration reference')
    model = load_model(checkpoint, corp.traits, identity)
    results = calibrate(corp, cat, panel, model)
    for method in ('model', 'random'):
        for k, v in reference['metrics']['single'][method].items():
            np.testing.assert_allclose(results['all'][method][k], v, atol=1.0e-5)
    save_json(
        args.out,
        dict(
            checkpoint=sha,
            split=panel.split,
            confidence_edges=[0.05, 0.10, 0.15, 0.20, 0.30, 0.50, 0.75],
            roles=ROLES,
            metrics=results,
        ),
    )
    print(
        [
            (
                k,
                v['positions'],
                v['nll_gain_bits'],
                v['model']['top_hit'],
                v['model']['top_confidence'],
            )
            for k, v in results.items()
        ]
    )


if __name__ == '__main__':
    main()
