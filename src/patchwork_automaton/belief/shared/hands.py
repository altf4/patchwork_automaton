"""Paired complete-list transfers on the frozen ordinary-hand panel."""

import argparse
from collections import defaultdict
import os
from pathlib import Path
from types import SimpleNamespace
import time

import numpy as np
import tensorflow as tf

from ..recognition.answers import histogram
from ..recognition.api import make_main
from ..recognition.conditioning import evidence, law
from ..recognition.data import Dataset
from ..recognition.family_check import groupby
from ..recognition.hands import STATS, draw_tables, pack, select_lists, simulate
from ..recognition.posterior import labels_for, top_names
from ..recognition.report import write
from ..recognition.worlds import panel
from ..schema import digest, read_json, save_json
from ..studies.benchmark import DRAWS, DRAW_SEED
from ..studies.core import Inputs, named_roles
from ..studies.forecast import Generator
from ..studies.scoring import empirical, paired
from ..train import configure
from .calibrate import checked
from .predict import JointPredictor, frame_inputs
from .reference import coins, decoder, original


def infer(d, f, engine, corrections, u, mode='match', batch=128, *, point_weights=None):
    """Save one context per position and exactly one proposed list per sampled world."""
    indices = []
    unadjusted, points = [], []
    z = []
    for lo in range(0, len(f), batch):
        sub = f[lo : lo + batch]
        x = frame_inputs(d, sub, mode)
        shown = d.p.public[sub]
        output = engine.read(x, shown)
        z.append(output.z.numpy())
        bins = labels_for(x)
        if point_weights is not None:
            probabilities = output.consensus(x, point_weights).copies
            point = top_names(
                engine.space, probabilities, d.p.size[sub] - np.count_nonzero(shown, axis=1)
            )
        for j, extra in enumerate(x['extra']):
            entry = evidence(engine.bank, extra, shown[j], output.neural, output.prior, j)
            ids, prob = law(entry, corrections[bins[j]])
            coin = u[lo + j, :, 0]
            indices.append(select_lists(ids, prob, coin))
            if point_weights is not None:
                # Same 256-candidate shortlist without either neural correction.
                unadjusted.append(select_lists(*law(entry, [0.0, 0.0]), coin))
                points.append(make_main(shown[j][shown[j] > 0], point[j], int(extra[0])).main)
    result = np.concatenate(z), np.array(indices, np.int32)
    if point_weights is None:
        return result
    return *result, np.asarray(unadjusted, np.int32), pack(points)


def sample_score(
    d, f, model, z, u, indices=None, *, neutral=False, batch=128, return_samples=False
):
    """Array z is aligned with f. No cached activations enter the new decoder.

    With indices, force the deck chosen with coin 0. A supplied-main diagnostic
    directly uses the true list, without exposing it to the public encoder.
    """
    output = defaultdict(list)
    generated = []
    role = named_roles(d.c)
    supplied = indices is None
    if supplied:
        decks = d.c.decks_dense[d.game[f]]
        gen = draw_tables(model, decks)
        indices = np.arange(len(f), dtype=np.int32)[:, None]
    else:
        decks = model.base.catalog.decks
        gen = model.draw
    k = u.shape[1]
    for lo in range(0, len(f), batch):
        s = slice(lo, lo + batch)
        sub = f[s]
        ix = indices[s]
        lists = decks[ix]
        exposed = histogram(d.p.public[sub], len(d.c.names))
        taken = exposed[np.arange(len(sub))[:, None, None], lists[:, :, :, 0]]
        pools = (lists[:, :, :, 1] - taken).astype(np.float32)
        remaining = d.p.size[sub] - (d.p.public[sub] > 0).sum(1)
        if (
            np.any(pools < 0)
            or np.any(pools.sum(2) != remaining[:, None])
            or np.any(lists[:, :, :, 1].sum(2) != d.p.size[sub, None])
        ):
            raise ValueError('Proposed list cannot produce the observation')
        random = u[s].copy()
        if not supplied:
            random[:, :, 0] = (np.arange(k) + 0.5) / k
        sizes = d.c.points[sub, 1].astype(np.int32)
        hands, selected = gen.draw(
            z[s],
            ix,
            pools,
            np.ones(ix.shape, np.float32),
            np.zeros_like(pools),
            sizes,
            random,
            tf.constant(neutral),
        )
        np.testing.assert_array_equal(
            selected.numpy().reshape(len(sub), k), np.broadcast_to(ix, (len(sub), k))
        )
        observed = hands.numpy()
        values = empirical(observed, Inputs.truth(d, sub), role)
        for key in values:
            output[key].append(values[key])
        if return_samples:
            generated.append(
                np.pad(observed, ((0, 0), (0, 0), (0, u.shape[-1] - 1 - observed.shape[2])))
            )
    result = {key: np.concatenate(values) for key, values in output.items()}
    if return_samples:
        return result, np.concatenate(generated)
    return result


def given_inventory(d, f, model, z, u, proposals):
    """Oracle counts, but the full-list embedding is still the public guess.

    This deliberately breaks the normal coupling between candidate support
    and the learned list vector. Use only to diagnose where oracle gains arise.
    Assign every (position, world) its own lookup row. All rows for a position
    have the same true inventory, but each has its original forecast embedding.
    """
    if proposals.shape != u.shape[:2]:
        raise ValueError('Expected one public proposal per world')
    true = d.c.decks_dense[d.game[f]]
    k = u.shape[1]
    keys = tf.gather(model.draw.shared.keys, proposals.ravel())
    ids = tf.repeat(tf.constant(true[:, :, 0], tf.int32), k, axis=0)
    draw = Generator(SimpleNamespace(m=model.base.model, ids=ids, keys=keys), model.base.cards)
    proxy = SimpleNamespace(
        draw=draw, base=SimpleNamespace(catalog=SimpleNamespace(decks=np.repeat(true, k, axis=0)))
    )
    index = np.arange(proposals.size, dtype=np.int32).reshape(proposals.shape)
    return sample_score(d, f, proxy, z, u, index)


def references(d, root, previous, folder):
    receipt = read_json(folder / 'verified.json')
    source = read_json(previous / 'transfer/receipt.json')
    if (
        digest(root / 'frames.npy') != receipt['frames']
        or source['frames'] != receipt['frames']
        or digest(folder / 'reference.npz') != receipt['compiled']
        or receipt['seed'] != DRAW_SEED
        or receipt['draws'] != DRAWS
        or receipt['signature'] != source['signature']
        or receipt['signature']['data'] != d.hash
        or digest(previous / 'exploratory/receipt.json') != receipt['previous']
    ):
        raise ValueError('Expected a verified matching panel')
    stats = {}
    for name in ('history', 'random', 'given_history', 'given_uniform'):
        path = (Path(os.environ['W']) / 'test-oracle' if name.startswith('given') else root) / (
            name + '.npz'
        )
        if name in source['old'] and digest(path) != source['old'][name]:
            raise ValueError('Original baseline changed')
        with np.load(path) as a:
            stats[name] = {k: a[k] for k in STATS}
    with np.load(folder / 'reference.npz') as a:
        indices = a['indices']
        stats['separate'] = {k: a[k] for k in STATS}
    return stats, indices


CONTRASTS = (
    ('joint', 'separate'),
    ('joint', 'history'),
    ('joint', 'random'),
    ('joint', 'joint_deck_old_hand'),
    ('joint', 'old_deck_joint_hand'),
    ('joint_deck_old_hand', 'separate'),
    ('old_deck_joint_hand', 'separate'),
    ('given_joint', 'given_history'),
    ('given_joint', 'given_uniform'),
    ('given_joint', 'joint'),
    ('given_joint', 'joint_inventory'),
    ('joint_inventory', 'joint'),
    ('joint_inventory', 'given_uniform'),
    ('given_history', 'separate_inventory'),
    ('separate_inventory', 'separate'),
    ('joint', 'joint_prior'),
    ('joint', 'joint_point'),
    ('joint', 'joint_uniform'),
    ('joint', 'joint_public'),
)


def summarize(d, f, stats, out):
    values = []
    differences = []
    groups = d.g[d.game[f], 1]
    for name, turn, mask in groupby(d, f):
        info = dict(group=name, turn=turn, n=int(mask.sum()))
        for label, rows in stats.items():
            values.append(
                dict(**info, arm=label, **{k: float(rows[k][mask].mean()) for k in STATS})
            )
        for a, b in CONTRASTS:
            if a not in stats or b not in stats:
                continue
            for key in ('matched', 'count_score', 'exact', 'any_hit', 'role_brier'):
                delta = stats[a][key][mask] - stats[b][key][mask]
                differences.append(
                    dict(**info, arm=a, reference=b, metric=key, **paired(delta, groups[mask]))
                )
    write(out / 'scores.csv', values)
    write(out / 'paired.csv', differences)
    for arm, row in stats.items():
        print(
            arm,
            round(row['matched'].mean() * 100, 5),
            round(row['count_score'].mean(), 7),
            flush=True,
        )


def sampled_list_score(d, f, bank, indices):
    """Overlap on the actual sampled mains, distinct from consensus accuracy."""
    results = []
    for lo in range(0, len(f), 128):
        sub = f[lo : lo + 128]
        selected = indices[lo : lo + 128]
        names = bank.cat.decks[selected, :, 0]
        count = bank.cat.decks[selected, :, 1]
        true = d.c.decks_dense[d.game[sub]]
        actual = np.zeros((len(sub), len(d.c.names)), np.int16)
        np.add.at(actual, (np.arange(len(sub))[:, None], true[:, :, 0]), true[:, :, 1])
        credit = np.minimum(count, actual[np.arange(len(sub))[:, None, None], names]).sum(2)
        seen = (d.p.public[sub] > 0).sum(1)[:, None]
        remaining = d.p.size[sub, None] - seen
        results.append(
            np.stack(
                [((credit - seen) / remaining).mean(1), (credit == d.p.size[sub, None]).mean(1)], 1
            )
        )
    return np.concatenate(results)


def run(args):
    t = time.monotonic()
    configure(42)
    d = Dataset(args.previous / 'features')
    root, f = panel(d, 2)
    net = JointPredictor.load(args.fit, args.bank, d.c.traits, d.info['vocab'])
    table = checked(args.calibration, net.signature)
    if (
        net.signature['data'] != d.hash
        or len(f) != 12000
        or net.signature['bank'] != digest(args.previous / 'lists/bank.json')
    ):
        raise ValueError('Wrong data or bank')
    stats, before = references(d, root, args.previous, args.reference)
    out = args.out
    out.mkdir(parents=True, exist_ok=False)
    u = coins(d, f)
    old = original(d, net, args.previous)
    model = decoder(net.net, net.bank.cat)
    z, indices, prior_ids, points = infer(
        d, f, net, table['match'][1], u, point_weights=table['match'][0]
    )
    print('LISTS', indices.shape, round(time.monotonic() - t, 1), flush=True)
    stats['joint'] = sample_score(d, f, model, z, u, indices)
    stats['old_deck_joint_hand'] = sample_score(d, f, model, z, u, before)
    stats['joint_deck_old_hand'] = simulate(d, f, old, old.draw, u, indices=indices)
    stats['joint_prior'] = sample_score(d, f, model, z, u, prior_ids)
    fixed = decoder(net.net, SimpleNamespace(decks=points))
    single = np.broadcast_to(np.arange(len(f), dtype=np.int32)[:, None], indices.shape)
    stats['joint_point'] = sample_score(d, f, fixed, z, u, single)
    stats['joint_uniform'] = sample_score(d, f, model, z, u, indices, neutral=True)
    stats['given_joint'] = sample_score(d, f, model, z, u)
    # Reproduce a known diagnostic through the new code path, independently of its encoder.
    uniform = sample_score(d, f, model, z, u, neutral=True)
    for key in STATS:
        np.testing.assert_allclose(
            uniform[key], stats['given_uniform'][key], atol=1e-10, rtol=1e-10
        )
    print('CHECKED true-list uniform', round(time.monotonic() - t, 1), flush=True)
    public, plain = infer(d, f, net, table['public'][1], u, mode='public')
    stats['joint_public'] = sample_score(d, f, model, public, u, plain)
    stats['joint_inventory'] = given_inventory(d, f, model, z, u, indices)
    stats['separate_inventory'] = given_inventory(d, f, old, d.p.context[f], u, before)
    summarize(d, f, stats, out)
    pairs = []
    g = d.g[d.game[f], 1]
    current = sampled_list_score(d, f, net.bank, indices)
    prior = sampled_list_score(d, f, net.bank, before)
    for key, turn, mask in groupby(d, f):
        for j, metric in enumerate(('recovered', 'exact')):
            a = current[mask, j]
            b = prior[mask, j]
            pairs.append(
                dict(
                    group=key,
                    turn=turn,
                    metric=metric,
                    n=len(a),
                    joint=float(a.mean()),
                    separate=float(b.mean()),
                    **paired(a - b, g[mask]),
                )
            )
    write(out / 'sampled_lists.csv', pairs)
    # Keep rows and sampled hypotheses on the training host for paired audits.
    np.savez(
        out / 'private.npz',
        frames=f,
        joint_indices=indices,
        **{name + '_' + k: v for name, row in stats.items() for k, v in row.items() if k in STATS},
    )
    save_json(
        out / 'receipt.json',
        dict(
            signature=net.signature,
            seed=DRAW_SEED,
            draws=DRAWS,
            calibration=digest(args.calibration),
            previous=digest(args.reference / 'verified.json'),
            frames=digest(root / 'frames.npy'),
            positions=len(f),
            matches=len(np.unique(g)),
            arms=list(stats),
            verified_uniform=True,
            random=digest(root / 'random.npz'),
            seconds=time.monotonic() - t,
            joint_worlds=int(indices.size),
            source=digest(Path(__file__)),
        ),
    )
    print('DONE', round(time.monotonic() - t, 1), flush=True)


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--previous', type=Path, default=Path(os.environ.get('O', '.')))
    p.add_argument('--reference', type=Path, default=Path('reference'))
    p.add_argument('--fit', type=Path, default=Path('fit'))
    p.add_argument('--bank', type=Path, default=Path('lists'))
    p.add_argument('--calibration', type=Path, default=Path('calibration.json'))
    p.add_argument('--out', type=Path, default=Path('hands'))
    run(p.parse_args())
