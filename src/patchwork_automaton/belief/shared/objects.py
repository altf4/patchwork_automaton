"""Evaluate each labeled face-down or exiled object as the first requested slot."""

import argparse
from collections import defaultdict
import os
from pathlib import Path
import time

import numpy as np
import tensorflow as tf

from ..data import expand
from ..network import D, log_masked
from ..recognition.answers import histogram
from ..recognition.conditioning import evidence, law, validate
from ..recognition.data import Dataset
from ..recognition.model import load as load_previous
from ..recognition.posterior import Predictor, labels_for
from ..recognition.report import write
from ..schema import FACE, EXILE, digest, read_json, save_json
from ..studies.scoring import paired
from ..train import configure
from .calibrate import checked
from .predict import JointPredictor, frame_inputs
from .reference import decoder, original


def slots(c, split):
    frames = np.flatnonzero(
        (c.games[c.games_for_frame, 2] == split) & (c.points[:, 3] > c.points[:, 1])
    ).astype(np.int32)
    row, offset = expand(c.points[frames, 3])
    labels = c.slots[c.qoffset[frames][row] + offset].astype(np.int32)
    active = labels[:, 1] > 1
    f = frames[row[active]]
    name, zone, origin = labels[active].T
    if (
        np.any(origin > c.points[f, 0])
        or np.any(origin < 0)
        or not np.all(np.isin(zone, (FACE, EXILE)))
    ):
        raise ValueError('Non-causal hidden object')
    return f, name, zone, origin


def object_prob(model, features, category, origin, pool):
    n = tf.shape(category)[0]
    shift = model.adjustments(
        features,
        tf.convert_to_tensor(category[:, None], tf.int32),
        tf.zeros([n, 1, D]),
        tf.zeros([n, 1, 1]),
        origin[:, None, :],
    )[:, 0, :]
    return tf.nn.softmax(log_masked(tf.convert_to_tensor(pool, tf.float32)) + shift).numpy()


def supplied(d, frames, model, z, history, kind, origin):
    m = model.base.model
    decks = d.c.decks_dense[d.game[frames]]
    ids = tf.constant(decks[:, :, 0], tf.int32)
    keys = m.list_embeddings(model.base.cards, ids, tf.constant(decks[:, :, 1], tf.float32))
    features = m.features(model.base.cards, z, keys, ids)
    pool, _ = d.c.pools_and_targets(frames)
    state = tf.gather_nd(history, np.stack([np.arange(len(frames)), origin], 1))
    return object_prob(m, features, kind, state, pool)


def complete_marginals(d, frames, model, z, history, kind, origin, proposals):
    """Sum over every shortlisted list, keeping unsupported positions separate."""
    n = len(frames)
    out = np.zeros((n, len(d.c.names)), float)
    lengths = np.array([len(ix) for ix, _ in proposals])
    if lengths.sum() == 0:
        return out
    row = np.repeat(np.arange(n), lengths)
    ix = np.concatenate([ix for ix, _ in proposals]).astype(np.int32)
    p = np.concatenate([prob for _, prob in proposals])
    decks = model.base.catalog.decks[ix]
    ids = decks[:, :, 0].astype(np.int32)
    visible = histogram(d.p.public[frames], out.shape[1])
    pool = decks[:, :, 1] - visible[row[:, None], ids]
    if np.any(pool < 0):
        raise ValueError('Negative pool')
    m = model.base.model
    features = m.features(
        model.base.cards, tf.gather(z, row), tf.gather(model.draw.shared.keys, ix), ids
    )
    state = tf.gather_nd(history, np.stack([row, origin[row]], axis=1))
    prob = object_prob(m, features, kind[row], state, pool)
    np.add.at(out, (row[:, None], ids), p[:, None] * prob)
    np.testing.assert_allclose(out.sum(1), lengths > 0, atol=1.0e-5)
    return out


def metrics(prob, target):
    truth = prob[np.arange(len(prob)), target]
    shared_top = prob == prob.max(1, keepdims=True)
    top = shared_top[np.arange(len(prob)), target] / shared_top.sum(1)
    return dict(
        top=top,
        sample=truth,
        brier=1.0 + (prob * prob).sum(1) - 2 * truth,
        coverage=(truth > 0).astype(float),
    )


def score(d, frames, zone, origin, net, current, baseline, old, new_law, old_law):
    x = frame_inputs(d, frames)
    shown = d.p.public[frames]
    output = net.read(x, shown)
    observed = baseline.neural(d.inputs(frames), shown)
    history, _ = old.base.model.advance(old.base.cards, tf.constant(x['events']))
    z = d.p.context[frames]
    likelihood = labels_for(x)
    pool, _ = d.c.pools_and_targets(frames)
    probs = {
        'uniform_main': pool / pool.sum(1, keepdims=True),
        'old_main': supplied(d, frames, old, z, history, zone, origin),
        'joint_main': supplied(d, frames, current, output.z, output.history, zone, origin),
    }
    for label, model, features, hist, distribution, corrections in (
        ('separate', old, z, history, observed, old_law),
        ('joint', current, output.z, output.history, output.neural, new_law),
    ):
        proposals = []
        for i, extra in enumerate(x['extra']):
            if output.compatible[i]:
                info = evidence(net.bank, extra, shown[i], distribution, output.prior, i)
                proposals.append(law(info, corrections[likelihood[i]]))
            else:
                proposals.append((np.array([], np.int32), np.array([], float)))
        probs[label] = complete_marginals(d, frames, model, features, hist, zone, origin, proposals)
    return probs, output.compatible


def evaluate(d, f, name, zone, origin, net, model, baseline, old, new_law, old_law, batch=32):
    rows = defaultdict(lambda: defaultdict(list))
    available = []
    for i in range(0, len(f), batch):
        s = slice(i, i + batch)
        probs, supported = score(
            d, f[s], zone[s], origin[s], net, model, baseline, old, new_law, old_law
        )
        actual = d.c.decks_dense[d.game[f[s]], :, 0] == name[s, None]
        if not np.all(actual.sum(1) == 1):
            raise ValueError('Target outside deck')
        for arm, p in probs.items():
            target = actual.argmax(1) if arm.endswith('_main') else name[s]
            for k, v in metrics(p, target).items():
                rows[arm][k].append(v)
        available.append(supported)
    return {
        arm: {k: np.concatenate(v) for k, v in a.items()} for arm, a in rows.items()
    }, np.concatenate(available)


def run(args):
    t = time.monotonic()
    configure(42)
    d = Dataset(args.previous / 'features')
    f, name, zone, origin = slots(d.c, 2)
    net = JointPredictor.load(args.fit, args.bank, d.c.traits, d.info['vocab'])
    new = checked(args.calibration, net.signature)['match'][1]
    space, before, meta = load_previous(args.previous / 'fit', d.c.traits, d.info['vocab'])
    if (
        meta['space'] != net.meta['space']
        or net.signature['bank'] != digest(args.previous / 'lists/bank.json')
        or d.hash != net.signature['data']
        or meta['inputs'] != d.hash
    ):
        raise ValueError('Previous training support mismatch')
    baseline = Predictor(space, before, meta, net.bank)
    signature = {**net.signature, 'network': meta['weights']}
    old_law = np.asarray(
        validate(read_json(args.previous / 'conditioning.json'), signature)['match']['soft']
    )
    old = original(d, net, args.previous)
    current = decoder(net.net, net.bank.cat)
    stats, valid = evaluate(d, f, name, zone, origin, net, current, baseline, old, new, old_law)
    groups = d.g[d.game[f], 1]
    rows = []
    differences = []
    for key, code in [('face_down', FACE), ('hidden_exile', EXILE)]:
        for arm, values in stats.items():
            mask = zone == code
            if not arm.endswith('_main'):
                mask &= valid
            rows.append(
                dict(
                    zone=key,
                    arm=arm,
                    slots=int(mask.sum()),
                    positions=len(np.unique(f[mask])),
                    matches=len(np.unique(groups[mask])),
                    **{k: float(v[mask].mean()) for k, v in values.items()},
                )
            )
        for a, b in [
            ('joint_main', 'old_main'),
            ('joint_main', 'uniform_main'),
            ('joint', 'separate'),
        ]:
            ix = (zone == code) & (valid if a == 'joint' else True)
            for metric in ('top', 'sample', 'brier'):
                delta = stats[a][metric] - stats[b][metric]
                differences.append(
                    dict(
                        zone=key, arm=a, reference=b, metric=metric, **paired(delta[ix], groups[ix])
                    )
                )
    args.out.mkdir(parents=True, exist_ok=False)
    write(args.out / 'scores.csv', rows)
    write(args.out / 'paired.csv', differences)
    save_json(
        args.out / 'receipt.json',
        dict(
            signature=net.signature,
            split=2,
            slots=len(f),
            matches=len(np.unique(groups)),
            supported=int(valid.sum()),
            source=digest(Path(__file__)),
            calibration=digest(args.calibration),
            seconds=time.monotonic() - t,
        ),
    )
    for row in rows:
        print(
            row['zone'],
            row['arm'],
            row['slots'],
            row['matches'],
            round(row['top'], 5),
            round(row['brier'], 5),
        )


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--previous', type=Path, default=Path(os.environ.get('O', '.')))
    p.add_argument('--fit', type=Path, default=Path('fit'))
    p.add_argument('--bank', type=Path, default=Path('lists'))
    p.add_argument('--calibration', type=Path, default=Path('calibration.json'))
    p.add_argument('--out', type=Path, default=Path('objects'))
    run(p.parse_args())
