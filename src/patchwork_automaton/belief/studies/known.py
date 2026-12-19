"""Secondary diagnostic with the actual list supplied and one unknown held copy.

First-card probabilities are computed before reading any hand labels. For
the hard-swap task the other held copies are intentionally revealed and a
true copy is paired with an unheld copy of the same type and mana value.
"""

import argparse
from collections import defaultdict
from pathlib import Path
import time

import numpy as np
import tensorflow as tf

from ..data import expand
from ..learner import marginal_stats
from ..network import log_masked
from ..schema import save_json
from ..train import configure
from .core import Inputs, source_hashes, load_weights
from .forecast import predict_one
from .hand import ARMS, HandDelta, features, slot_shift
from .host import Host


def swaps(shift, positive, alternatives):
    """Balanced two-copy test. A logit tie earns half a correct comparison."""
    diff = shift - shift[np.arange(len(shift)), positive, None]
    denom = alternatives.sum(1)
    win = (diff < 0) + 0.5 * (diff == 0)
    win = (win * alternatives).sum(1) / np.maximum(denom, 1.0)
    loss = (np.logaddexp(0.0, diff) * alternatives).sum(1) / np.maximum(denom, 1.0)
    return denom > 0, win, loss


def diagnostic(d, models, hosts, f):
    m = d.model
    c = d.c
    deck = c.decks_dense[c.games_for_frame[f]]
    ids = tf.constant(deck[:, :, 0], tf.int32)
    count = tf.constant(deck[:, :, 1], tf.float32)
    # Pool construction uses the registered list and confirmed public cards.
    pool, slots = c.pools_and_targets(f)
    pool = pool.astype(np.float32)
    keys = m.list_embeddings(d.cards, ids, count)
    x, ft = features(
        m,
        d.cards,
        tf.constant(d.public.context[f]),
        ids,
        count,
        tf.constant(pool),
        keys,
        tf.nest.map_structure(tf.constant, hosts['control'].public(f)),
    )
    outputs = {'history': tf.zeros_like(x['old'])}
    for arm, (net, run) in models.items():
        obs = x
        if arm in ('attention', 'slots'):
            obs = dict(x, **tf.nest.map_structure(tf.constant, hosts[arm].public(f)))
        if run is None:
            net(obs)
            load_weights(Path('fit') / arm, net, d.meta, arm)
            run = predict_one(net)
            models[arm] = (net, run)
        outputs[arm] = run(obs)[0]
    prob = {
        arm: tf.nn.softmax(log_masked(x['pool']) + x['old'] + delta)
        for arm, delta in outputs.items()
    }
    # Teacher-forced diagnostic. Withhold every held copy once.
    sizes = c.points[f, 1].astype(np.int32)
    row, col = expand(sizes)
    held = slots[row, col, 0].astype(np.int32)
    actual = np.zeros_like(pool)
    np.add.at(actual, (row, held), 1.0)
    rest = (pool - actual)[row]
    names = deck[row, :, 0]
    key = names[np.arange(len(row)), held]
    close = (
        (d.kind[names] == d.kind[key, None])
        & (d.cost[names] == d.cost[key, None])
        & (names != key[:, None])
    )
    alternatives = rest * close
    chosen = tf.gather(d.cards, key)
    all_cards = tf.reduce_sum(tf.gather(d.cards, ids) * actual[:, :, None], axis=1)
    prefix = tf.gather(all_cards, row) - chosen
    last = slot_shift(
        m, tuple(tf.gather(t, row) for t in ft), prefix, tf.constant(sizes[row] - 1)
    ).numpy()
    out = {}
    for arm, delta in outputs.items():
        value = marginal_stats(prob[arm], actual).numpy()
        selected, correct, loss = swaps(last + delta.numpy()[row], held, alternatives)

        def average(metric):
            return np.bincount(row, weights=metric * selected, minlength=len(f)) / np.maximum(
                valid, 1.0
            )

        valid = np.bincount(row, weights=selected.astype(float), minlength=len(f))
        out[arm] = dict(zip(('nll', 'hit', 'top', 'brier'), value.T))
        out[arm].update(swap_accuracy=average(correct), swap_loss=average(loss), comparable=valid)
    return out


def run(args):
    configure(42)
    d = Inputs()
    f = d.eligible(args.split)
    if args.limit:
        f = f[: args.limit]
    folder = args.out
    folder.mkdir(parents=True, exist_ok=False)
    hosts = {arm: Host(d, arm) for arm in ('control', 'attention', 'slots')}
    models = {arm: (HandDelta(d, arm), None) for arm in ARMS}
    rows = defaultdict(lambda: defaultdict(list))
    started = time.monotonic()
    for start in range(0, len(f), args.batch):
        chunk = f[start : start + args.batch]
        result = diagnostic(d, models, hosts, chunk)
        for arm, values in result.items():
            for name, v in values.items():
                rows[arm][name].append(v)
        if start == 0 or (start // args.batch + 1) % 50 == 0:
            print(
                'KNOWN',
                start + len(chunk),
                len(f),
                round(time.monotonic() - started, 2),
                flush=True,
            )
    report = dict(
        inputs=d.meta, sources=source_hashes(), positions=len(f), split=args.split, means={}
    )
    np.save(folder / 'frames.npy', f)
    for arm, entries in rows.items():
        fields = {k: np.concatenate(v) for k, v in entries.items()}
        valid = fields['comparable'] > 0
        report['positions_with_swaps'] = int(valid.sum())
        report['held_copies_with_swaps'] = int(fields['comparable'].sum())
        report['means'][arm] = {
            k: float(v[valid].mean() if k.startswith('swap') else v.mean(dtype=float))
            for k, v in fields.items()
            if k != 'comparable'
        }
        np.savez(folder / (arm + '.npz'), **fields)
        print('KNOWN', arm, report['means'][arm], flush=True)
    report.update(seconds=time.monotonic() - started)
    save_json(folder / 'receipt.json', report)


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--out', type=Path, required=True)
    p.add_argument('--split', type=int, choices=[1, 2], required=True)
    p.add_argument('--limit', type=int, default=0)
    p.add_argument('--batch', type=int, default=1024)
    run(p.parse_args())
