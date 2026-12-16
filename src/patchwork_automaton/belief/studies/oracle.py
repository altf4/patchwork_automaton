"""Descriptive ceiling diagnostics on the same whole-hand positions.

These use the registered list as a privileged answer. They never feed an
evaluation, a rollout or a model selection decision. The catalogue oracle
picks the closest remaining inventory using the true list, not the hand.
"""

import argparse
from collections import defaultdict
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import tensorflow as tf

from ..blind import Panel
from ..network import log_masked
from ..schema import save_json
from ..train import configure
from .benchmark import DRAWS, DRAW_SEED
from .core import Inputs, source_hashes
from .forecast import Generator
from .panels import get_panel, selected, slice_panel
from .rank import Shared
from .scoring import analytical, dense, empirical


def privileged(d, frames, uniform, weights):
    c = d.c
    deck = c.decks_dense[c.games_for_frame[frames]]
    ids = tf.constant(deck[:, :, 0], tf.int32)
    keys = d.model.list_embeddings(d.cards, ids, tf.constant(deck[:, :, 1], tf.float32))
    table = SimpleNamespace(m=d.model, keys=keys, ids=ids)
    draw = Generator(table, d.cards)
    queries = tf.constant(d.public.context[frames])
    pool, _ = c.pools_and_targets(frames)
    pool = tf.constant(pool, tf.float32)
    for start in range(0, len(frames), 128):
        cut = slice(start, start + 128)
        batch = frames[cut]
        n = len(batch)
        z = queries[cut]
        count = pool[cut]
        feats = d.model.features(d.cards, z, keys[cut], ids[cut])
        pred = tf.nn.softmax(log_masked(count) + d.model.first(feats))
        true = d.truth(batch)
        size = counts(true)
        for neutral, name in [(True, 'given_uniform'), (False, 'given_history')]:
            p = count / tf.reduce_sum(count, axis=1, keepdims=True) if neutral else pred
            masses = dense(ids[cut].numpy(), p.numpy(), len(d.c.names))
            hand, _ = draw.draw(
                z,
                tf.range(start, start + n)[:, None],
                count[:, None, :],
                tf.ones([n, 1]),
                tf.zeros_like(count[:, None, :]),
                size,
                uniform[cut],
                tf.constant(neutral),
            )
            metrics = empirical(hand.numpy(), true, d.role)
            metrics.update(analytical(masses, true, d.catalog.background))
            for k, v in metrics.items():
                weights[name][k].append(v)


def counts(h):
    return np.count_nonzero(h, axis=1).astype(np.int32)


def catalogue(d, frames, uniform, panel, shared, draw, rows):
    c = d.c
    indices = np.searchsorted(panel.frames, frames)
    np.testing.assert_array_equal(panel.frames[indices], frames)
    for start in range(0, len(frames), 64):
        cut = slice(start, start + 64)
        sub = frames[cut]
        n = len(sub)
        x = slice_panel(panel, indices[cut])
        x['z'] = d.public.context[sub]
        a = shared.forward(tf.nest.map_structure(tf.constant, x))
        proposed = a['ids'].numpy()
        remaining, _ = c.pools_and_targets(sub)
        actual = c.decks_dense[c.games_for_frame[sub], :, 0]
        have = np.zeros((n, len(c.names)), np.int16)
        have[np.arange(n)[:, None], actual] = remaining
        target = have[np.arange(n)[:, None, None], proposed]
        copies = np.minimum(x['pool'], target).sum(2)
        best = np.where(x['valid'], copies, -1.0).max(1)
        tied = x['valid'] & (copies == best[:, None])
        chosen = np.argmax(np.where(tied, x['prior'] + a['old'].numpy(), -np.inf), axis=1)
        posterior = tf.one_hot(chosen, x['valid'].shape[1])
        h = c.events[d.now[sub], 5].astype(np.int32)
        output, _ = draw.draw(
            x['z'],
            x['index'],
            x['pool'],
            posterior,
            tf.zeros_like(a['shift']),
            h,
            uniform[cut],
            tf.constant(False),
        )
        prob = tf.nn.softmax(log_masked(x['pool']) + a['shift']) * posterior[:, :, None]
        forecast = dense(proposed, prob.numpy(), len(c.names))
        # No information about which cards were held participated in the choice.
        true = d.truth(sub)
        values = empirical(output.numpy(), true, d.role)
        values.update(analytical(forecast, true, d.catalog.background))
        values['best_list_overlap'] = best / remaining.sum(1)
        values['exact_candidate'] = (best == remaining.sum(1)).astype(float)
        y = np.zeros_like(have)
        r, j = np.nonzero(true)
        np.add.at(y, (r, true[r, j]), 1)
        max_cards = np.minimum(x['pool'], y[np.arange(n)[:, None, None], proposed]).sum(2).max(1)
        values['any_can_hold_all'] = (max_cards == h).astype(float)
        values['max_hand_overlap'] = max_cards / h
        label = 'closest_' + str(panel.info['limit'])
        for k, v in values.items():
            rows[label][k].append(v)
        if start == 0 or (start // 64 + 1) % 64 == 0:
            print('ORACLE', label, start + n, len(frames), flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--out', type=Path, required=True)
    args = p.parse_args()
    configure(42)
    d = Inputs()
    narrow = get_panel(d, 2)
    wide = Panel(d.root / 'analysis/wide', d.c, d.catalog)
    frames = narrow.frames[selected(d, narrow)]
    np.testing.assert_array_equal(frames, wide.frames[selected(d, wide)])
    frames0 = np.load('test/primary/frames.npy')
    np.testing.assert_array_equal(frames, frames0)
    uniform = np.random.default_rng(DRAW_SEED).random(
        (len(frames), DRAWS, int(d.c.points[frames, 1].max()) + 1)
    )
    output = args.out
    output.mkdir(parents=True, exist_ok=False)
    rows = defaultdict(lambda: defaultdict(list))
    privileged(d, frames, uniform, rows)
    shared = Shared(d)
    draw = Generator(shared, d.cards)
    for panel in (narrow, wide):
        catalogue(d, frames, uniform, panel, shared, draw, rows)
    means = {}
    for arm, fields in rows.items():
        data = {k: np.concatenate(v) for k, v in fields.items()}
        if not all(np.isfinite(v).all() for v in data.values()):
            raise FloatingPointError(arm)
        np.savez(output / (arm + '.npz'), **data)
        means[arm] = {k: float(v.mean()) for k, v in data.items()}
        print(
            'CEILING',
            arm,
            {
                k: round(v, 6)
                for k, v in means[arm].items()
                if k
                in (
                    'count_score',
                    'matched',
                    'hit',
                    'top',
                    'any_can_hold_all',
                    'exact_candidate',
                    'best_list_overlap',
                )
            },
            flush=True,
        )
    np.save(output / 'frames.npy', frames)
    save_json(
        output / 'receipt.json',
        dict(
            inputs=d.meta,
            sources=source_hashes(),
            split=2,
            means=means,
            positions=len(frames),
            privileged=True,
            draws=DRAWS,
        ),
    )


if __name__ == '__main__':
    main()
