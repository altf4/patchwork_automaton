"""Sensitivity to proposal coverage, scoring ALL compatible training lists exactly.

The population and checkpoints stay frozen. Uses bounded blocks even for
positions with no exposed cards. This is a diagnostic, not a latency target.
"""

import argparse
from collections import defaultdict
from pathlib import Path
import time

import numpy as np
import tensorflow as tf

from ..network import log_masked
from ..schema import S, save_json
from ..train import configure
from .benchmark import DRAWS, DRAW_SEED
from .core import Inputs, source_hashes
from .forecast import Forecast
from .panels import get_panel, selected
from .scoring import analytical, dense, empirical


def batches(counts, budget=32768, max_rows=128):
    """Bound padding while keeping the order mapping explicit."""
    ix = np.argsort(counts, kind='stable')[::-1]
    j = 0
    while j < len(ix):
        end = j + min(max_rows, max(1, budget // int(counts[ix[j]])))
        yield ix[j:end]
        j = end


def public(d, f):
    exposed = np.zeros((len(f), len(d.c.names)), np.float32)
    names = d.public.public[f]
    i, j = np.nonzero(names)
    np.add.at(exposed, (i, names[i, j]), 1.0)
    return dict(
        z=d.public.context[f], state=d.c.events[d.now[f], :S].astype(np.int32), visible=exposed
    )


def exhaustive_inputs(d, f, counts):
    n, width = len(f), int(counts.max())
    x = public(d, f)
    index = np.zeros((n, width), np.int32)
    valid = np.arange(width) < counts[:, None]
    log = np.zeros((n, width), np.float32)
    for i, t in enumerate(f):
        names = d.public.public[t]
        exposed = tuple(names[: np.count_nonzero(names)])
        ix, like = d.catalog.compatible(int(d.public.size[t]), exposed)
        if len(ix) != counts[i]:
            raise ValueError('Eligibility mismatch')
        index[i, : len(ix)] = ix
        index[i, len(ix) :] = ix[0]
        log[i, : len(ix)] = like
    prior = d.catalog.logfreq[index].astype(np.float32)
    return dict(x, index=index, valid=valid, prior=prior, log=prior + log)


class Exhaustive:
    def __init__(self, forecast):
        self.table = forecast.shared
        self.rank = forecast.rank
        self.qty = forecast.qty
        self.draw = forecast.generate

    def pools(self, x):
        ids = tf.gather(self.table.ids, x['index'])
        observed = tf.gather(x['visible'], ids, batch_dims=1)
        pool = tf.gather(self.qty, x['index']) - observed
        tf.debugging.assert_non_negative(pool)
        return {**x, 'pool': pool}

    @tf.function(reduce_retracing=True)
    def probabilities(self, x):
        x = self.pools(x)
        a = self.table.forward(x)
        logits, delta = self.rank((x, a))
        old = tf.nn.softmax(tf.where(x['valid'], x['prior'] + a['old'], -1e8))
        new = tf.nn.softmax(logits)
        first = log_masked(x['pool']) + a['shift']
        return old, new, tf.nn.softmax(first), tf.nn.softmax(first + delta)

    def generate(self, x, index, adjust, u):
        n, k = index.shape
        zero = np.zeros((n, k), np.float32)
        x = self.pools(
            tf.nest.map_structure(
                tf.constant, dict(x, index=index, valid=zero == 0, prior=zero, log=zero)
            )
        )
        if adjust:
            _, shift = self.rank((x, self.table.forward(x)))
        else:
            shift = tf.zeros_like(x['pool'])
        # Deck choices were made against the full catalogue CDF already.
        fixed = u.copy()
        fixed[:, :, 0] = (np.arange(k) + 0.5) / k
        hand, check = self.draw.draw(
            x['z'],
            x['index'],
            x['pool'],
            tf.ones_like(x['prior']) / k,
            shift,
            x['state'][:, 5],
            fixed,
            tf.constant(False),
        )
        np.testing.assert_array_equal(index, check.numpy())
        return hand.numpy()


def choose(index, mass, u):
    cdf = mass.cumsum(axis=1, dtype=float)
    cdf /= cdf[:, -1:]
    ix = np.stack([np.searchsorted(q, v, side='right') for q, v in zip(cdf, u)])
    return np.take_along_axis(index, ix, axis=1)


def run(args):
    start = time.monotonic()
    configure(42)
    d = Inputs()
    panel = get_panel(d, 2)
    chosen = selected(d, panel)
    frames = panel.frames[chosen]
    np.testing.assert_array_equal(frames, np.load('test/primary/frames.npy'))
    counts = panel.counts[chosen]
    if args.smoke:
        sample = np.argsort(counts)[:: max(1, len(counts) // 72)]
        frames = frames[sample]
        counts = counts[sample]
    n = len(frames)
    limit = int(d.c.points[frames, 1].max())
    uniforms = np.random.default_rng(DRAW_SEED).random((n, DRAWS, limit + 1))
    names = d.catalog.decks[:, :, 0]
    router = Forecast(d, panel, rank_root=Path('fit/rank-verified'), ranking_only=True)
    exact = Exhaustive(router)
    chosen_decks = {key: np.empty((n, DRAWS), np.int32) for key in ['history', 'rank']}
    arms = ['history', 'rank_only', 'rank']
    rows = {key: defaultdict(lambda: np.full(n, np.nan)) for key in arms}
    catalog_index = {row.tobytes(): i for i, row in enumerate(d.catalog.decks)}
    done = 0
    print('ALL', n, int(counts.sum()), int(counts.max()), flush=True)
    for step, j in enumerate(batches(counts, args.budget)):
        f = frames[j]
        x = exhaustive_inputs(d, f, counts[j])
        old, new, p, q = [a.numpy() for a in exact.probabilities(x)]
        for key, w in [('history', old), ('rank', new)]:
            chosen_decks[key][j] = choose(x['index'], w, uniforms[j, :, 0])
        # Private answers are only read after the predictive distributions and
        # chosen list IDs have been fixed for every position in this batch.
        true_id = np.array(
            [
                catalog_index.get(deck.tobytes(), -1)
                for deck in d.c.decks_dense[d.c.games_for_frame[f]]
            ]
        )
        truth = d.truth(f)
        ids = names[x['index']]
        for key, weights, prob in [('history', old, p), ('rank_only', new, p), ('rank', new, q)]:
            mass = dense(ids, weights[:, :, None] * prob, len(d.c.names))
            scores = analytical(mass, truth, d.catalog.background)
            scores['list_exact'] = ((x['index'] == true_id[:, None]) * weights).sum(1)
            scores['top_list_exact'] = x['index'][np.arange(len(f)), weights.argmax(1)] == true_id
            scores['list_concentration'] = (weights**2).sum(1)
            for metric, val in scores.items():
                rows[key][metric][j] = val
        done += len(j)
        if step == 0 or (step + 1) % 512 == 0:
            print(
                'CATALOG',
                step + 1,
                done,
                len(frames),
                round(time.monotonic() - start, 1),
                flush=True,
            )
    for i in range(0, n, 128):
        cut = slice(i, i + 128)
        f = frames[cut]
        x = public(d, f)
        for key in arms:
            ids = chosen_decks['history' if key == 'history' else 'rank'][cut]
            samples = exact.generate(x, ids, key == 'rank', uniforms[cut])
            for name, val in empirical(samples, d.truth(f), d.role).items():
                rows[key][name][cut] = val
    args.out.mkdir(parents=True, exist_ok=False)
    np.save(args.out / 'frames.npy', frames)
    means = {}
    for key, metrics in rows.items():
        if not np.isfinite(list(metrics.values())).all():
            raise ValueError('Missing scores')
        means[key] = {k: float(v.mean()) for k, v in metrics.items()}
        np.savez(args.out / (key + '.npz'), **metrics)
        print(
            'COMPLETE',
            key,
            {
                k: round(v, 7)
                for k, v in means[key].items()
                if k in ('nll', 'hit', 'top', 'matched', 'count_score', 'list_exact')
            },
            flush=True,
        )
    save_json(
        args.out / 'receipt.json',
        dict(
            inputs=d.meta,
            split=2,
            positions=n,
            source=source_hashes(),
            draws=DRAWS,
            draw_seed=DRAW_SEED,
            lists=int(counts.sum()),
            ceiling=int(counts.max()),
            smoke=args.smoke,
            rank=router.receipts['rank']['sha256'],
            means=means,
            seconds=time.monotonic() - start,
        ),
    )


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--out', type=Path, required=True)
    p.add_argument('--budget', type=int, default=32768)
    p.add_argument('--smoke', action='store_true')
    run(p.parse_args())
