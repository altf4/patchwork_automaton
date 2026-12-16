"""End-to-end multiset hand evaluation under hidden lists, one position per match.

One compatible-deck proposal panel and common uniform variates reduce noise.
Only the scoring code can access the cards held by the recording player.
"""

import argparse
import time
from pathlib import Path

import numpy as np
import tensorflow as tf

from .blind import Panel, PublicInference, list_keys, restore
from .data import Corpus
from .network import MEMORY, Belief, D, log_masked
from .retrieval import Catalog
from .schema import read_json, save_json
from .train import configure

# Narrow probes, by identity, for presence only. No claim of castability or lethal.
ROLES = {
    'burn': [
        'Lightning Strike',
        'Lightning Helix',
        'Burst Lightning',
        'Boltwave',
        'Boros Charm',
        'Shock',
    ],
    'counters': ['No More Lies', 'Three Steps Ahead', 'Spell Pierce', 'Negate', 'Essence Scatter'],
    'sweepers': [
        'Day of Judgment',
        'Deadly Cover-Up',
        'Split Up',
        'Ultima',
        'Pyroclasm',
        'Fumigate',
    ],
}


def multiset_hits(samples, truth):
    """Intersection size, including duplicate cards. Zero is padding."""
    # Count a guessed copy only if that many copies are in the target hand.
    occurrence = samples[:, :, :, None] == samples[:, :, None, :]
    rank = np.tril(occurrence).sum(-1)
    copies = (samples[:, :, :, None] == truth[:, None, None, :]).sum(-1)
    return ((samples > 0) & (rank <= copies)).sum(-1)


def select(corp, panel, target, seed):
    game = corp.games_for_frame[panel.ix]
    match = corp.games[game, 1]
    rng = np.random.default_rng(seed)
    order = rng.permutation(len(match))
    # Only ordinary hands for this diagnostic. Hidden objects get their own test.
    candidates = panel.eligible[order]
    frames = panel.frames[candidates]
    no_down = np.ones(len(frames), bool)
    for pos in range(0, len(frames), 8192):
        from .data import expand

        ix = frames[pos : pos + 8192]
        r, c = expand(corp.points[ix, 2])
        obj = corp.objects[corp.ooffset[ix][r] + c]
        no_down[pos + np.unique(r[obj[:, 0] == 2])] = False
    order = order[no_down]
    _, first = np.unique(match[order], return_index=True)
    chosen = order[rng.permutation(first)[:target]]
    return np.sort(panel.eligible[chosen])


def draw_cdf(prob, u):
    # Use a right-open interval for each positive probability. The fallback
    # for floating point roundoff is the last nonzero bucket.
    cdf = tf.cumsum(tf.cast(prob, tf.float64), axis=-1)
    cdf = cdf / cdf[..., -1:]
    return tf.reduce_sum(tf.cast(cdf <= u[..., None], tf.int32), axis=-1)


class Draw:
    def __init__(self, model):
        self.model = model

    @tf.function(reduce_retracing=True)
    def generate(
        self, z, q, keys, decks, index, neural_prior, random_prior, pools, valid, sizes, unif
    ):
        # One row of candidate lists per position. Choose a list, stick to it.
        m = self.model
        n, k = tf.shape(unif)[0], tf.shape(unif)[1]
        logits = 20.0 * tf.reduce_sum(tf.gather(keys, index) * q[:, None, :], axis=2)
        neutral = tf.nn.softmax(tf.where(valid, random_prior, -1.0e8))
        posterior = tf.nn.softmax(tf.where(valid, neural_prior + logits, -1.0e8))

        def choose(prob):
            idx = draw_cdf(prob[:, None, :], unif[:, :, 0])
            chosen = tf.reshape(tf.gather(index, idx, batch_dims=1), [-1])
            pool = tf.reshape(tf.gather(pools, idx, batch_dims=1), [-1, tf.shape(pools)[2]])
            return chosen, tf.gather(decks, chosen), pool

        d, ids, pool = choose(posterior)
        _, baseline_ids, baseline = choose(neutral)
        nc = n * k
        cards = m.cards()
        cache = m.features(cards, tf.repeat(z, k, axis=0), tf.gather(keys, d), ids)
        prefix = tf.zeros([nc, 1, D])
        kind = tf.ones([nc, 1], tf.int32)
        origin = tf.zeros([nc, 1, MEMORY])
        steps = tf.reduce_max(sizes)
        generated = tf.TensorArray(tf.int32, size=steps)
        for i in tf.range(steps):
            shift = m.adjustments(
                cache, kind, prefix / 3.0, tf.fill([nc, 1, 1], tf.cast(i, tf.float32) / 7.0), origin
            )
            pred = tf.nn.softmax(shift[:, 0] + log_masked(pool))
            u = tf.reshape(unif[:, :, i + 1], [-1])
            active = tf.repeat(sizes > i, k)

            def take(prob, inventory, candidates):
                # Inactive worlds get a harmless nonempty distribution.
                p = tf.where(active[:, None], prob, tf.ones_like(prob))
                ix = draw_cdf(p, u)
                card = tf.where(active, tf.gather(candidates, ix, batch_dims=1), 0)
                left = inventory - tf.one_hot(ix, tf.shape(inventory)[1]) * tf.cast(
                    active[:, None], tf.float32
                )
                tf.debugging.assert_non_negative(left)
                return card, left

            chosen, pool = take(pred, pool, ids)
            prior, baseline = take(baseline, baseline, baseline_ids)
            prefix += tf.gather(cards, chosen)[:, None, :]
            generated = generated.write(i, tf.stack([chosen, prior], axis=0))
        return tf.reshape(tf.transpose(generated.stack(), [1, 2, 0]), [2, n, k, steps])


def report(corp, cards, truth, sizes, roles):
    hit = multiset_hits(cards, truth)
    overlap = hit / sizes[:, None]
    results = {
        'matched_fraction': float(overlap.mean()),
        'mean_cards': float(hit.mean()),
        'exact': float((hit == sizes[:, None]).mean()),
        'at_least_one': float((hit > 0).mean()),
    }
    errors = []
    for kind, names in roles.items():
        ids = [corp.names.index(q) for q in names]
        y = np.isin(truth, ids).any(-1).astype(float)
        p = np.isin(cards, ids).any(-1).mean(-1)
        errors.append((p - y) ** 2)
        results[kind] = dict(
            actual=float(y.mean()),
            predicted=float(p.mean()),
            brier=float(np.mean((p - y) ** 2)),
            positives=int(y.sum()),
            corrected_brier=float(np.mean((p - y) ** 2 - p * (1 - p) / (cards.shape[1] - 1))),
        )
    return results, np.column_stack([overlap.mean(1), *errors])


def hands(corp, catalog, panel, which, engine, drawer, k, seed):
    start = time.monotonic()
    ix = panel.frames[which]
    h = corp.points[ix, 1].astype(np.int32)
    z, q = engine.encode(corp, ix, panel.split)
    keys, deck_ids = list_keys(engine.model, catalog)
    rng = np.random.default_rng(seed)
    maxh = int(h.max())
    samples = np.zeros((2, len(ix), k, maxh), np.int16)
    for i in range(0, len(which), 128):
        sel = which[i : i + 128]
        n = len(sel)
        valid = np.arange(panel.info['limit'])[None, :] < panel.lengths[sel, None]
        idx = panel.start[sel, None] + np.arange(panel.info['limit'])[None, :]
        idx = np.where(valid, idx, 0)
        uniforms = rng.random((n, k, maxh + 1))
        y = drawer.generate(
            z[i : i + n],
            q[i : i + n],
            keys,
            deck_ids,
            panel.deck[idx],
            panel.prior[idx],
            panel.log[idx],
            np.asarray(panel.remaining[idx], np.float32),
            valid,
            h[i : i + n],
            uniforms,
        ).numpy()
        samples[:, i : i + n, :, : y.shape[-1]] = y
    truth = np.zeros((len(ix), maxh), np.int16)
    for i, frame in enumerate(ix):
        pos = corp.qoffset[frame]
        truth[i, : h[i]] = corp.slots[pos : pos + h[i], 0]
    assert np.all((samples > 0).sum(-1) == h[None, :, None])
    assert (truth > 0).sum() == h.sum()
    model, m = report(corp, samples[0], truth, h, ROLES)
    base, b = report(corp, samples[1], truth, h, ROLES)
    rng = np.random.default_rng(800)
    delta = m - b
    ci = np.percentile(
        np.stack([delta[rng.integers(len(ix), size=len(ix))].mean(0) for _ in range(1000)]),
        [2.5, 97.5],
        axis=0,
    ).T
    return dict(
        positions=len(ix),
        draws=k,
        roles=ROLES,
        mean_size=float(h.mean()),
        model=model,
        random=base,
        delta_intervals=dict(zip(['matched_fraction', *ROLES], ci.tolist())),
        seconds=time.monotonic() - start,
    )


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--pack', type=Path, default=Path('pack'))
    ap.add_argument('--panel', type=Path, required=True)
    ap.add_argument('--model', type=Path, required=True)
    ap.add_argument('--out', type=Path, required=True)
    ap.add_argument('--epochs', nargs='+', default=['best'])
    ap.add_argument('--positions', type=int, default=8192)
    ap.add_argument('--draws', type=int, default=32)
    args = ap.parse_args()
    configure(42)
    corp = Corpus(args.pack, verify=False)
    identity = corp.receipt['vocab_sha256']
    catalog = Catalog.load(args.panel.parent / 'catalog.npz', identity)
    panel = Panel(args.panel, corp, catalog)
    which = select(corp, panel, args.positions, 217 + panel.split)
    if panel.split == 2 and args.epochs != ['best']:
        raise ValueError('Only selected weights on test')
    model = Belief(corp.traits, read_json(args.model / 'protocol.json')['model'] == 'history')
    model.build_for_inference()
    engine = PublicInference(model)
    drawer = Draw(model)
    args.out.mkdir(exist_ok=True, parents=True)
    for item in args.epochs:
        name = 'best' if item == 'best' else f'epoch{int(item):02}'
        meta = restore(model, args.model / (name + '.npz'), identity)
        result = hands(corp, catalog, panel, which, engine, drawer, args.draws, 4242)
        out = args.out / (name + '.json')
        if out.exists():
            raise FileExistsError(out)
        save_json(out, dict(epoch=meta['epoch'], checkpoint=meta['sha256'], **result))
        print(
            name,
            result['seconds'],
            result['model']['matched_fraction'],
            result['random']['matched_fraction'],
            flush=True,
        )


if __name__ == '__main__':
    main()
