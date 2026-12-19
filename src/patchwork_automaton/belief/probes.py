"""Final held-out diagnostics for provided lists and face-down locations.

All queried slots use an empty decoding prefix. In particular a known-list
prediction of a face-down card never has access to the answer for the hand.
"""

import argparse
from pathlib import Path

import numpy as np
import tensorflow as tf

from .blind import by_row, list_keys, marginal, public_batch, to_tensor
from .data import Corpus
from .learner import marginal_stats
from .metrics import bootstrap, compare, groups
from .network import MEMORY, D, load_model, log_masked
from .retrieval import Catalog, evidence
from .schema import EXILE, FACE, HAND, S, digest, read_json, save_json
from .train import configure


def summarize(corp, frames, rows):
    result = compare(rows)
    if len(rows):
        result['paired'] = bootstrap(corp, frames, rows)
    return result


class Probe:
    def __init__(self, model):
        self.model = model

    @tf.function(reduce_retracing=True)
    def context(self, x, origin):
        m = self.model
        c = m.cards()
        hist, _ = m.advance(c, x['events'])
        now = tf.gather_nd(x['events'], x['at'])
        past = tf.gather_nd(hist, x['at']) if m.recurrent else None
        z = m.position(c, now[:, :S], x['objects'], x['owner'], past)
        query = tf.math.l2_normalize(m.list_query(z), axis=1, epsilon=1.0e-6)
        state = (
            tf.gather_nd(hist, origin) if m.recurrent else tf.zeros([tf.shape(origin)[0], MEMORY])
        )
        return z, query, state

    @tf.function(reduce_retracing=True)
    def known_hand(self, z, decks, gi, pool, truth):
        m = self.model
        c = m.cards()
        ids = decks[:, :, 0]
        keys = m.list_embeddings(c, ids, tf.cast(decks[:, :, 1], tf.float32))
        features = m.features(c, z, tf.gather(keys, gi), tf.gather(ids, gi))
        p = tf.nn.softmax(log_masked(pool) + m.first(features))
        base = pool / tf.reduce_sum(pool, axis=1, keepdims=True)
        score = tf.concat([marginal_stats(p, truth), marginal_stats(base, truth)], 1)
        return score, tf.gather(keys, gi)

    @tf.function(reduce_retracing=True)
    def predict_hidden(self, z, state, kind, keys, ids, pool):
        m = self.model
        n = tf.shape(z)[0]
        features = m.features(m.cards(), z, keys, ids)
        shift = m.adjustments(
            features, kind[:, None], tf.zeros([n, 1, D]), tf.zeros([n, 1, 1]), state[:, None, :]
        )
        return tf.nn.softmax(log_masked(pool) + shift[:, 0, :])


def collect(corp, engine, split):
    rows, frames, rare = [], [], []
    for b in corp.batches(split, 192):
        ix = b['f']
        pool, labels = corp.pools_and_targets(ix)
        deck = corp.decks_dense[b['g']].astype(np.int32)
        # Only the type of hidden location and its observable origin enter
        # context(). The labels themselves are used for scoring below.
        r, j = np.nonzero(labels[:, :, 1] > HAND)
        refs = np.column_stack((b['gi'][r], labels[r, j, 2])).astype(np.int32)
        z, q, state = engine.context(to_tensor(public_batch(corp, b)), refs)
        truth = np.zeros_like(pool, np.float32)
        u, v = np.nonzero(labels[:, :, 1] == HAND)
        np.add.at(truth, (u, labels[u, v, 0]), 1.0)
        scores, keys = engine.known_hand(z, deck, b['gi'], pool.astype(np.float32), truth)
        frames.append(ix)
        rows.append(scores.numpy())
        if len(r):
            ids = deck[b['gi'][r], :, 0]
            rare.append(
                dict(
                    frames=ix[r],
                    z=z.numpy()[r],
                    query=q.numpy()[r],
                    state=state.numpy(),
                    zone=labels[r, j, 1].astype(np.int32),
                    ids=ids,
                    keys=keys.numpy()[r],
                    pool=pool[r].astype(np.float32),
                    truth=labels[r, j, 0],
                )
            )
    slots = {k: np.concatenate([s[k] for s in rare]) for k in rare[0]} if rare else {}
    return np.concatenate(frames), np.concatenate(rows), slots


def hidden(corp, engine, cat, s, limit=64):
    """Compare each labeled face/exile slot with a random residual physical copy."""
    if not s:
        return {}
    truth = np.eye(s['pool'].shape[1], dtype=np.float32)[s['truth']]
    p = engine.predict_hidden(s['z'], s['state'], s['zone'], s['keys'], s['ids'], s['pool'])
    base = s['pool'] / s['pool'].sum(1, keepdims=True)
    known = np.column_stack((marginal_stats(p, truth).numpy(), marginal_stats(base, truth).numpy()))

    rng = np.random.default_rng(717)
    memo = {}
    indices, priors, logs, pools, rows = [], [], [], [], []
    for i, (size, obs) in enumerate(evidence(corp, s['frames'])):
        if (size, obs) not in memo:
            memo[size, obs] = cat.candidates(size, obs, limit, rng)
        deck, prior, log, pool = memo[size, obs]
        if len(deck):
            rows.append(np.full(len(deck), i, np.int32))
            indices.append(deck)
            priors.append(prior)
            logs.append(log)
            pools.append(pool)
    ix = np.empty(0, np.int32)
    blind = np.empty((0, 8))
    if rows:
        ix, row = np.unique(np.concatenate(rows), return_inverse=True)
        d = np.concatenate(indices)
        n = len(ix)
        ids = cat.decks[d, :, 0].astype(np.int32)
        pool = np.concatenate(pools).astype(np.float32)
        keys = list_keys(engine.model, cat)[0].numpy()[d]
        query = s['query'][ix[row]]
        logits = 20.0 * np.sum(keys * query, axis=1)
        model_w = by_row(np.concatenate(priors) + logits, row, n)
        random_w = by_row(np.concatenate(logs), row, n)
        pred = []
        for a in range(0, len(d), 8192):
            part = slice(a, a + 8192)
            take = ix[row[part]]
            pred.append(
                engine.predict_hidden(
                    s['z'][take],
                    s['state'][take],
                    s['zone'][take],
                    keys[part],
                    ids[part],
                    pool[part],
                ).numpy()
            )
        flat = (row[:, None] * cat.ncards + ids).ravel()
        label = s['ids'][ix, s['truth'][ix]]

        def score(w, prob):
            mix = np.bincount(flat, (w[:, None] * prob).ravel(), minlength=n * cat.ncards).reshape(
                n, -1
            )
            np.testing.assert_allclose(mix.sum(1), 1.0, atol=1.0e-5)
            return marginal(mix, cat.background, np.ones(n), np.arange(n), label)

        blind = np.column_stack(
            [
                score(model_w, np.concatenate(pred)),
                score(random_w, pool / pool.sum(1, keepdims=True)),
            ]
        )
    out = {}
    for name, zone in [('face', FACE), ('exile', EXILE)]:
        mask = s['zone'] == zone
        covered = mask[ix]
        out[name] = dict(
            provided=summarize(corp, s['frames'][mask], known[mask]),
            hidden=summarize(corp, s['frames'][ix[covered]], blind[covered]),
        )
    return out


def run(corp, path, cat, out, split):
    protocol = read_json(path / 'protocol.json')
    meta = read_json(path / 'result.json')
    dest = out / 'best.json'
    if dest.exists():
        raise FileExistsError(dest)
    if protocol['pack_sha256'] != digest(corp.path / 'packed.json') or meta[
        'best_sha256'
    ] != digest(path / 'best.npz'):
        raise ValueError('Unverified model selection')
    engine = Probe(load_model(path / 'best.npz', corp.traits, corp.receipt['vocab_sha256']))
    frames, scores, slots = collect(corp, engine, split)
    if (
        not np.isfinite(scores).all()
        or len(np.unique(frames)) != corp.games[corp.splits[split], 5].sum()
    ):
        raise ValueError('Invalid scores or frame coverage')
    metrics = groups(corp, frames, scores)
    if split == 1:
        np.testing.assert_allclose(
            metrics['hand']['model']['nll'], meta['validation']['hand']['model']['nll'], atol=1.0e-6
        )
    for name, mask in [
        ('hand', corp.points[frames, 1] > 0),
        ('single', corp.points[frames, 1] == 1),
    ]:
        metrics[name]['paired'] = bootstrap(corp, frames[mask], scores[mask])
    metrics['locations'] = hidden(corp, engine, cat, slots)
    out.mkdir(parents=True, exist_ok=True)
    np.savez(out / 'best.npz', frames=frames, scores=scores)
    save_json(
        dest,
        dict(
            epoch=meta['best_epoch'], checkpoint=meta['best_sha256'], split=split, metrics=metrics
        ),
    )
    print('PROBES', protocol['model'], split, metrics['hand']['model'], flush=True)


if __name__ == '__main__':
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--pack', type=Path, required=True)
    ap.add_argument('--model', type=Path, required=True)
    ap.add_argument('--catalog', type=Path, required=True)
    ap.add_argument('--out', type=Path, required=True)
    ap.add_argument('--split', type=int, choices=[1, 2], default=2)
    args = ap.parse_args()
    configure(42)
    corpus = Corpus(args.pack, verify=False)
    catalog = Catalog.load(args.catalog, corpus.receipt['vocab_sha256'])
    run(corpus, args.model, catalog, args.out, args.split)
