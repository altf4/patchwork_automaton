"""Evaluate with private deck, hand and menu data withheld from the predictor.

Use shared public candidate lists for all checkpoints. A repeat of any guessed
card counts as a single hit in the hand-contains metric. A uniformly selected
physical card in the true hand defines marginal log loss. Only that log score
uses a 1% background mix so omitted printings have finite loss.
"""

import argparse
import time
from pathlib import Path

import numpy as np
import tensorflow as tf

from .data import Corpus, expand
from .metrics import bootstrap, groups
from .network import Belief, log_masked
from .retrieval import Catalog, evidence, subtract
from .schema import E, S, digest, read_json, save_json
from .train import configure

BACKGROUND = 0.01


class Panel:
    def __init__(self, path, corp, catalog):
        self.path = Path(path)
        self.info = read_json(path / 'summary.json')
        if self.info['pack_sha256'] != digest(corp.path / 'packed.json'):
            raise ValueError('Stale proposals')
        for name in ('frames', 'start', 'counts', 'lengths', 'prior', 'log', 'deck'):
            setattr(self, name, np.load(path / (name + '.npy'), mmap_mode='r'))
        good = self.lengths != 0
        self.eligible = np.flatnonzero(good)
        self.split = self.info['split']
        self.ix = self.frames[good]
        assert np.all(corp.games[corp.games_for_frame[self.ix], 2] == self.split)
        assert np.all(corp.points[self.ix, 1] >= 1)
        pool_file = path / 'remaining.npy'
        if not pool_file.exists():
            # Recompute each distinct evidence set once. No submitted lists or
            # hidden cards from the evaluation partition are used here.
            pool = np.empty((len(self.deck), catalog.decks.shape[1]), dtype=np.int16)
            starts, unique = np.unique(self.start[good], return_index=True)
            indices = self.eligible[unique]
            assert self.lengths[indices].sum() == len(self.deck)
            for offset in range(0, len(indices), 4096):
                sub = indices[offset : offset + 4096]
                for j, (size, obs) in zip(sub, evidence(corp, self.frames[sub])):
                    a = self.start[j]
                    b = a + self.lengths[j]
                    pool[a:b] = subtract(catalog.decks[self.deck[a:b]], obs)
                    if not np.all(np.sum(pool[a:b], axis=1) == size - len(obs)):
                        raise ValueError('Public evidence and list sizes disagree')
            temp = pool_file.with_suffix('.part')
            with temp.open('wb') as f:
                np.save(f, pool)
            temp.replace(pool_file)
        self.remaining = np.load(pool_file, mmap_mode='r')

    def batches(self, limit=16384):
        # Group by count for balanced device work while keeping a stable score order.
        ranges = np.cumsum(self.lengths[self.eligible], dtype=np.int64) // limit
        for rows in np.split(self.eligible, np.flatnonzero(np.diff(ranges)) + 1):
            r, c = expand(self.lengths[rows])
            yield rows, r, self.start[rows][r] + c


def public_batch(c, b):
    base = c.eoffset[b['g']]
    ends = base + c.games[b['g'], 4]
    ev = c.events[np.minimum(base[:, None] + np.arange(b['length']), ends[:, None] - 1)]
    where = np.stack([b['gi'], c.points[b['f'], 0]], axis=1)
    return dict(events=ev, objects=c.objects[b['o']], owner=b['oi'], at=where)


def to_tensor(batch):
    return {k: tf.convert_to_tensor(v, dtype=tf.int32) for k, v in batch.items()}


class PublicInference:
    """The only predictor input is a public stream and a batch of hypothetical lists."""

    def __init__(self, model):
        self.model = model

    @tf.function(
        input_signature=[
            {
                'events': tf.TensorSpec([None, None, E], tf.int32),
                'objects': tf.TensorSpec([None, 5], tf.int32),
                'owner': tf.TensorSpec([None], tf.int32),
                'at': tf.TensorSpec([None, 2], tf.int32),
            }
        ]
    )
    def context(self, x):
        m = self.model
        c = m.cards()
        h, _ = m.advance(c, x['events'])
        state = tf.gather_nd(x['events'], x['at'])[:, :S]
        past = tf.gather_nd(h, x['at']) if m.recurrent else None
        z = m.position(c, state, x['objects'], x['owner'], past)
        q = tf.math.l2_normalize(m.list_query(z), axis=-1, epsilon=1.0e-6)
        return z, q

    @tf.function(reduce_retracing=True)
    def first_draw(self, z, q, row, deck_index, all_keys, deck_ids, remaining):
        """Return list scores and conditional card probabilities for a flat batch."""
        m = self.model
        keys = tf.gather(all_keys, deck_index)
        score = 20.0 * tf.reduce_sum(tf.gather(q, row) * keys, axis=-1)
        ids = tf.gather(deck_ids, deck_index)
        ft = m.features(m.cards(), tf.gather(z, row), keys, ids)
        pred = tf.nn.softmax(m.first(ft) + log_masked(remaining))
        return score, pred

    def encode(self, corp, ix, split):
        order = np.full(len(corp.points), -1, np.int32)
        order[ix] = np.arange(len(ix), dtype=np.int32)
        z = np.empty((len(ix), 192), np.float32)
        q = np.empty((len(ix), 96), np.float32)
        seen = 0
        games = np.unique(corp.games_for_frame[ix])
        for b in corp.batches(split, 192, only=games):
            context, query = self.context(to_tensor(public_batch(corp, b)))
            indices = order[b['f']]
            dst = indices[indices >= 0]
            z[dst] = context.numpy()[indices >= 0]
            q[dst] = query.numpy()[indices >= 0]
            seen += len(dst)
        if seen != len(ix):
            raise RuntimeError('Missing prediction contexts')
        return z, q


def by_row(logits, row, n):
    maximum = np.full(n, -np.inf, dtype=np.float64)
    np.maximum.at(maximum, row, logits)
    w = np.exp(logits - maximum[row])
    return w / np.bincount(row, weights=w, minlength=n)[row]


def targets(corp, ix):
    """Only for computing metrics after prediction."""
    h = corp.points[ix, 1]
    i, j = expand(h)
    y = corp.slots[corp.qoffset[ix][i] + j]
    assert np.all(y[:, 1] == 1)
    return h, i, y[:, 0]


def marginal(prob, background, h, r, ids):
    p = prob[r, ids]
    scores = -np.log((1.0 - BACKGROUND) * p + BACKGROUND * background[ids])
    nll = np.bincount(r, weights=scores, minlength=len(h)) / h
    brier = (
        1.0
        + np.sum(np.square(prob), axis=1)
        - 2.0 * np.bincount(r, weights=p, minlength=len(h)) / h
    )
    # True hand is sorted. Ignore repeats for the "appears in hand" question.
    keep = np.r_[True, (np.diff(r) != 0) | (np.diff(ids) != 0)]
    idx = r[keep]
    sample = np.bincount(idx, weights=p[keep], minlength=len(h))
    maximum = prob.max(axis=1)
    num = (prob == maximum[:, None]).sum(1)
    top = np.bincount(idx, weights=(p[keep] == maximum[idx]).astype(float), minlength=len(h)) / num
    return np.stack([nll, sample, top, brier], axis=1)


def list_keys(model, catalog):
    ids = tf.convert_to_tensor(catalog.decks[:, :, 0], tf.int32)
    count = tf.convert_to_tensor(catalog.decks[:, :, 1], tf.float32)
    return model.list_embeddings(model.cards(), ids, count), ids


def score(corp, catalog, panel, engine, details=False, observe=None):
    """Score the panel. Optionally inspect forecasts after each batch is scored."""
    start = time.monotonic()
    z, q = engine.encode(corp, panel.ix, panel.split)
    print('public contexts', len(z), 'seconds', round(time.monotonic() - start, 1), flush=True)
    keys, deck_ids = list_keys(engine.model, catalog)
    nc = catalog.ncards
    result = []
    extra = []
    pos = 0
    hits = 0
    for batch, row, source in panel.batches():
        n = len(batch)
        dix = panel.deck[source]
        remaining = panel.remaining[source].astype(np.float32)
        list_score, card = engine.first_draw(
            tf.convert_to_tensor(z[pos : pos + n]),
            tf.convert_to_tensor(q[pos : pos + n]),
            tf.convert_to_tensor(row),
            tf.convert_to_tensor(dix),
            keys,
            deck_ids,
            tf.convert_to_tensor(remaining),
        )
        pos += n
        neural = by_row(panel.prior[source] + list_score.numpy(), row, n)
        count = by_row(panel.log[source], row, n)
        base_card = remaining / remaining.sum(axis=1, keepdims=True)
        nn_card = card.numpy()
        card_idx = catalog.decks[dix, :, 0]
        flat = (row[:, None] * nc + card_idx).ravel()

        def mix(w, prob):
            return np.bincount(flat, weights=(w[:, None] * prob).ravel(), minlength=n * nc).reshape(
                n, nc
            )

        pp = mix(neural, nn_card)
        rr = mix(count, base_card)
        np.testing.assert_allclose(pp.sum(1), 1.0, atol=2.0e-5)
        np.testing.assert_allclose(rr.sum(1), 1.0, atol=2.0e-5)
        h, j, c = targets(corp, panel.frames[batch])
        hits += int((rr[j, c] > 0).sum())
        truth = (catalog.background, h, j, c)
        result.append(np.column_stack((marginal(pp, *truth), marginal(rr, *truth))))
        if observe is not None:
            observe(panel.frames[batch], pp, rr)
        if details:
            # Swapping just one component isolates list scoring from hand prediction.
            extra.append(
                np.column_stack(
                    (
                        marginal(mix(neural, base_card), *truth),
                        marginal(mix(count, nn_card), *truth),
                    )
                )
            )
    scores = np.concatenate(result)
    assert np.isfinite(scores).all() and pos == len(panel.ix)
    metrics = groups(corp, panel.ix, scores)
    metrics['target_copy_support'] = hits / int(corp.points[panel.ix, 1].sum())
    metrics['coverage'] = len(panel.ix) / len(panel.frames)
    metrics['seconds'] = time.monotonic() - start
    if details:
        from .metrics import compare

        ablations = np.concatenate(extra)
        metrics['deck_only'] = compare(np.column_stack([ablations[:, :4], scores[:, 4:]]))
        metrics['hand_only'] = compare(np.column_stack([ablations[:, 4:], scores[:, 4:]]))
        metrics['paired'] = bootstrap(corp, panel.ix, scores)
        single = corp.points[panel.ix, 1] == 1
        metrics['paired_single'] = bootstrap(corp, panel.ix[single], scores[single])
    return metrics, scores


def restore(model, path, expected):
    meta = read_json(path.with_suffix('.json'))
    if (
        meta['sha256'] != digest(path)
        or meta['vocab_sha256'] != expected
        or meta['recurrent'] != model.recurrent
    ):
        raise ValueError('Checkpoint identity mismatch')
    with np.load(path) as data:
        model.set_weights([data['arr_' + str(i)] for i in range(len(data.files))])
    return meta


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--pack', type=Path, required=True)
    p.add_argument('--panel', type=Path, required=True)
    p.add_argument('--model', type=Path, required=True)
    p.add_argument('--out', type=Path, required=True)
    p.add_argument('--epochs', nargs='+', default=['best'])
    p.add_argument('--details', action='store_true')
    args = p.parse_args()
    configure(42)
    corp = Corpus(args.pack, verify=False)
    identity = corp.receipt['vocab_sha256']
    catalog = Catalog.load(args.panel.parent / 'catalog.npz', identity)
    panel = Panel(args.panel, corp, catalog)
    protocol = read_json(args.model / 'protocol.json')
    assert protocol['pack_sha256'] == panel.info['pack_sha256']
    if panel.split == 2 and args.epochs != ['best']:
        raise ValueError('Use selected checkpoint on test')
    model = Belief(corp.traits, protocol['model'] == 'history')
    model.build_for_inference()
    engine = PublicInference(model)
    args.out.mkdir(exist_ok=True, parents=True)
    for epoch in args.epochs:
        name = 'best' if epoch == 'best' else f'epoch{int(epoch):02}'
        report_path = args.out / (name + '.json')
        if report_path.exists():
            raise FileExistsError(report_path)
        meta = restore(model, args.model / (name + '.npz'), identity)
        print('Evaluating', name, 'on', len(panel.ix), flush=True)
        metrics, scores = score(corp, catalog, panel, engine, args.details)
        save_json(
            report_path,
            dict(
                epoch=meta['epoch'],
                name=name,
                model=protocol['model'],
                checkpoint_sha256=meta['sha256'],
                panel=panel.info,
                background=BACKGROUND,
                metrics=metrics,
            ),
        )
        np.savez(args.out / (name + '.npz'), frames=panel.ix, scores=scores)
        print(
            'BLIND',
            name,
            metrics['hand'],
            metrics['single'],
            'seconds',
            metrics['seconds'],
            flush=True,
        )


if __name__ == '__main__':
    main()
