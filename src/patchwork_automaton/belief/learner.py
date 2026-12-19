"""Device-resident packed data, short bucketed recurrent updates, diagnostic metrics."""

import numpy as np
import tensorflow as tf

from .network import Belief, load_model

SPEC = {key: tf.TensorSpec([None], tf.int32) for key in ('g', 'f', 'gi', 'o', 'oi')}
SPEC.update({key: tf.TensorSpec([], tf.int32) for key in ('unique', 'length', 'slots')})


class DeviceData:
    def __init__(self, corp):
        self.corp = corp
        for key in ('events', 'points', 'objects', 'decks_dense', 'eoffset', 'pools', 'answers'):
            setattr(self, key, tf.convert_to_tensor(getattr(corp, key)))

    def select(self, b):
        ix, frames = b['g'], b['f']
        offsets = tf.gather(self.eoffset, ix)[:, None]
        # Padded suffixes are ignored and never seen by earlier causal outputs.
        event_idx = offsets + tf.range(b['length'])[None, :]
        ends = offsets + tf.gather(self.lengths, ix)[:, None]
        event_idx = tf.minimum(event_idx, ends - 1)
        event = tf.cast(tf.gather(self.events, event_idx), tf.int32)
        at = tf.stack([b['gi'], tf.cast(tf.gather(self.points, frames)[:, 0], tf.int32)], axis=1)
        rows = tf.gather(self.decks_dense, ix)[:, : b['unique'], :]
        x = dict(
            events=event,
            at=at,
            objects=tf.cast(tf.gather(self.objects, b['o']), tf.int32),
            owner=b['oi'],
            deck=tf.cast(rows[:, :, 0], tf.int32),
            count=tf.cast(rows[:, :, 1], tf.float32),
        )
        pool = tf.cast(tf.gather(self.pools, frames)[:, : b['unique']], tf.float32)
        slots = tf.cast(tf.gather(self.answers, frames)[:, : b['slots'], :], tf.int32)
        return x, pool, slots

    def initialize(self):
        self.lengths = tf.constant(self.corp.games[:, 4], dtype=tf.int32)
        return self


def marginal_stats(prob, truth):
    """First-sample metrics. Truth is a multiset of the unknown cards in hand."""
    labels = truth / tf.maximum(1.0, tf.reduce_sum(truth, axis=1, keepdims=True))
    hits = tf.cast(truth > 0, tf.float32)
    modes = tf.cast(prob == tf.reduce_max(prob, axis=1, keepdims=True), tf.float32)
    top = tf.reduce_sum(modes * hits, axis=1) / tf.reduce_sum(modes, axis=1)
    sample = tf.reduce_sum(hits * prob, axis=1)
    nll = -tf.reduce_sum(labels * tf.math.log(tf.maximum(prob, 1.0e-30)), axis=1)
    brier = 1.0 + tf.reduce_sum(prob * prob - 2.0 * labels * prob, axis=1)
    return tf.stack([nll, sample, top, brier], axis=1)


def make_steps(dataset, model, optimizer):
    @tf.function(input_signature=[SPEC])
    def update(b):
        x, pool, slots = dataset.select(b)
        with tf.GradientTape() as tape:
            loss, means, logits, hand, _, _, _ = model.objective(x, pool, slots, training=True)
        grad = tape.gradient(loss, model.trainable_variables)
        if any(t is None for t in grad):
            raise ValueError(
                'Disconnected weights: '
                + repr([v.path for v, t in zip(model.trainable_variables, grad) if t is None])
            )
        clipped, gnorm = tf.clip_by_global_norm(grad, 1.0)
        tf.debugging.assert_all_finite(gnorm, 'Non-finite gradients')
        optimizer.apply_gradients(zip(clipped, model.trainable_variables))
        return tf.concat([tf.stack([loss, gnorm]), means], axis=0)

    @tf.function(input_signature=[SPEC])
    def validate(b):
        x, pool, slots = dataset.select(b)
        _, means, logits, hand, query, z, hist = model.objective(x, pool, slots, training=False)
        pred = tf.nn.softmax(logits)
        random = pool / tf.reduce_sum(pool, axis=1, keepdims=True)
        metrics = tf.concat([marginal_stats(pred, hand), marginal_stats(random, hand)], axis=-1)
        return metrics, means, query, z

    return update, validate


def smoke(path, out):
    import time

    from .data import Corpus

    assert tf.config.list_physical_devices('GPU')
    tf.keras.utils.set_random_seed(42)
    tf.config.experimental.enable_op_determinism()
    tf.config.experimental.enable_tensor_float_32_execution(False)
    c = Corpus(path)
    c.prepare()
    print('loaded', len(c.games))
    d = DeviceData(c).initialize()
    for recurrent in (True, False):
        m = Belief(c.traits, recurrent)
        m.build_for_inference()
        print('model', recurrent, m.count_params())
        opt = tf.keras.optimizers.Adam(0.001)
        update, validate = make_steps(d, m, opt)
        rng = np.random.default_rng(42)
        first = next(c.batches(0, 96, rng))
        x, pool, targets = d.select(first)
        first_n = first['f'].size
        print('batch', first_n, x['events'].shape, targets.shape)
        out1 = m.objective(x, pool, targets, False)
        copy = m.objective(x, pool, targets, False)
        print('repeat input max delta', float(tf.reduce_max(tf.abs(out1[2] - copy[2]))))
        # Alters every target ID. Only the loss is allowed to change.
        altered = tf.concat([tf.zeros_like(targets[:, :, :1]), targets[:, :, 1:]], axis=2)
        out2 = m.objective(x, pool, altered, False)
        np.testing.assert_array_equal(out1[2], out2[2])
        if recurrent:
            events = x['events'][:4]
            cids = m.cards()
            all_h, _ = m.advance(cids, events)
            mid = events.shape[1] // 2
            h0, s = m.advance(cids, events[:, :mid])
            h1, _ = m.advance(cids, events[:, mid:], s)
            np.testing.assert_allclose(tf.concat([h0, h1], axis=1), all_h, atol=3.0e-5)
        print('answer isolation passed')
        t = time.monotonic()
        for j in range(15):
            result = update(first).numpy()
            if j in (0, 1, 14):
                print('step', j, result, 'seconds', time.monotonic() - t, flush=True)
                t = time.monotonic()
            if j == 0:
                original = result[0]
        assert result[0] < original
        before = validate(first)[0].numpy()
        m.export(out, c.receipt['vocab_sha256'], 0)
        after = load_model(out, c.traits, c.receipt['vocab_sha256'])
        again = make_steps(d, after, opt)[1](first)[0].numpy()
        np.testing.assert_allclose(before, again, atol=1.0e-5)
        t = time.monotonic()
        for b in c.batches(0, 96, rng):
            arr = update(b).numpy()
            assert np.isfinite(arr).all()
        print(
            'variable shapes ok in',
            time.monotonic() - t,
            'seconds, peak',
            tf.config.experimental.get_memory_info('GPU:0'),
            flush=True,
        )
    print('SMOKE OK')


if __name__ == '__main__':
    import sys

    smoke(*sys.argv[1:])
