"""Execution-layout equivalence for masked, bounded attention batches."""
import unittest
from unittest.mock import patch

import keras
import numpy as np
import tensorflow as tf

from patchwork_automaton.neural.compact_attention_model import IdentityAttentionResidual
from test_compact_attention import batch, enable, fixture
from test_compact_identity import record


def reference(layer, q, k, v, query_lengths, key_lengths):
    """Original independent full-key attention, with no padded operations."""
    queries = tf.split(q, query_lengths)
    keys = tf.split(k, key_lengths)
    values = tf.split(v, key_lengths)
    return tf.concat([layer._one_attention(rows) for rows in zip(queries, keys, values)], axis=0)


class BatchedAttentionTests(unittest.TestCase):
    def compare(self, query_lengths, key_lengths, *, compiled=False):
        rng = np.random.default_rng(501)
        layer = IdentityAttentionResidual(width=8, heads=2)
        q, k, v = [tf.constant(rng.normal(size=(n, 8)).astype(np.float32) * .4)
                   for n in (sum(query_lengths), sum(key_lengths), sum(key_lengths))]
        upstream = tf.constant(rng.normal(size=q.shape).astype(np.float32))
        with tf.GradientTape() as tape:
            tape.watch((q, k, v))
            expected = reference(layer, q, k, v, query_lengths, key_lengths)
            loss = tf.reduce_sum(expected * upstream)
        gradients = tape.gradient(loss, (q, k, v))

        def candidate(q, k, v, ql, kl):
            with tf.GradientTape() as tape:
                tape.watch((q, k, v))
                result = layer.attend(q, k, v, ql, kl)
                loss = tf.reduce_sum(result * upstream)
            return result, [tf.convert_to_tensor(g) for g in tape.gradient(loss, (q, k, v))]
        if compiled:
            candidate = tf.function(candidate, autograph=False)
        actual, changed = candidate(q, k, v, tf.constant(query_lengths), tf.constant(key_lengths))
        np.testing.assert_allclose(actual, expected, rtol=3e-5, atol=2e-6)
        for original, new in zip(gradients, changed):
            np.testing.assert_allclose(tf.convert_to_tensor(original), new, rtol=4e-5, atol=3e-6)
        return actual.numpy()

    def test_more_than_one_group_with_unsorted_lengths_empty_and_zero_queries(self):
        rng = np.random.default_rng(88)
        ql = rng.integers(0, 6, size=267).tolist()
        kl = rng.integers(0, 24, size=267).tolist()
        ql[1], kl[1] = 133, 3
        ql[88], kl[88] = 1, 139
        self.compare(ql, kl, compiled=True)

    def test_small_execution_budgets_force_group_and_query_tiles_without_key_truncation(self):
        ql = [0, 9, 1, 27, 4, 16, 5]
        kl = [5, 1, 43, 3, 0, 7, 2]
        with patch.multiple(IdentityAttentionResidual, _attention_group_size=3,
                            _attention_query_tile=4, _attention_score_elements=96,
                            _attention_token_elements=128):
            self.compare(ql, kl, compiled=True)

    def test_all_empty_keys_return_correct_shape_with_connected_zero_gradients(self):
        layer = IdentityAttentionResidual(width=8, heads=2)
        for ql, kl in [([3, 0, 2], [0, 0, 0]), ([], []), ([0, 0], [2, 3])]:
            q, k, v = [tf.zeros((n, 8)) for n in (sum(ql), sum(kl), sum(kl))]
            with tf.GradientTape() as tape:
                tape.watch((q, k, v))
                result = layer.attend(q, k, v, tf.constant(ql, tf.int32), tf.constant(kl, tf.int32))
                loss = tf.reduce_sum(result)
            np.testing.assert_array_equal(result, np.zeros((sum(ql), 8)))
            for tensor, gradient in zip((q, k, v), tape.gradient(loss, (q, k, v))):
                self.assertIsNotNone(gradient)
                np.testing.assert_array_equal(gradient, np.zeros(tensor.shape))

    def test_nonzero_model_heads_preserve_adam_update_and_moment_arrays(self):
        _, original = fixture()
        _, candidate = fixture()
        enable(original)
        enable(candidate)
        b = batch([record(lands=0), record(lands=9), record(lands=1), record(lands=4)], [2, 0, 3, 1, 2])
        optimizers = [keras.optimizers.Adam(learning_rate=3.e-4) for _ in range(2)]
        # Populate the saved moment arrays and iteration count before testing
        # the actual gradient step, rather than checking only fresh Adam state.
        for model, optimizer in zip((original, candidate), optimizers):
            optimizer.apply_gradients((tf.ones_like(var) * .01, var) for var in model.trainable_variables)
        def step(model, optimizer):
            with tf.GradientTape() as tape:
                output = model(b)
                loss = tf.reduce_sum(tf.square(output['logits'] - .3)) + tf.reduce_sum(tf.square(output['value'] + .2))
            gradients = tape.gradient(loss, model.trainable_variables)
            self.assertTrue(all(g is not None for g in gradients))
            optimizer.apply_gradients(zip(gradients, model.trainable_variables))
        with patch.object(IdentityAttentionResidual, 'attend', reference):
            step(original, optimizers[0])
        step(candidate, optimizers[1])
        for a, b in zip(original.weights, candidate.weights):
            np.testing.assert_allclose(a.numpy(), b.numpy(), rtol=3e-5, atol=2e-6)
        for a, b in zip(optimizers[0].variables, optimizers[1].variables):
            np.testing.assert_allclose(a.numpy(), b.numpy(), rtol=4e-5, atol=3e-6)


if __name__ == '__main__':
    unittest.main()
