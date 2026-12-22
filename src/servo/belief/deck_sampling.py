"""Sample complete opponent registrations without consulting a target list."""

from collections import Counter
from dataclasses import dataclass

import numpy as np
import tensorflow as tf

from .deck_network import CONTEXT


@dataclass(frozen=True)
class DeckList:
    """Canonical (identity, copies) pairs. Only retrieved main decks have a catalogue ID."""

    main: tuple[tuple[int, int], ...]
    sideboard: tuple[tuple[int, int], ...] | None = None
    list_id: int | None = None

    def named(self, names):
        def render(pairs):
            return {names[i]: qty for i, qty in pairs} if pairs is not None else None

        return dict(main=render(self.main), sideboard=render(self.sideboard))


def representative(samples):
    """Choose a real joint draw minimizing mean main-deck copy error, then sideboard error."""
    if not samples:
        raise ValueError('Empty sample')

    def losses(section):
        counts = Counter()
        totals = []
        for row in samples:
            pairs = getattr(row, section) or ()
            counts.update((card, i) for card, n in pairs for i in range(n))
            totals.append(sum(n for _, n in pairs))
        return [
            len(samples) * total
            - 2
            * sum(counts[card, i] for card, n in (getattr(row, section) or ()) for i in range(n))
            for total, row in zip(totals, samples)
        ]

    best = min(zip(losses('main'), losses('sideboard'), range(len(samples))))
    return samples[best[-1]]


def pairs(row):
    return tuple((int(i), int(row[i])) for i in np.flatnonzero(row))


def _draw(logits, u):
    # All randomness comes from the caller's independent planning generator.
    # A parallel float32 scan can round a long constant plateau up or down.
    # Counting all CDF entries below u then occasionally lands on a masked ID.
    # Choose the first positive-mass crossing and never allow a plateau to win.
    mass = tf.where(logits > -1.0e8, tf.nn.softmax(logits), 0.0)
    cumulative = tf.cumsum(tf.cast(mass, tf.float64), axis=1)
    target = tf.cast(u[:, None], tf.float64) * cumulative[:, -1:]
    hit = (mass > 0) & (cumulative > target)
    first = tf.argmax(tf.cast(hit, tf.int32), axis=1, output_type=tf.int32)
    fallback = tf.argmax(logits, axis=1, output_type=tf.int32)
    return tf.where(tf.reduce_any(hit, axis=1), first, fallback)


class DeckGenerator:
    """Batched, frozen autoregressive sampler. Main and sideboard share copy limits."""

    def __init__(self, net, *, compiled=False):
        self.net = net
        self.n = net.n
        self.caps = net.caps.numpy()
        self.support = net.support.numpy()
        self.compiled = compiled
        self.token, self.keys = net.vocabulary()
        self._decode = tf.function(
            self._section,
            jit_compile=compiled,
            input_signature=[
                tf.TensorSpec([None, CONTEXT], tf.float32),
                tf.TensorSpec([None, self.n], tf.int32),
                tf.TensorSpec([None], tf.int32),
                tf.TensorSpec([], tf.int32),
                tf.TensorSpec([None, None], tf.float32),
            ],
        )

        self._fill = tf.function(
            lambda z, base, length, draw: self._section(
                z, base, length, tf.constant(1), draw, fixed_length=True
            ),
            jit_compile=compiled,
            input_signature=[
                tf.TensorSpec([None, CONTEXT], tf.float32),
                tf.TensorSpec([None, self.n], tf.int32),
                tf.TensorSpec([None], tf.int32),
                tf.TensorSpec([None, 31], tf.float32),
            ],
        )

    def _section(self, z, base, size, section, random, *, fixed_length=False):
        mode = tf.fill(tf.shape(size), section)
        room = tf.where(
            tf.gather(self.net.support, section)[None, :], self.net.caps[None, :] - base, 0
        )

        def side_size():
            logits = self.net.predict_size(z, base, self.token)
            feasible = tf.range(16)[None, :] <= tf.reduce_sum(room, axis=1, keepdims=True)
            return _draw(tf.where(feasible, logits, -1.0e9), random[:, 0])

        # Predict the sideboard length before observing any sideboard cards.
        length = size if fixed_length else tf.cond(section == 1, side_size, lambda: size)
        rows = tf.range(tf.shape(size)[0])

        def body(i, left, prefix):
            logits, state = self.net.decode(z, base, prefix, left, mode, self.token, self.keys)
            choice = _draw(logits, random[:, 1 + 2 * i])
            active = left > 0
            ok = tf.gather(logits, choice, batch_dims=1) > -1.0e8
            tf.debugging.assert_equal(
                tf.reduce_all(~active | ok), True, message='No legal identity'
            )
            amount = self.net.copies(state, base, left, choice, self.token)
            # Do not exhaust the final identities before filling a small card pool.
            capacity = tf.reduce_sum(tf.where(prefix == 0, room, 0), axis=1)
            minimum = left - capacity + tf.gather(room, choice, batch_dims=1)
            amount = tf.where(
                tf.range(1, 1 + tf.shape(amount)[1])[None, :] >= minimum[:, None], amount, -1.0e9
            )
            count = tf.where(active, 1 + _draw(amount, random[:, 2 + 2 * i]), 0)
            prefix = tf.tensor_scatter_nd_add(prefix, tf.stack([rows, choice], axis=1), count)
            return i + 1, left - count, prefix

        _, left, result = tf.while_loop(
            lambda i, left, prefix: tf.reduce_any(left > 0),
            body,
            (tf.constant(0), length, tf.zeros_like(base)),
            parallel_iterations=1,
        )
        tf.debugging.assert_equal(left, tf.zeros_like(left))
        tf.debugging.assert_equal(tf.reduce_sum(result, axis=1), length)
        tf.debugging.assert_less_equal(base + result, self.net.caps[None, :])
        return result

    def _inputs(self, z, base):
        z = np.asarray(z, dtype=np.float32)
        base = np.asarray(base)
        if (
            z.shape != (len(base), CONTEXT)
            or base.shape != (len(z), self.n)
            or not np.issubdtype(base.dtype, np.integer)
        ):
            raise ValueError('Wrong shape or type for deck completion')
        if not np.isfinite(z).all() or (base < 0).any() or (base > self.caps).any():
            raise ValueError('Inconsistent evidence or copy limits')
        return z, base.astype(np.int32, copy=False)

    def main(self, z, known, sizes, rng):
        z, known = self._inputs(z, known)
        sizes = np.asarray(sizes)
        if (
            sizes.shape != (len(z),)
            or not np.issubdtype(sizes.dtype, np.integer)
            or (sizes > 256).any()
            or (sizes <= 0).any()
        ):
            raise ValueError('Invalid main deck sizes')
        left = sizes.astype(np.int32) - known.sum(1, dtype=np.int32)
        if (left < 0).any():
            raise ValueError('More known copies than cards')
        if (left > ((self.caps - known) * self.support[0]).sum(1)).any():
            raise ValueError('Insufficient distinct cards and copies for this deck')
        noise = rng.random((len(z), 513), dtype=np.float32)
        result = self._decode(z, known, left, 0, noise).numpy()
        if (
            (result.sum(1) != left).any()
            or (result[:, ~self.support[0]] != 0).any()
            or (result + known > self.caps).any()
        ):
            raise RuntimeError('Generated main deck violates card or size limits')
        return known + result

    def side(self, z, main, rng):
        z, main = self._inputs(z, main)
        noise = rng.random((len(z), 31), dtype=np.float32)
        result = self._decode(z, main, np.zeros(len(z), np.int32), 1, noise).numpy()
        if (
            (result.sum(1) > 15).any()
            or (result[:, ~self.support[1]] != 0).any()
            or (result + main > self.caps).any()
        ):
            raise RuntimeError('Generated sideboard violates card or size limits')
        return result

    def fill_side(self, z, reserved, length, rng):
        """Complete exactly the open slots of a proposed registration."""
        z, base = self._inputs(z, reserved)
        length = np.asarray(length)
        capacity = ((self.caps - base) * self.support[1]).sum(1)
        if (
            length.shape != (len(z),)
            or not np.issubdtype(length.dtype, np.integer)
            or (length < 0).any()
            or (length > 15).any()
            or (length > capacity).any()
        ):
            raise ValueError('Inconsistent number of open sideboard slots')
        noise = rng.random((len(z), 31), dtype=np.float32)
        result = self._fill(z, base, length.astype(np.int32), noise).numpy()
        if (
            (result.sum(1) != length).any()
            or (result[:, ~self.support[1]] != 0).any()
            or (result + base > self.caps).any()
        ):
            raise RuntimeError('Invalid registration completion')
        return result

    def sample(self, z, reserve, size, k, rng):
        known = np.bincount(reserve, minlength=self.n).astype(np.int32)
        contexts = np.repeat(np.asarray(z).reshape(1, CONTEXT), k, axis=0)
        full = self.main(contexts, np.repeat(known[None, :], k, axis=0), np.full(k, size), rng)
        extra = self.side(contexts, full, rng)
        return [DeckList(pairs(m), pairs(s)) for m, s in zip(full, extra)]
