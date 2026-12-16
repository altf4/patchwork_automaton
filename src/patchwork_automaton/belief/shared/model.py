"""One public representation, two conditional predictions.

Only the public path can predict a main. The conditional decoder scores a
supplied main in training and a drawn main for a hypothetical world.
"""

from pathlib import Path

import numpy as np
import tensorflow as tf

from ..network import Belief, log_masked
from ..recognition.model import make_input
from ..recognition.public import QUEUES, WINDOW
from ..recognition.space import Space
from ..schema import E, HAND, S, digest, read_json, save_json

L = tf.keras.layers
ARCH = 'shared-gru-v1'
PUBLIC = frozenset(
    ('events', 'at', 'objects', 'owner', 'seen', 'ours', 'first', 'friends', 'seq', 'extra')
)


def public_inputs(batch, clues):
    return {
        **{k: batch[k] for k in ('events', 'at', 'objects', 'owner')},
        **{k: clues[k] for k in ('seen', 'ours', 'first', 'friends', 'seq', 'extra')},
    }


class JointBelief(Belief):
    """Share card embeddings, causal GRUs, board and evidence fusion across both tasks."""

    def __init__(self, space, traits):
        super().__init__(traits, recurrent=True)
        self.list_query = None  # The copy and family heads replace in-batch retrieval.
        self.prior = tf.constant(space.odds)
        self.clock = L.Dense(48, activation='silu')
        self.recent = L.Dense(80, activation='silu')
        self.side = L.Dense(64, activation='silu')
        self.mix = L.Dense(352)
        self.n1 = L.LayerNormalization()
        self.expand = L.Dense(512, activation='silu')
        self.contract = L.Dense(352)
        self.n2 = L.LayerNormalization()
        self.fusion_drop = L.Dropout(0.14)
        self.copy_head = L.Dense(space.width)
        self.family_head = L.Dense(len(space.labels))

    def fuse(self, cards, x, board, state, training=False):
        # One card table for event tokens, current objects, match clues, candidate
        # decks, and the hidden decoder. Scale the ID and trait channels separately.
        table = tf.concat([3.0 * cards[:, :32], 0.35 * tf.tanh(cards[:, 32:])], axis=1)

        def pool(tokens):
            valid = tf.cast(tokens >= 4, tf.float32)[:, :, None]
            total = tf.reduce_sum(tf.gather(table, tokens) * valid, axis=1)
            return total * tf.math.rsqrt(tf.maximum(1.0, tf.reduce_sum(valid, axis=1)))

        seq = x['seq']
        visible = tf.cast(seq[:, :, :1] >= 4, tf.float32)
        when = tf.cast(seq[:, :, 2:3], tf.float32)
        age = tf.cast(state[:, None, :1], tf.float32) - when
        rank = tf.linspace(-1.0, 0.0, WINDOW)[None, :, None] * tf.ones_like(when)
        timing = self.clock(
            tf.concat([tf.one_hot(seq[:, :, 1], 5), age / 8.0, when / 8.0, rank], axis=2)
        )
        tokens = self.recent(tf.concat([tf.gather(table, seq[:, :, 0]), timing], axis=-1)) * visible
        changes = tf.reduce_sum(tokens, 1) * tf.math.rsqrt(
            tf.maximum(1.0, tf.reduce_sum(visible, 1))
        )
        extra = x['extra']
        other = self.side(
            tf.concat(
                [
                    tf.cast(state, tf.float32) / self.scale,
                    tf.cast(extra[:, :1] - 60, tf.float32) / 8.0,
                    tf.one_hot(extra[:, 1], 4),
                    tf.one_hot(extra[:, 2], len(QUEUES)),
                    *[
                        tf.math.log1p(
                            tf.reduce_sum(tf.cast(x[k] >= 4, tf.float32), 1, keepdims=True)
                        )
                        for k in ('seen', 'first')
                    ],
                ],
                axis=1,
            )
        )
        h = self.n1(
            self.mix(
                tf.concat(
                    [
                        0.25 * board,
                        other,
                        changes,
                        tf.reduce_max(tokens, 1),
                        tf.reduce_sum(tokens * tf.exp(2.0 * rank), 1),
                        *[pool(x[k]) for k in ('seen', 'ours', 'first', 'friends')],
                    ],
                    axis=1,
                )
            )
        )
        z = self.n2(h + self.contract(self.fusion_drop(self.expand(h), training=training)))
        return self.fusion_drop(z, training=training)

    def call(self, x, training=False):
        if frozenset(x) != PUBLIC:
            raise ValueError('The shared encoder accepts public inputs only')
        c = self.cards()
        hist, _ = self.advance(c, x['events'], training=training)
        state = tf.gather_nd(x['events'], x['at'])[:, :S]
        board = self.position(
            c, state, x['objects'], x['owner'], tf.gather_nd(hist, x['at']), training=training
        )
        z = self.fuse(c, x, board, state, training=training)
        return (self.copy_head(z) + self.prior, self.family_head(z)), z, hist, c

    def hidden_loss(self, c, z, hist, gi, deck, count, pool, slots, training):
        keys = self.list_embeddings(c, deck, count)
        ids = tf.gather(deck, gi)
        features = self.features(c, z, tf.gather(keys, gi), ids)
        conditional, truth, zone = self.conditional(
            c, features, ids, pool, slots, gi, hist, training
        )
        logits = log_masked(pool) + self.first(features)
        hand = tf.reduce_sum(truth * tf.cast(zone == HAND, tf.float32)[:, :, None], axis=1)
        n = tf.reduce_sum(hand, axis=1)
        ce = -tf.reduce_sum(hand * tf.nn.log_softmax(logits), axis=1) / tf.maximum(1.0, n)
        first = tf.reduce_sum(ce) / tf.maximum(1.0, tf.reduce_sum(tf.cast(n > 0.0, tf.float32)))
        return tf.stack([tf.reduce_mean(conditional), first]), logits, hand

    def build_for_inference(self):
        x = public_inputs(
            dict(
                events=tf.zeros((1, 1, E), tf.int32),
                at=tf.zeros((1, 2), tf.int32),
                objects=tf.zeros((0, 5), tf.int32),
                owner=tf.zeros(0, tf.int32),
            ),
            make_input(),
        )
        _, z, _, c = self.call(x)
        ids = tf.ones((1, 1), tf.int32)
        keys = self.list_embeddings(c, ids, tf.ones((1, 1)))
        self.first(self.features(c, z, keys, ids))
        self.built = True
        return self

    def save_epoch(self, folder, protocol, epoch):
        folder = Path(folder)
        weights = folder / 'best.npz'
        temp = weights.with_suffix('.part')
        with temp.open('wb') as fp:
            np.savez(fp, *self.get_weights())
        temp.replace(weights)
        save_json(
            folder / 'best.json',
            dict(
                architecture=ARCH,
                epoch=epoch,
                weights=digest(weights),
                space=digest(folder / 'space.json'),
                inputs=protocol['inputs'],
                vocab=protocol['vocab'],
                options=protocol['options'],
                protocol=digest(folder / 'protocol.json'),
            ),
        )


def load(folder, traits, vocab):
    folder = Path(folder)
    meta = read_json(folder / 'best.json')
    if (
        meta['architecture'] != ARCH
        or meta['vocab'] != vocab
        or meta['weights'] != digest(folder / 'best.npz')
        or meta['space'] != digest(folder / 'space.json')
        or meta['protocol'] != digest(folder / 'protocol.json')
    ):
        raise ValueError('Incompatible joint checkpoint')
    space = Space.load(folder, vocab)
    model = JointBelief(space, traits).build_for_inference()
    with np.load(folder / 'best.npz') as weights:
        model.set_weights([weights[f'arr_{i}'] for i in range(len(weights.files))])
    return space, model, meta
