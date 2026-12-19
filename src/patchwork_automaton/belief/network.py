"""Keras observer model. The public encoder never receives lists, answers or menu data."""

from pathlib import Path

import numpy as np
import tensorflow as tf

from .schema import FORMAT, HAND, SCALE, E, S, digest, read_json, save_json

L = tf.keras.layers
D = 64
MEMORY = 192
KEY = 96


def normalized(width):
    return tf.keras.Sequential([L.Dense(width, activation='silu'), L.LayerNormalization()])


def log_masked(counts):
    return tf.where(counts > 0, tf.math.log(tf.maximum(counts, 1.0)), -1.0e8)


def norm(x):
    return tf.math.l2_normalize(x, axis=-1, epsilon=1.0e-6)


class Belief(tf.keras.Model):
    """Gated recurrent public encoder, list retriever and shared conditional slot scorer."""

    def __init__(self, traits, recurrent=True):
        super().__init__(name='belief')
        self.recurrent = recurrent
        self.traits = tf.constant(traits, dtype=tf.float32)
        self.scale = tf.constant(SCALE, tf.float32)
        self.identity = self.add_weight(
            name='card_id',
            shape=(len(traits), 32),
            initializer=tf.keras.initializers.RandomNormal(stddev=0.05),
        )
        self.project = L.Dense(32, activation='silu')
        self.node = L.Dense(64, activation='silu')
        self.node_out = L.Dense(64)
        self.board = normalized(128)
        if recurrent:
            self.event_card = L.Dense(16, use_bias=False)
            self.event = normalized(128)
            self.gru1 = L.GRU(MEMORY, return_sequences=True, return_state=True)
            self.gru2 = L.GRU(MEMORY, return_sequences=True, return_state=True)
        self.join = normalized(192)
        self.drop = L.Dropout(0.1)
        self.list_node = L.Dense(64, activation='silu')
        self.list_key = tf.keras.Sequential([L.Dense(128, activation='silu'), L.Dense(KEY)])
        self.list_query = L.Dense(KEY)
        self.card_key = tf.keras.Sequential(
            [L.Dense(96, activation='silu'), L.Dense(D), L.LayerNormalization()]
        )
        self.condition = L.Dense(128)
        self.slot = L.Dense(128, use_bias=False)
        self.decode = L.Dense(D)
        self.base_bias = L.Dense(1)

    def cards(self):
        c = tf.concat([self.identity, self.project(self.traits)], axis=-1)
        return tf.concat([tf.zeros_like(c[:1]), c[1:]], axis=0)

    def advance(self, cards, events, initial=None, training=False):
        """One causal step or a batch of full, right-padded sequences."""
        if not self.recurrent:
            return None, None
        v = tf.cast(events[:, :, :S], tf.float32) / self.scale
        c = tf.gather(self.event_card(cards), events[:, :, S:])
        x = tf.concat([v, tf.reshape(c, [tf.shape(v)[0], tf.shape(v)[1], (E - S) * 16])], axis=-1)
        e = self.event(x, training=training)
        h1, s1 = self.gru1(
            e, initial_state=None if initial is None else initial[0], training=training
        )
        h2, s2 = self.gru2(
            h1, initial_state=None if initial is None else initial[1], training=training
        )
        return h2, (s1, s2)

    def position(self, cards, state, objects, owner, history, training=False):
        # Keep the v1 shape and weights. Stack cards combine the unused bit
        # zero with the seat bit. All original rows remain bit-identical.
        kinds = objects[:, 1]
        role = tf.one_hot(tf.where(kinds > 10, kinds - 10, kinds), 11)
        role += tf.one_hot(tf.where(kinds > 10, 0, -1), 11)
        numbers = tf.cast(objects[:, 2:], tf.float32) / tf.constant([1.0, 5.0, 5.0])
        ids = tf.gather(cards, objects[:, 0])
        # Explicit role-card interaction keeps the same card on the other side distinct.
        nodes = self.node_out(self.node(tf.concat([ids, role, numbers], axis=-1)))
        pooled = tf.math.unsorted_segment_sum(nodes, owner, tf.shape(state)[0])
        direct = tf.cast(state, tf.float32) / self.scale
        pooled = self.board(tf.concat([direct, pooled / 4.0], axis=-1), training=training)
        items = [pooled, direct]
        if self.recurrent:
            items.append(history)
        context = self.join(tf.concat(items, axis=-1), training=training)
        return self.drop(context, training=training)

    def list_embeddings(self, cards, ids, counts):
        vectors = tf.gather(self.list_node(cards), ids)
        summary = tf.reduce_sum(vectors * counts[:, :, None], axis=1)
        return norm(self.list_key(summary / 10.0))

    def call(self, x, training=False):
        c = self.cards()
        hist, _ = self.advance(c, x['events'], training=training)
        now = tf.gather_nd(x['events'], x['at'])[:, :S]
        h = tf.gather_nd(hist, x['at']) if self.recurrent else None
        z = self.position(c, now, x['objects'], x['owner'], h, training=training)
        root = norm(self.list_query(z))
        lists = self.list_embeddings(c, x['deck'], x['count'])
        return c, z, root, lists, hist if self.recurrent else tf.zeros([1, 1, 1])

    def features(self, c, z, lists, ids):
        """Prepare one public decision per row with a supplied or proposed list."""
        return (
            self.condition(tf.concat([z, lists], axis=-1)),
            tf.gather(self.card_key(c), ids),
            tf.gather(tf.squeeze(self.base_bias(c), -1), ids),
        )

    def adjustments(self, features, kind, earlier, number, origin):
        # Shape [decisions, locations, distinct cards]. No label in a location's
        # own representation. Prefix information covers previous sampled slots only.
        ctx, keys, bias = features
        args = [tf.one_hot(kind, 4), earlier, number]
        if self.recurrent:
            args.append(origin)
        x = ctx[:, None, :] + self.slot(tf.concat(args, axis=-1))
        q = self.decode(tf.nn.silu(x))
        return tf.matmul(q, keys, transpose_b=True) / 8.0 + bias[:, None, :]

    def first(self, features):
        """Scores before drawing ANY unknown card. Used for hand metrics."""
        n = tf.shape(features[0])[0]
        return self.adjustments(
            features,
            tf.ones([n, 1], tf.int32),
            tf.zeros([n, 1, D]),
            tf.zeros([n, 1, 1]),
            tf.zeros([n, 1, MEMORY]),
        )[:, 0, :]

    def conditional(self, c, features, ids, pool, slots, gi, hist, training):
        """Randomize an unordered hand each pass. Locations keep their event references."""
        m = tf.shape(slots)[1]
        valid = slots[:, :, 1] > 0
        if training:
            random = tf.random.uniform(tf.shape(valid))
            order = tf.argsort(tf.where(valid, random, 2.0), axis=1)
            slots = tf.gather(slots, order, batch_dims=1)
        position, zone, origin = tf.unstack(slots, num=3, axis=2)
        active = tf.cast(zone > 0, tf.float32)
        specific = tf.cast(zone > HAND, tf.float32)
        truth = tf.one_hot(position, tf.shape(ids)[1]) * active[:, :, None]
        seen = tf.cumsum(truth, axis=1, exclusive=True)
        available = pool[:, None, :] - seen
        previous = tf.matmul(seen, tf.gather(c, ids)) / 3.0
        amount = tf.broadcast_to(
            tf.cast(tf.range(m), tf.float32)[None, :, None] / 7.0, [tf.shape(gi)[0], m, 1]
        )
        if self.recurrent:
            ref = tf.stack([tf.broadcast_to(gi[:, None], tf.shape(origin)), origin], axis=-1)
            state = tf.gather_nd(hist, ref) * specific[:, :, None]
        else:
            state = None
        # Shared decoder for all hidden locations. Exposure to rare hidden
        # objects is upweighted only in this conditional objective.
        shift = self.adjustments(features, zone, previous, amount, state)
        ce = tf.nn.sparse_softmax_cross_entropy_with_logits(
            labels=position, logits=log_masked(available) + shift
        )
        loss = tf.reduce_sum(ce * active * (1.0 + 3.0 * specific), axis=1) / tf.maximum(
            1.0, tf.reduce_sum(active, 1)
        )
        return loss, truth, zone

    def objective(self, x, pool, slots, training):
        c, z, query, keys, hist = self(x, training=training)
        gi = x['at'][:, 0]
        ids = tf.gather(x['deck'], gi)
        features = self.features(c, z, tf.gather(keys, gi), ids)
        cond, truth, zone = self.conditional(c, features, ids, pool, slots, gi, hist, training)
        # First-card proper scoring rule over all copies of a randomized hand.
        logits = log_masked(pool) + self.first(features)
        hand = tf.reduce_sum(truth * tf.cast(zone == HAND, tf.float32)[:, :, None], axis=1)
        hand_label = hand / tf.maximum(1.0, tf.reduce_sum(hand, axis=1, keepdims=True))
        first = -tf.reduce_sum(hand_label * tf.nn.log_softmax(logits), axis=1)
        # In-batch density-ratio learning. Repeated lists give the correct
        # empirical prior and need not be distinguished within identical copies.
        retrieval = 20.0 * tf.matmul(query, keys, transpose_b=True)
        contrast = tf.nn.sparse_softmax_cross_entropy_with_logits(labels=gi, logits=retrieval)

        def per_game(y):
            return tf.reduce_mean(tf.math.unsorted_segment_mean(y, gi, tf.shape(keys)[0]))

        means = tf.stack([per_game(v) for v in (cond, first, contrast)])
        loss = means[0] + 0.65 * means[1] + 0.24 * means[2]
        return loss, means, logits, hand, query, z, hist

    def build_for_inference(self):
        x = {
            'events': tf.zeros((1, 1, E), tf.int32),
            'at': tf.zeros((1, 2), tf.int32),
            'objects': tf.zeros((0, 5), tf.int32),
            'owner': tf.zeros(0, tf.int32),
            'deck': tf.ones((1, 1), tf.int32),
            'count': tf.ones((1, 1), tf.float32),
        }
        c, z, _, keys, _ = self.call(x, training=False)
        self.first(self.features(c, z, keys, x['deck']))
        self.built = True

    def export(self, path, vocab_hash, epoch):
        path = Path(path)
        # Layers used outside call() have also been built at this point.
        tmp = path.with_suffix('.tmp')
        with tmp.open('wb') as f:
            np.savez(f, *[w.numpy() for w in self.weights])
        tmp.replace(path)
        save_json(
            path.with_suffix('.json'),
            dict(
                epoch=epoch,
                format=FORMAT,
                recurrent=self.recurrent,
                vocab_sha256=vocab_hash,
                sha256=digest(path),
                shapes=[list(w.shape) for w in self.weights],
            ),
        )


def load_model(path, traits, vocab_hash):
    path = Path(path)
    meta = read_json(path.with_suffix('.json'))
    if (
        meta['sha256'] != digest(path)
        or meta['vocab_sha256'] != vocab_hash
        or meta['format'] != FORMAT
    ):
        raise ValueError('Incompatible belief checkpoint')
    model = Belief(traits, meta['recurrent'])
    model.build_for_inference()
    with np.load(path) as data:
        model.set_weights([data['arr_' + str(i)] for i in range(len(data.files))])
    return model
