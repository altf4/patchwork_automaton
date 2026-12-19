"""Invariants for observed facts, closed-list generation and distribution scores."""

import tempfile
import unittest
from collections import Counter
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import tensorflow as tf

from patchwork_automaton.belief.deck_data import inventories
from patchwork_automaton.belief.deck_metrics import measure, similarity
from patchwork_automaton.belief.deck_network import DeckNet, load_deck_net, section_limits
from patchwork_automaton.belief.deck_posterior import factors, public_bins
from patchwork_automaton.belief.deck_sampling import DeckGenerator, DeckList, _draw, representative
from patchwork_automaton.belief.deck_train import random_prefix
from patchwork_automaton.belief.network import Belief
from patchwork_automaton.belief.retrieval import Catalog
from patchwork_automaton.belief.sampler import (
    BeliefSampler,
    HiddenObject,
    Position,
    UnsupportedPosition,
)
from patchwork_automaton.belief.schema import E, FACE, MAX_UNIQUE


def position():
    events = np.zeros((2, E), np.int32)
    events[:, :3] = [[1, 3, 1], [1, 11, 1]]
    events[:, 5:9] = [3, 2, 5, 4]
    board = np.array([[4, 1, 0, 0, 0], [2, 1, 0, 2, 2], [5, 2, 0, 0, 0], [3, 9, 0, 0, 0]], np.int32)
    return Position(
        events,
        board,
        (HiddenObject('face', FACE, 0, allowed=frozenset({6})),),
        known_hand=(5, 5),
        known_library=((0, 7), (4, 8)),
    )


class DeckTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        tf.keras.utils.set_random_seed(42)
        n = 24
        cls.names = [str(i) for i in range(n)]
        cls.traits = np.zeros((n, 10), np.float32)
        cls.traits[7:9, 0] = 1.0
        cls.encoder = Belief(cls.traits)
        cls.encoder.build_for_inference()
        support = np.ones((2, n), bool)
        support[:, :4] = False
        cap = np.array([0] * 4 + [4] * (n - 4))
        cls.net = DeckNet(cls.traits, cap, support, 0).initialize()
        cls.gen = DeckGenerator(cls.net)
        pool = np.zeros((1, MAX_UNIQUE, 2), np.int16)
        pool[0, :5] = [[4, 2], [5, 2], [6, 2], [7, 2], [8, 2]]
        cls.cat = Catalog(pool, np.array([1]), n)
        cls.direct = BeliefSampler(cls.encoder, cls.cat, cls.names, cls.gen)
        cls.mix = BeliefSampler(
            cls.encoder,
            cls.cat,
            cls.names,
            cls.gen,
            dict(fractions=[0] * 5, coefficients=[[1.0, 0.0, 0.0]] * 5),
        )

    def test_generated_worlds_keep_every_known_copy(self):
        p = position()

        def rng():
            return np.random.default_rng(712)

        worlds = self.direct.sample(p, 24, rng())
        self.assertEqual(worlds, self.direct.sample(p, 24, rng()))
        self.assertEqual([w.deck for w in worlds], self.direct.sample_decks(p, 24, rng()))
        self.assertGreater(len({w.deck.main for w in worlds}), 1)
        for w in worlds:
            self.assertIsNone(w.list_id)
            self.assertEqual(w.objects['face'], 6)
            self.assertGreaterEqual(w.hand.count(5), 2)
            self.assertEqual((w.library[0], w.library[-1]), (7, 8))
            deck = Counter(dict(w.deck.main))
            self.assertEqual(deck, Counter([4, *w.hand, *w.library, *w.objects.values()]))
            extra = Counter(dict(w.deck.sideboard))
            self.assertLessEqual(sum(extra.values()), 15)
            self.assertTrue(all(i >= 4 and 0 < n <= 4 for i, n in (deck + extra).items()))

    def test_fallback_for_unseen_combinations(self):
        p = position()
        seen = self.mix.sample(p, 4, np.random.default_rng(5))
        self.assertTrue(all(w.list_id == 0 and w.deck.sideboard is not None for w in seen))
        new = replace(p, known_hand=(10, 10), known_library=((0, 11), (4, 12)))
        for w in self.mix.sample(new, 6, np.random.default_rng(5)):
            self.assertIsNone(w.list_id)
            self.assertGreaterEqual(dict(w.deck.main)[10], 2)
            self.assertEqual(w.library[0], 11)
            self.assertEqual(w.objects['face'], 6)
        with self.assertRaises(UnsupportedPosition):
            self.mix.sample(
                replace(new, known_hand=(4, 4, 4), known_library=((0, 4),)),
                2,
                np.random.default_rng(16),
            )

    def test_arbitrary_size_and_complete_evidence(self):
        z = np.zeros((2, 192), np.float32)
        visible = np.zeros((2, len(self.names)), np.int32)
        visible[0, 4:10] = 3
        main = self.gen.main(z, visible, np.array([18, 63]), np.random.default_rng(5))
        np.testing.assert_array_equal(main.sum(1), [18, 63])
        np.testing.assert_array_equal(main[0], visible[0])
        with self.assertRaises(ValueError):
            self.gen.main(z, visible, np.array([17, 10]), np.random.default_rng(5))

    def test_projection_needs_no_answers(self):
        p = position()
        # No deck, hand, sideboard or hidden-slot arrays exist on this object.
        c = SimpleNamespace(
            events=p.events,
            objects=p.board,
            points=np.array([[1, 3, 4, 4, 0]]),
            games_for_frame=np.array([0]),
            eoffset=np.array([0]),
            ooffset=np.array([0]),
            owners=np.array(
                [False, True, False, True, False, True, False, False, True, False, False]
            ),
        )
        size, public = inventories(c, np.array([0]))
        self.assertEqual(size[0], 10)
        self.assertEqual(public[0, public[0] > 0].tolist(), [4])

    def test_checkpoint_binding_and_count_caps(self):
        def rng():
            return np.random.default_rng(72)

        with tempfile.TemporaryDirectory() as d:
            path = Path(d) / 'ck.npz'
            self.net.save_checkpoint(path, 'v', 'h', 2)
            other = DeckGenerator(load_deck_net(path, self.traits, 'v', 'h'))
            self.assertEqual(
                other.sample(np.zeros(192), [4, 5], 20, 6, rng()),
                self.gen.sample(np.zeros(192), [4, 5], 20, 6, rng()),
            )
            for v, h in [('wrong', 'h'), ('v', 'wrong')]:
                with self.assertRaises(ValueError):
                    load_deck_net(path, self.traits, v, h)
        cap, support = section_limits(
            self.cat.decks, np.array([[4, 4, 4, 9, 0]]), np.array([True]), self.traits, 0
        )
        self.assertEqual(cap[4], 5)
        self.assertEqual(cap[8], 64)
        self.assertFalse(support[0, 9])
        self.assertTrue(support[1, 9])
        self.assertFalse(support[:, :4].any())

    def test_training_prefix_never_contains_target_group(self):
        ids = tf.constant([[8, 9, 7, 0], [6, 7, 0, 0]])
        qty = tf.constant([[2, 1, 4, 0], [1, 0, 0, 0]])
        cards, taken, choice, amount = random_prefix(
            ids, qty, tf.fill([2, 4], 0.5), tf.constant([0.999, 0.9])
        )
        np.testing.assert_array_equal(choice, [9, 6])
        np.testing.assert_array_equal(amount, [1, 1])
        self.assertFalse(tf.reduce_any((cards == choice[:, None]) & (taken > 0)))
        np.testing.assert_array_equal(tf.reduce_sum(taken, axis=1), [6, 0])

    def test_representative_is_a_real_draw(self):
        a = DeckList(((4, 1), (5, 2)), ((7, 1),))
        b = DeckList(((4, 2), (5, 1)), ((7, 1),))
        c = DeckList(((4, 3),), ())
        self.assertEqual(representative([a, b, c]), b)
        self.assertEqual(b.named(self.names), dict(main={'4': 2, '5': 1}, sideboard={'7': 1}))

    def test_copy_score_and_no_credit_for_visible(self):
        draws = np.array([[[2, 2, 0], [2, 2, 0], [3, 0, 1]]], np.int16)
        truth = np.array([[2, 1, 1]], np.int16)
        known = np.array([[1, 0, 0]], np.int16)
        empty = np.zeros_like(truth)
        stats = measure(
            truth, empty, known, draws, np.zeros_like(draws), np.array([True, False, False])
        )
        self.assertAlmostEqual(stats['unknown_overlap'][0], 2 / 3)
        self.assertAlmostEqual(stats['full_overlap'][0], 3 / 4)

        def shared(i, j):
            return np.minimum(draws[0, i], draws[0, j]).sum()

        expected = [np.mean([shared(i, j) for j in range(3) if i != j]) for i in range(3)]
        np.testing.assert_allclose(similarity(draws)[0], expected)
        self.assertAlmostEqual(stats['count_score'][0], (4 - 6 + np.mean(expected)) / 3)

    def test_categorical_draw_skips_masked_plateaus(self):
        # Many disallowed identities separate the legal candidates.
        logits = np.full(5088, -1.0e9, np.float32)
        logits[[423, 1801, 4901]] = np.log([0.25, 0.5, 0.25])
        u = tf.constant([0.0, 0.2, 0.3, 0.7, 0.8, 1.0 - 2.0**-24])
        sampled = _draw(tf.constant(np.tile(logits, (len(u), 1))), u).numpy()
        np.testing.assert_array_equal(sampled, [423, 423, 1801, 1801, 4901, 4901])

    def test_candidate_terms_do_not_use_answers(self):
        self.assertEqual(public_bins([0, 1, 2, 3, 5, 6, 9, 10]).tolist(), [0, 1, 1, 2, 2, 3, 3, 4])
        f = factors(
            self.cat.decks,
            np.zeros(len(self.names)),
            np.zeros(1),
            np.zeros(1),
            np.ones(1),
            np.ones(len(self.names)) / len(self.names),
        )
        np.testing.assert_array_equal(f, np.zeros((1, 3)))
