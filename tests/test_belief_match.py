"""Closed match inference uses one legal registration for both games."""

import itertools
import tempfile
import unittest
from collections import Counter
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import tensorflow as tf

from patchwork_automaton.belief.deck_match import FirstGame, SwapNet
from patchwork_automaton.belief.deck_match_train import paired_games
from patchwork_automaton.belief.deck_network import DeckNet
from patchwork_automaton.belief.deck_partition import MatchModel, posterior, partition
from patchwork_automaton.belief.deck_sampling import DeckGenerator
from patchwork_automaton.belief.network import Belief
from patchwork_automaton.belief.retrieval import Catalog, softmax
from patchwork_automaton.belief.sampler import (
    BeliefSampler,
    HiddenObject,
    Position,
    UnsupportedPosition,
)
from patchwork_automaton.belief.schema import E, FACE, MAX_UNIQUE


class PartitionTests(unittest.TestCase):
    def test_conditioned_probability_and_draws_match_exhaustive_enumeration(self):
        total = np.array([[2, 3, 1]])
        known = np.array([[1, 2, 0]])
        left = np.array([2])
        rng = np.random.default_rng(14)
        logits = rng.normal(size=(1, 3, 16))
        log, table, weights = posterior(logits, total, known, left)
        prob = [softmax(row[: n + 1]) for row, n in zip(logits[0], total[0])]
        possible, mass, evidence = [], 0, []
        for a, b, c in itertools.product(range(3), range(4), range(2)):
            if a + b + c != 2:
                continue
            value = prob[0][a] * prob[1][b] * prob[2][c]
            mass += value
            if a <= 1 and b <= 1:
                possible.append([a, b, c])
                evidence.append(value * (2 - a) * (3 if b == 0 else 1))
        self.assertAlmostEqual(float(np.exp(log[0])), sum(evidence) / mass)
        sample = partition(table, weights, np.zeros(30000, int), np.full(30000, 2), rng)
        freq = [(sample == combo).all(1).mean() for combo in possible]
        np.testing.assert_allclose(freq, np.array(evidence) / sum(evidence), atol=0.011)
        self.assertAlmostEqual(sum(freq), 1)

    def test_observed_copies_can_never_leave_main(self):
        for n in (0, 1, 15):
            total = np.array([[1, 15, 0]])
            _, table, weights = posterior(
                np.zeros((1, 3, 16)), total, np.array([[1, 0, 0]]), np.array([n])
            )
            draws = partition(
                table, weights, np.zeros(24, int), np.full(24, n), np.random.default_rng(6)
            )
            np.testing.assert_array_equal(draws, np.tile([0, n, 0], (24, 1)))
        with self.assertRaises(ValueError):
            posterior(np.zeros((1, 3, 16)), total, total, np.array([1]))

    def test_no_cross_seat_pairs(self):
        c = SimpleNamespace(
            games=np.array([[4, 15, 0, 1], [8, 15, 0, 2], [4, 15, 0, 2], [10, 16, 0, 3]]),
            splits=[np.arange(4)],
        )
        np.testing.assert_array_equal(paired_games(c, 0), [[0, 2]])

    def test_public_ownership_and_bounces(self):
        board = np.array(
            [
                [4, 8, 0, 0, 0],
                [4, 3, 0, 0, 0],
                [7, 7, 0, 0, 0],
                [3, 9, 0, 0, 0],
                [2, 1, 0, 0, 0],
                [5, 2, 0, 0, 0],
            ]
        )
        events = np.zeros((2, E), np.int32)
        events[:, 5] = 3
        events[:, 7] = 54
        # Private facts are deliberately different and must never be forwarded.
        a = Position(events, board, known_hand=(19,))
        b = replace(a, known_hand=(12,), known_library=((10, 8),))
        self.assertEqual(FirstGame.from_positions([a, b]), FirstGame(60, (4, 4), (5, 7)))
        with self.assertRaises(ValueError):
            FirstGame.from_positions([])


class MatchTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        tf.keras.utils.set_random_seed(42)
        n = 24
        cls.traits = np.zeros((n, 12), np.float32)
        support = np.ones((2, n), bool)
        support[:, :4] = False
        cap = np.array([0] * 4 + [4] * (n - 4))
        net = DeckNet(cls.traits, cap, support, 0).initialize()
        gen = DeckGenerator(net)
        cls.gen = gen
        pool = np.array(
            [[[4, 2, 0], [5, 2, 1], [6, 1, 0], [7, 2, 0], [8, 1, 0], [9, 2, 0], [10, 0, 1]]],
            np.int32,
        )
        cls.past = FirstGame(10, (4, 5, 9), (14,))
        cls.net = SwapNet(cls.traits).build_for_use()
        cls.model = MatchModel(cls.net, pool, np.array([1]), gen)
        encoder = Belief(cls.traits)
        encoder.build_for_inference()
        ref = np.zeros((1, MAX_UNIQUE, 2), np.int16)
        ref[0, :6] = pool[0, :6, :2]
        cls.belief = BeliefSampler(
            encoder,
            Catalog(ref, np.array([1]), n),
            [str(i) for i in range(n)],
            gen,
            match_model=cls.model,
        )
        events = np.zeros((2, E), np.int32)
        events[:, 1] = [3, 11]
        events[:, 5:9] = [2, 4, 6, 1]
        board = np.array([[10, 1, 0, 0, 0], [2, 1, 0, 0, 0]], np.int32)
        cls.pos = Position(
            events,
            board,
            (HiddenObject('face', FACE, 0, allowed=frozenset({5})),),
            known_hand=(4,),
            known_library=((1, 7),),
        )

    def test_match_world_conserves_registration_and_current_facts(self):
        def start():
            return np.random.default_rng(78)

        worlds = self.belief.sample(self.pos, 32, start(), first_game=self.past)
        decks = self.belief.sample_decks(self.pos, 32, start(), first_game=self.past)
        self.assertEqual([w.deck for w in worlds], decks)
        self.assertIn(
            self.belief.predict_deck(self.pos, start(), draws=32, first_game=self.past), decks
        )
        for w in worlds:
            self.assertEqual(w.library[1], 7)
            self.assertEqual(w.objects['face'], 5)
            self.assertIn(4, w.hand)
            self.assertIsNone(w.list_id)
            current = Counter(dict(w.deck.main))
            self.assertEqual(current, Counter([10, *w.hand, *w.library, 5]))
            self.assertEqual(
                current + Counter(dict(w.deck.sideboard)),
                Counter({4: 2, 5: 3, 6: 1, 7: 2, 8: 1, 9: 2, 10: 1}),
            )

    def test_no_compatible_registration_retains_evidence(self):
        # Different earlier main size and never catalogued earlier card.
        past = FirstGame(11, (16, 16, 16, 17), ())
        worlds = self.belief.sample(self.pos, 16, np.random.default_rng(3), first_game=past)
        for w in worlds:
            total = Counter(dict(w.deck.main)) + Counter(dict(w.deck.sideboard))
            self.assertFalse(Counter(past.opponent) - total)
            self.assertTrue(11 <= sum(total.values()) <= 25)
            self.assertEqual(w.objects['face'], 5)
            self.assertEqual(w.library[1], 7)
        with self.assertRaises(UnsupportedPosition):
            self.belief.sample(
                self.pos, 2, np.random.default_rng(3), first_game=FirstGame(40, (), ())
            )

    def test_fixed_length_side_and_checkpoint_validation(self):
        rows = self.gen.fill_side(
            np.zeros((3, 192)),
            np.zeros((3, 24), np.int32),
            np.array([0, 8, 15]),
            np.random.default_rng(72),
        )
        np.testing.assert_array_equal(rows.sum(1), [0, 8, 15])
        with tempfile.TemporaryDirectory() as d:
            path = Path(d) / 'test.npz'
            self.net.export(path, 'test', 1)
            restored = SwapNet.load(path, self.traits, 'test')
            for x, y in zip(restored.get_weights(), self.net.get_weights(), strict=True):
                np.testing.assert_array_equal(x, y)
            with self.assertRaises(ValueError):
                SwapNet.load(path, self.traits, 'other')
