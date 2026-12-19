"""Synthetic public-only checks for the optional weighted rollout interface."""

import unittest

import numpy as np
import tensorflow as tf

from patchwork_automaton.belief.network import Belief
from patchwork_automaton.belief.retrieval import Catalog
from patchwork_automaton.belief.sampler import (
    Assignment,
    BeliefSampler,
    Position,
    UnsupportedPosition,
)
from patchwork_automaton.belief.schema import E, MAX_UNIQUE
from patchwork_automaton.belief.studies.rank import ClosedRank
from patchwork_automaton.belief.studies.ranked_hands import RankedHands
from patchwork_automaton.belief.studies.weighted_hands import Ensemble, WeightedHands, public_chain


def spending_model(x):
    # Five is spent quickly, all other copies are comparatively unlikely to leave.
    return tf.where(x['hand'] == 5, 2.0, -1.0)


def example_positions():
    events = np.zeros((3, E), np.int32)
    events[:, 0] = [1, 1, 2]
    events[:, 1] = [3, 11, 3]
    events[:, 5] = [3, 2, 3]
    events[:, 7] = [2, 2, 1]
    events[:, 3:5] = 20
    empty = np.zeros((0, 5), np.int32)
    board = np.array([[4, 1, 0, 0, 0]], np.int32)
    return (Position(events[:1], empty), Position(events[:2], board), Position(events, board))


class Weights(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        tf.keras.utils.set_random_seed(42)
        traits = np.zeros((9, 8), np.float32)
        model = Belief(traits)
        model.build_for_inference()
        decks = np.zeros((2, MAX_UNIQUE, 2), np.int16)
        decks[0, :3] = [[4, 1], [5, 2], [6, 2]]
        decks[1, :3] = [[4, 1], [5, 2], [7, 2]]
        base = BeliefSampler(
            model, Catalog(decks, np.array([5, 2]), len(traits)), list(map(str, range(9)))
        )
        cls.ranked = RankedHands(base, ClosedRank(), 0.5)
        cls.weighted = WeightedHands(cls.ranked, spending_model, 0.25)

    def test_weights_match_exact_spends(self):
        start, end, _ = example_positions()
        ranked = self.ranked.infer(end, 64, np.random.default_rng(51), mode='scaled')[1]
        sample = self.weighted.infer(end, 64, np.random.default_rng(51), earlier=[start])
        self.assertEqual(tuple(ranked), sample.worlds)
        self.assertEqual(sample.updates, 1)
        self.assertEqual(sample.draws, 0)
        fives = np.asarray([w.hand.count(5) for w in sample.worlds])
        self.assertGreater(len(np.unique(fives)), 1)
        # The likelihood for the known spent copy is the same in every world.
        ll = -fives * np.logaddexp(0, 2) - (2 - fives) * np.logaddexp(0, -1)
        raw = np.exp(0.25 * ll)
        np.testing.assert_allclose(sample.weights, raw / raw.sum(), atol=1e-8)
        self.assertLess(sample.effective_size, len(sample.worlds))
        self.assertLess(sample.expectation(fives), fives.mean())

    def test_memory_prefixes_and_exchangeable_draw(self):
        start, end, current = example_positions()
        memory = self.weighted.memory()
        memory.update(end.events)
        a = self.weighted.infer(
            current, 17, np.random.default_rng(23), earlier=[start, end], memory=memory
        )
        b = self.weighted.infer(current, 17, np.random.default_rng(23), earlier=[start, end])
        self.assertEqual(a.worlds, b.worlds)
        self.assertEqual((a.updates, a.draws), (1, 1))
        np.testing.assert_allclose(a.weights, b.weights, atol=1e-7)
        for w in a.worlds:
            self.assertEqual(len(w.hand), 3)
            self.assertEqual(len(w.library), 1)
            self.assertNotIn(4, w.library + w.hand)

    def test_missing_interval_breaks_chain(self):
        start, end, current = example_positions()
        for earlier in ([], [start], [end]):
            sample = self.weighted.infer(current, 17, np.random.default_rng(3), earlier=earlier)
            self.assertEqual(sample.updates, 0)
            self.assertAlmostEqual(sample.effective_size, 17)
            np.testing.assert_allclose(sample.weights, 1 / 17)

    def test_no_spend_is_public_evidence(self):
        start, end, _ = example_positions()
        obs = end.events.copy()
        obs[1, 5] = 3
        kept = Position(obs, start.board)
        sample = self.weighted.infer(kept, 51, np.random.default_rng(3), earlier=[start])
        self.assertEqual(sample.updates, 1)
        self.assertGreater(np.ptp(sample.weights), 0)

    def test_copy_threshold_and_world_alignment(self):
        a = Assignment(1, (5, 5), (), {})
        b = Assignment(2, (6, 5), (), {})
        sample = Ensemble((a, b), np.array([0.25, 0.75]), 1, 0)
        self.assertEqual(sample.probability_held([5]), 1.0)
        self.assertEqual(sample.probability_held([5], 2), 0.25)
        self.assertEqual(sample.probability_held([5, 6], 2), 1.0)
        self.assertEqual(sample.probability_held([5, 5], 2), 0.25)
        np.testing.assert_equal(sample.expectation([[1, 0], [0, 1]]), [0.25, 0.75])
        with self.assertRaises(ValueError):
            sample.expectation([0.1])
        with self.assertRaises(ValueError):
            sample.expectation([0.1, float('nan')])
        with self.assertRaises(ValueError):
            sample.weights[0] = 0
        with self.assertRaises(ValueError):
            sample.probability_held([1])
        for w in ([1.0], [-1, 2], [0.1, 0.1], [0, np.nan]):
            with self.assertRaises(ValueError):
                Ensemble((a, b), w, 0, 0)

    def test_private_or_inconsistent_prefix_rejected(self):
        start, end, current = example_positions()
        private = Position(start.events, start.board, known_hand=(4,))
        wrong = Position(start.events.copy(), start.board)
        wrong.events[0, 3] -= 1
        with self.assertRaises(ValueError):
            public_chain([], 9)
        for pos in ((end, start), (end, end), (wrong, current), (private, end)):
            with self.assertRaises(UnsupportedPosition):
                public_chain(pos, 9)
