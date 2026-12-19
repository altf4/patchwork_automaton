"""Public deck ranking and action inference with synthetic cards."""

import unittest
from types import SimpleNamespace

import numpy as np
import tensorflow as tf
from patchwork_automaton.belief.hands import Draw
from patchwork_automaton.belief.network import Belief, norm
from patchwork_automaton.belief.retrieval import Catalog
from patchwork_automaton.belief.schema import S, E, MAX_SLOTS, MAX_UNIQUE
from patchwork_automaton.belief.studies.core import ROLE_NAMES
from patchwork_automaton.belief.studies.forecast import Generator
from patchwork_automaton.belief.studies.opponent import Behavior
from patchwork_automaton.belief.studies.particle import previous, resample, systematic
from patchwork_automaton.belief.studies.rank import ClosedRank, Shared
from patchwork_automaton.belief.studies.ranked_hands import RankedHands
from patchwork_automaton.belief.sampler import BeliefSampler, Position, UnsupportedPosition
from patchwork_automaton.belief.studies.transitions import (
    difference,
    observable_links,
    chains,
    ACT,
    DRAW,
    STOP,
)


def small():
    traits = np.random.default_rng(7).normal(size=(12, 12)).astype(np.float32)
    net = Belief(traits)
    net.build_for_inference()
    decks = np.zeros((2, MAX_UNIQUE, 2), np.int16)
    decks[0, :3] = [[4, 1], [5, 2], [6, 2]]
    decks[1, :3] = [[4, 1], [5, 2], [7, 2]]
    cat = Catalog(decks, np.array([2, 3]), 12)
    return SimpleNamespace(
        model=net,
        cards=net.cards(),
        catalog=cat,
        c=SimpleNamespace(traits=traits),
        role=np.zeros((12, len(ROLE_NAMES)), np.float32),
        cost=np.arange(12, dtype=np.int32) % 4,
        kind=np.ones(12, np.int32),
    )


class Inference(unittest.TestCase):
    def test_portable_catalogue_modes(self):
        d = small()
        sampler = RankedHands(
            BeliefSampler(d.model, d.catalog, list(map(str, range(12)))), ClosedRank(), 0.5
        )
        ev = np.zeros((2, E), np.int32)
        ev[-1, 1] = 3
        ev[-1, 5] = 2
        ev[-1, 7] = 2
        board = np.array([[4, 1, 0, 0, 0]], np.int32)
        position = Position(ev, board)
        for mode in ('history', 'rank', 'rank_only', 'exposure', 'scaled'):

            def infer():
                return sampler.infer(position, 12, np.random.default_rng(1), mode=mode)

            first, worlds = infer()
            self.assertEqual(worlds, infer()[1])
            self.assertAlmostEqual(float(first.sum()), 1.0, places=6)
            self.assertEqual(first[4], 0.0)
            for world in worlds:
                self.assertEqual(len(world.hand), 2)
                self.assertEqual(len(world.library), 2)
                multiset = np.bincount([4, *world.hand, *world.library], minlength=12)
                np.testing.assert_array_equal(multiset, d.catalog.copies[:, world.list_id])
        restricted = Position(ev, board, known_hand=(5,))
        with self.assertRaises(UnsupportedPosition):
            sampler.infer(restricted, 2, np.random.default_rng(1), mode='rank')

    def test_missing_or_invalid_calibration(self):
        d = small()
        base = BeliefSampler(d.model, d.catalog, list(map(str, range(12))))
        with self.assertRaises(ValueError):
            RankedHands(base, ClosedRank(), -0.1)
        sampler = RankedHands(base, ClosedRank())
        with self.assertRaisesRegex(ValueError, 'validation selection'):
            sampler.infer(None, 4, np.random.default_rng(42), mode='scaled')

    def test_original_draws_and_inventories(self):
        d = small()
        tab = Shared(d)
        n = 3
        z = tf.zeros([n, 192])
        idx = tf.constant([[0, 1]] * n)
        priors = tf.zeros([n, 2])
        counts = d.catalog.decks[:, :, 1].astype(np.float32)
        pool = tf.constant(np.tile(counts[None], (n, 1, 1)))
        valid = tf.constant([[True, False], [True, True], [False, True]])
        sizes = tf.constant([1, 2, 5])
        u = np.random.default_rng(4).random((n, 32, 6))
        q = norm(d.model.list_query(z))
        original = Draw(d.model)
        ref = original.generate(z, q, tab.keys, tab.ids, idx, priors, priors, pool, valid, sizes, u)
        x = dict(
            z=z, index=idx, pool=pool, state=tf.zeros([n, S]), valid=valid, prior=priors, log=priors
        )
        a = tab.forward(x)
        score, _ = ClosedRank()((x, a))
        self.assertTrue(np.all(tf.nn.softmax(score).numpy()[~valid.numpy()] == 0.0))
        engine = Generator(tab, d.cards)
        for i in range(2):
            w = tf.nn.softmax(tf.where(valid, priors if i else a['old'], -1e8))
            hand, deck = engine.draw(
                z, idx, pool, w, tf.zeros_like(pool), sizes, u, tf.constant(bool(i))
            )
            np.testing.assert_array_equal(hand, ref[i])
            for row, which in zip(hand.numpy()[-1], deck.numpy()[-1]):
                np.testing.assert_array_equal(
                    np.bincount(row, minlength=12), d.catalog.copies[:, which]
                )


class Filter(unittest.TestCase):
    def test_no_missed_multiplicities(self):
        ok, spent = difference(
            np.array([[4, 5, 0, 0], [5, 6, 6, 0], [4, 4, 0, 0]]),
            np.array([[4, 4, 5, 8], [5, 6, 7, 8], [4, 4, 4, 4]]),
        )
        np.testing.assert_array_equal(ok, [True, False, True])
        np.testing.assert_array_equal(spent[:, :2], [[4, 8], [0, 0], [4, 4]])

    def test_stop_on_mixed_paths_or_gap(self):
        event = np.zeros((7, E), np.int32)
        event[:, 0] = [1, 1, 2, 2, 3, 3, 4]
        event[:, 1] = [3, 11, 3, 11, 3, 11, 3]
        event[:, 5] = [3, 2, 3, 3, 3, 3, 3]
        event[:, 7] = [57, 57, 56, 56, 55, 55, 57]
        exposed = np.array([[0, 0], [4, 0], [4, 0], [4, 0], [4, 5], [4, 5], [0, 0]])
        modes, spent = observable_links(
            event, np.arange(7), np.array([0, 0, 0, 0, 0, 0, 1]), exposed, np.array([60] * 7)
        )
        np.testing.assert_array_equal(modes, [STOP, ACT, DRAW, ACT, STOP, ACT, STOP])
        np.testing.assert_array_equal(spent[:, 0], [0, 4, 0, 0, 0, 0, 0])
        np.testing.assert_array_equal(
            chains(np.array([3, 5, 6]), modes, 4), [[0, 1, 2, 3], [0, 0, 0, 5], [0, 0, 0, 0]]
        )

    def test_inversion_conserves_card_counts(self):
        now = np.array([[[4, 4, 0, 0], [6, 5, 0, 0]], [[4, 4, 5, 0], [6, 7, 8, 0]]])
        spent = np.array([[4, 5, 0, 0], [0, 0, 0, 0]])
        old, mask = previous(
            now,
            np.array([ACT, DRAW]),
            spent,
            np.array([4, 1]),
            np.array([2, 3]),
            np.random.default_rng(42),
        )
        np.testing.assert_array_equal(old[0], [[4, 4, 4, 5], [6, 5, 4, 5]])
        np.testing.assert_array_equal(mask[0], [False, False, True, True])
        self.assertTrue(np.isin(old[1, 1, 0], [6, 7, 8]))
        self.assertEqual(np.count_nonzero(old[1]), 2)

    def test_uniform_filter_and_concentrated_filter(self):
        w = np.array([[0.0, 1.0, 0.0, 0.0], [0.25, 0.25, 0.25, 0.25]])
        np.testing.assert_array_equal(
            systematic(w, np.array([0.0, 0.99])), [[1, 1, 1, 1], [0, 1, 2, 3]]
        )
        log = np.array([[[-99.0, 0.0, -99.0, -99.0]] * 3] * 2)
        a = np.array([[True, False, True], [False, False, False]])
        u = np.full((2, 3), 0.5)
        identity = np.tile(np.arange(4), (2, 1))
        np.testing.assert_array_equal(resample(log, a, 0.0, u)[0], identity)
        ix, stats = resample(log, a, 1.0, u)
        np.testing.assert_array_equal(ix, [[1] * 4, [0, 1, 2, 3]])
        np.testing.assert_array_equal(stats['intermediate'], [1, 0])
        np.testing.assert_array_equal(stats['ancestry'], [1, 4])

    def test_behavior_is_equivariant_to_card_order(self):
        net = Behavior(small())
        hand = np.zeros((1, MAX_SLOTS), np.int32)
        hand[0, :4] = [4, 6, 4, 5]
        x = dict(hand=tf.constant(hand), state=tf.zeros([1, S], tf.int32), z=tf.zeros([1, 192]))
        logits = net(x).numpy()
        np.testing.assert_allclose(logits[0, 0], logits[0, 2], atol=1e-6)
        x['hand'] = tf.constant(hand[:, ::-1])
        np.testing.assert_allclose(net(x).numpy()[:, ::-1], logits, atol=1e-6)


if __name__ == '__main__':
    unittest.main()
