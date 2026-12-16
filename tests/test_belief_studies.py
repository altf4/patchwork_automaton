"""Behavioral and information-boundary checks for the six controlled trials."""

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
from patchwork_automaton.belief.studies.forward_filter import (
    advance,
    draw_uniform,
    assemble,
    schedule,
)
from patchwork_automaton.belief.studies.hand import hard_alternatives
from patchwork_automaton.belief.studies.joint import Joint
from patchwork_automaton.belief.studies.memory import live_slots, carry, numpy_window, BoundaryIndex
from patchwork_automaton.belief.studies.opponent import Behavior, targets, metrics
from patchwork_automaton.belief.studies.particle import previous, resample, systematic
from patchwork_automaton.belief.studies.proposals import training_folds
from patchwork_automaton.belief.studies.rank import ClosedRank, Shared, opposite_frequencies
from patchwork_automaton.belief.studies.known import swaps
from patchwork_automaton.belief.studies.ranked_hands import RankedHands
from patchwork_automaton.belief.studies.tactical_report import discrimination
from patchwork_automaton.belief.sampler import BeliefSampler, Position, UnsupportedPosition
from patchwork_automaton.belief.studies.scoring import empirical, analytical, paired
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


class Scores(unittest.TestCase):
    def test_duplicates_exchangeable_and_partial_credit(self):
        roles = np.zeros((10, 4), np.float32)
        roles[4, 0] = 1.0
        samples = np.array([[[4, 4], [4, 5]], [[5, 4], [4, 5]]])
        y = np.array([[4, 4, 0], [4, 5, 0]])
        a = empirical(samples, y, roles)
        np.testing.assert_allclose(a['matched'], [0.75, 1.0])
        np.testing.assert_allclose(a['exact'], [0.5, 1.0])
        np.testing.assert_allclose(a['count_score'], [0.25, 0.0])
        np.testing.assert_array_equal(a['burn_brier'], 0.0)
        b = empirical(samples[:, :, ::-1], y[:, ::-1], roles)
        for k, v in a.items():
            np.testing.assert_array_equal(v, b[k])
        with self.assertRaises(ValueError):
            empirical(samples, np.array([[4, 0], [4, 5]]), roles)

    def test_analytical_ignores_identity_repeats_for_hit_but_not_nll(self):
        p = np.array([[0.0, 0.0, 0.0, 0.0, 0.1, 0.3, 0.6]])
        bg = np.ones(7) / 7
        score = analytical(p, np.array([[5, 4, 5, 0]]), bg)
        self.assertAlmostEqual(score['hit'][0], 0.4)
        self.assertEqual(score['top'][0], 0.0)
        self.assertAlmostEqual(
            score['nll'][0], -(np.log(0.099 + 0.01 / 7) + 2 * np.log(0.297 + 0.01 / 7)) / 3
        )

    def test_whole_match_intervals(self):
        delta = np.array([1.0, 1.0, -1.0, -1.0])
        result = paired(delta, [10, 10, 20, 20])
        self.assertEqual(result['clusters'], 2)
        self.assertAlmostEqual(result['se'], 1.0)
        self.assertGreater(result['se'], paired(delta, np.arange(4))['se'])

    def test_no_equivalent_negative(self):
        shift = tf.constant([[12.0, -5.0]])
        positive = tf.constant([[1.0, 0.0]])
        same = tf.constant([[1, 1]])
        loss = hard_alternatives(shift, positive, tf.constant([[3.0, 0.0]]), same, same)
        self.assertEqual(float(loss[0]), 0.0)
        higher = hard_alternatives(-shift, positive, tf.ones_like(shift), same, same)
        self.assertGreater(float(higher[0]), 16.9)

    def test_accuracy_ties_and_swap_weights(self):
        self.assertAlmostEqual(
            discrimination(np.array([1.0, 0.5, 0.5, 0.1]), np.array([1.0, 0.0, 1.0, 0.0])), 0.875
        )
        self.assertIsNone(discrimination(np.ones(3), np.zeros(3)))
        valid, win, loss = swaps(
            np.array([[0.0, -1.0, 1.0, 0.0]]), np.array([0]), np.array([[0.0, 2.0, 1.0, 1.0]])
        )
        self.assertTrue(valid[0])
        self.assertEqual(win[0], 0.625)
        self.assertGreater(loss[0], 0.0)


class Inference(unittest.TestCase):
    def test_popularity_only_counts_the_other_fold(self):
        s = small()
        c = SimpleNamespace(decks_dense=s.catalog.decks[[0, 0, 1, 1, 1, 1]])
        freq = opposite_frequencies(c, s.catalog, np.array([0, 1, 0, 0, 0, -1]))
        np.testing.assert_array_equal(freq, [[1, 0], [1, 3]])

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

    def test_match_folds_never_use_another_game_from_the_query(self):
        games = np.array([[0, 3], [1, 3], [2, 6], [3, 9], [4, 6], [5, 14], [6, 19], [7, 20]])
        folds = training_folds(
            SimpleNamespace(games=games, splits=[np.arange(6), np.array([6]), np.array([7])])
        )
        self.assertEqual(folds[0], folds[1])
        self.assertEqual(folds[2], folds[4])
        self.assertEqual(set(folds[:6]), {0, 1})
        np.testing.assert_array_equal(folds[6:], [-1, -1])

    def test_recurrence_matches_explicit_updates(self):
        rng = np.random.default_rng(2)
        orig = rng.normal(size=(3, 11, 5))
        gate = rng.uniform(0.5, 0.99, size=orig.shape)
        update = rng.normal(size=orig.shape)
        out = carry(tf.constant(orig), tf.constant(update), tf.constant(gate))
        for i in range(11):
            x = orig[:, i]
            for j in range(i + 1, 11):
                x = gate[:, j] * x + (1 - gate[:, j]) * update[:, j]
            np.testing.assert_allclose(x, out[:, i], rtol=1e-9, atol=1e-9)

    def test_empty_hand_discards_older_slots(self):
        live, born, _ = live_slots(
            tf.constant([[7.0, 3.0, 2.0, 0.0, 1.0, 1.0, 3.0]]),
            tf.constant([[False, True, True, True, True, True, True]]),
        )
        np.testing.assert_array_equal(born, [[0, 3, 0, 0, 1, 0, 2]])
        np.testing.assert_array_equal(live, [[False, False, False, False, True, False, True]])

    def test_both_histories_are_causal_and_cannot_cross_games(self):
        ev = np.zeros((12, E), np.int32)
        ev[:, 0] = np.arange(12)
        ev[:, 5] = [3, 2, 1, 1, 1, 0, 3, 3, 2, 1, 2, 1]
        d = SimpleNamespace(
            c=SimpleNamespace(events=ev, eoffset=np.array([0, 6]), games_for_frame=np.array([1])),
            now=np.array([8]),
        )

        def windows():
            return [
                BoundaryIndex(d).batch(d, np.array([0])),
                numpy_window(ev, d.now, np.array([6])),
            ]

        original = windows()
        ev[9:] = 44
        ev[:6] = 42
        for a, b in zip(original, windows()):
            for key in ('events', 'valid'):
                np.testing.assert_array_equal(a[key], b[key])
            self.assertGreaterEqual(a['events'][:, :, 0].min(), 6)
            self.assertEqual(a['events'][:, :, 0].max(), 8)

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

    def test_joint_is_independent_of_future_public_events(self):
        d = small()
        m = Joint(d)
        event = np.zeros((3, E), np.int32)
        event[:, 5] = 2
        event[:, 0] = [2, 3, 4]
        window = numpy_window(event, np.array([1]), np.array([0]))
        public = dict(state=event[1:2, :S], attention=window, slots=window)
        x = dict(
            events=event[None],
            at=np.array([[0, 1]], np.int32),
            objects=np.zeros((0, 5), np.int32),
            owner=np.zeros(0, np.int32),
            deck=np.array([[4, 5, 6]], np.int32),
            count=np.array([[2.0, 1.0, 2.0]], np.float32),
        )

        def predict():
            return m(tf.nest.map_structure(tf.constant, (x, x['count'], public)))['logits'].numpy()

        predict()
        m.read.layers[-1].kernel.assign(tf.ones_like(m.read.layers[-1].kernel) * 0.05)
        answer = predict()
        event[-1] = 4
        np.testing.assert_allclose(predict(), answer, atol=1e-6)


class Filter(unittest.TestCase):
    def test_forward_filter_committed_reveals_and_new_draws(self):
        rng = np.random.default_rng(5)
        k = 8
        modes = np.array([[ACT, DRAW, ACT]], np.int8)
        spent = np.zeros((1, 3, MAX_SLOTS), np.int16)
        spent[0, 0, 0] = 4
        prior, born, revealed = schedule(np.array([[2, 1, 2, 2]]), modes, spent, k, rng)
        np.testing.assert_array_equal(born[0, 1], np.ones(k))
        self.assertTrue(revealed[0, 0, 1])
        hand = np.zeros((1, k, MAX_SLOTS), np.int16)
        hand[0, :, 0] = [5, 6, 6, 6, 6, 6, 6, 6]
        first = assemble(prior[:, 0], hand)
        np.testing.assert_array_equal(first[:, :, 1], 4)
        names = np.tile([5, 6, 7, 8], (1, k, 1))
        inventory = np.ones_like(names)
        pool = inventory.copy()
        pool[0, 0, 0] = 0
        pool[0, 1:, 1] = 0
        plan = dict(
            modes=modes,
            hand=hand,
            pool=pool,
            prior=prior,
            steps=np.array([[4, 5, 6]]),
            revealed=revealed,
            names=names,
            inventory=inventory,
            born=born,
            uniforms=rng.random((1, 3, k, 1)),
            offsets=np.array([[0.1, 0.4, 0.1]]),
        )
        base = np.zeros_like(hand)
        base[:, :, :2] = 5

        def outcome(before, cards, observed):
            # The first name survives, and only one parent has it.
            score = -100.0 * (cards[:, :, 0] != 5)
            return np.repeat(score[:, :, None], 2, axis=2)

        result, diag = advance(plan, outcome, 1.0, base)
        np.testing.assert_array_equal(result[:, :, 0], 5)
        self.assertGreater(len(np.unique(result[0, :, 1])), 1)
        self.assertEqual(diag['intermediate'][0], 1)
        np.testing.assert_array_equal(plan['hand'], hand)
        with self.assertRaises(ValueError):
            draw_uniform(
                names, inventory * 0, hand, np.ones((1, k), dtype=int), rng.random((1, k, 1))
            )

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

    def test_exchangeable_spends_and_probability_score(self):
        hand = np.array([[4, 4, 7, 0], [4, 6, 0, 0]])
        y, valid = targets(hand, np.array([[4, 0, 0, 0], [4, 4, 0, 0]]))
        np.testing.assert_array_equal(valid, [True, False])
        np.testing.assert_array_equal(y[0], [0.5, 0.5, 0, 0])
        values = metrics(tf.zeros([2, 4]), tf.constant(y), tf.constant(hand))
        self.assertAlmostEqual(float(values[0, 0]), np.log(2), places=5)
        self.assertAlmostEqual(float(values[0, 1]), 0.25, places=5)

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
