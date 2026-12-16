"""Public inference tests with synthetic mini decks."""

from collections import Counter
import unittest
import numpy as np

from patchwork_automaton.belief.deck_match import FirstGame
from patchwork_automaton.belief.sampler import Position, UnsupportedPosition
from patchwork_automaton.belief.schema import E, S
from patchwork_automaton.belief.recognition.api import Recognition, make_main, template
from patchwork_automaton.belief.recognition.bank import Bank
from patchwork_automaton.belief.shared.calibrate import optimum
from patchwork_automaton.belief.recognition.conditioning import GRID, GROUPS, choose, law
from patchwork_automaton.belief.recognition.posterior import (
    coherent,
    setting,
    top_names,
    labels_for,
)
from patchwork_automaton.belief.recognition.public import QUEUES, encode, queue_id, stream
from patchwork_automaton.belief.recognition.space import Space, unpack
from patchwork_automaton.belief.recognition.templates import best, quantiles, refine
from patchwork_automaton.belief.recognition.worlds import distribution, ranked


def mini():
    space = Space([0, 0, 0, 0, 3, 2, 1, 2, 0], ['A', 'B', 'C'], np.zeros(8))
    decks = np.array([[[4, 3], [5, 1]], [[4, 2], [5, 2]]], np.int16)
    decks = np.pad(decks, ((0, 1), (0, 1), (0, 0)))
    decks[2] = [[4, 1], [6, 1], [7, 2]]
    pop = np.zeros((2, len(QUEUES), 3), np.int32)
    pop[0, 1, :] = [8, 1, 1]
    pop[0, 2, :] = [1, 3, 7]
    pop[1, 1, :] = [1, 7, 2]
    return Bank(space, decks, pop, np.array([0, 1, 2], np.int32))


def example():
    x = np.zeros((9, E), np.int32)
    x[:, 0] = [1, 1, 1, 2, 2, 2, 3, 3, 3]
    x[0, S] = 4
    x[3, S + 4] = 5
    x[4, S + 1] = 6
    x[6, S + 2] = 7
    x[8, S + 6] = 8
    return x


class PublicEvidence(unittest.TestCase):
    def test_prefix_ignores_future_and_other_game(self):
        x = example()
        a = stream(x, [3, 6], [0, 3])
        np.testing.assert_array_equal(a[0], stream(x[:4], [3], [0])[0])
        np.testing.assert_array_equal(a[1], stream(x[3:7], [3], [0])[0])
        np.testing.assert_array_equal(a[:, -2:, 0], [[4, 5], [5, 7]])
        x[7:, S:] = 6
        np.testing.assert_array_equal(a, stream(x, [3, 6], [0, 3]))

    def test_first_game_never_uses_future_memory(self):
        pos = Position(example(), np.array([[4, 1, 0, 0, 0], [7, 2, 0, 2, 3]]))
        history = FirstGame(60, (4, 5), (7,))
        with self.assertRaises(ValueError):
            encode(pos, 9, 60, [4], first=history)
        x = encode(pos, 9, 60, [4], game=2, queue='Ladder', first=history)
        self.assertEqual(x['ours'][0, 0], 7)
        np.testing.assert_array_equal(x['first'][0, :2], [5, 4])
        self.assertEqual(labels_for(x)[0], 13)
        a = setting(x, 'public')
        self.assertFalse(a['extra'][0, 2])
        self.assertFalse(a['first'].any())
        self.assertFalse(a['friends'].any())
        self.assertEqual(x['extra'][0, 2], queue_id('Ladder'))
        self.assertEqual(labels_for(a)[0], 7)
        with self.assertRaises(ValueError):
            queue_id('private-id')


class NameCounts(unittest.TestCase):
    def setUp(self):
        self.bank = mini()
        self.space = self.bank.space

    def test_unordered_copies(self):
        ids = unpack(self.bank.cat.decks)
        np.testing.assert_array_equal(self.space.index(ids)[0], [0, 1, 2, 3])
        np.testing.assert_array_equal(self.space.index(np.array([[8, 4, 4, 0]])), [[-1, 0, 1, -1]])

    def test_coherence_masks_confirmed(self):
        raw = np.array([[0.05, 0.10, 0.99, 0.04, 0.60, 0.12, 0.00, 0.01]] * 3)
        shown = np.array([[5, 4, 4], [8, 0, 0], [7, 6, 0]])
        q = coherent(self.space, raw, shown, np.array([4, 4, 2]))
        np.testing.assert_allclose(q.sum(1), [1.0, 3.0, 0.0], atol=1e-4)
        self.assertTrue((q[0, [0, 1, 3]] == 0).all())
        self.assertTrue(np.all(np.diff(q[1, :3]) <= 0))
        self.assertTrue(np.all(np.diff(q[1, 3:5]) <= 0))
        picks = top_names(self.space, q, np.array([1, 3, 0]))
        self.assertTrue((picks[2] == 0).all())
        for i, n in enumerate((1, 3, 0)):
            np.testing.assert_array_equal(
                picks[i, :n], top_names(self.space, q[i : i + 1], np.array([n]))[0]
            )
        self.assertEqual(make_main([8], picks[1], 4).main[-1], (8, 1))

    def test_projection_extremes(self):
        for x in (0.0, 1.0):
            q = coherent(self.space, np.full((2, 8), x), np.array([[5], [0]]), np.array([4, 4]))
            np.testing.assert_allclose(q.sum(1), [3.0, 4.0], atol=1e-4)
            self.assertEqual(q[0, 3], 0)

    def test_shrinkage_optimum(self):
        term = np.array([[[-1, 1], [1.0, 2]], [[-3.0, 1.0], [0, 0]]])
        np.testing.assert_allclose(optimum(term), [[0.5, 0], [1, 0]])

    def test_bayes_and_missing_support(self):
        a, wa = self.bank.posterior(4, [4, 4], 1, 1)
        b, wb = self.bank.posterior(4, [4, 4], 1, 2)
        np.testing.assert_array_equal(a, b)
        self.assertEqual(a.tolist(), [0, 1])
        self.assertGreater(wa[0], wb[0])
        self.assertEqual(len(self.bank.posterior(4, [8], 1, 2)[0]), 0)
        q = coherent(self.space, np.full((1, 8), 0.4), np.array([[8]]), np.array([4]))[0]
        idx, ok, main = best(self.bank, (4, 1, 2), np.array([8]), q)
        self.assertFalse(ok)
        self.assertIn((8, 1), main.main)
        self.assertEqual(sum(n for _, n in main.main), 4)
        clean = refine(self.bank, idx, q, [], 4, edits=0)
        self.assertEqual(clean.main, template(self.bank, idx).main)

    def test_ranked_world_score(self):
        net = np.array([0, 0.5, 0.4, 0.2, 0.2, 0.5, 0.5, 0.7])
        prior = np.array([0, 0.2, 0.1, 0.4, 0.4, 0.6, 0.6, 0.7])
        choice = ranked(self.bank, (4, 1, 1), np.array([4, 0]), net, prior)
        index, baseline = distribution(choice, 0.0)
        ix, posterior = self.bank.posterior(4, [4], 1, 1)
        np.testing.assert_array_equal(index, ix)
        np.testing.assert_allclose(baseline, posterior)
        _, corrected = distribution(choice, 1.0)
        self.assertAlmostEqual(corrected.sum(), 1)
        self.assertGreater(corrected[0], baseline[0])

    def test_soft_family_law_and_validation(self):
        entry = (
            np.array([0, 1, 2]),
            np.log([0.4, 0.4, 0.2]),
            np.array([[0.0, 0.0, 0.0], [1.0, 0.0, -2.0]]),
        )
        _, p = law(entry, [0, 0.5])
        self.assertAlmostEqual(p.sum(), 1)
        self.assertGreater(p[0], p[1])
        self.assertLess(p[2], 0.2)
        # A stored selection uses one pair of weights per evidence bin.
        terms = np.zeros((GROUPS, len(GRID)))
        terms[0] = -GRID[:, 1]
        counts = np.zeros(GROUPS)
        counts[0] = 1
        selected = choose(terms, counts)
        self.assertEqual(selected['soft'][0], selected['soft'][-1])
        self.assertGreater(selected['soft'][0][1], 0)
        self.assertEqual(selected['copy_only'][0][1], 0)
        self.assertEqual(selected['family_only'][0][0], 0)

    def test_sampling_and_unknown_caps(self):
        a = template(self.bank, 0)
        r = Recognition(a, a, a, (), Counter({4: 1}), np.zeros(8), self.bank, None)
        self.assertEqual(r.at_least(4), 1.0)
        self.assertEqual(r.at_least(4, 4), 0.0)
        with self.assertRaises(UnsupportedPosition):
            r.sample(2, np.random.default_rng(42))
        with self.assertRaises(ValueError):
            r.at_least(1)
        ids, p = quantiles(np.array([2, 0, 1]), np.array([0.01, 0.89, 0.10]), 2)
        np.testing.assert_array_equal(ids, [0])
        np.testing.assert_array_equal(p, [1.0])


if __name__ == '__main__':
    unittest.main()
