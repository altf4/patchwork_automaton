"""Public inference and paired evaluation tests with synthetic mini decks."""

from collections import Counter
from types import SimpleNamespace
import unittest
import numpy as np

from patchwork_automaton.belief.deck_match import FirstGame
from patchwork_automaton.belief.sampler import Position, UnsupportedPosition
from patchwork_automaton.belief.schema import E, S
from patchwork_automaton.belief.recognition.answers import histogram, matching
from patchwork_automaton.belief.recognition.api import Recognition, make_main, template
from patchwork_automaton.belief.recognition.bank import Bank
from patchwork_automaton.belief.recognition.calibrate import optimum
from patchwork_automaton.belief.recognition.conditioning import GRID as FAMILY_GRID
from patchwork_automaton.belief.recognition.conditioning import GROUPS, choose, law, losses
from patchwork_automaton.belief.recognition.cohort import CUTOFF, games
from patchwork_automaton.belief.recognition.posterior import (
    coherent,
    setting,
    top_names,
    labels_for,
)
from patchwork_automaton.belief.recognition.public import QUEUES, encode, queue_id, stream
from patchwork_automaton.belief.recognition.report import same_games
from patchwork_automaton.belief.recognition.space import Space, unpack
from patchwork_automaton.belief.recognition.templates import best, quantiles, refine
from patchwork_automaton.belief.recognition.worlds import GRID, distribution, grid_scores, ranked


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

    def test_purge_matches_spanning_december(self):
        d = SimpleNamespace(
            split=np.array([0, 0, 0, 1, 2, 2, 2]),
            g=np.stack([np.arange(7), [3, 3, 4, 5, 6, 6, 7]], 1),
            labels={'day': CUTOFF + np.array([-1, 0, -2, -1, -1, 0, 1])},
        )
        np.testing.assert_array_equal(games(d, 0, 'before'), [2])
        np.testing.assert_array_equal(games(d, 1, 'before'), [3])
        np.testing.assert_array_equal(games(d, 2, 'before'), [6])

    def test_matched_progress(self):
        game = np.array([3, 3, 3, 4, 4, 5, 5])
        t = np.array([1, 2, 3, 1, 3, 1, 2])
        ok = np.array([1, 1, 1, 1, 1, 1, 0], bool)
        np.testing.assert_array_equal(
            same_games(game, t, ok, 2), [True, True, False, False, False, False, False]
        )
        t[1] = 1
        with self.assertRaises(ValueError):
            same_games(game, t, ok, 2)


class NameCounts(unittest.TestCase):
    def setUp(self):
        self.bank = mini()
        self.space = self.bank.space

    def test_count_control_needs_no_family_annotations(self):
        data = SimpleNamespace(
            split=np.array([0, 0, 0, 2]),
            c=SimpleNamespace(decks_dense=self.bank.cat.decks, names=list(range(9))),
        )
        # There is no labels member on this synthetic corpus.
        space = Space.learn(data, np.arange(3), cards_only=True)
        np.testing.assert_array_equal(space.target(data), [-1, -1, -1, -1])
        np.testing.assert_array_equal(space.caps, self.space.caps)
        self.assertEqual(space.labels, ['<disabled>'])

    def test_unordered_copies(self):
        ids = unpack(self.bank.cat.decks)
        np.testing.assert_array_equal(self.space.index(ids)[0], [0, 1, 2, 3])
        np.testing.assert_array_equal(self.space.index(np.array([[8, 4, 4, 0]])), [[-1, 0, 1, -1]])
        a = histogram(np.array([[4, 4, 5, 0], [5, 4, 4, 0]]), 9)
        np.testing.assert_array_equal(a[0], a[1])
        self.assertEqual(matching(a[:1], histogram(np.array([[4, 5, 5]]), 9))[0], 2)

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
        actual = self.space.index(unpack(self.bank.cat.decks))[0]
        values = grid_scores(self.bank, choice, actual, 4, 3)
        for t, score in zip(GRID, values, strict=True):
            ids, weights = distribution(choice, t)
            q, _ = self.bank.marginal(ids, weights)
            y = np.zeros(8)
            y[actual] = 1.0
            self.assertAlmostEqual(score, float(((q - y) ** 2).sum() / 3), places=6)

    def test_soft_family_law_and_validation(self):
        entry = (
            np.array([0, 1, 2]),
            np.log([0.4, 0.4, 0.2]),
            np.array([[0.0, 0.0, 0.0], [1.0, 0.0, -2.0]]),
        )
        truth = self.space.index(unpack(self.bank.cat.decks))[0]
        score = losses(self.bank, entry, truth, 4, 3)
        for i, w in enumerate(FAMILY_GRID):
            index, p = law(entry, w)
            q, _ = self.bank.marginal(index, p)
            y = np.zeros_like(q)
            y[truth] = 1.0
            self.assertAlmostEqual(score[i], float(((q - y) ** 2).sum() / 3), places=6)
        terms = np.zeros((GROUPS, len(score)))
        terms[0] = score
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
