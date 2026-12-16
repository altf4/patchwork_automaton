"""Synthetic checks for a causal joint deck and private-state observer."""

from collections import Counter
from dataclasses import replace
from types import SimpleNamespace
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np
import tensorflow as tf

from patchwork_automaton.belief.recognition.bank import Bank
from patchwork_automaton.belief.recognition.conditioning import GROUPS
from patchwork_automaton.belief.recognition.posterior import MODES
from patchwork_automaton.belief.recognition.public import QUEUES, encode
from patchwork_automaton.belief.recognition.space import Space
from patchwork_automaton.belief.sampler import HiddenObject, Position, UnsupportedPosition
from patchwork_automaton.belief.schema import E, EXILE, FACE, S, save_json
from patchwork_automaton.belief.shared.api import JointSampler
from patchwork_automaton.belief.shared.hands import sampled_list_score
from patchwork_automaton.belief.shared.model import JointBelief, load
from patchwork_automaton.belief.shared.predict import JointPredictor, single_inputs
from patchwork_automaton.belief.shared.train import PrefixSchedule


def example():
    x = np.zeros((5, E), np.int32)
    x[:, :3] = [[1, 3, 1], [1, 5, 1], [1, 11, 1], [2, 3, 0], [3, 3, 1]]
    x[:, 3:9] = [20, 18, 3, 2, 5, 6]
    x[1, S] = 4
    x[3, S + 1] = 7
    board = np.array([[4, 1, 0, 2, 2], [2, 1, 0, 2, 2], [2, 5, 0, 0, 0], [7, 2, 1, 2, 3]], np.int32)
    return Position(x, board, (HiddenObject('a', FACE, 2), HiddenObject('b', EXILE, 3)))


def inputs(p):
    return single_inputs(p, encode(p, 12, 11, [4]))


class SharedTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        tf.keras.utils.set_random_seed(42)
        cls.traits = np.random.default_rng(21).normal(size=(12, 8)).astype(np.float32)
        decks = np.array(
            [
                [[4, 1], [5, 1], [6, 1], [7, 4], [8, 3], [9, 1]],
                [[4, 2], [5, 1], [7, 1], [8, 4], [9, 1], [10, 2]],
            ],
            np.int16,
        )
        caps = np.zeros(len(cls.traits), np.int32)
        np.maximum.at(caps, decks[:, :, 0].ravel(), decks[:, :, 1].ravel())
        cls.space = Space(caps, ['A', 'B'], np.zeros(caps.sum()))
        pop = np.zeros((2, len(QUEUES), 2), np.int32)
        pop[0, 1] = [3, 2]
        bank = Bank(cls.space, decks, pop, np.array([0, 1], np.int32))
        cls.model = JointBelief(cls.space, cls.traits).build_for_inference()
        predictor = JointPredictor(cls.space, cls.model, {}, bank)
        weights = {mode: (np.full((GROUPS, 2), 0.5), np.zeros((GROUPS, 2))) for mode in MODES}
        cls.sampler = JointSampler([str(i) for i in range(12)], predictor, weights)

    def test_public_input_boundary(self):
        x = inputs(example())
        for field in ['hand', 'deck', 'family', 'pool', 'context', 'slots']:
            with self.assertRaises(ValueError):
                self.model({**x, field: np.zeros((1, 1), np.int32)})

    def test_no_future_leak(self):
        x = inputs(example())
        raw, z, _, _ = self.model(x)
        future = np.full((1, 4, E), 8, np.int32)
        future[0, :, S:] = 5
        y = {**x, 'events': np.concatenate([x['events'], future], 1)}
        later, h, _, _ = self.model(y)
        np.testing.assert_allclose(h, z, atol=1.0e-5)
        for a, b in zip(raw, later):
            np.testing.assert_allclose(a, b, atol=1.0e-5)
        y['events'][0, 1, S] = 10
        self.assertGreater(float(tf.reduce_max(tf.abs(self.model(y)[1] - z))), 1.0e-6)

    def test_true_list_never_enters_public_latent(self):
        p = example()
        m = self.model
        (copy, family), z, _, c = m(inputs(p))
        lists = self.sampler.engine.bank.cat.decks
        ids = tf.constant(lists[:, :, 0], tf.int32)
        keys = m.list_embeddings(c, ids, tf.constant(lists[:, :, 1], tf.float32))
        # Hold candidate names fixed and vary only the whole-list embedding.
        shift = m.first(m.features(c, tf.repeat(z, 2, axis=0), keys, tf.repeat(ids[:1], 2, axis=0)))
        self.assertGreater(float(tf.reduce_max(tf.abs(shift[1] - shift[0]))), 1.0e-6)
        (new, f), latent, _, _ = m(inputs(p))
        for a, b in ((copy, new), (family, f), (z, latent)):
            np.testing.assert_array_equal(a, b)

    def test_ordinary_and_empty_hands(self):
        for h in (0, 3, 7):
            p = example()
            p.events[-1, [5, 7]] = [h, 10 - h]
            p = replace(p, hidden=(), board=p.board[[0, 3]])
            plan = self.sampler.infer(p)
            with self.assertRaises(ValueError):
                plan.sample(0, np.random.default_rng(1))
            a = plan.sample(24, np.random.default_rng(171))
            self.assertEqual(a, plan.sample(24, np.random.default_rng(171)))
            for world in a:
                self.assertEqual(len(world.hand), h)
                self.assertEqual(len(world.library), 10 - h)
                self.assertEqual(
                    Counter([4, *world.hand, *world.library]), Counter(dict(world.deck.main))
                )

    def test_without_replacement_and_seed(self):
        forecast = self.sampler.infer(example())
        self.assertTrue(forecast.supported)
        self.assertEqual(forecast.deck.at_least(4), 1.0)
        draws = forecast.sample(64, np.random.default_rng(12))
        self.assertEqual(draws, forecast.sample(64, np.random.default_rng(12)))
        self.assertEqual(set(a.list_id for a in draws), {0, 1})
        for a in draws:
            self.assertEqual((len(a.hand), len(a.library), len(a.objects)), (3, 5, 2))
            self.assertEqual(
                Counter([4, *a.objects.values(), *a.hand, *a.library]), Counter(dict(a.deck.main))
            )

    def test_competing_masks_and_known_offsets(self):
        p = example()
        a, b = p.hidden
        constrained = replace(
            p,
            hidden=(replace(a, allowed=frozenset({5, 6})), replace(b, allowed=frozenset({5}))),
            known_hand=(8, 8),
            known_library=((0, 7), (4, 9)),
        )
        plan = self.sampler.infer(constrained)
        np.testing.assert_array_equal(plan.output.z, self.sampler.infer(p).output.z)
        for v in plan.sample(8, np.random.default_rng(1)):
            self.assertEqual((v.hand[:2], v.library[0], v.library[-1]), ((8, 8), 7, 9))
            self.assertEqual(v.objects, {'a': 6, 'b': 5})
            self.assertEqual(v.list_id, 0)
        with self.assertRaises(UnsupportedPosition):
            self.sampler.infer(replace(constrained, known_hand=(5, 8))).sample(
                1, np.random.default_rng(1)
            )

    def test_joint_effect_constraints(self):
        p = example()
        p = replace(p, hidden=tuple(replace(o, allowed=frozenset({5, 6})) for o in p.hidden))
        for v in self.sampler.infer(p).sample(8, np.random.default_rng(1)):
            self.assertEqual(set(v.objects.values()), {5, 6})
        p = replace(p, known_library=((0, 6),))
        with self.assertRaises(UnsupportedPosition):
            self.sampler.infer(p)

    def test_known_face_and_copy_reservation(self):
        p = example()
        p = replace(p, hidden=(replace(p.hidden[0], known=6), p.hidden[1]), known_hand=(7,))
        plan = self.sampler.infer(p)
        self.assertAlmostEqual(plan.deck.at_least(6), 1.0)
        for world in plan.sample(8, np.random.default_rng(2)):
            self.assertEqual(world.objects['a'], 6)
            self.assertNotIn(6, [*world.hand, *world.library, world.objects['b']])

    def test_novel_list_abstains_or_explicit_repair(self):
        p = replace(example(), known_hand=(11,))
        value = self.sampler.infer(p)
        self.assertFalse(value.supported)
        with self.assertRaises(UnsupportedPosition):
            value.sample(1, np.random.default_rng(2))
        for world in self.sampler.infer(p, allow_repair=True).sample(16, np.random.default_rng(2)):
            self.assertIsNone(world.list_id)
            self.assertIn(11, world.hand)
            self.assertEqual(
                Counter([4, *world.objects.values(), *world.hand, *world.library]),
                Counter(dict(world.deck.main)),
            )

    def test_malformed_position_or_mode(self):
        p = example()
        with self.assertRaises(ValueError):
            self.sampler.infer(p, queue='Play', mode='public')
        with self.assertRaises(UnsupportedPosition):
            self.sampler.infer(replace(p, hidden=()))
        with self.assertRaises(UnsupportedPosition):
            self.sampler.infer(replace(p, known_library=((0, 5), (0, 6))))

    def test_reusable_observation_snapshot(self):
        p = example()
        forecast = self.sampler.infer(p)
        p.events[-1, 7] = 100
        p.board[0, 0] = 5
        self.assertEqual(len(forecast.sample(1, np.random.default_rng(2))[0].library), 5)

    def test_serialization(self):
        with TemporaryDirectory() as temp:
            root = Path(temp)
            self.space.save(root, 'test')
            meta = dict(options={}, vocab='test', inputs='synthetic')
            save_json(root / 'protocol.json', meta)
            self.model.save_epoch(root, meta, 1)
            _, restored, _ = load(root, self.traits, 'test')
            x = inputs(example())
            np.testing.assert_array_equal(restored(x)[1], self.model(x)[1])
            with self.assertRaises(ValueError):
                load(root, self.traits, 'different')
            with (root / 'best.npz').open('ab') as f:
                f.write(b'corrupt')
            with self.assertRaises(ValueError):
                load(root, self.traits, 'test')

    def test_sampled_mains_are_scored_by_copy_with_visible_cards_excluded(self):
        bank = self.sampler.engine.bank
        d = SimpleNamespace(
            game=np.array([0, 1]),
            c=SimpleNamespace(names=self.sampler.names, decks_dense=bank.cat.decks),
            p=SimpleNamespace(public=np.array([[4, 0], [4, 0]]), size=np.array([11, 11])),
        )
        selected = np.array([[0, 1], [1, 1]])
        # Seven matching cards between the distinct lists including one shown card.
        result = sampled_list_score(d, np.array([0, 1]), bank, selected)
        np.testing.assert_allclose(result, [[0.8, 0.5], [1.0, 1.0]])

    def test_time_strata_cover_every_frame(self):
        games = np.zeros((5, 7), np.int32)
        games[:, 5] = [1, 4, 6, 7, 80]
        c = SimpleNamespace(games=games, foffset=np.array([0, 1, 5, 11, 18], np.int32))
        sample = PrefixSchedule(c, np.arange(5), 6, np.random.default_rng(42))
        seen = set()
        for epoch in range(1, 15):
            ids = sample.select(epoch)
            self.assertEqual(len(set(ids)), 23)
            seen.update(ids)
        self.assertEqual(seen, set(range(98)))
