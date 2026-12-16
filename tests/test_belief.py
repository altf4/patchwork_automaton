"""Offline safety and numerical tests for the belief pipeline. No live match access."""

import tempfile
import unittest
from collections import Counter
from dataclasses import replace
from pathlib import Path

import numpy as np
import tensorflow as tf
from patchwork_automaton.belief.blind import marginal
from patchwork_automaton.belief.data import expand
from patchwork_automaton.belief.hands import multiset_hits
from patchwork_automaton.belief.learner import marginal_stats
from patchwork_automaton.belief.network import Belief, load_model
from patchwork_automaton.belief.observer import RustMageObserver
from patchwork_automaton.belief.retrieval import Catalog, softmax, subtract
from patchwork_automaton.belief.sampler import (
    BeliefSampler,
    HiddenObject,
    Position,
    PublicMemory,
    UnsupportedPosition,
    feasible,
    ordered_library,
)
from patchwork_automaton.belief.schema import EXILE, FACE, MAX_UNIQUE, E
from patchwork_automaton.belief.timeline import Stream


def fixture():
    names = ['<pad>', '<unknown>', '<down>', '<token>', 'A', 'B', 'C', 'D', 'E', 'F', 'G']
    traits = np.random.default_rng(4).normal(size=(len(names), 12)).astype(np.float32)
    model = Belief(traits)
    model.build_for_inference()
    decks = np.zeros((2, MAX_UNIQUE, 2), np.int16)
    decks[0, :6] = [[4, 1], [5, 1], [6, 1], [7, 3], [8, 3], [9, 1]]
    decks[1, :6] = [[4, 2], [5, 1], [6, 1], [7, 1], [8, 4], [10, 1]]
    cat = Catalog(decks, np.array([3, 1]), len(names))
    return model, cat, names, traits


def example():
    events = np.zeros((3, E), np.int32)
    events[:, :3] = [[1, 3, 1], [2, 11, 0], [3, 3, 1]]
    events[:, 3:9] = [20, 20, 2, 2, 4, 4]
    board = np.array(
        [
            [4, 1, 0, 0, 0],
            [2, 1, 0, 2, 2],
            [2, 1, 1, 2, 2],
            [2, 5, 0, 0, 0],
            [7, 2, 1, 3, 3],
            [3, 9, 1, 1, 1],
        ],
        np.int32,
    )
    objects = (
        HiddenObject('face1', FACE, 0, allowed=frozenset({5, 6})),
        HiddenObject('face2', FACE, 1, allowed=frozenset({5})),
        HiddenObject('exile', EXILE, 2),
    )
    return Position(events, board, objects, known_hand=(7,), known_library=((0, 8), (3, 9)))


class BeliefTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        tf.keras.utils.set_random_seed(42)
        tf.config.experimental.enable_op_determinism()
        tf.config.experimental.enable_tensor_float_32_execution(False)
        cls.model, cls.catalog, cls.names, cls.traits = fixture()
        cls.sampler = BeliefSampler(cls.model, cls.catalog, cls.names)

    def test_legal_conservation_and_repeatability(self):
        p = example()

        def sample():
            return self.sampler.sample(p, 32, np.random.default_rng(9))

        worlds = sample()
        self.assertEqual(worlds, sample())
        for w in worlds:
            self.assertEqual(w.list_id, 0)
            self.assertEqual(w.hand[0], 7)
            self.assertEqual((w.library[0], w.library[3]), (8, 9))
            self.assertEqual((w.objects['face1'], w.objects['face2']), (6, 5))
            self.assertEqual(
                Counter([4, *w.hand, *w.objects.values(), *w.library]),
                Counter({4: 1, 5: 1, 6: 1, 7: 3, 8: 3, 9: 1}),
            )

    def test_no_silent_replacements(self):
        p = example()
        bad = replace(p, known_hand=(10,))
        with self.assertRaises(UnsupportedPosition):
            self.sampler.sample(bad, 1, np.random.default_rng(3))
        bad = replace(p, hidden=p.hidden[1:])
        with self.assertRaises(UnsupportedPosition):
            self.sampler.sample(bad, 1, np.random.default_rng(3))
        bad = replace(p, hidden=tuple(replace(o, allowed=frozenset([5])) for o in p.hidden))
        with self.assertRaises(UnsupportedPosition):
            self.sampler.sample(bad, 1, np.random.default_rng(3))

    def test_assignment_feasibility_and_invalid_counts(self):
        inv = Counter(range(4, 18))
        allowed = frozenset(inv)
        self.assertTrue(feasible(inv, [allowed] * 14))
        self.assertFalse(feasible(inv, [allowed] * 15))
        self.assertEqual(sum(inv.values()), 14)
        self.assertTrue(feasible(Counter({4: 2}), [{4}, {4}]))
        p = example()
        p.events[-1, 7] = -1
        with self.assertRaises(UnsupportedPosition):
            self.sampler.sample(p, 1, np.random.default_rng(2))

    def test_incremental_memory_replays_changed_prefix(self):
        p = example()
        mem = PublicMemory(self.sampler)
        mem.update(p.events[:1])
        other = p.events.copy()
        other[0, 3] = 7
        for pos in (p, p, replace(p, events=other), p):
            for a, b in zip(self.sampler.context(pos, mem), self.sampler.context(pos)):
                np.testing.assert_allclose(a, b, atol=3.0e-5)
        for rank in (True, False):
            a, b = (
                self.sampler.sample(p, 24, np.random.default_rng(17), memory=m, rank_lists=rank)
                for m in (None, mem)
            )
            self.assertEqual(a, b)

    def test_top_bottom_and_unconstrained(self):
        self.assertEqual(ordered_library([9], 3, {0: 5, 2: 7}, np.random.default_rng(7)), (5, 9, 7))
        with self.assertRaises(UnsupportedPosition):
            ordered_library([8], 1, {0: 7}, np.random.default_rng(7))

    def test_posterior_counts(self):
        idx, _, logw, pool = self.catalog.candidates(10, (4, 8), 0, np.random.default_rng(6))
        self.assertEqual(list(idx), [0, 1])
        np.testing.assert_allclose(softmax(logw), [9 / 17, 8 / 17])
        np.testing.assert_array_equal(pool.sum(1), [8, 8])
        with self.assertRaises(ValueError):
            subtract(self.catalog.decks, [4, 4])

    def test_no_future_leak_and_reload(self):
        p = example()
        states = p.events.copy()
        states[2, 3:6] = [9, 10, 0]
        z1, _ = self.model.advance(self.sampler.cards, tf.constant(p.events[None]))
        z2, _ = self.model.advance(self.sampler.cards, tf.constant(states[None]))
        np.testing.assert_array_equal(z1[:, :2], z2[:, :2])
        with tempfile.TemporaryDirectory() as temp:
            ck = Path(temp) / 'net.npz'
            self.model.export(ck, 'example', 2)
            other = load_model(ck, self.traits, 'example')
            restored = BeliefSampler(other, self.catalog, self.names)
            self.assertEqual(
                self.sampler.sample(p, 8, np.random.default_rng(7)),
                restored.sample(p, 8, np.random.default_rng(7)),
            )
            with self.assertRaises(ValueError):
                load_model(ck, self.traits, 'bad')

    def test_raw_hand_and_face_stay_private(self):
        def projection(hand_id, face_id):
            state = Stream(1, Counter([4, 5, 6, 7]), 1, 1, {91: 4, 92: 5, 93: 6, 94: 7}, Counter())
            state.players = {1: {'lifeTotal': 20}, 2: {'lifeTotal': 18}}
            state.turn = {'activePlayer': 1, 'phase': 'Phase_Main1', 'turnNumber': 1}
            state.zones[('Battlefield', None)] = {'zoneId': 9, 'objectInstanceIds': [20]}
            state.zones[('Hand', 1)] = {'zoneId': 10, 'objectInstanceIds': [21]}
            state.zones[('Hand', 2)] = {'zoneId': 11, 'objectInstanceIds': [22]}
            state.zones[('Library', 1)] = {'zoneId': 12, 'objectInstanceIds': [23, 24]}
            state.zones[('Library', 2)] = {'zoneId': 13, 'objectInstanceIds': [25, 26, 27]}
            state.objects[20] = dict(
                type='GameObjectType_Card',
                grpId=face_id,
                ownerSeatId=1,
                controllerSeatId=1,
                visibility='Visibility_Private',
                viewers=[1],
                zoneId=9,
                isFacedown=True,
                power={'value': 2},
                toughness={'value': 2},
            )
            state.objects[21] = dict(
                type='GameObjectType_Card',
                grpId=hand_id,
                ownerSeatId=1,
                visibility='Visibility_Private',
                viewers=[1],
                zoneId=10,
            )
            state.record()
            state.objects[21]['secret_menu'] = [hand_id, face_id]
            state.record()
            return state.result

        a, b = projection(91, 92), projection(93, 94)
        self.assertEqual(a.events, b.events)
        self.assertEqual(len(a.events), 1)
        self.assertEqual(a.objects, [(2, 1, 0, 2, 2)])
        self.assertEqual(a.objects, b.objects)
        self.assertNotEqual(a.slots, b.slots)
        self.assertEqual(a.slots[1][0], 5)

    def test_hit_metrics_count_duplicates_once(self):
        p = tf.constant([[0.25, 0.25, 0.5], [0.5, 0.5, 0.0]])
        target = tf.constant([[1.0, 3.0, 0.0], [0.0, 1.0, 0.0]])
        scores = marginal_stats(p, target).numpy()
        np.testing.assert_allclose(scores[:, 1], [0.5, 0.5])
        np.testing.assert_allclose(scores[:, 2], [0.0, 0.5])
        np.testing.assert_allclose(scores[:, 0], [np.log(4.0), np.log(2.0)])

    def test_ragged_empty_rows(self):
        row, col = expand(np.array([0, 2, 0, 1]))
        self.assertEqual(list(row), [1, 1, 3])
        self.assertEqual(list(col), [0, 1, 0])

    def test_blind_marginal_multiset_and_ties(self):
        p = np.asarray([[0.4, 0.4, 0.2], [0.0, 1.0, 0.0]])
        scores = marginal(
            p,
            np.array([0.5, 0.3, 0.2]),
            np.array([3, 1]),
            np.array([0, 0, 0, 1]),
            np.array([0, 0, 2, 0]),
        )
        self.assertAlmostEqual(scores[0, 1], 0.6)
        self.assertAlmostEqual(scores[0, 2], 0.5)
        self.assertAlmostEqual(scores[1, 1], 0.0)
        self.assertAlmostEqual(scores[1, 0], -np.log(0.005))
        samples = np.array([[[1, 1, 1], [1, 1, 3], [3, 2, 3]], [[1, 0, 0], [3, 0, 0], [4, 0, 0]]])
        targets = np.array([[1, 3, 3], [4, 0, 0]])
        np.testing.assert_array_equal(multiset_hits(samples, targets), [[1, 2, 2], [0, 0, 1]])

    def test_history_chunks_agree_with_prefix(self):
        events = tf.constant(example().events[None])
        cards = self.model.cards()
        whole, _ = self.model.advance(cards, events)
        first, state = self.model.advance(cards, events[:, :1])
        rest, _ = self.model.advance(cards, events[:, 1:], state)
        np.testing.assert_allclose(whole, tf.concat([first, rest], 1), atol=3.0e-5)

    @staticmethod
    def view():
        return dict(
            schema=227,
            revision=0,
            viewer='P0',
            turn=1,
            step='Pregame',
            decision='mulligan',
            active='P1',
            outcome=None,
            actions=[],
            players=[dict(life=20, hand_count=2, library_count=8) for _ in range(2)],
            objects=[],
            stack=[],
            waiting_triggers=[],
            known_hand=[],
            known_library_top=[None, None],
        )

    def test_redacted_observer_known_constraints(self):
        reader = RustMageObserver('P0', self.names)
        raw = self.view()
        self.assertIsNone(reader.observe(raw))
        ref = dict(card=77, generation=3)
        face = dict(
            id=77,
            zone='Battlefield',
            owner='P1',
            controller='P1',
            reference=ref,
            card='SECRET',
            token=None,
            tapped=False,
            attacking=False,
            power=2,
            toughness=2,
            kinds=99,
        )
        known = dict(
            id=20, zone='Hand', owner='P1', reference=dict(card=20, generation=1), card='B'
        )
        raw['players'][1]['library_count'] -= 1
        raw.update(
            revision=1,
            step='Main1',
            decision='priority',
            objects=[face, known],
            face_down_permanents=[dict(object=ref)],
            known_hand=[known['reference']],
            known_library_top=[None, dict(card='C')],
        )
        p = reader.observe(raw, allowed={'77/3': {7, 8}})
        self.assertEqual(p.hidden, (HiddenObject('77/3', FACE, 0, None, frozenset({7, 8})),))
        self.assertEqual(p.known_hand, (5,))
        self.assertEqual(p.known_library, ((0, 6),))
        self.assertEqual(p.board.tolist(), [[2, 1, 0, 2, 2]])
        worlds = self.sampler.sample(p, 12, np.random.default_rng(42))
        for w in worlds:
            self.assertIn(5, w.hand)
            self.assertEqual(w.library[0], 6)
            self.assertIn(w.objects['77/3'], {7, 8})
        raw.update(revision=2, actions=[dict(kind='PrivateChoice', card='G')])
        self.assertIsNone(reader.observe(raw))
        self.assertEqual(len(reader.stream.result.events), 1)
        self.assertFalse(reader.stream.result.slots)

    def test_observer_rejects_unknown_views_and_gaps(self):
        for change in (
            dict(revision=2),
            dict(viewer='P1'),
            dict(schema=1),
            dict(
                objects=[
                    dict(zone='Hand', owner='P1', card='A', reference=dict(card=1, generation=1))
                ]
            ),
        ):
            reader = RustMageObserver('P0', self.names)
            raw = self.view()
            reader.observe(raw)
            raw.update(revision=1, step='Main1', decision='priority')
            raw.update(change)
            with self.assertRaises(UnsupportedPosition):
                reader.observe(raw)
            with self.assertRaises(UnsupportedPosition):
                reader.observe(self.view())


if __name__ == '__main__':
    unittest.main()
