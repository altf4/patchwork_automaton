"""Compatibility of decision labels with the archived reader and fixture exporter."""

import unittest

import numpy as np

from patchwork_automaton.belief.observer import RustMageObserver
from patchwork_automaton.belief.position import Position, UnsupportedPosition, check_position
from patchwork_automaton.belief.schema import (
    DECISION_EVENTS,
    E,
    MAX_EVENTS,
    STACK_A,
    STACK_B,
    STATE,
)


NAMES = ['<pad>', '<unknown>', '<face-down>', '<token>', 'A', 'B']


def view(revision, *, step='Main1', actor='P0', decision='priority'):
    return {
        'schema': 227,
        'viewer': 'P0',
        'actor': actor,
        'revision': revision,
        'turn': 1,
        'step': step,
        'decision': decision,
        'active': 'P1',
        'outcome': None,
        'players': [dict(life=20, hand_count=7, library_count=53) for _ in range(2)],
        'objects': [],
        'stack': [],
        'actions': [],
        'waiting_triggers': [],
        'known_hand': [],
        'known_library_top': [None, None],
    }


def reader(decisions=True):
    obs = RustMageObserver('P0', NAMES, decisions=decisions)
    obs.observe(view(0, step='Pregame', decision='mulligan'))
    return obs


class DecisionLabels(unittest.TestCase):
    def test_accept_exact_span_without_adding_private_events(self):
        obs = reader()
        self.assertIsNone(obs.observe(view(1, actor='P1', decision='pay_costs')))
        obs.atomic_payment(start=1, steps=4)
        point = obs.observe(view(5))
        self.assertEqual(len(point.events), 1)
        with self.assertRaises(UnsupportedPosition):
            obs.atomic_payment(start=5, steps=1)

    def test_reject_partial_duplicate_and_invalid_receipts(self):
        for start, steps in [(0, 2), (1, True), (1, 0), (1, -1), (1.0, 1)]:
            with self.subTest(start=start, steps=steps):
                obs = reader()
                obs.observe(view(1, decision='pay_costs'))
                with self.assertRaises(UnsupportedPosition):
                    obs.atomic_payment(start=start, steps=steps)
                with self.assertRaises(UnsupportedPosition):
                    obs.observe(view(2))
        obs = reader()
        obs.observe(view(1, decision='pay_costs'))
        obs.atomic_payment(start=1, steps=1)
        with self.assertRaises(UnsupportedPosition):
            obs.atomic_payment(start=1, steps=1)
        obs = reader()
        obs.observe(view(1, decision='pay_costs'))
        obs.atomic_payment(start=1, steps=3)
        with self.assertRaises(UnsupportedPosition):
            obs.observe(view(3))

    def test_same_phase_can_have_multiple_decisions_without_making_events(self):
        for extended in (False, True):
            obs = reader(extended)
            first = obs.observe(view(1))
            self.assertIsNotNone(first)
            raw = view(2)
            raw['actions'] = [{'kind': 'PrivateChoice', 'card': 'B'}]
            second = obs.observe(raw)
            if extended:
                np.testing.assert_array_equal(first.events, second.events)
            else:
                self.assertIsNone(second)
            self.assertEqual(len(obs.stream.result.events), 1)
            for i, kind in enumerate(('attackers', 'blockers'), 3):
                position = obs.observe(view(i, step=kind.title(), decision=kind))
                self.assertEqual(position is not None, extended)

    def test_stack_reserves_only_the_owners_physical_card(self):
        obs = reader()
        raw = view(1)
        raw['stack'] = [{'id': 123}, {'id': 124}]
        for i, name in enumerate(['B', 'A']):
            raw['players'][i]['hand_count'] -= 1
            raw['objects'].append(
                dict(
                    id=i,
                    zone='Stack',
                    owner=f'P{i}',
                    controller=f'P{1 - i}',
                    reference=dict(card=i, generation=1),
                    card=name,
                    token=None,
                    tapped=False,
                    attacking=False,
                    kinds=0,
                    power=0,
                    toughness=0,
                )
            )
        position = obs.observe(raw)
        self.assertEqual(
            sorted(position.board.tolist()), [[4, STACK_A, 0, 0, 0], [5, STACK_B, 0, 0, 0]]
        )
        self.assertEqual(check_position(position, len(NAMES)), (60, [4], [4]))
        self.assertIsNone(reader(False).observe(raw))

    def test_opponent_steps_do_not_consume_the_viewers_decision(self):
        obs = reader()
        self.assertIsNone(obs.observe(view(1, actor='P1')))
        self.assertIsNotNone(obs.observe(view(2)))
        self.assertFalse(obs.stream.result.slots)

    def test_repeated_mulligans_track_hand_reduction_not_cumulative_bottoms(self):
        obs = reader()
        obs.observe(view(1, step='Pregame', actor='P1', decision='bottom'))
        reduced = view(2, step='Pregame', actor='P1', decision='mulligan')
        reduced['players'][1].update(hand_count=6, library_count=54)
        obs.observe(reduced)
        obs.observe(view(3, step='Pregame', actor='P1', decision='bottom'))
        kept = view(4)
        kept['players'][1].update(hand_count=5, library_count=55)
        point = obs.observe(kept)
        self.assertEqual(point.events[-1, STATE.index('mulls_a')], 2)

    def test_extended_history_does_not_change_legacy_limit(self):
        board = np.zeros((0, 5), dtype=np.int32)
        events = np.zeros((DECISION_EVENTS + 1, E), dtype=np.int32)
        events[:, 1] = 3
        events[:, 5:9] = [7, 7, 53, 53]
        self.assertEqual(check_position(Position(events[:MAX_EVENTS], board), len(NAMES))[0], 60)
        with self.assertRaises(UnsupportedPosition):
            check_position(Position(events[: MAX_EVENTS + 1], board), len(NAMES))
        self.assertEqual(
            check_position(Position(events[:-1], board, decisions=True), len(NAMES))[0], 60
        )
        with self.assertRaises(UnsupportedPosition):
            check_position(Position(events, board, decisions=True), len(NAMES))
