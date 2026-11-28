"""Reachability, privacy, and sibling checks against the deployed Direct runtime."""
import os
from pathlib import Path
import unittest

from patchwork_automaton.replay.tactical_setup import (
    BASIC_LANDS, Setup, combat_board, generate_combat, open_game, opening_decks, replay_setup,
)

RUNTIME = Path(os.environ.get('TACTICAL_RUNTIME', '.local/control-runtime/runtime'))


@unittest.skipUnless((RUNTIME / 'librustmage.so').exists(), 'requires the pinned Direct runtime')
class TacticalSetupTests(unittest.TestCase):
    def test_opening_recipe_gives_both_seats_their_own_role_cards(self):
        hands = [['Grizzly Bears', 'Goblin Piker'], ['Piranha Fly']]
        decks = opening_decks(RUNTIME, 751, 'P1', hands, [('Forest', 'Mountain'), 'Island'])
        with open_game(RUNTIME, Setup(751, 'P1', decks, [], {})) as (game, raw):
            self.assertEqual(raw['viewer'], raw['actor'])
            for i, hand in enumerate(hands):
                seat = f'P{i}'
                visible = [o for o in game.observe(seat)['objects'] if o['zone'] == 'Hand']
                self.assertEqual({o['owner'] for o in visible}, {seat})
                self.assertCountEqual([o['name'] for o in visible if o['name'] not in BASIC_LANDS], hand)
                self.assertCountEqual([card for card in decks[i] if card not in BASIC_LANDS], hand)

    def test_replay_keeps_the_private_menu_and_both_siblings(self):
        generated = generate_combat(RUNTIME, 1)
        restored = Setup.from_dict(generated.to_dict())
        swap = generate_combat(RUNTIME, 1, variant='seat_swap')
        pressure = generate_combat(RUNTIME, 1, variant='pressure')
        with replay_setup(RUNTIME, generated) as (_, original):
            for setup in (restored, pressure, swap):
                with replay_setup(RUNTIME, setup) as (game, raw):
                    self.assertEqual(raw['viewer'], raw['actor'])
                    self.assertEqual(combat_board(raw), combat_board(original))
                    for seat in ('P0', 'P1'):
                        self.assertTrue(all(o['name'] in BASIC_LANDS for o in game.observe(seat)['objects']
                                            if o['zone'] == 'Hand'))
                    if setup is restored:
                        self.assertEqual(original, raw)
        self.assertEqual(generated.tags['life'], swap.tags['life'][::-1])
        self.assertNotEqual(generated.tags['life'], pressure.tags['life'])
        self.assertEqual(generated.tags['structure'], swap.tags['structure'])
        self.assertEqual(generated.tags['role_signature'], pressure.tags['role_signature'])

    def test_requested_combat_boundary_includes_real_strategic_choices(self):
        for decision, pick in [('blockers', 'Block'), ('attackers', 'Attack')]:
            with self.subTest(decision=decision):
                setup = generate_combat(RUNTIME, 0, decision=decision)
                with replay_setup(RUNTIME, setup) as (_, raw):
                    self.assertEqual(raw['decision'], decision)
                    self.assertIn(pick, {a['kind'] for a in raw['actions']})
