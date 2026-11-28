"""Exercise combat, equipment and protection decisions against real cards."""
import os
from pathlib import Path
import unittest

from patchwork_automaton.replay.tactical_board_skills import _equipment_moves, generate_board_skill, solve_board_skill
from patchwork_automaton.replay.tactical_exchanges import generate_exchange, solve_exchange
from patchwork_automaton.replay.tactical_protection import generate_protection, solve_protection
from patchwork_automaton.replay.tactical_setup import apply_action, replay_setup
from patchwork_automaton.replay.tactical_stack_choices import generate_stack_choice, solve_stack_choice
from patchwork_automaton.replay.tactical_turn_choices import generate_turn_choice, solve_turn_choice


RUNTIME = Path(os.environ.get('TACTICAL_RUNTIME', '.local/control-runtime/runtime'))


@unittest.skipUnless((RUNTIME / 'librustmage.so').is_file(), 'Set TACTICAL_RUNTIME to the pinned schema-227 runtime')
class BoardSkillsTests(unittest.TestCase):
    def test_targeted_exile_and_destruction_sweeper_need_different_protection(self):
        for seed, expected in ((2, 'Snakeskin Veil'), (3, 'Take Up the Shield')):
            setup = generate_protection(RUNTIME, seed)
            with self.subTest(seed=seed), replay_setup(RUNTIME, setup) as (game, raw):
                result = solve_protection(game, raw)
                names = {o['id']: o['name'] for o in raw['objects']}
                self.assertEqual(result['status'], 'verified')
                self.assertEqual([names[a['card']] for a in result['accepted_actions']], [expected])

    def test_planeswalker_has_to_be_killable_to_beat_damage_to_player(self):
        for seed, kind in ((8, 'AttackPlaneswalker'), (1, 'Attack')):
            setup = generate_board_skill(RUNTIME, seed, 'planeswalker')
            with self.subTest(seed=seed), replay_setup(RUNTIME, setup) as (game, raw):
                result = solve_board_skill('planeswalker', game, raw)
                self.assertEqual(result['categories'], [kind])
                self.assertIn('AttackPlaneswalker', {a['kind'] for a in result['offered_actions']})

    def test_equipment_allocation_is_graded_after_native_activation(self):
        setup = generate_board_skill(RUNTIME, 2, 'equipment')
        with replay_setup(RUNTIME, setup) as (game, raw):
            result = solve_board_skill('equipment', game, raw)
            self.assertEqual(result['status'], 'verified')
            self.assertEqual(raw['decision'], 'targets')
            self.assertEqual(len(result['offered_actions']), 2)
            self.assertTrue(result['accepted_actions'])

    def test_exchange_families_support_opposite_decisions(self):
        examples = (
            ('anthem', 0, 'remove_other'), ('anthem', 1, 'remove_anthem'),
            ('modes', 0, '1'), ('modes', 4, '0'),
            ('sacrifice', 0, 'Pass'), ('sacrifice', 6, 'AnnounceActivate'),
            ('second_spell', 2, 'AnnounceCast'), ('second_spell', 4, 'Pass'),
        )
        for family, seed, expected in examples:
            setup = generate_exchange(RUNTIME, seed, family)
            with self.subTest(family=family, seed=seed), replay_setup(RUNTIME, setup) as (game, raw):
                result = solve_exchange(family, game, raw)
                self.assertEqual(result['status'], 'verified')
                self.assertEqual(result['categories'], [expected])
                self.assertTrue(result['labels'])

    def test_interior_x_is_graded_in_the_full_native_domain(self):
        setup = generate_stack_choice(RUNTIME, 1, 'x')
        with replay_setup(RUNTIME, setup) as (game, raw):
            result = solve_stack_choice('x', game, raw)
            self.assertEqual(result['accepted_actions'], [dict(kind='ChooseX', value=1)])
            self.assertEqual(result['categories'], ['interior'])
            self.assertEqual(result['labels'][0]['x_domain']['maximum'], 2**32 - 1)
            def too_large(view, candidates):
                self.assertIsNone(candidates)
                return dict(kind='ChooseX', value=2**32 - 1)
            failed = solve_stack_choice('x', game, raw, select_action=too_large)
            self.assertEqual(failed['failure'], 'unfundable_X')
            self.assertLess(tuple(failed['score']), tuple(result['score']))

    def test_scaled_buff_trigger_changes_order_with_its_partner(self):
        for seed, expected in ((1, 'place_scaled_buff_first'), (2, 'place_other_trigger_first')):
            setup = generate_stack_choice(RUNTIME, seed, 'trigger_order')
            with self.subTest(seed=seed), replay_setup(RUNTIME, setup) as (game, raw):
                self.assertEqual(raw['decision'], 'order_triggers')
                result = solve_stack_choice('trigger_order', game, raw)
                self.assertEqual(result['categories'], [expected])
                self.assertEqual(len(result['accepted_actions']), 1)

    def test_deployment_phase_depends_on_current_combat_impact(self):
        for seed, good, name, step in ((0, 'develop', 'Empyrean Eagle', 'Main1'),
                                       (1, 'develop', 'Brazen Scourge', 'Main1'),
                                       (4, 'Pass', 'Goblin Piker', 'Main2')):
            setup = generate_turn_choice(RUNTIME, seed, 'combat_development')
            with self.subTest(seed=seed), replay_setup(RUNTIME, setup) as (game, raw):
                result = solve_turn_choice('combat_development', game, raw)
                self.assertEqual(result['categories'], [good])
                casts = []
                for action in result['witness']:
                    if action['kind'] == 'AnnounceCast':
                        source = next(o for o in raw['objects'] if o['id'] == action['card'])
                        casts.append((source['name'], raw['step']))
                    raw = apply_action(game, raw, action)
                self.assertEqual(casts, [(name, step)])

    def test_matching_removal_to_attackers_and_preserving_an_unused_answer(self):
        examples = (
            (3, ['use_burn', 'use_flexible_answer'], {'Lightning Strike': 'Grizzly Bears', 'Murder': 'Fire Elemental'}),
            (4, ['use_burn'], {'Shock': 'Swab Goblin'}),
            (5, ['use_flexible_answer'], {'Swords to Plowshares': 'Fire Elemental'}),
        )
        for seed, good, expected_pairs in examples:
            setup = generate_turn_choice(RUNTIME, seed, 'answer_allocation')
            with self.subTest(seed=seed), replay_setup(RUNTIME, setup) as (game, raw):
                result = solve_turn_choice('answer_allocation', game, raw)
                self.assertEqual(result['categories'], good)
                targets = {}
                for action in result['witness']:
                    names = {o['id']: o['name'] for o in raw['objects']}
                    if action['kind'] == 'AnnounceCast':
                        card = names[action['card']]
                    if action['kind'] == 'ChooseTarget':
                        targets[card] = names[action['target']['Card']]
                    raw = apply_action(game, raw, action)
                self.assertEqual(targets, expected_pairs)


class FundingTests(unittest.TestCase):
    def test_filter_recognizes_only_unfundable_identified_equipment(self):
        equip = dict(kind='AnnounceActivate', card=12, ability=0)
        moves = [{'kind': 'Pass'}, equip, dict(equip, card=15)]
        view = dict(decision='priority', actor='P0', players=[{'mana': [0]*6}, {}], actions=moves,
                    objects=[dict(id=12, name='Fireshrieker', controller='P0', zone='Battlefield'),
                             dict(id=15, name='Something else', controller='P0', zone='Battlefield')])
        self.assertEqual(_equipment_moves(view, ()), [moves[0], moves[2]])
        view['players'][0]['mana'][0] = 2
        self.assertEqual(_equipment_moves(view, ()), moves)
