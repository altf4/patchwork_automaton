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
        from patchwork_automaton.replay.tactical_card_roles import named_card
        for seed, threat, needed in ((19, 'targeted_exile', 'hexproof'), (3, 'destroy_all', 'indestructible')):
            setup = generate_protection(RUNTIME, seed)
            with self.subTest(seed=seed), replay_setup(RUNTIME, setup) as (game, raw):
                self.assertEqual(setup.tags['threat'], threat)
                result = solve_protection(game, raw)
                names = {o['id']: o['name'] for o in raw['objects']}
                self.assertEqual(result['status'], 'verified')
                self.assertTrue(result['accepted_actions'])
                for a in result['accepted_actions']:
                    self.assertEqual(a['kind'], 'AnnounceCast')
                    self.assertIn(needed, named_card(names[a['card']]).oracle_text.lower())

    def test_planeswalker_has_to_be_killable_to_beat_damage_to_player(self):
        for seed, kind in ((3, 'AttackPlaneswalker'), (2, 'Attack')):
            setup = generate_board_skill(RUNTIME, seed, 'planeswalker')
            with self.subTest(seed=seed), replay_setup(RUNTIME, setup) as (game, raw):
                result = solve_board_skill('planeswalker', game, raw)
                self.assertEqual(result['categories'], [kind])
                self.assertIn('AttackPlaneswalker', {a['kind'] for a in result['offered_actions']})

    def test_equipment_allocation_is_graded_after_native_activation(self):
        setup = generate_board_skill(RUNTIME, 0, 'equipment')
        with replay_setup(RUNTIME, setup) as (game, raw):
            result = solve_board_skill('equipment', game, raw)
            self.assertEqual(result['status'], 'verified')
            self.assertEqual(raw['decision'], 'targets')
            self.assertEqual(len(result['offered_actions']), 2)
            self.assertTrue(result['accepted_actions'])

    def test_exchange_families_support_opposite_decisions(self):
        from patchwork_automaton.replay.tactical_setup import SetupRejected
        examples = {
            'anthem': ((4, 15, 1, 11, 5, 31), {'remove_other', 'remove_anthem'}),
            'modes': ((3, 38, 51, 68, 4), {'0', '1'}),
            'sacrifice': ((1, 10, 12, 24, 58), {'Pass', 'AnnounceActivate'}),
            'second_spell': ((10, 13, 15, 17), {'AnnounceCast', 'Pass'}),
        }
        for family, (seeds, expected) in examples.items():
            seen = set()
            for seed in seeds:
                try:
                    setup = generate_exchange(RUNTIME, seed, family)
                except SetupRejected:
                    continue
                with replay_setup(RUNTIME, setup) as (game, raw):
                    result = solve_exchange(family, game, raw)
                if result['status'] == 'verified' and result['labels'] and len(result['categories']) == 1:
                    seen.update(result['categories'])
                if expected <= seen:
                    break
            with self.subTest(family=family):
                self.assertTrue(expected <= seen, seen)

    def test_interior_x_is_graded_in_the_full_native_domain(self):
        setup = generate_stack_choice(RUNTIME, 0, 'x')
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

    def test_x_funding_follows_the_generated_spell_and_untapped_basics(self):
        from patchwork_automaton.replay.tactical_card_roles import named_card
        from patchwork_automaton.replay.tactical_setup import BASIC_LANDS
        colors = set()
        for seed in (0, 2):
            setup = generate_stack_choice(RUNTIME, seed, 'x')
            with replay_setup(RUNTIME, setup) as (game, raw):
                spell = named_card(setup.tags['interaction'])
                colors.update(spell.lands)
                sources = [o for o in raw['objects'] if o['controller'] == raw['actor']
                           and o['zone'] == 'Battlefield' and o['name'] in BASIC_LANDS and not o['tapped']]
                maximum = (len(sources) - spell.mana_value) // spell.mana_cost.count('{X}')
                result = solve_stack_choice('x', game, raw)
                self.assertEqual(result['unfundable_range']['minimum'], maximum + 1)
                self.assertEqual({a['value'] for a in result['offered_actions']}, set(range(maximum + 1)))
        self.assertGreaterEqual(len(colors), 2)

    def test_scaled_buff_trigger_changes_order_with_its_partner(self):
        for seed, expected in ((0, 'place_scaled_buff_first'), (1, 'place_other_trigger_first')):
            setup = generate_stack_choice(RUNTIME, seed, 'trigger_order')
            with self.subTest(seed=seed), replay_setup(RUNTIME, setup) as (game, raw):
                self.assertEqual(raw['decision'], 'order_triggers')
                result = solve_stack_choice('trigger_order', game, raw)
                self.assertEqual(result['categories'], [expected])
                self.assertEqual(len(result['accepted_actions']), 1)

    def test_deployment_phase_depends_on_current_combat_impact(self):
        for seed, good, step in ((4, 'develop', 'Main1'), (19, 'develop', 'Main1'), (33, 'Pass', 'Main2')):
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
                self.assertEqual(casts, [(setup.tags['held'][0], step)])

    def test_matching_removal_to_attackers_and_preserving_an_unused_answer(self):
        # Held cards are [damage, unrestricted answer]. The opposing bodies
        # are [in damage range, too large for damage] independently of identity.
        examples = ((2, ['use_burn', 'use_flexible_answer'], [(0,0),(1,1)]),
                    (9, ['use_flexible_answer'], [(1,1)]),
                    (62, ['use_burn'], [(0,0)]))
        for seed, good, assignments in examples:
            setup = generate_turn_choice(RUNTIME, seed, 'answer_allocation')
            held = setup.tags['held']
            threats = next(hand for hand in setup.tags['roles'] if hand != held)
            expected_pairs = {held[spell]: threats[body] for spell, body in assignments}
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
        from patchwork_automaton.replay.tactical_spells import menu_version
        with menu_version(1):
            self.assertEqual(_equipment_moves(view, ()), [moves[0], moves[2]])
        # An unknown permanent may produce mana or change an equip cost.
        self.assertEqual(_equipment_moves(view, ()), moves)
        view['objects'][1]['name'] = 'Savannah Lions'
        view['players'][0]['mana'][0] = 1
        self.assertEqual(_equipment_moves(view, ()), [moves[0], moves[2]])
        view['players'][0]['mana'][0] = 2
        self.assertEqual(_equipment_moves(view, ()), moves)
