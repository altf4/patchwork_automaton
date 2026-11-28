"""Independent tactical expectations replayed on the production rules engine."""
import os
from pathlib import Path
import unittest

from examples.verify_tactical_scenarios import _check_witness
from patchwork_automaton.replay.tactical_setup import AUTO_PAY, Setup, apply_action, open_game, opening_decks, replay_setup
from patchwork_automaton.replay.tactical_solver import solve_combat


RUNTIME = Path(os.environ.get('TACTICAL_RUNTIME', '.local/control-runtime/runtime'))


def position(hands, lands, *, decision, turn=7):
    decks = opening_decks(RUNTIME, 17, 'P0', hands, lands)
    setup = Setup(17, 'P0', decks, [], {'family': 'combat'})
    with open_game(RUNTIME, setup) as (game, raw):
        while raw['turn'] <= turn:
            if raw['turn'] == turn and raw['decision'] == decision:
                return setup
            opts = raw['actions']
            stages = ('Keep', 'FinishOpeningHand', 'PlayLand', 'AnnounceCast', 'FinishAttackers',
                      'FinishBlockers', 'Discard', 'Pass')
            if raw['turn'] == turn and decision == 'blockers':
                stages = ('Attack', *stages)
            if raw['decision'] == 'pay_costs':
                action = AUTO_PAY
            else:
                action = next(a for kind in stages for a in opts if a['kind'] == kind)
            raw = apply_action(game, raw, action)
            setup.actions.append(action)
    raise AssertionError('Failed to set up requested declaration')


@unittest.skipUnless((RUNTIME / 'librustmage.so').is_file(), 'Set TACTICAL_RUNTIME to the pinned schema-227 runtime')
class CombatTests(unittest.TestCase):
    def test_equivalent_orders_all_work_without_training_a_forced_finish(self):
        setup = position([['Savannah Lions'] * 2, ['Savannah Lions']], ['Plains', 'Plains'], decision='attackers')
        with replay_setup(RUNTIME, setup) as (game, raw):
            result = solve_combat(game, raw)
            self.assertEqual(result['status'], 'verified')
            self.assertEqual(result['categories'], ['attack_all'])
            self.assertEqual(result['accepted_actions'], [a for a in raw['actions'] if a['kind'] == 'Attack'])
            self.assertEqual(result['accepted_actions'], result['labels'][0]['accepted_actions'])
            self.assertEqual(game.observe(raw['actor'])['revision'], raw['revision'])
            after = _check_witness(game, raw, result)
            self.assertEqual(after['turn'], raw['turn'] + 1)
            self.assertTrue(all(len(l['accepted_actions']) < len(l['graded_actions']) for l in result['labels']))

    def test_hold_or_make_a_profitable_block_against_best_reply(self):
        for decision, expected in [('attackers', 'FinishAttackers'), ('blockers', 'Block')]:
            with self.subTest(decision=decision):
                setup = position([['Savannah Lions'], ['Hill Giant']], ['Plains', 'Mountain'], decision=decision, turn=11)
                with replay_setup(RUNTIME, setup) as (game, raw):
                    result = solve_combat(game, raw, horizon='current_combat')
                    self.assertEqual(result['status'], 'verified')
                    self.assertEqual([a['kind'] for a in result['accepted_actions']], [expected])
                    if expected == 'Block':
                        self.assertEqual(result['categories'], ['win_block'])

    def test_return_attack_changes_a_correct_declaration(self):
        # The flyer deals two unopposed now. If it attacks, the 3/3 can return
        # for three. Keeping both creatures untapped threatens a double block.
        setup = position([['Piranha Fly', 'Savannah Lions'], ['Hill Giant']],
                         [['Island', 'Plains'], 'Mountain'], decision='attackers', turn=11)
        with replay_setup(RUNTIME, setup) as (game, raw):
            names = {c['id']: c['name'] for c in raw['objects']}
            now = solve_combat(game, raw, horizon='current_combat')
            later = solve_combat(game, raw, horizon='return_attack')
            self.assertEqual([names[a['card']] for a in now['accepted_actions']], ['Piranha Fly'])
            self.assertEqual(later['accepted_actions'], [{'kind': 'FinishAttackers'}])

    def test_budget_failure_has_no_partial_labels_and_preserves_original(self):
        setup = position([['Savannah Lions'], ['Savannah Lions']], ['Plains', 'Plains'], decision='attackers')
        with replay_setup(RUNTIME, setup) as (game, raw):
            result = solve_combat(game, raw, max_nodes=1)
            self.assertEqual((result['status'], result['reason'], result['labels']), ('ungraded', 'search_budget', []))
            self.assertEqual(game.observe(raw['actor'])['revision'], raw['revision'])
