import os
from pathlib import Path
import unittest

from patchwork_automaton.replay.tactical_etb_removal import generate_etb_removal, solve_etb_removal
from patchwork_automaton.replay.tactical_etb_roles import AWAKEN
from patchwork_automaton.replay.tactical_setup import AUTO_PAY, apply_action, replay_setup


RUNTIME = Path(os.environ.get('TACTICAL_RUNTIME', '.local/control-runtime/runtime'))


@unittest.skipUnless((RUNTIME / 'librustmage.so').is_file(), 'Requires the pinned native Direct runtime')
class EntryRemovalTests(unittest.TestCase):
    def test_awaken_first_chapter_destroys_itself_on_opposing_lands_only(self):
        setup = generate_etb_removal(RUNTIME, 0, source_name=AWAKEN, structure='lands_only')
        self.assertEqual(setup.tags['source'], AWAKEN)
        with replay_setup(RUNTIME, setup) as (game, root):
            score = solve_etb_removal(game, root)
            self.assertEqual(score['accepted_actions'], [dict(kind='Pass')])
            card = next(o['id'] for o in root['objects'] if o['name'] == AWAKEN)
            self.assertFalse(any(o['zone'] == 'Battlefield' and o['kinds'] & 2 == 0 for o in root['objects']))
            # Take the losing branch. The spell resolves before the chapter asks
            # for a target, and the Saga itself is its only legal target.
            view = apply_action(game, root, dict(kind='AnnounceCast', card=card))
            steps = []
            for _ in range(16):
                obj = next(o for o in view['objects'] if o['id'] == card)
                if obj['zone'] == 'Graveyard':
                    break
                if view['decision'] == 'targets':
                    options = [a for a in view['actions'] if a['kind'] != 'Concede']
                    self.assertEqual(obj['zone'], 'Battlefield')
                    self.assertEqual(options, [dict(kind='ChooseTarget', target={'Card': card})])
                    move = options[0]
                else:
                    move = AUTO_PAY if view['decision'] == 'pay_costs' else dict(kind='Pass')
                steps.append(move['kind'])
                view = apply_action(game, view, move)
            self.assertIn('ChooseTarget', steps)
            self.assertEqual(obj['zone'], 'Graveyard')

    def test_awaken_aims_at_an_enemy_with_targets_on_both_sides(self):
        setup = generate_etb_removal(RUNTIME, 1, source_name=AWAKEN, structure='competing_targets')
        self.assertEqual(setup.tags['source'], AWAKEN)
        with replay_setup(RUNTIME, setup) as (game, root):
            grade = solve_etb_removal(game, root)
            self.assertEqual(grade['categories'], ['AnnounceCast'])
            label = next(l for l in grade['labels'] if l['decision'] == 'targets')
            legal = {m['target']['Card'] for m in label['graded_actions'] if m['kind'] == 'ChooseTarget'}
            objects = {o['id']: o for o in root['objects']}
            self.assertTrue(any(objects[k]['name'] == AWAKEN for k in legal))
            self.assertTrue(all(objects[m['target']['Card']]['controller'] != root['actor']
                                for m in label['accepted_actions']))

    def test_same_creature_can_be_held_cast_for_trigger_or_cast_to_block(self):
        for scene, expected in (('ineligible_permanent', 'Pass'), ('opposing_victim', 'AnnounceCast'),
                                ('lethal_attacker', 'AnnounceCast')):
            with self.subTest(scene=scene):
                setup = generate_etb_removal(RUNTIME, 0, source_name='Chomping Changeling', structure=scene)
                self.assertEqual(setup.tags['source'], 'Chomping Changeling')
                with replay_setup(RUNTIME, setup) as (game, root):
                    grade = solve_etb_removal(game, root)
                    self.assertEqual(grade['categories'], [expected])
                    if scene == 'opposing_victim':
                        target = next(l for l in grade['labels'] if l['decision'] == 'targets')
                        self.assertEqual([a['kind'] for a in target['accepted_actions']], ['ChooseTarget'])
                        self.assertIn(dict(kind='FinishTargets'), target['graded_actions'])
                    if scene == 'lethal_attacker':
                        block = next(l for l in grade['labels'] if l['decision'] == 'blockers')
                        self.assertEqual(block['accepted_actions'][0]['kind'], 'Block')
                        self.assertFalse(any(a['kind'] == 'ChooseTarget' for a in grade['witness']))

                        def pass_and_take_attack(view, options):
                            if view['actor'] != root['actor']:
                                attack = next((a for a in options if a['kind'] == 'Attack'), None)
                                if attack is not None:
                                    return attack
                            return next((a for a in options if a['kind'] == 'Pass'), options[0])

                        line = solve_etb_removal(game, root, select_action=pass_and_take_attack)
                        self.assertEqual(line['native_outcome'], {'Winner': 'P0'})
                        self.assertEqual(root['actor'], 'P1')

    def test_reclamation_sage_uses_mandatory_target_and_optional_destruction(self):
        setup = generate_etb_removal(RUNTIME, 0, source_name='Reclamation Sage', structure='opposing_victim')
        with replay_setup(RUNTIME, setup) as (game, root):
            grade = solve_etb_removal(game, root)
            self.assertEqual(grade['categories'], ['AnnounceCast'])
            kinds = [a['kind'] for a in grade['witness']]
            self.assertLess(kinds.index('ChooseTarget'), kinds.index('ChooseOptional'))
            effect = next(l for l in grade['labels'] if l['decision'] == 'optional_effect')
            self.assertEqual(effect['accepted_actions'], [dict(kind='ChooseOptional', accept=True)])
            self.assertIn(dict(kind='ChooseOptional', accept=False), effect['graded_actions'])
