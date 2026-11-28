import os
from pathlib import Path
import unittest

from patchwork_automaton.replay.tactical_setup import replay_setup
from patchwork_automaton.replay.tactical_zones import generate_zone_setup, solve_zone

RUNTIME = Path(os.environ.get('TACTICAL_RUNTIME', '.local/control-runtime/runtime'))


@unittest.skipUnless((RUNTIME / 'librustmage.so').exists(), 'requires the pinned Direct runtime')
class ZoneTests(unittest.TestCase):
    def grade(self, family, seed):
        setup = generate_zone_setup(RUNTIME, seed, family)
        with replay_setup(RUNTIME, setup) as (game, raw):
            result = solve_zone(game, raw, family)
            self.assertEqual(result['status'], 'verified', result.get('reason'))
            return raw, result

    def test_library_clock_rewards_casting_and_passing(self):
        self.assertEqual(self.grade('library_clock', 4)[1]['categories'], ['cast draw spell'])
        self.assertEqual(self.grade('library_clock', 0)[1]['categories'], ['hold draw spell'])

    def test_library_clock_can_compare_two_draw_spells_at_the_same_native_root(self):
        raw, result = self.grade('library_clock', 1)
        names = {o['id']: o['name'] for o in raw['objects']}
        offered = {names[a['card']] for a in result['offered_actions'] if a['kind'] == 'AnnounceCast'}
        accepted = {names[a['card']] for a in result['accepted_actions'] if a['kind'] == 'AnnounceCast'}
        self.assertEqual(len(offered), 2)
        self.assertEqual(len(accepted), 1)

    def test_library_clock_reaches_real_damage_and_an_opposing_attacker(self):
        raw, result = self.grade('library_clock', 7)
        enemy = [o for o in raw['objects'] if o['zone'] == 'Battlefield' and o['kinds'] & 1
                 and o['controller'] != raw['actor']]
        self.assertTrue(enemy)
        self.assertLess(raw['players'][int(raw['actor'][1])]['life'], 20)
        self.assertEqual(result['categories'], ['hold draw spell'])

    def test_disruption_candidates_are_revealed_at_the_current_boundary(self):
        raw, result = self.grade('hand_disruption', 11)
        visible = {ref['card'] for ref in raw['known_hand']}
        self.assertEqual(raw['decision'], 'revealed_discard')
        self.assertTrue(all(a['object']['card'] in visible for a in result['offered_actions']))
        self.assertLess(len(result['accepted_actions']), len(result['offered_actions']))
        self.assertEqual([label['prefix'] for label in result['labels']], [[]])

    def test_reanimation_candidates_differ_in_evasion_and_size(self):
        for seed, expected in [(2, 'return ground creature'), (5, 'return reach creature')]:
            raw, result = self.grade('graveyard', seed)
            targets = {a['target']['Card'] for a in result['accepted_actions']}
            self.assertTrue(targets)
            self.assertTrue(all(o['zone'] == 'Graveyard' for o in raw['objects'] if o['id'] in targets))
            self.assertEqual(result['categories'], [expected])

    def test_bounce_works_from_either_side_of_combat(self):
        self.assertEqual(self.grade('bounce', 5)[1]['categories'], ['return opposing creature'])
        self.assertEqual(self.grade('bounce', 56)[1]['categories'], ['return own creature'])
        # The same burn-on-the-stack window can require returning an attacking
        # enemy when preserving the doomed creature would lose on combat damage.
        raw, result = self.grade('bounce', 12)
        self.assertTrue(raw['stack'])
        self.assertEqual(result['categories'], ['return opposing creature'])

    def test_signatures_include_visible_zone_decisions(self):
        from patchwork_automaton.replay.tactical_dataset import describe_position, position_signature
        setup = generate_zone_setup(RUNTIME, 0, 'library_clock')
        with replay_setup(RUNTIME, setup) as (_, raw):
            altered = dict(raw, players=[dict(p) for p in raw['players']])
            altered['players'][0]['library_count'] = 0
            self.assertNotEqual(position_signature(raw), position_signature(altered))
            self.assertNotEqual(describe_position(raw, setup)['structure_group'],
                                describe_position(altered, setup)['structure_group'])
        setup = generate_zone_setup(RUNTIME, 11, 'hand_disruption')
        with replay_setup(RUNTIME, setup) as (_, raw):
            selected = raw['actions'][-1]['object']['card']
            altered = dict(raw, objects=[dict(o, name='Hill Giant' if o['name'] != 'Hill Giant'
                                              else 'Goblin Piker') if o['id'] == selected else o
                                         for o in raw['objects']])
            self.assertNotEqual(position_signature(raw), position_signature(altered))
