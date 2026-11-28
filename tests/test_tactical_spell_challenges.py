"""Paired spell drills must flip the best concrete action on one life point."""
import os
from pathlib import Path
import unittest

from patchwork_automaton.replay.tactical_dataset import flip_evidence
from patchwork_automaton.replay.tactical_setup import replay_setup
from patchwork_automaton.replay.tactical_spell_challenges import generate_spell_challenge
from patchwork_automaton.replay.tactical_spells import _target_card, solve_spell


RUNTIME = Path(os.environ.get('TACTICAL_RUNTIME', '.local/control-runtime/runtime'))


@unittest.skipUnless((RUNTIME / 'librustmage.so').is_file(), 'Set TACTICAL_RUNTIME to the pinned schema-227 runtime')
class SpellChallengeTests(unittest.TestCase):
    def pair(self, family, seed):
        views, solutions, setups = [], [], []
        for variant in ('base', 'pressure'):
            setup = generate_spell_challenge(RUNTIME, seed, family, variant)
            with replay_setup(RUNTIME, setup) as (game, view):
                setups.append(setup)
                views.append(view)
                solutions.append(solve_spell(game, view))
        self.assertEqual(setups[0].decks, setups[1].decks)
        self.assertEqual(views[0]['actions'], views[1]['actions'])
        proof = flip_evidence(*views, *solutions)
        self.assertEqual(abs(proof['life'][0] - proof['life'][1]), 1)
        self.assertTrue(all(s['labels'] for s in solutions))
        order = sorted(range(2), key=lambda i: proof['life'][i])
        return [(views[i], solutions[i]['accepted_actions']) for i in order]

    def test_stack_burn_goes_face_only_if_lethal(self):
        for seed in (0, 1, 2):
            with self.subTest(seed=seed):
                (low, kill), (high, respond) = self.pair('stack', seed)
                self.assertEqual(low['decision'], 'targets')
                self.assertEqual(len(low['stack']), 1)
                self.assertEqual(kill, [dict(kind='ChooseTarget', target={'Player': low['active']})])
                attacker = next(o for o in high['objects'] if o['attacking'])
                self.assertEqual([_target_card(a) for a in respond], [attacker['id']])

    def test_single_life_point_changes_removal_and_pump_timing(self):
        for family, seeds in (('removal', (0, 1, 5)), ('timing', (0, 2, 3, 4))):
            cards = set()
            for seed in seeds:
                with self.subTest(family=family, seed=seed):
                    (low, act), (_, wait) = self.pair(family, seed)
                    self.assertEqual([a['kind'] for a in act], ['AnnounceCast'])
                    self.assertEqual(wait, [dict(kind='Pass')])
                    card = next(o['name'] for o in low['objects'] if o['id'] == act[0]['card'])
                    cards.add(card)
            self.assertEqual(len(cards), len(seeds))
