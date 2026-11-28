"""Known contrasting actions for engine-backed resource decisions."""
import os
from pathlib import Path
import unittest

from patchwork_automaton.replay.tactical_resources import generate_resource_setup, solve_resource
from patchwork_automaton.replay.tactical_setup import replay_setup

RUNTIME = Path(os.environ.get('TACTICAL_RUNTIME', '.local/control-runtime/runtime'))


@unittest.skipUnless((RUNTIME / 'librustmage.so').exists(), 'requires the pinned Direct runtime')
class ResourceTests(unittest.TestCase):
    def check_decision(self, family, seed, kind):
        setup = generate_resource_setup(RUNTIME, seed, family)
        with replay_setup(RUNTIME, setup) as (game, raw):
            result = solve_resource(game, raw, family)
            self.assertEqual(result['status'], 'verified', result.get('reason'))
            self.assertEqual({a['kind'] for a in result['accepted_actions']}, {kind})
            self.assertEqual(result['labels'][0]['prefix'], [])
        return setup

    def test_expiring_resource_and_more_valuable_hand_spell(self):
        self.check_decision('expiring', 0, 'AnnounceExile')
        self.check_decision('expiring', 411, 'AnnounceCast')

    def test_symmetry_cast_and_hold_with_real_sacrifices(self):
        self.check_decision('symmetry', 10, 'AnnounceCast')
        self.assertEqual(self.check_decision('symmetry', 7, 'Pass').tags['resource'], 'Deadly Brew')
