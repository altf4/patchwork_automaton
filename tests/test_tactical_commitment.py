import os
from pathlib import Path
import unittest

from patchwork_automaton.replay.tactical_commitment import generate_commitment, solve_commitment
from patchwork_automaton.replay.tactical_setup import replay_setup


RUNTIME = Path(os.environ.get('TACTICAL_RUNTIME', '.local/control-runtime/runtime'))


@unittest.skipUnless((RUNTIME / 'librustmage.so').is_file(), 'Requires the pinned native Direct runtime')
class CommitmentTests(unittest.TestCase):
    def test_visible_sweeper_and_batching_each_change_whether_to_add_a_creature(self):
        for family, seed, expected in [('sweeper_commitment', 0, 'Pass'),
                                       ('sweeper_commitment', 5, 'AnnounceCast'),
                                       ('spell_batching', 79, 'AnnounceCast'),
                                       ('spell_batching', 4, 'Pass')]:
            with self.subTest(family=family, seed=seed):
                setup = generate_commitment(RUNTIME, seed, family)
                with replay_setup(RUNTIME, setup) as (game, raw):
                    result = solve_commitment(game, raw, family)
                self.assertEqual(result['status'], 'verified')
                self.assertEqual(result['categories'], [expected])
