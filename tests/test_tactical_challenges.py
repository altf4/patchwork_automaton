import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from patchwork_automaton.replay.tactical_challenges import (
    balanced_corpus, flip_evidence, verify_challenge,
)
from patchwork_automaton.replay.tactical_setup import SetupRejected, generate_combat, replay_setup
from patchwork_automaton.replay.tactical_solver import solve_combat

RUNTIME = Path(os.environ.get('TACTICAL_RUNTIME', '.local/control-runtime/runtime'))
NATIVE = (RUNTIME / 'librustmage.so').exists()


class ChallengeTests(unittest.TestCase):
    def test_life_only_pair_requires_disjoint_legal_root_actions(self):
        a, b = {'kind': 'FinishAttackers'}, {'kind': 'Attack', 'card': 6}
        high = dict(players=[dict(life=16), dict(life=10)], revision=12, actor='P1', decision='attackers')
        low = dict(high, players=[dict(life=2), dict(life=10)], revision=16)
        first = dict(status='verified', actor='P1', decision='attackers',
                     offered_actions=[a, b], accepted_actions=[a])
        second = dict(first, accepted_actions=[b])
        self.assertEqual(flip_evidence(high, low, first, second)['life'], [16, 2])
        for raw, solution in (
            (low, dict(second, accepted_actions=[a, b])),
            (low, dict(second, offered_actions=[b])),
            (low, dict(second, accepted_actions=[{'kind': 'Block'}])),
            (low, dict(second, actor='P0')),
            (dict(low, step='EndCombat'), second),
            (dict(low, players=[dict(life=2), dict(life=8)]), second),
        ):
            with self.assertRaises(SetupRejected):
                flip_evidence(high, raw, first, solution)

    def test_challenge_verifier_checks_declared_parent_quotas(self):
        config = dict(purpose='coverage', families=['combat'], quotas=dict(training=2, validation=0, test=0))
        with TemporaryDirectory() as tmp:
            records = Path(tmp) / 'records'
            records.write_text(json.dumps(dict(variant='base', pair_kind='base', family='combat',
                                               partition='training')) + '\n')
            with self.assertRaisesRegex(ValueError, 'quotas'):
                verify_challenge(None, dict(challenge=config), records)

    @unittest.skipUnless(NATIVE, 'requires the pinned Direct runtime')
    def test_controlled_pair_replays_exactly_one_changed_field(self):
        roots, solutions = [], []
        for variant in ('base', 'pressure'):
            setup = generate_combat(RUNTIME, 4279681776113865742, decision='blockers',
                                    variant=variant, controlled_race=True)
            with replay_setup(RUNTIME, setup) as (game, raw):
                roots.append(raw)
                solutions.append(solve_combat(game, raw, horizon='current_combat'))
        self.assertEqual(flip_evidence(*roots, *solutions),
                         dict(player='P0', life=[17, 2], distinct_root_moves=2))

    @unittest.skipUnless(NATIVE, 'requires the pinned Direct runtime')
    def test_impossible_quota_leaves_no_partial_output(self):
        with TemporaryDirectory() as tmp:
            output = Path(tmp) / 'corpus'
            with self.assertRaisesRegex(ValueError, 'unmet parent quotas'):
                balanced_corpus(RUNTIME, output, families=['hand_disruption'], quotas=dict(training=2),
                                max_attempts=1)
            self.assertFalse(output.exists())
