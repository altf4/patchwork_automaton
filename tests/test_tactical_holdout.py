import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from patchwork_automaton.replay.tactical_dataset import RecordValidator, position_partition
from patchwork_automaton.replay.tactical_holdout import card_holdout, holdout_from_manifest
from patchwork_automaton.replay.tactical_setup import Setup, replay_setup


RUNTIME = Path(os.environ.get('TACTICAL_RUNTIME', '.local/control-runtime/runtime'))


class CardIdentityHoldoutTests(unittest.TestCase):
    def test_isolated_card_reservations_and_incompatible_axes(self):
        holdout = card_holdout(43)
        names = {p: next(n for n, bucket in holdout.by_name.items() if bucket == p)
                 for p in ('test', 'validation', 'training')}
        def assign(structure, combo, cards):
            meta = dict(structure_group=f'{structure:08x}', card_group=f'{combo:08x}', roles=cards)
            return position_partition(meta, holdout)
        for part, reserved in names.items():
            if part == 'training':
                continue
            self.assertEqual(assign(40, 40, [reserved, 'Island', reserved]), (part, 'card_identity_only'))
            index = 0 if part == 'test' else 6
            self.assertEqual(assign(index, 56, [reserved]), (part, 'structure_and_card_identity'))
            self.assertEqual(assign(56, index, [reserved]), (part, 'card_combination_and_card_identity'))
            self.assertEqual(assign(index, index, [reserved]), (part, 'structure_and_card_combination_and_card_identity'))
        self.assertEqual(assign(40, 40, [names['validation'], names['test']]), (None, None))
        self.assertEqual(assign(0, 40, [names['validation']]), (None, None))
        self.assertEqual(assign(40, 6, [names['test']]), (None, None))
        self.assertEqual(assign(40, 40, ['Plains', 'Forest']), ('training', 'neither'))
        meta = dict(structure_group='00000028', card_group='00000028', roles=[names['test']])
        self.assertEqual(position_partition(meta), ('training', 'neither'))

    def test_receipt_pins_rule_and_membership_and_ignores_basic_lands(self):
        policy = card_holdout(0)
        self.assertEqual(policy.receipt, holdout_from_manifest({'card_identity_holdout': policy.receipt}).receipt)
        self.assertNotEqual(policy.receipt['assignments_sha256'], card_holdout(1).receipt['assignments_sha256'])
        self.assertIsNone(holdout_from_manifest({}))
        for invalid in (dict(policy.receipt, seed=1), dict(policy.receipt, validation_percent=4), None):
            with self.assertRaisesRegex(ValueError, 'holdout'):
                holdout_from_manifest({'card_identity_holdout': invalid})
        self.assertEqual(policy.by_name['Plains'], 'training')
        basic = [name for name in policy.by_name if name.startswith('Snow-Covered')]
        self.assertTrue(all(policy.by_name[n] == 'training' for n in basic))
        for part in ('validation', 'test'):
            self.assertGreater(policy.receipt['identities_by_bucket'][part], 200)

    @unittest.skipUnless((RUNTIME/'librustmage.so').is_file(), 'requires the pinned native runtime')
    def test_native_replay_recomputes_identity_reservations_across_all_splits(self):
        from examples.verify_tactical_scenarios import verify
        from patchwork_automaton.replay.tactical_challenges import balanced_corpus
        with TemporaryDirectory() as d:
            output = Path(d)/'corpus'
            data = balanced_corpus(RUNTIME, output, families=['combat'], quotas=dict(training=2, validation=2, test=2),
                                   horizon='current_combat', seed=31, holdout_card_seed=31)
            policy = holdout_from_manifest(data)
            self.assertEqual(verify(output, RUNTIME)['independent_parents'], 6)
            rows = [json.loads(line) for line in (output/'puzzles.jsonl').read_text().splitlines()]
            self.assertEqual({r['partition'] for r in rows}, {'training', 'validation', 'test'})
            for row in rows:
                reserved = {policy.by_name[name] for deck in row['setup']['decks'] for name in deck} - {'training'}
                self.assertTrue(reserved <= {row['partition']})
            row = next(r for r in rows if r['holdout_axis'] == 'card_identity_only')
            setup = Setup.from_dict(row['setup'])
            with replay_setup(RUNTIME, setup) as (_, raw):
                with self.assertRaisesRegex(ValueError, 'partition assignment'):
                    RecordValidator(policy).check(dict(row, partition='training'), setup, raw, row['solution'])
                with self.assertRaisesRegex(ValueError, 'holdout axis'):
                    RecordValidator(policy).check(dict(row, holdout_axis='neither'), setup, raw, row['solution'])
