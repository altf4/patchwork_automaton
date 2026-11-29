"""Production-wide split, restart, and mechanism guarantees."""
from pathlib import Path
import json
import os
import tempfile
import unittest
from unittest.mock import patch

from examples.produce_tactical_curriculum import check_mechanisms, connect, contains_test_package, finalize_at_cutoff, main
from examples.verify_tactical_scenarios import verify
from patchwork_automaton.replay.tactical_combo import FAMILIES
from patchwork_automaton.replay.tactical_combo_decks import packages

RUNTIME = Path(os.environ.get('TACTICAL_RUNTIME', '.local/control-runtime/runtime'))


class ProductionTests(unittest.TestCase):
    def config(self, seed):
        return dict(families=FAMILIES, holdout_card_seed=seed, pilot_training=100, validation=100, test=100)

    def test_ordinary_deck_cannot_sneak_a_heldout_package_into_training(self):
        core = next(p.names for p in packages() if int(p.key[:8], 16) % 5 == 0)
        row = dict(partition='training', diversity={}, setup=dict(decks=[list(core), ['Island']]))
        self.assertTrue(contains_test_package(row))
        row['partition'] = 'test'
        self.assertFalse(contains_test_package(row))
        row.update(partition='training', setup=dict(decks=[[core[0]], list(core[1:])]))
        self.assertFalse(contains_test_package(row))

    @patch('examples.produce_tactical_curriculum.certified', return_value=True)
    def test_reserving_an_entire_mechanism_is_rejected(self, _):
        with self.assertRaisesRegex(ValueError, 'life_feedback.*spell_copy'):
            check_mechanisms(None, self.config(31))

    def test_cutoff_never_relaxes_holdout_counts(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            config = dict(families=['stack'], full_training=3, validation=1, test=1)
            conn = connect(root, config)
            with conn:
                conn.executemany("insert into records(family,part,stage) values('stack',?,'full')",
                                 [('training',), ('test',)])
            conn.close()
            with self.assertRaisesRegex(ValueError, 'held-out quotas'):
                finalize_at_cutoff(root, config, None)
            self.assertFalse((root/'cutoff.json').exists())

    @unittest.skipUnless((RUNTIME/'librustmage.so').is_file(), 'Requires the pinned RustMage runtime')
    def test_default_split_has_working_native_packages_in_each_mechanism(self):
        check_mechanisms(RUNTIME, self.config(3))

    @unittest.skipUnless((RUNTIME/'librustmage.so').is_file(), 'Requires the pinned RustMage runtime')
    def test_resume_and_extend_preserves_pilot_and_heldout_parents(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            common = ['produce_tactical_curriculum', str(root), '--runtime', str(RUNTIME),
                      '--workers', '2', '--corpus-families', 'stack', 'combat',
                      '--pilot-training', '1', '--full-training', '3', '--validation', '1',
                      '--test', '1', '--natural-validation', '0']
            def run(stage):
                with patch('sys.argv', common + ['--stage', stage]):
                    main()
                folder = root / stage
                rows = [json.loads(line) for line in (folder/'puzzles.jsonl').read_text().splitlines()]
                return {row['parent_id']:row for row in rows}
            pilot = run('pilot')
            full = run('full')
            self.assertEqual(pilot, run('pilot'))
            self.assertEqual(full, run('full'))
            self.assertEqual(len(full), 10)
            self.assertEqual(len({r['position_signature'] for r in full.values()}), len(full))
            self.assertEqual(pilot, {p:full[p] for p in pilot})
            self.assertTrue(all(full[p]['partition'] == 'training' for p in full.keys()-pilot.keys()))
            self.assertEqual(verify(root/'full', RUNTIME)['verified_records'], len(full))

    @unittest.skipUnless((RUNTIME/'librustmage.so').is_file(), 'Requires the pinned RustMage runtime')
    def test_freeze_keeps_partial_training_and_all_pilot_holdouts(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            common = ['generator', tmp, '--runtime', str(RUNTIME), '--workers', '1',
                      '--corpus-families', 'stack', 'combat', '--pilot-training', '1', '--full-training', '3',
                      '--validation', '1', '--test', '1', '--natural-validation', '0']
            def run(*args):
                with patch('sys.argv', [*common, *args]):
                    main()
            run('--stage', 'pilot')
            run('--stage', 'full', '--families', 'combat')
            self.assertFalse((root/'full').exists())
            run('--stage', 'full', '--finalize-at-cutoff')
            original = (root/'cutoff.json').read_bytes()
            self.assertEqual(json.loads(original)['training_by_family'], {'combat': 3, 'stack': 1})
            result = json.loads((root/'full/manifest.json').read_bytes())
            self.assertEqual(result['independent_parents'], 8)
            self.assertEqual(result['challenge']['quotas'], dict(training=3, validation=1, test=1))
            self.assertEqual(verify(root/'full', RUNTIME)['verified_records'], 8)
            run('--stage', 'full', '--finalize-at-cutoff')
            self.assertEqual((root/'cutoff.json').read_bytes(), original)
            with self.assertRaisesRegex(ValueError, 'finalized'):
                run('--stage', 'full')
            (root/'cutoff.json').write_bytes(original + b' ')
            with self.assertRaisesRegex(ValueError, '[Cc]utoff'):
                verify(root/'full', RUNTIME)
