"""Production-wide split, restart, and mechanism guarantees."""
from pathlib import Path
import json
import os
import tempfile
import unittest
from unittest.mock import patch

from examples.produce_tactical_curriculum import check_mechanisms, main
from examples.verify_tactical_scenarios import verify
from patchwork_automaton.replay.tactical_combo import FAMILIES

RUNTIME = Path(os.environ.get('TACTICAL_RUNTIME', '.local/control-runtime/runtime'))


class ProductionTests(unittest.TestCase):
    def config(self, seed):
        return dict(families=FAMILIES, holdout_card_seed=seed, pilot_training=100, validation=100, test=100)

    @patch('examples.produce_tactical_curriculum.certified', return_value=True)
    def test_reserving_an_entire_mechanism_is_rejected(self, _):
        with self.assertRaisesRegex(ValueError, 'life_feedback.*spell_copy'):
            check_mechanisms(None, self.config(31))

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
