"""A verifier repair cannot repin history or forgive unrelated failures."""
from copy import deepcopy
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from patchwork_automaton.baselines.standard_decks import HARTFORD_DECKS
from test_hartford_gae99_evaluation import evaluation, launch, outcome


class RecoveryProvenanceTests(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)

    def write(self, name, value):
        path = self.root / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(value, sort_keys=True) + '\n')
        return path

    def failure(self):
        return dict(status='failed',
            error="ValueError('Published outcomes differ from original completed handoffs')")

    def test_historical_manifest_rebuild_uses_original_evaluator_and_preserves_bytes(self):
        original = launch()
        old_script = str(self.root / 'original-project/evaluate.py')
        original['evaluations']['control-vs-parent']['script'] = old_script
        archived_launch = self.write('archive/launch.json', original)
        config = evaluation.protocol(original, 'control-vs-parent')
        base = dict(schema=1, config=config, models={'parent': {'sha256': 'a' * 64}},
                    files={old_script: 'b' * 64}, training=False, comparison='control-vs-parent')
        planned = evaluation.schedule(config, HARTFORD_DECKS, 'a' * 64)
        manifest = dict(base, schedule_sha256=evaluation.value_sha(planned))
        manifest_path = self.write('panel/manifest.json', manifest)
        schedule_path = self.write('panel/schedule.json', planned)
        before = manifest_path.read_bytes()
        record = dict(original_launch={'path': str(archived_launch)}, historical_evaluations={
            'control-vs-parent': {'manifest': str(manifest_path), 'schedule': str(schedule_path)}})
        current = deepcopy(original)
        current['evaluations']['control-vs-parent']['script'] = str(self.root / 'new-ops/evaluate.py')
        with patch.object(evaluation, 'validate_recovery', return_value=record), \
                patch.object(evaluation, '_input_manifest', return_value=base) as build:
            self.assertEqual(evaluation.input_manifest(current, 'control-vs-parent'), base)
            build.assert_called_once_with(original, 'control-vs-parent', evaluator_path=old_script)
            self.assertEqual(manifest_path.read_bytes(), before)
            changed = deepcopy(manifest)
            changed['models']['parent']['sha256'] = 'c' * 64
            manifest_path.write_text(json.dumps(changed))
            with self.assertRaisesRegex(ValueError, 'Historical endpoint differs'):
                evaluation.input_manifest(current, 'control-vs-parent')
        # The validator rejected the alteration; it never rewrote either version.
        self.assertEqual(json.loads(manifest_path.read_text()), changed)

    def test_only_exact_pinned_verification_failure_is_resolved(self):
        config = evaluation.protocol(launch(), 'control-vs-parent')
        planned = evaluation.schedule(config, HARTFORD_DECKS, 'a' * 64)[:1]
        row = outcome(planned[0])
        self.write(f"games/game-{row['index']}.json", dict(row=row, sha256=evaluation.value_sha(row)))
        failure = self.write('failures/attempt-original.json', self.failure())
        allowed = {str(failure): evaluation.sha(failure)}
        with self.assertRaisesRegex(ValueError, 'Unresolved evaluation failures'):
            evaluation.load_results(self.root, planned)
        self.assertEqual(evaluation.load_results(self.root, planned, allowed_failures=allowed),
                         {row['index']: row})
        extra = self.write('failures/game-new.json', dict(status='failed', error='different fault'))
        with self.assertRaisesRegex(ValueError, 'Unresolved evaluation failures'):
            evaluation.load_results(self.root, planned, allowed_failures=allowed)
        extra.unlink()
        failure.write_text(json.dumps(dict(self.failure(), extra='changed evidence')))
        with self.assertRaisesRegex(ValueError, 'missing or changed'):
            evaluation.load_results(self.root, planned, allowed_failures=allowed)
        failure.write_text(json.dumps(dict(status='failed', error='gameplay failure')))
        allowed[str(failure)] = evaluation.sha(failure)
        with self.assertRaisesRegex(ValueError, 'Only the pinned post-completion'):
            evaluation.load_results(self.root, planned, allowed_failures=allowed)

    def test_recovery_record_archive_and_original_preservation_map_cannot_change(self):
        original = dict(project=str(self.root / 'training-project'), preserved_files={'old-pin': 'hash'})
        archived_launch = self.write('archive/launch.json', original)
        evidence = self.write('archive/evidence.json', {'original': True})
        ops = self.write('new-ops/evaluate.py', {'frozen': True})
        record = dict(schema=1, amendment=evaluation.RECOVERY_AMENDMENT,
            training_project=original['project'], original_launch={
                'path': str(archived_launch), 'sha256': evaluation.sha(archived_launch)},
            preserved_files={str(evidence): evaluation.sha(evidence)},
            ops_files={str(ops): evaluation.sha(ops)})
        record_path = self.write('amendment.json', record)
        current = dict(original, evaluation_recovery={
            'record': str(record_path), 'sha256': evaluation.sha(record_path)})
        changed = deepcopy(current)
        changed['preserved_files']['old-pin'] = 'replacement'
        with self.assertRaisesRegex(ValueError, 'changed training, gameplay or parent provenance'):
            evaluation.validate_recovery(changed)
        evidence.write_text('tampered archive')
        with self.assertRaisesRegex(ValueError, 'Pinned artifact changed'):
            evaluation.validate_recovery(current)
        record_path.write_text(json.dumps(dict(record, amendment='unapproved')))
        with self.assertRaisesRegex(ValueError, 'record is not pinned'):
            evaluation.validate_recovery(current)


if __name__ == '__main__':
    unittest.main()
