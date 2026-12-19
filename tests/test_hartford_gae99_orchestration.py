"""Admission and audit gates for the fresh, sequential GAE(.99) experiment."""
import importlib.util
import json
from pathlib import Path
import subprocess
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch


OPS = Path(__file__).resolve().parents[1] / 'docs/benchmarks/hartford-identity-gae99-ab-2026-11-04'


def load_suite():
    spec = importlib.util.spec_from_file_location('gae99_orchestration_audit', OPS / 'audit_training.py')
    audit = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(audit)
    spec = importlib.util.spec_from_file_location('gae99_orchestration_suite', OPS / 'run_suite.py')
    suite = importlib.util.module_from_spec(spec)
    with patch.dict(sys.modules, {'audit_training': audit}):
        spec.loader.exec_module(suite)
    return suite


class GAE99OrchestrationTests(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)
        self.suite = load_suite()
        self.events = []
        self.launch = dict(project=str(self.root / 'project'), arms={}, evaluations={},
                           training_audit=str(self.root / 'training-audit.json'))
        for name in ('control', 'gae'):
            output = self.root / name
            output.mkdir()
            (output / 'report.json').write_text(json.dumps({'status': 'prepared'}))
            self.launch['arms'][name] = dict(output=str(output), command=['train-' + name])
        for name in ('head-to-head', 'control-vs-parent', 'gae-vs-parent'):
            self.launch['evaluations'][name] = dict(script=str(OPS / 'evaluate.py'))
        self.path = self.root / 'launch.json'
        self.path.write_text(json.dumps(self.launch))

    def run_subprocess(self, command, **kwargs):
        if command[0].startswith('train-'):
            name = command[0][len('train-'):]
            event = 'train:' + name
            self.events.append(event)
            (self.root / name / 'report.json').write_text(json.dumps({'status': 'complete'}))
        elif Path(command[1]).name == 'audit_training.py':
            name = command[command.index('--arm') + 1] if '--arm' in command else 'both'
            self.events.append('audit:' + name)
        else:
            name = command[command.index('--comparison') + 1]
            self.events.append('evaluate:' + name)
        return SimpleNamespace(stdout=json.dumps(dict(passed=True)))

    def invoke(self, subprocess_side_effect=None):
        with patch.object(sys, 'argv', ['run_suite.py', '--launch', str(self.path)]), \
                patch.object(self.suite, 'verify_static'), \
                patch.object(self.suite.subprocess, 'run', side_effect=subprocess_side_effect or self.run_subprocess):
            self.suite.main()

    def test_all_three_panels_wait_for_both_individual_and_combined_audits(self):
        self.invoke()
        self.assertEqual(self.events, [
            'train:control', 'audit:control', 'train:gae', 'audit:gae', 'audit:both',
            'evaluate:head-to-head', 'evaluate:control-vs-parent', 'evaluate:gae-vs-parent'])
        progress = json.loads((self.root / 'progress.json').read_text())
        self.assertEqual((progress['status'], progress['collection_games'], progress['evaluation_games']),
                         ('complete', 100000, 30000))

    def test_training_or_audit_failure_blocks_all_endpoint_games(self):
        for failure in ('train:control', 'audit:control', 'train:gae', 'audit:gae', 'audit:both'):
            with self.subTest(failure=failure):
                self.events.clear()
                for name in ('control', 'gae'):
                    (self.root / name / 'report.json').write_text(json.dumps({'status': 'prepared'}))

                def fail(command, **kwargs):
                    result = self.run_subprocess(command, **kwargs)
                    if self.events[-1] == failure:
                        raise subprocess.CalledProcessError(1, command)
                    return result

                with self.assertRaises(subprocess.CalledProcessError):
                    self.invoke(fail)
                self.assertFalse(any(event.startswith('evaluate:') for event in self.events))

    def test_completed_control_is_never_retrained_by_fresh_orchestrator(self):
        (self.root / 'control/report.json').write_text(json.dumps({'status': 'complete'}))
        with self.assertRaisesRegex(ValueError, 'controlled resume'):
            self.invoke()
        self.assertEqual(self.events, [])


if __name__ == '__main__':
    unittest.main()
