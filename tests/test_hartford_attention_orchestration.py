"""Admission and audit gates for the fresh, sequential attention experiment."""
import importlib.util
import fcntl
from copy import deepcopy
from contextlib import nullcontext
import json
from pathlib import Path
import subprocess
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch


OPS = Path(__file__).resolve().parents[1] / 'docs/benchmarks/hartford-identity-attention-ab-2026-11-04'


def load_suite():
    spec = importlib.util.spec_from_file_location('attention_orchestration_audit', OPS / 'audit_training.py')
    audit = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(audit)
    spec = importlib.util.spec_from_file_location('attention_orchestration_suite', OPS / 'run_suite.py')
    suite = importlib.util.module_from_spec(spec)
    with patch.dict(sys.modules, {'audit_training': audit}):
        spec.loader.exec_module(suite)
    return suite


class AttentionOrchestrationTests(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)
        self.suite = load_suite()
        self.events = []
        self.launch = dict(project=str(self.root / 'project'), arms={}, evaluations={},
                           training_audit=str(self.root / 'training-audit.json'))
        for name in ('control', 'attention'):
            output = self.root / name
            output.mkdir()
            (output / 'report.json').write_text(json.dumps({'status': 'prepared'}))
            self.launch['arms'][name] = dict(output=str(output), command=['train-' + name])
        for name in ('head-to-head', 'control-vs-parent', 'attention-vs-parent'):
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
                patch.object(self.suite, 'validate_matched_configs'), \
                patch.object(self.suite.subprocess, 'run', side_effect=subprocess_side_effect or self.run_subprocess):
            self.suite.main()

    def test_all_three_panels_wait_for_both_individual_and_combined_audits(self):
        self.invoke()
        self.assertEqual(self.events, [
            'train:control', 'audit:control', 'train:attention', 'audit:attention', 'audit:both',
            'evaluate:head-to-head', 'evaluate:control-vs-parent', 'evaluate:attention-vs-parent'])
        progress = json.loads((self.root / 'progress.json').read_text())
        self.assertEqual((progress['status'], progress['collection_games'], progress['evaluation_games']),
                         ('complete', 100000, 30000))

    def test_training_or_audit_failure_blocks_all_endpoint_games(self):
        for failure in ('train:control', 'audit:control', 'train:attention', 'audit:attention', 'audit:both'):
            with self.subTest(failure=failure):
                self.events.clear()
                for name in ('control', 'attention'):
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

    def test_an_existing_orchestrator_lock_prevents_a_duplicate_launch(self):
        with (self.root / 'orchestrator.lock').open('a') as lock:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            with self.assertRaises(BlockingIOError):
                self.invoke()
        self.assertEqual(self.events, [])


class MatchedConfigTests(unittest.TestCase):
    def setUp(self):
        spec = importlib.util.spec_from_file_location('attention_training_audit', OPS / 'audit_training.py')
        self.audit = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(self.audit)
        common = dict(skip_evaluations=True, rounds=50, opponent_recipe='diverse',
            advantage_estimator='monte-carlo', gae_lambda=.95, advantage_gamma=1.,
            critic_target='terminal_outcome', continuation_profile='attention-ab-v1',
            attention_width=32, attention_heads=2, attention_seed=562611040,
            seed=552611040000, learning_rate=.0003, entropy_weight=.01,
            fork={'parent_hashes': {'policy.keras': 'same-parent'}})
        self.launch = {'arms': {
            'control': {'config': dict(deepcopy(common), attention_arm='control',
                architecture='compact-identity-standard-v2', initialization='continue_full_identity_checkpoint')},
            'attention': {'config': dict(deepcopy(common), attention_arm='attention',
                architecture='compact-attention-standard-v1', initialization='expand_identity_preserve_adam_rng')},
        }}

    def test_only_the_approved_architecture_and_initialization_differences_are_allowed(self):
        self.audit.validate_matched_configs(self.launch)
        changes = [('learning_rate', .1), ('entropy_weight', .5), ('seed', 5),
            ('advantage_estimator', 'gae'), ('gae_lambda', .99),
            ('architecture', 'compact-identity-standard-v2'),
            ('initialization', 'random'), ('attention_width', 64), ('attention_heads', 4),
            ('attention_seed', 7), ('attention_arm', 'control'), ('skip_evaluations', False)]
        for field, value in changes:
            bad = deepcopy(self.launch)
            bad['arms']['attention']['config'][field] = value
            with self.subTest(field=field), self.assertRaises(ValueError):
                self.audit.validate_matched_configs(bad)
        bad = deepcopy(self.launch)
        bad['arms']['attention']['config']['fork']['parent_hashes']['policy.keras'] = 'different'
        with self.assertRaises(ValueError):
            self.audit.validate_matched_configs(bad)


class OpponentConversionAuditTests(unittest.TestCase):
    def test_recomputes_conversion_and_rejects_changed_missing_or_extra_records(self):
        spec = importlib.util.spec_from_file_location('attention_conversion_audit', OPS / 'audit_training.py')
        audit = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(audit)
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            config = dict(attention_width=32, attention_heads=2, attention_seed=562611040,
                          fork={'external_opponents': {}})
            directory = root / 'attention-opponents'
            directory.mkdir()
            for version in ('1025', '1050', '1075'):
                parent = root / ('parent-' + version)
                parent.mkdir()
                (parent / 'policy.keras').write_text('identity-' + version)
                config['fork']['external_opponents'][version] = dict(path=str(parent),
                    hashes={'policy.keras': audit.sha(parent / 'policy.keras')})
                record = audit.opponent_conversion_record(config, version,
                    {'exact_shared_arrays': True}, 'converted-' + version)
                (directory / (version + '.json')).write_text(json.dumps(record))

            def convert(model, config, *, evidence):
                evidence.update(exact_shared_arrays=True)
                return SimpleNamespace(get_weights=lambda: 'converted-' + model)

            fake_modules = {
                'patchwork_automaton.neural.devices': SimpleNamespace(device_scope=lambda _: nullcontext()),
                'patchwork_automaton.neural.standard_policy': SimpleNamespace(StandardPolicy=SimpleNamespace(
                    load=lambda path: SimpleNamespace(model=path.parent.name.removeprefix('parent-')))),
                'patchwork_automaton.neural.inference_processes': SimpleNamespace(weights_digest=lambda value: value),
                'patchwork_automaton.rl.hartford_attention': SimpleNamespace(compatible_opponent=convert),
            }
            with patch.dict(sys.modules, fake_modules):
                result = audit.audit_opponent_conversions(root, config)
                self.assertEqual(len(result['files']), 3)
                self.assertTrue(result['original_identity_functions_preserved'])
                target = directory / '1050.json'
                original = target.read_text()
                for field, value in [('derived_weights_sha256', 'wrong'),
                                     ('checkpoint_sha256', 'wrong'), ('transfer', {'exact_shared_arrays': False})]:
                    changed = json.loads(original)
                    changed[field] = value
                    target.write_text(json.dumps(changed))
                    with self.subTest(field=field), self.assertRaises(ValueError):
                        audit.audit_opponent_conversions(root, config)
                target.write_text(original)
                extra = directory / '1099.json'
                extra.write_text(original)
                with self.assertRaises(ValueError):
                    audit.audit_opponent_conversions(root, config)
                extra.unlink()
                target.unlink()
                with self.assertRaises(ValueError):
                    audit.audit_opponent_conversions(root, config)


if __name__ == '__main__':
    unittest.main()
