"""The optimized redo preserves the old attempt and cannot retrain control."""
from copy import deepcopy
import importlib.util
import json
from pathlib import Path
import subprocess
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch


OPS = Path(__file__).resolve().parents[1] / 'docs/benchmarks/hartford-identity-attention-ab-2026-11-04'


def load(name):
    spec = importlib.util.spec_from_file_location('attention_redo_test_' + name, OPS / (name + '.py'))
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


class RedoPreservationTests(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)
        self.audit = load('audit_training')
        self.original = self.root / 'attention-original'
        self.original.mkdir()
        (self.original / 'report.json').write_text(json.dumps(dict(completed_games=4000)))
        (self.original / 'successful-game.json').write_text('retained outcome')
        old = self.root / 'old-project'
        new = self.root / 'new-project'
        old.mkdir();new.mkdir()
        self.relative_model = 'src/patchwork_automaton/neural/compact_attention_model.py'
        self.old_model, self.new_model = old / self.relative_model, new / self.relative_model
        self.old_model.parent.mkdir(parents=True);self.new_model.parent.mkdir(parents=True)
        self.old_model.write_text('original loop')
        self.new_model.write_text('optimized equivalent attention')
        self.previous = dict(project=str(old), source_hashes={self.relative_model: self.audit.sha(self.old_model)},
            arms={'control': dict(output=str(self.root / 'control'), config={'role': 'control'},
                                 initial_checkpoint_hashes={'policy.keras': 'control'}),
                  'attention': dict(output=str(self.original), config={'role': 'attention'},
                                   initial_checkpoint_hashes={'policy.keras': 'attention'})})
        self.previous_path = self.root / 'previous-launch.json'
        self.previous_path.write_text(json.dumps(self.previous))
        self.benchmark_path = self.root / 'benchmark.json'
        self.benchmark = {category: {variant: dict(passed=True, new_games=0, production_updates=0,
            input_games=800, initial_state={'optimizer': 'same', 'rng': 'same'},
            artifact_hashes_before_and_after={str(self.new_model): self.audit.sha(self.new_model)})
            for variant in ('reference', 'candidate')}
            for category in ('implementations', 'cpu_implementations', 'full_update')}
        self.benchmark.update(passed=True, numerical_equivalence_passed=True)
        self.benchmark_path.write_text(json.dumps(self.benchmark))
        self.guard = self.root / 'benchmark-guard'
        self.guard.mkdir()
        (self.guard / 'guard-status.json').write_text(json.dumps({'guard_exit_code': 0}))
        self.validation_path = self.root / 'validation.json'
        self.validation = dict(passed=True, numerical_equivalence_passed=True,
            model_sha256=self.audit.sha(self.new_model), benchmark=str(self.benchmark_path),
            benchmark_sha256=self.audit.sha(self.benchmark_path), guard=str(self.guard), guard_exit_code=0)
        self.validation_path.write_text(json.dumps(self.validation))
        old_files = {str(p): self.audit.sha(p) for p in self.original.rglob('*') if p.is_file()}
        self.record_path = self.root / 'redo.json'
        self.record = dict(schema=1, kind='batched-attention-full-redo-v1',
            user_authorized_full_redo=True, original_output=str(self.original),
            new_output=str(self.root / 'attention-new'), previous_launch=str(self.previous_path),
            previous_launch_sha256=self.audit.sha(self.previous_path),
            initial_checkpoint_hashes=deepcopy(self.previous['arms']['attention']['initial_checkpoint_hashes']),
            preserved_files=old_files,
            validation=dict(path=str(self.validation_path), sha256=self.audit.sha(self.validation_path)))
        self.launch = dict(project=str(new), source_hashes={self.relative_model: self.audit.sha(self.new_model)},
            engine_files={}, arms=deepcopy(self.previous['arms']),
            preserved_files=dict(old_files, **{str(self.old_model): self.audit.sha(self.old_model),
                str(self.previous_path): self.audit.sha(self.previous_path),
                str(self.validation_path): self.audit.sha(self.validation_path),
                str(self.benchmark_path): self.audit.sha(self.benchmark_path),
                str(self.guard / 'guard-status.json'): self.audit.sha(self.guard / 'guard-status.json')}))
        self.launch['arms']['control']['source_project'] = str(old)
        self.launch['arms']['attention'].update(output=self.record['new_output'], source_project=str(new))
        self.publish_record()

    def publish_record(self):
        self.record_path.write_text(json.dumps(self.record))
        digest = self.audit.sha(self.record_path)
        self.launch['attention_redo'] = dict(record=str(self.record_path), sha256=digest)
        self.launch['preserved_files'][str(self.record_path)] = digest

    def test_pins_complete_old_attempt_and_original_control_source(self):
        self.audit.verify_static(self.launch)
        evidence = self.audit.verify_attention_redo(self.launch)
        self.assertTrue(evidence['original_attempt_preserved'])
        self.assertEqual(evidence['superseded_committed_games'], 4000)
        self.assertEqual(evidence['old_attempt_games_included_in_redo'], 0)
        self.assertEqual(self.audit.arm_source_project(self.launch, 'control'), Path(self.previous['project']))

    def test_changed_or_added_old_attempt_file_blocks(self):
        path = self.original / 'successful-game.json'
        path.write_text('changed')
        with self.assertRaisesRegex(ValueError, 'preservation changed'):
            self.audit.verify_attention_redo(self.launch)
        path.write_text('retained outcome')
        (self.original / 'extra-game.json').write_text('unexpected')
        with self.assertRaisesRegex(ValueError, 'inventory'):
            self.audit.verify_attention_redo(self.launch)

    def test_incomplete_old_attempt_file_map_blocks(self):
        self.record['preserved_files'].pop(str(self.original / 'successful-game.json'))
        self.publish_record()
        with self.assertRaisesRegex(ValueError, 'inventory'):
            self.audit.verify_attention_redo(self.launch)

    def test_reusing_old_output_or_changing_initial_state_or_protocol_blocks(self):
        for change in ('output', 'cp0', 'config', 'control-source'):
            with self.subTest(change=change):
                bad = deepcopy(self.launch)
                if change == 'output':
                    bad['arms']['attention']['output'] = str(self.original)
                elif change == 'cp0':
                    bad['arms']['attention']['initial_checkpoint_hashes']['policy.keras'] = 'different'
                elif change == 'config':
                    bad['arms']['attention']['config']['seed'] = 99
                else:
                    bad['arms']['control']['source_project'] = bad['project']
                with self.assertRaises(ValueError):
                    self.audit.verify_attention_redo(bad)

    def test_missing_authorization_or_failed_validation_blocks(self):
        self.record['user_authorized_full_redo'] = False
        self.publish_record()
        with self.assertRaisesRegex(ValueError, 'authorization'):
            self.audit.verify_attention_redo(self.launch)
        self.record['user_authorized_full_redo'] = True
        self.validation_path.write_text(json.dumps({'passed': False}))
        digest = self.audit.sha(self.validation_path)
        self.record['validation']['sha256'] = digest
        self.launch['preserved_files'][str(self.validation_path)] = digest
        self.publish_record()
        with self.assertRaisesRegex(ValueError, 'validation'):
            self.audit.verify_attention_redo(self.launch)

    def test_changed_amendment_previous_launch_and_validation_hashes_block(self):
        for path in (self.record_path, self.previous_path, self.validation_path):
            with self.subTest(path=path):
                original = path.read_bytes()
                path.write_bytes(original + b' ')
                with self.assertRaises(ValueError):
                    self.audit.verify_attention_redo(self.launch)
                path.write_bytes(original)

    def test_validation_must_bind_exact_model_code_and_full_benchmark_inputs(self):
        for change in ('validation-model', 'benchmark-model', 'optimizer-state', 'incomplete-update'):
            with self.subTest(change=change):
                validation = deepcopy(self.validation)
                benchmark = deepcopy(self.benchmark)
                if change == 'validation-model':
                    validation['model_sha256'] = 'another-model'
                elif change == 'benchmark-model':
                    benchmark['implementations']['candidate']['artifact_hashes_before_and_after'][str(self.new_model)] = 'another-model'
                elif change == 'optimizer-state':
                    benchmark['full_update']['candidate']['initial_state']['optimizer'] = 'different'
                else:
                    benchmark['full_update'].pop('reference')
                self.benchmark_path.write_text(json.dumps(benchmark))
                validation['benchmark_sha256'] = self.audit.sha(self.benchmark_path)
                self.launch['preserved_files'][str(self.benchmark_path)] = validation['benchmark_sha256']
                self.validation_path.write_text(json.dumps(validation))
                digest = self.audit.sha(self.validation_path)
                self.record['validation']['sha256'] = digest
                self.launch['preserved_files'][str(self.validation_path)] = digest
                self.publish_record()
                with self.assertRaises(ValueError):
                    self.audit.verify_attention_redo(self.launch)


class RedoOrchestrationTests(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)
        self.audit = load('audit_training')
        self.evaluation = load('evaluate')
        with patch.dict(sys.modules, {'audit_training': self.audit, 'evaluate': self.evaluation}):
            self.suite = load('redo_suite')
        self.launch = dict(output=str(self.root), project=str(self.root / 'project'),
            control=str(self.root / 'new-launch'), training_audit=str(self.root / 'new-training-audit.json'),
            arms={'control': {'command': ['train-control']}, 'attention': {'command': ['train-attention']}},
            evaluations={name: {'script': str(OPS / 'evaluate.py')} for name in self.evaluation.COMPARISONS})
        Path(self.launch['control']).mkdir()
        self.events = []
        self.redo = {'original_output': str(self.root / 'old-attention')}

    def run_subprocess(self, command, **kwargs):
        if command[0].startswith('train-'):
            self.events.append(command[0])
        elif Path(command[1]).name == 'audit_training.py':
            name = command[command.index('--arm') + 1] if '--arm' in command else 'both'
            self.events.append('audit-' + name)
        else:
            self.events.append('evaluate-' + command[command.index('--comparison') + 1])
        return SimpleNamespace(stdout=json.dumps(dict(passed=True, attention_redo=self.redo)))

    def invoke(self, side_effect=None):
        with patch.object(self.suite, 'verify_redo_admission', return_value=self.redo), \
                patch.object(self.suite, 'verify_static'), \
                patch.object(self.suite.subprocess, 'run', side_effect=side_effect or self.run_subprocess):
            self.suite.run_suite(self.launch, self.root / 'launch.json')

    def test_only_attention_trains_and_every_endpoint_waits_for_all_audits(self):
        self.invoke()
        self.assertEqual(self.events, ['audit-control', 'train-attention', 'audit-attention', 'audit-both',
            'evaluate-head-to-head', 'evaluate-control-vs-parent', 'evaluate-attention-vs-parent'])
        final = json.loads((Path(self.launch['control']) / 'suite-progress.json').read_text())
        self.assertTrue(final['superseded_attention_games_excluded'])
        self.assertEqual(final['collection_games'], 100000)

    def test_failure_or_missing_redo_evidence_blocks_endpoint(self):
        def fail(command, **kwargs):
            result = self.run_subprocess(command, **kwargs)
            if self.events[-1] == 'audit-control':
                return SimpleNamespace(stdout=json.dumps({'passed': True}))
            return result
        with self.assertRaisesRegex(ValueError, 'provenance'):
            self.invoke(fail)
        self.assertEqual(self.events, ['audit-control'])

    def test_training_and_all_audit_failures_block_every_endpoint(self):
        for event in ('audit-control', 'train-attention', 'audit-attention', 'audit-both'):
            with self.subTest(event=event):
                self.events.clear()
                for filename in ('control-audit-recheck.json', 'attention-audit.json'):
                    (Path(self.launch['control']) / filename).unlink(missing_ok=True)
                Path(self.launch['training_audit']).unlink(missing_ok=True)

                def fail(command, **kwargs):
                    value = self.run_subprocess(command, **kwargs)
                    if self.events[-1] == event:
                        raise subprocess.CalledProcessError(1, command)
                    return value

                with self.assertRaises(subprocess.CalledProcessError):
                    self.invoke(fail)
                self.assertFalse(any(name.startswith('evaluate-') for name in self.events))
                self.assertNotIn('train-control', self.events)

    def test_existing_audit_is_never_overwritten(self):
        target = Path(self.launch['control']) / 'control-audit-recheck.json'
        target.write_text('original evidence')
        with self.assertRaises(FileExistsError):
            self.invoke()
        self.assertEqual(target.read_text(), 'original evidence')
        self.assertNotIn('train-attention', self.events)

    def test_endpoint_protocol_unchanged_and_both_old_new_outputs_must_be_empty(self):
        previous = dict(guard='old-guard', evaluations={})
        launch = dict(guard='new-guard', evaluations={})
        for name, values in self.evaluation.COMPARISONS.items():
            common = dict(values, games=10000, workers=48, runners=2, inference_processes=2,
                          opponent_inference_processes=2, game_timeout=20, max_turns=50, max_decisions=6000)
            previous['evaluations'][name] = dict(common, guard='old-guard', script='old.py',
                output=str(self.root / ('old-' + name)))
            launch['evaluations'][name] = dict(common, guard='new-guard', script='new.py',
                output=str(self.root / ('new-' + name)))
        launch['evaluation'] = launch['evaluations']['head-to-head']
        self.suite.verify_panels(launch, previous)
        old = Path(previous['evaluations']['control-vs-parent']['output'])
        old.mkdir();(old / 'game.json').write_text('retained')
        with self.assertRaisesRegex(ValueError, 'artifacts'):
            self.suite.verify_panels(launch, previous)
        self.assertEqual((old / 'game.json').read_text(), 'retained')


if __name__ == '__main__':
    unittest.main()
