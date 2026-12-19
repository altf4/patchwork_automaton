"""Pinned Adam protocols, read-only audits, durable reuse, and result reporting."""
from collections import Counter
from copy import deepcopy
from datetime import datetime, timedelta
import importlib.util
import io
import json
from pathlib import Path
import shutil
import sys
import tempfile
import unittest
from unittest.mock import patch
import zipfile

import h5py
import numpy as np

from examples import train_hartford_ppo as driver
from patchwork_automaton.baselines.standard_decks import HARTFORD_DECKS
from patchwork_automaton.rl import hartford_adam_ab as adam


HERE = Path(__file__).resolve().parents[1] / 'docs/benchmarks/hartford-identity-adam-ab-2026-11-05'


def load(name):
    spec = importlib.util.spec_from_file_location('adam_ops_' + name, HERE / (name + '.py'))
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


audit = load('audit_training')
with patch.dict(sys.modules, audit_training=audit):
    evaluation = load('evaluate')
    monitor = load('monitor')
with patch.dict(sys.modules, audit_training=audit, evaluate=evaluation, monitor=monitor):
    finalizer = load('finalize')
    suite = load('run_suite')


def write(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, sort_keys=True, indent=2) + '\n')
    return audit.sha(path)


def endpoint_launch(root):
    project = root / 'project-v1'
    guard = root / 'run-guard-v1'
    result = dict(output=str(root), project=str(project), guard=str(guard), control=str(root / 'run-launch-v1'))
    result['evaluations'] = {name: dict(values, **evaluation.ENDPOINT_LIMITS, guard=str(guard),
        output=str(root / name), script=str(project / 'scripts/hartford-adam-ab/evaluate.py'))
        for name, values in evaluation.COMPARISONS.items()}
    return result


def model_archive(path, values=(1., 2.)):
    blob = io.BytesIO()
    with h5py.File(blob, 'w') as model:
        model.create_dataset('actor/weights', data=np.asarray(values, np.float32))
    with zipfile.ZipFile(path, 'w') as archive:
        archive.writestr('model.weights.h5', blob.getvalue())


def optimizers(folder, actor, critic, moment=1.):
    for filename, count, rate in (('optimizer.npz', actor, .0001), ('critic-optimizer.npz', critic, .0003)):
        np.savez(folder / filename, v0=np.asarray(count, np.int64), v1=np.asarray(rate, np.float32),
                 v2=np.full((2, 3), moment, np.float32), v3=np.full((2, 3), moment / 2, np.float32))


def prepared_launch(root):
    launch = endpoint_launch(root)
    parent = root / 'parent/checkpoints/round-0050'
    parent.mkdir(parents=True)
    model_archive(parent / 'policy.keras')
    write(parent / 'policy.manifest.json', {'architecture': 'compact-identity-standard-v2'})
    optimizers(parent, 100, 200)
    write(parent / 'state.json', dict(round=50, config={}, optimizer_steps=100, critic_optimizer_steps=200,
                                     trainer_rng_state=np.random.default_rng(41).bit_generator.state))
    report = parent.parent.parent / 'report.json'
    report_sha = write(report, {'status': 'complete'})
    fork = dict(parent_checkpoint=str(parent), parent_hashes=driver.checkpoint_hashes(parent),
                parent_report=str(report), parent_report_sha256=report_sha,
                parent_lineage_checkpoint=200, parent_total_exposure_games=400000,
                external_opponents={str(n): dict(hashes={'policy.keras': 'f' * 64}) for n in (1025, 1050, 1075)})
    common = dict(continuation_profile='adam-ab-v1', rounds=10, games_per_round=5000, value_max_steps=785,
                  seed=672611050000, skip_evaluations=True, opponent_recipe='diverse',
                  advantage_estimator='monte-carlo', fork=fork)
    launch.update(parent_policy_sha256=fork['parent_hashes']['policy.keras'], arms={}, engine={'version': 'test'})
    for name in ('inherited', 'fresh'):
        config = dict(common, adam_state=name)
        output = root / name
        report = adam.prepare_checkpoint(output, config)
        (output / 'run.lock').touch()
        launch['arms'][name] = dict(output=str(output), config=config,
                                   initial_checkpoint_hashes=report['checkpoints']['0'])
    project = Path(launch['project'])
    write(project / 'scripts/build-direct-standard.py', 'test source')
    return launch


def committed_arm(launch, name):
    arm = launch['arms'][name]
    root, config = Path(arm['output']), arm['config']
    report = audit.read(root / 'report.json')
    initial = audit.read(root / 'checkpoints/round-0000/state.json')
    for number in range(1, 11):
        planned = driver.planned_training(config, number)
        for row in planned:
            if row['opponent_kind'] == 'frozen_neural':
                version = str(row['opponent_version'])
                external = config['fork']['external_opponents'].get(version)
                hashes = external['hashes'] if external else report['checkpoints'][version]
                row['opponent_checkpoint_sha256'] = hashes['policy.keras']
        rows = [dict(row, trajectories=[], status='draw', winner_seat=None, draw=True,
                     learner_won=False, adjudicated=True, reason='max_turns') for row in planned]
        games_path = root / 'rounds' / f'round-{number:04d}/games.json'
        actor = initial['optimizer_steps'] + 2 * number
        critic = initial['critic_optimizer_steps'] + 785 * number
        update = dict(advantage_estimator='monte-carlo', advantage_gamma=1., critic_target='terminal_outcome',
                      gae_lambda=None, value_max_steps=785, optimizer_steps=actor, critic_optimizer_steps=critic,
                      accepted_steps=2, critic_steps=785, rejected_epochs=number % 2)
        result = dict(round=number, training_games=4000, validation_games=1000, update=update,
                      validation_read_only=True, games_file=str(games_path), games_sha256=write(games_path, rows),
                      validation=dict(value_before={'mse': .8}, value_after={'mse': .7},
                                      policy_surrogate_gain={'mean': .001}),
                      collection_seconds=10., update_seconds=4., validation_seconds=1.,
                      resources=dict(minimum_available_ram_bytes=3 * 1024 ** 3,
                                     minimum_free_disk_bytes=50 * 1024 ** 3, peak_temporary_disk_bytes=1024))
        checkpoint = root / 'checkpoints' / f'round-{number:04d}'
        shutil.copytree(root / 'checkpoints/round-0000', checkpoint)
        optimizers(checkpoint, actor, critic)
        write(checkpoint / 'state.json', dict(initial, round=number, round_result=result,
                                             optimizer_steps=actor, critic_optimizer_steps=critic))
        report['rounds'].append(result)
        report['checkpoints'][str(number)] = driver.checkpoint_hashes(checkpoint)
    report.update(status='complete', completed_games=50000, lineage_checkpoint=210, total_exposure_games=450000,
                  evaluation_games=0, evaluations={}, finished_at=(datetime.fromisoformat(report['started_at'])
                  + timedelta(seconds=200)).isoformat())
    write(root / 'report.json', report)
    write(root / 'manifest.json', dict(config=config, pins=dict(source=driver.source_manifest(launch['project']),
                                                              readiness={'engine': launch['engine']})))
    write(root / 'checkpoints/latest.json', {'checkpoint': 'round-0010'})
    return report


def endpoint_outcome(game):
    return dict(game, trajectories=[], actions=None, status='win' if game['learner_seat'] == 0 else 'loss',
                winner_seat=game['learner_seat'], draw=False, learner_won=True)


class ProtocolTests(unittest.TestCase):
    def test_all_panels_have_exact_disjoint_balanced_identities(self):
        launch = endpoint_launch(Path('/tmp/adam-endpoints'))
        all_ids, all_seeds = set(), set()
        expected_seeds = (682611050000, 692611050000, 702611050000)
        for (name, panel), seed in zip(evaluation.COMPARISONS.items(), expected_seeds, strict=True):
            config = evaluation.protocol(launch, name)
            rows = evaluation.schedule(config, HARTFORD_DECKS, 'a' * 64)
            ids, seeds = {row['index'] for row in rows}, {row['seed'] for row in rows}
            self.assertEqual(ids, set(range(panel['game_index_base'], panel['game_index_base'] + panel['games'])))
            self.assertEqual(seeds, set(range(seed, seed + panel['games'])))
            self.assertFalse(ids & all_ids)
            self.assertFalse(seeds & all_seeds)
            all_ids.update(ids)
            all_seeds.update(seeds)
            balance = Counter((r['learner_deck'], r['opponent_deck'], r['learner_seat'], r['starting_player']) for r in rows)
            self.assertEqual(len(balance), 400)
            self.assertEqual(set(balance.values()), {panel['games'] // 400})
            self.assertEqual({r['behavior_version'] for r in rows}, {210})
            self.assertEqual({r['opponent_version'] for r in rows}, {200 if panel['opponent'] == 'parent' else 210})
        self.assertEqual(all_ids, set(range(50000)))
        self.assertEqual(len(all_seeds), 50000)

    def test_protocol_rejects_mutations_in_any_panel(self):
        original = endpoint_launch(Path('/tmp/adam-endpoints'))
        for field, changed in (('games', 1000), ('seed', 1), ('opponent', 'fresh'), ('game_index_base', 0),
                               ('workers', 96), ('script', '/tmp/unpinned.py'), ('guard', '/tmp/other')):
            bad = deepcopy(original)
            bad['evaluations']['fresh-vs-parent'][field] = changed
            with self.subTest(field=field), self.assertRaises(ValueError):
                evaluation.protocol(bad, 'head-to-head')

    def test_collection_schedules_match_and_config_changes_fail_closed(self):
        with tempfile.TemporaryDirectory() as folder:
            launch = prepared_launch(Path(folder))
            with patch.object(adam, 'PARENT_POLICY_SHA256', launch['parent_policy_sha256']):
                evidence = audit.audit_schedules(launch)
                self.assertEqual(evidence['matched_games_per_arm'], 50000)
                self.assertEqual((evidence['seed_min'], evidence['seed_max']), (672611050000, 672611099999))
                for field, value in (('rounds', 50), ('games_per_round', 1000), ('value_max_steps', 157),
                                     ('seed', 1), ('skip_evaluations', False), ('adam_state', 'inherited'),
                                     ('opponent_recipe', 'current'), ('learning_rate', .02)):
                    bad = deepcopy(launch)
                    bad['arms']['fresh']['config'][field] = value
                    with self.subTest(field=field), self.assertRaises(ValueError):
                        audit.validate_matched_configs(bad)


class CheckpointTests(unittest.TestCase):
    def test_both_cp0_states_and_zero_reset_proof_are_independently_checked(self):
        with tempfile.TemporaryDirectory() as folder:
            launch = prepared_launch(Path(folder))
            inherited = audit.validate_initial(launch, 'inherited')
            fresh = audit.validate_initial(launch, 'fresh')
            self.assertEqual((inherited['optimizer_steps'], inherited['critic_optimizer_steps']), (100, 200))
            self.assertEqual((fresh['optimizer_steps'], fresh['critic_optimizer_steps']), (0, 0))
            self.assertEqual(inherited['trainer_rng_state'], fresh['trainer_rng_state'])
            root = Path(launch['arms']['fresh']['output'])
            proof_path = root / 'adam-state-transfer.json'
            proof = audit.read(proof_path)
            self.assertTrue(proof['optimizers']['actor']['moments_zero'])
            self.assertTrue(proof['optimizers']['critic']['moments_zero'])
            proof['optimizers']['critic']['checkpoint_zero_steps'] = 200
            write(proof_path, proof)
            with self.assertRaisesRegex(ValueError, 'transfer evidence'):
                audit.validate_initial(launch, 'fresh')

    def test_finite_checks_reject_nonfinite_model_slots_and_mismatched_steps(self):
        with tempfile.TemporaryDirectory() as folder:
            launch = prepared_launch(Path(folder))
            checkpoint = Path(launch['arms']['fresh']['output']) / 'checkpoints/round-0000'
            self.assertEqual(audit.finite_checkpoint(checkpoint), 1)
            optimizers(checkpoint, 0, 0, moment=float('inf'))
            with self.assertRaisesRegex(ValueError, 'Adam'):
                audit.finite_checkpoint(checkpoint)
            optimizers(checkpoint, 1, 0)
            with self.assertRaisesRegex(ValueError, 'Adam'):
                audit.finite_checkpoint(checkpoint)
            optimizers(checkpoint, 0, 0)
            model_archive(checkpoint / 'policy.keras', (float('nan'),))
            with self.assertRaisesRegex(ValueError, 'Nonfinite model'):
                audit.finite_checkpoint(checkpoint)

    def test_complete_history_uses_reason_and_rejects_later_optimizer_reset(self):
        with tempfile.TemporaryDirectory() as folder:
            launch = prepared_launch(Path(folder))
            report = committed_arm(launch, 'fresh')
            result = audit.audit_arm(launch, 'fresh')
            self.assertEqual(result['adjudications'], {'max_turns': 50000})
            self.assertEqual(result['partitions'], {'training': 40000, 'validation': 10000})
            self.assertEqual(result['final_optimizer_steps'], 20)
            self.assertEqual(result['final_critic_optimizer_steps'], 7850)
            self.assertTrue(result['optimizer_steps_continuous'])
            self.assertEqual(result['diagnostics']['rejected_epochs'], 5)
            self.assertEqual(result['diagnostics']['measured_phase_seconds'], 150.)
            root = Path(launch['arms']['fresh']['output'])
            checkpoint = root / 'checkpoints/round-0002'
            state = audit.read(checkpoint / 'state.json')
            # Coherent files and hashes still must not conceal a second reset.
            state['optimizer_steps'] = 2
            state['round_result']['update']['optimizer_steps'] = 2
            report['rounds'][1] = state['round_result']
            optimizers(checkpoint, 2, 1570)
            write(checkpoint / 'state.json', state)
            report['checkpoints']['2'] = driver.checkpoint_hashes(checkpoint)
            write(root / 'report.json', report)
            with self.assertRaisesRegex(ValueError, 'iterations reset'):
                audit.audit_arm(launch, 'fresh')


class PreservationTests(unittest.TestCase):
    def test_prior_experiment_manifest_and_each_preserved_file_are_hashed(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            original = root / 'prior/games.json'
            digest = write(original, ['retained'])
            manifest = root / 'prior-preservation.json'
            manifest_sha = write(manifest, {'files': {str(original): digest}})
            launch = dict(project=str(root / 'project'), preserved_files={}, engine_files={}, source_hashes={},
                          prior_experiment_preservation={'path': str(manifest), 'sha256': manifest_sha})
            pins = audit.static_files(launch)
            self.assertEqual(pins[str(original)], digest)
            audit.verify_files(pins)
            write(original, ['changed'])
            with self.assertRaisesRegex(ValueError, 'Pinned artifact'):
                audit.verify_files(pins)
            write(manifest, {'files': {}})
            with self.assertRaisesRegex(ValueError, 'preservation manifest'):
                audit.static_files(launch)

    def test_handoffs_reuse_original_outcomes_and_validate_collector_telemetry(self):
        launch = endpoint_launch(Path('/tmp/adam-endpoints'))
        config = evaluation.protocol(launch, 'fresh-vs-parent')
        planned = evaluation.schedule(config, HARTFORD_DECKS, 'b' * 64)[:1]
        row = endpoint_outcome(planned[0])
        telemetry = dict(worker_pid=123, worker_cpu_seconds=.1, worker_inference_seconds=.2,
                         worker_inference_requests=3, opponent_inference_seconds=.4, opponent_inference_requests=5)
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            path = root / 'handoffs' / f"game-{row['index']}.json"
            write(path, dict(row=row, sha256=evaluation.value_sha(row)))
            published = dict(row, **telemetry)
            output = root / 'games' / path.name
            write(output, dict(row=published, sha256=evaluation.value_sha(published)))
            before = (path.read_bytes(), output.read_bytes())
            actual = evaluation.load_results(root, planned)
            evaluation.verify_handoffs(root, planned, actual)
            self.assertEqual(before, (path.read_bytes(), output.read_bytes()))
            for changed in (dict(published, decisions=999), dict(published, seed=1),
                            dict(published, worker_pid=0), dict(published, worker_cpu_seconds=float('nan'))):
                with self.subTest(changed=changed), self.assertRaises(ValueError):
                    evaluation.validate_handoff_publication(changed, row)
            write(path, dict(row=row, sha256='wrong'))
            with self.assertRaisesRegex(ValueError, 'checksum'):
                evaluation.load_handoffs(root, planned)
            write(root / 'failures/attempt.json', {})
            with self.assertRaisesRegex(ValueError, 'Unresolved'):
                evaluation.load_results(root, planned)


class GuardTests(unittest.TestCase):
    def prepare(self, root):
        launch = endpoint_launch(root)
        command = ['/venv/python', '-u', str(root / 'project-v1/scripts/hartford-adam-ab/run_suite.py'),
                   '--launch', str(root / 'launch.json')]
        path = Path(launch['control']) / 'command.json'
        launch.update(command_argv=command, preserved_files={str(path): write(path, command)})
        guard = dict(status='exited', guard_exit_code=0, child_exit_code=0, exit_code=0,
            command_file=str(path.resolve()), command=command, command_sha256=evaluation.value_sha(command),
            limits=dict(min_available_mib=1536, memory_grace_seconds=5, check_seconds=2, terminate_grace_seconds=15),
            cwd=launch['project'], attempts=1, process_group=9999999, elapsed_seconds=30.,
            windows_awake=dict(requested=True, ready=True, release={'graceful_release': True}))
        write(Path(launch['guard']) / 'guard-status.json', guard)
        samples = [dict(low_memory_seconds=0., elapsed_seconds=float(n), available_memory_bytes=3 * 1024 ** 3,
                        process_group_rss_bytes=100000) for n in (2, 4)]
        (Path(launch['guard']) / 'host-memory-samples.jsonl').write_text(''.join(json.dumps(row) + '\n' for row in samples))
        return launch, guard

    def test_canonical_command_digest_is_distinct_from_formatted_file_hash(self):
        with tempfile.TemporaryDirectory() as folder:
            launch, guard = self.prepare(Path(folder))
            file_digest = next(iter(launch['preserved_files'].values()))
            self.assertNotEqual(file_digest, guard['command_sha256'])
            with patch.object(evaluation.os, 'killpg', side_effect=ProcessLookupError):
                _, evidence = evaluation.validate_guard(launch)
                self.assertEqual(evidence['command_sha256'], guard['command_sha256'])
                self.assertEqual(evidence['command_file_sha256'], file_digest)
                guard['command_sha256'] = file_digest
                write(Path(launch['guard']) / 'guard-status.json', guard)
                with self.assertRaisesRegex(ValueError, 'configuration changed'):
                    evaluation.validate_guard(launch)

    def test_guard_rejects_active_group_changed_argv_and_memory_breach(self):
        with tempfile.TemporaryDirectory() as folder:
            launch, guard = self.prepare(Path(folder))
            with patch.object(evaluation.os, 'killpg', return_value=None):
                with self.assertRaisesRegex(ValueError, 'still present'):
                    evaluation.validate_guard(launch)
            with patch.object(evaluation.os, 'killpg', side_effect=ProcessLookupError):
                changed = dict(guard, command=['different'])
                write(Path(launch['guard']) / 'guard-status.json', changed)
                with self.assertRaises(ValueError):
                    evaluation.validate_guard(launch)
                write(Path(launch['guard']) / 'guard-status.json', guard)
                path = Path(launch['guard']) / 'host-memory-samples.jsonl'
                row = json.loads(path.read_text().splitlines()[0])
                row['low_memory_seconds'] = 5.
                path.write_text(json.dumps(row) + '\n')
                with self.assertRaisesRegex(ValueError, 'memory guard breach'):
                    evaluation.validate_guard(launch)


class FinalizationTests(unittest.TestCase):
    def test_plots_and_report_include_measured_costs_holdout_and_rejected_attempts(self):
        rows = [dict(round=n, collection_seconds=10., update_seconds=4., validation_seconds=1.,
                     validation=dict(value_before={'mse': .8}, value_after={'mse': .7 - n * .01},
                                     policy_surrogate_gain={'mean': n * .001}),
                     update=dict(rejected_epochs=n % 2, accepted_steps=2, critic_steps=785),
                     resources=dict(minimum_available_ram_bytes=3 * 1024 ** 3,
                                    minimum_free_disk_bytes=50 * 1024 ** 3, peak_temporary_disk_bytes=1024))
                for n in range(1, 11)]
        info = audit.diagnostics(dict(rounds=rows, started_at='2026-11-05T01:00:00+00:00',
                                      finished_at='2026-11-05T01:10:00+00:00'))
        diagnostics = {name: info for name in ('inherited', 'fresh')}
        training = dict(arms={name: {'diagnostics': info} for name in diagnostics})
        results = {name: dict(summary=dict(games=panel['games'], wins=panel['games'] // 2, draws=0,
                                           losses=panel['games'] // 2, score=.5, score_ci95=[.49, .51],
                                           adjudicated_games=3, adjudication_reasons={'max_turns': 3}))
                   for name, panel in evaluation.COMPARISONS.items()}
        audits = {name: dict(evaluation_recorded_attempt_seconds=100., attempts_without_finished_timing=0)
                  for name in results}
        resources = dict(elapsed_seconds=500., minimum_available_gib=3., peak_process_group_rss_bytes=1024 ** 3)
        report = finalizer.build_report({'parent_policy_sha256': 'a' * 64}, training, results, audits, resources)
        self.assertIn('Rejected actor epoch attempts | 5 | 5', report)
        self.assertIn('Holdout', report)
        self.assertIn('30,000', report)
        self.assertIn('only at local checkpoint zero', report)
        self.assertIn('max_turns', report)
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            finalizer.plot(results, diagnostics, root)
            hashes = {path.name: audit.sha(path) for path in root.iterdir()}
            self.assertEqual(set(hashes), {'comparisons.png', 'comparisons.svg',
                                           'training-diagnostics.png', 'training-diagnostics.svg'})
            finalizer.plot(results, diagnostics, root)
            self.assertEqual(hashes, {path.name: audit.sha(path) for path in root.iterdir()})

    def test_completed_finalization_reuses_only_hash_verified_local_artifacts(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            launch_sha = write(root / 'launch.json', {})
            result_sha = write(root / 'result.json', {'passed': True})
            expected = dict(status='complete', launch_sha256=launch_sha, artifact_sha256={'result.json': result_sha})
            write(root / 'completion.json', expected)
            with patch.object(finalizer, 'HERE', root), patch.object(finalizer, 'fetch') as fetch:
                self.assertEqual(finalizer.finish(), expected)
                fetch.assert_not_called()
                write(root / 'result.json', {'passed': False})
                with self.assertRaisesRegex(ValueError, 'Pinned artifact changed'):
                    finalizer.finish()

    def test_repeat_retains_audit_timestamp_and_rejects_changed_evidence(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / 'audit.json'
            finalizer.retain(path, dict(passed=True, audited_at='original'))
            finalizer.retain(path, dict(passed=True, audited_at='retry'))
            self.assertEqual(audit.read(path)['audited_at'], 'original')
            with self.assertRaisesRegex(ValueError, 'evidence changed'):
                finalizer.retain(path, dict(passed=False, audited_at='retry'))
            artifact = Path(folder) / 'result.svg'
            finalizer.retain_bytes(artifact, b'rendered')
            finalizer.retain_bytes(artifact, b'rendered')
            with self.assertRaisesRegex(ValueError, 'artifact changed'):
                finalizer.retain_bytes(artifact, b'changed')

    def test_completed_suite_skips_training_and_uses_only_three_precommitted_endpoints(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            launch = endpoint_launch(root)
            launch.update(remote_launch=str(root / 'launch.json'), environment={}, remote={'venv_python': '/python'},
                training_audit=str(root / 'training-audit.json'), schedule_audit={'passed': True},
                arms={name: dict(output=str(root / name), command=['train', name]) for name in ('inherited', 'fresh')})
            write(root / 'launch.json', launch)
            for arm in launch['arms'].values():
                write(Path(arm['output']) / 'report.json', {'status': 'complete'})
            for panel in launch['evaluations'].values():
                write(Path(panel['output']) / 'summary.json', dict(status='complete', games=panel['games']))
            with patch.object(sys, 'argv', ['suite', '--launch', launch['remote_launch']]), \
                    patch.object(suite, 'static_files', return_value={}), \
                    patch.object(suite, 'audit_schedules', return_value={'passed': True}), \
                    patch.object(suite, 'validate_initial'), patch.object(suite, 'audit_arm', return_value={'passed': True}), \
                    patch.object(suite.subprocess, 'run') as invoked:
                suite.main()
            self.assertEqual(invoked.call_count, 3)
            self.assertEqual([call.args[0][-1] for call in invoked.call_args_list], list(evaluation.COMPARISONS))
            self.assertTrue(audit.read(root / 'training-audit.json')['passed'])
            self.assertEqual(audit.read(root / 'suite-progress.json')['status'], 'complete')


if __name__ == '__main__':
    unittest.main()
