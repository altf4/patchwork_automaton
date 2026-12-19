"""The Adam ablation changes both optimizers exactly once and matches collection."""
from collections import Counter
from copy import deepcopy
import json
import shutil
import unittest
from unittest.mock import patch

import numpy as np

import test_hartford_ab_fork as fixtures
from examples import train_hartford_ppo as driver
from patchwork_automaton.rl import hartford_adam_ab as adam
from patchwork_automaton.rl import hartford_rollout_ab as rollout


class AdamForkTests(unittest.TestCase):
    def setUp(self):
        fixture = fixtures.ForkTests()
        fixture.setUp()
        self.addCleanup(fixture.doCleanups)
        self.root = fixture.root
        self.parent = self.root / 'control/checkpoints/round-0050'
        shutil.copytree(fixture.parent, self.parent)
        state = json.loads((self.parent / 'state.json').read_text())
        previous = state['config']
        opponents = {}
        for number in (25, 50, 75):
            path = fixture.parent.parent / f'round-{number:04d}'
            opponents[str(1000 + number)] = dict(path=str(path), hashes=driver.checkpoint_hashes(path),
                                                parent_checkpoint=number)
        previous.update(rounds=50, seed=552611040000, attention_arm='control', opponent_recipe='diverse',
            identity_width=16, input_representation='sparse-identity-standard-v2',
            advantage_estimator='monte-carlo', gae_lambda=.95, fork=dict(external_opponents=opponents))
        state.update(round=50, config=previous, round_result=dict(round=50))
        driver.atomic_json(self.parent / 'state.json', state)
        for _, name, step_key, rate_key in adam.OPTIMIZERS:
            np.savez(self.parent / name, v0=np.asarray(state[step_key], np.int64),
                v1=np.asarray(previous[rate_key], np.float32), v2=np.ones((2, 3), np.float32),
                v3=np.full((2, 3), .5, np.float32), v4=np.full(2, .125, np.float32),
                v5=np.full(2, .25, np.float32))
        self.publish_parent_report()
        for path in self.parent.iterdir():
            path.chmod(0o444)
        self.pin = patch.object(rollout, 'PARENT_POLICY_SHA256', driver.sha256(self.parent / 'policy.keras'))
        self.pin.start()
        self.addCleanup(self.pin.stop)

    def publish_parent_report(self):
        state = json.loads((self.parent / 'state.json').read_text())
        driver.atomic_json(self.parent.parent.parent / 'report.json', dict(status='complete', completed_games=50000,
            config=state['config'], lineage_checkpoint=200, total_exposure_games=400000,
            evaluation_games=0, evaluations={}, rounds=[dict(round=n) for n in range(1, 50)] + [state['round_result']],
            checkpoints={'50': driver.checkpoint_hashes(self.parent)}))

    def args(self, arm='inherited'):
        return driver.parser().parse_args(['--architecture', 'compact-identity',
            '--fork-from', str(self.parent), '--fork-from-sha256', driver.checkpoint_bundle_sha256(self.parent),
            '--continuation-profile', adam.PROFILE, '--adam-state', arm,
            '--rounds', '10', '--games-per-round', '5000', '--compact-input-mib', '1024',
            '--skip-evaluations', '--seed', '672611050000', '--eval-seed', '992611050000',
            '--output', str(self.root / arm)])

    def test_profile_requires_only_adam_arm_and_exact_rollout_protocol(self):
        for key, value in [('adam_state', None), ('games_per_round', 1000), ('rounds', 50),
                ('architecture', 'compact'), ('compact_input_mib', 512), ('opponent_recipe', 'current'),
                ('advantage_estimator', 'gae'), ('skip_evaluations', False), ('game_timeout', 60),
                ('seed', 552611040000), ('fork_from_sha256', '0' * 64)]:
            with self.subTest(key=key):
                args = self.args()
                setattr(args, key, value)
                with self.assertRaises(ValueError):
                    driver.configuration(args)
        args = self.args()
        args.continuation_profile = 'rollout-ab-v1'
        with self.assertRaisesRegex(ValueError, '--adam-state'):
            driver.configuration(args)
        args.adam_state = None
        baseline = driver.configuration(args)
        actual = driver.configuration(self.args())
        expected = dict(baseline, experiment='hartford-identity-adam-ab-v1', continuation_profile=adam.PROFILE,
                        initialization='continue_identity_checkpoint_adam_ab', adam_state='inherited')
        self.assertEqual(actual, expected)
        self.assertEqual(actual['value_max_steps'], 785)
        with patch.object(rollout, 'PARENT_POLICY_SHA256', '0' * 64):
            with self.assertRaisesRegex(ValueError, 'parent policy'):
                driver.configuration(self.args())
        report_path = self.parent.parent.parent / 'report.json'
        report = json.loads(report_path.read_text())
        report['total_exposure_games'] = 450000
        driver.atomic_json(report_path, report)
        with self.assertRaisesRegex(ValueError, '400K exposure'):
            driver.configuration(self.args())

    def test_all_ten_schedules_match_with_4000_1000_split_and_diverse_quotas(self):
        configs = [driver.configuration(self.args(arm)) for arm in adam.ARM_STATES]
        values = [dict(c) for c in configs]
        for value in values:
            value.pop('adam_state')
        self.assertEqual(*values)
        seeds = set()
        for number in range(1, 11):
            first, second = (driver.planned_training(c, number) for c in configs)
            self.assertEqual(first, second)
            self.assertEqual(len(first), 5000)
            self.assertEqual(Counter(row['partition'] for row in first), {'training': 4000, 'validation': 1000})
            self.assertEqual(Counter(row['opponent_version'] for row in first),
                             {number - 1: 2900, 1025: 500, 1050: 500, 1075: 500, None: 600})
            self.assertEqual({row['behavior_version'] for row in first}, {number - 1})
            self.assertFalse(seeds.intersection(row['seed'] for row in first))
            seeds.update(row['seed'] for row in first)
        self.assertEqual(len(seeds), 50000)

    def test_checkpoint_zero_exact_model_rng_and_both_optimizer_policies(self):
        before = driver.checkpoint_hashes(self.parent)
        original = json.loads((self.parent / 'state.json').read_text())
        for arm in adam.ARM_STATES:
            args = self.args(arm)
            config = driver.configuration(args)
            report = driver.prepare_fork_checkpoint(args.output, config)
            checkpoint = args.output / 'checkpoints/round-0000'
            state = json.loads((checkpoint / 'state.json').read_text())
            self.assertEqual(state['trainer_rng_state'], original['trainer_rng_state'])
            self.assertEqual(state['lineage_checkpoint'], 200)
            self.assertNotIn('round_result', state)
            for name in ('policy.keras', 'policy.manifest.json'):
                self.assertEqual(driver.sha256(checkpoint / name), before[name])
            proof = adam.audit_transfer(checkpoint, config)
            self.assertEqual(proof['original_parent_hashes'], before)
            self.assertEqual(proof['reset_applied_at_checkpoint_zero'], arm == 'fresh')
            for role, name, step_key, _ in adam.OPTIMIZERS:
                expected_steps = 0 if arm == 'fresh' else original[step_key]
                self.assertEqual(state[step_key], expected_steps)
                self.assertEqual(proof['optimizers'][role]['checkpoint_zero_steps'], expected_steps)
                self.assertEqual(proof['optimizers'][role]['moments_zero'], arm == 'fresh')
                with np.load(self.parent / name) as parent, np.load(checkpoint / name) as child:
                    for key in parent.files:
                        expected = np.zeros_like(parent[key]) if arm == 'fresh' and key != 'v1' else parent[key]
                        np.testing.assert_array_equal(child[key], expected)
                if arm == 'inherited':
                    self.assertEqual(driver.sha256(checkpoint / name), before[name])
            hashes = driver.checkpoint_hashes(checkpoint)
            self.assertEqual(driver.prepare_fork_checkpoint(args.output, config), report)
            self.assertEqual(driver.checkpoint_hashes(checkpoint), hashes)
        self.assertEqual(driver.checkpoint_hashes(self.parent), before)

    def test_resume_preserves_latest_state_and_rejects_arm_changes(self):
        args = self.args('fresh')
        config = driver.configuration(args)
        report = driver.prepare_fork_checkpoint(args.output, config)
        driver.atomic_json(args.output / 'manifest.json', dict(config=config))
        root = args.output / 'checkpoints'
        latest = root / 'round-0001'
        shutil.copytree(root / 'round-0000', latest)
        state = json.loads((latest / 'state.json').read_text())
        state.update(round=1, optimizer_steps=7, critic_optimizer_steps=13, trainer_rng_state={'advanced': True})
        driver.atomic_json(latest / 'state.json', state)
        for _, name, step_key, _ in adam.OPTIMIZERS:
            with np.load(latest / name) as archive:
                arrays = {key: archive[key].copy() for key in archive.files}
            arrays['v0'][...] = state[step_key]
            arrays['v2'][...] = .25
            np.savez(latest / name, **arrays)
        driver.atomic_json(root / 'latest.json', dict(checkpoint=latest.name))
        before = driver.checkpoint_hashes(latest)
        args.resume = True
        self.assertEqual(driver.configuration(args), config)
        self.assertEqual(driver.prepare_fork_checkpoint(args.output, config), report)
        self.assertEqual(driver.checkpoint_hashes(latest), before)
        self.assertEqual(json.loads((root / 'latest.json').read_text())['checkpoint'], latest.name)
        args.adam_state = 'inherited'
        with self.assertRaisesRegex(ValueError, 'saved optimizer arm'):
            driver.configuration(args)
        shutil.rmtree(root / 'round-0000')
        with self.assertRaisesRegex(ValueError, 'Refusing to reset'):
            driver.prepare_fork_checkpoint(args.output, config)
        self.assertEqual(driver.checkpoint_hashes(latest), before)

    def test_saved_backtracked_learning_rates_are_preserved(self):
        # PPO may save a reduced rate while the immutable config keeps its
        # original rate. The ablation must preserve that actual saved scalar.
        for _, name, _, _ in adam.OPTIMIZERS:
            path = self.parent / name
            with np.load(path) as archive:
                arrays = {key: archive[key].copy() for key in archive.files}
            arrays['v1'] /= 8
            path.chmod(0o644)
            np.savez(path, **arrays)
            path.chmod(0o444)
        self.publish_parent_report()
        for arm in adam.ARM_STATES:
            args = self.args(arm)
            config = driver.configuration(args)
            driver.prepare_fork_checkpoint(args.output, config)
            for _, name, _, _ in adam.OPTIMIZERS:
                with np.load(self.parent / name) as parent, np.load(args.output / 'checkpoints/round-0000' / name) as child:
                    np.testing.assert_array_equal(parent['v1'], child['v1'])

    def test_tampered_moments_steps_rng_and_evidence_are_rejected(self):
        args = self.args('fresh')
        config = driver.configuration(args)
        driver.prepare_fork_checkpoint(args.output, config)
        checkpoint = args.output / 'checkpoints/round-0000'
        for _, name, _, _ in adam.OPTIMIZERS:
            path = checkpoint / name
            original = path.read_bytes()
            for key in ('v0', 'v1', 'v2', 'v3'):
                with np.load(path) as archive:
                    arrays = {key: archive[key].copy() for key in archive.files}
                arrays[key].flat[0] += 1
                np.savez(path, **arrays)
                with self.assertRaises(ValueError):
                    adam.audit_transfer(checkpoint, config)
                path.write_bytes(original)
        state_path = checkpoint / 'state.json'
        original = state_path.read_bytes()
        state = json.loads(original)
        state['trainer_rng_state'] = {'changed': True}
        driver.atomic_json(state_path, state)
        with self.assertRaisesRegex(ValueError, 'state or RNG'):
            adam.audit_transfer(checkpoint, config)
        state_path.write_bytes(original)
        record = args.output / 'adam-state-transfer.json'
        evidence = json.loads(record.read_text())
        evidence['reset_applied_at_checkpoint_zero'] = False
        driver.atomic_json(record, evidence)
        with self.assertRaisesRegex(ValueError, 'transfer evidence'):
            adam.audit_transfer(checkpoint, config)

    def test_production_save_load_preserves_policy_rng_and_fresh_resume(self):
        from patchwork_automaton.neural.compact_standard_model import CompactActorCritic
        from patchwork_automaton.neural.compact_identity_model import transfer_v1
        from patchwork_automaton.neural.experiment import make_trainer, save_checkpoint, load_checkpoint
        from patchwork_automaton.neural.standard_policy import StandardPolicy
        old = CompactActorCritic()
        old(old.example_inputs())
        model = transfer_v1(old)
        previous = json.loads((self.parent / 'state.json').read_text())['config']
        trainer = make_trainer(model, previous)
        for index, optimizer in enumerate((trainer.optimizer, trainer.critic_optimizer)):
            optimizer.iterations.assign(123 + index)
            for variable in optimizer.variables[2:]:
                variable.assign(np.full(variable.shape, .125, np.float32))
        trainer.rng.random(19)
        original_rng = deepcopy(trainer.rng.bit_generator.state)
        shutil.rmtree(self.parent)
        save_checkpoint(self.parent.parent, model, trainer,
                        dict(round=50, config=previous, round_result=dict(round=50)), policy_type=StandardPolicy)
        self.publish_parent_report()
        for path in self.parent.iterdir():
            path.chmod(0o444)
        before = driver.checkpoint_hashes(self.parent)
        with patch.object(rollout, 'PARENT_POLICY_SHA256', driver.sha256(self.parent / 'policy.keras')):
            for arm in adam.ARM_STATES:
                args = self.args(arm)
                config = driver.configuration(args)
                driver.prepare_fork_checkpoint(args.output, config)
                restored, resumed, state = load_checkpoint(args.output / 'checkpoints', policy_type=StandardPolicy)
                for first, second in zip(model.get_weights(), restored.get_weights()):
                    np.testing.assert_array_equal(first, second)
                for key in ('logits', 'value'):
                    np.testing.assert_array_equal(model(model.example_inputs())[key], restored(model.example_inputs())[key])
                self.assertEqual(resumed.rng.bit_generator.state, original_rng)
                for source, target in ((trainer.optimizer, resumed.optimizer),
                                       (trainer.critic_optimizer, resumed.critic_optimizer)):
                    for i, (first, second) in enumerate(zip(source.variables, target.variables)):
                        expected = np.zeros_like(first) if arm == 'fresh' and i != 1 else np.asarray(first)
                        np.testing.assert_array_equal(second, expected)
                resumed.optimizer.iterations.assign(11)
                resumed.critic_optimizer.iterations.assign(17)
                for optimizer in (resumed.optimizer, resumed.critic_optimizer):
                    for variable in optimizer.variables[2:]:
                        variable.assign(np.full(variable.shape, .25, np.float32))
                resumed.rng.random(9)
                advanced_rng = deepcopy(resumed.rng.bit_generator.state)
                latest = save_checkpoint(args.output / 'checkpoints', restored, resumed,
                                         dict(round=1, config=config), policy_type=StandardPolicy)
                latest_before = driver.checkpoint_hashes(latest)
                driver.prepare_fork_checkpoint(args.output, config)
                _, again, advanced = load_checkpoint(args.output / 'checkpoints', policy_type=StandardPolicy)
                self.assertEqual(advanced['round'], 1)
                self.assertEqual((int(again.optimizer.iterations), int(again.critic_optimizer.iterations)), (11, 17))
                self.assertEqual(again.rng.bit_generator.state, advanced_rng)
                for optimizer in (again.optimizer, again.critic_optimizer):
                    for variable in optimizer.variables[2:]:
                        np.testing.assert_array_equal(variable, np.full(variable.shape, .25, np.float32))
                self.assertEqual(driver.checkpoint_hashes(latest), latest_before)
        self.assertEqual(driver.checkpoint_hashes(self.parent), before)
