"""Strict attention continuation admission and complete Adam/RNG expansion."""
from copy import deepcopy
import json
import shutil
import unittest
from unittest.mock import patch

import test_hartford_gae_fork as fixtures
from examples import train_hartford_ppo as driver
from patchwork_automaton.rl import hartford_attention as attention


class AttentionForkTests(unittest.TestCase):
    # Share the completed diverse lineage fixture without rerunning GAE tests.
    def args(self, arm='control', profile=None):
        architecture = 'compact-identity' if arm == 'control' else 'compact-attention'
        return driver.parser().parse_args(['--architecture', architecture,
            '--fork-from', str(self.parent), '--fork-from-sha256', driver.checkpoint_bundle_sha256(self.parent),
            '--continuation-profile', 'attention-ab-v1', '--advantage-estimator', 'monte-carlo',
            '--rounds', '50', '--skip-evaluations', '--seed', '552611040000',
            '--eval-seed', '982611040000', '--output', str(self.root / arm)])

    def setUp(self):
        fixtures.GAEForkTests.setUp(self)
        self.pin = patch.object(attention, 'PARENT_POLICY_SHA256', driver.sha256(self.parent / 'policy.keras'))
        self.pin.start(); self.addCleanup(self.pin.stop)

    def test_matching_schedules_and_unchanged_control(self):
        configs = [driver.configuration(self.args(arm)) for arm in ('control', 'attention')]
        values = [deepcopy(c) for c in configs]
        for value in values:
            for key in ('architecture', 'initialization', 'attention_arm'): value.pop(key)
        self.assertEqual(*values)
        for number in range(1, 51):
            self.assertEqual(*(driver.planned_training(c, number) for c in configs))
        args = self.args(); args.output.mkdir()
        before = driver.checkpoint_hashes(self.parent)
        driver.prepare_fork_checkpoint(args.output, configs[0])
        child = args.output / 'checkpoints/round-0000'
        for name, digest in before.items():
            if name != 'state.json': self.assertEqual(driver.sha256(child / name), digest)
        self.assertEqual(driver.checkpoint_hashes(self.parent), before)

    def test_resume_rejects_any_architecture_or_credit_change(self):
        for arm in ('control', 'attention'):
            args = self.args(arm); config = driver.configuration(args)
            args.output.mkdir(); driver.atomic_json(args.output / 'manifest.json', dict(config=config))
            args.resume = True
            self.assertEqual(driver.configuration(args), config)
            for key, value in [('attention_seed', 1), ('attention_heads', 4), ('gae_lambda', .99),
                    ('advantage_estimator', 'gae'), ('use_rules', True), ('attention_arm', 'other')]:
                changed = deepcopy(config); changed[key] = value
                driver.atomic_json(args.output / 'manifest.json', dict(config=changed))
                with self.assertRaisesRegex(ValueError, 'saved architecture or training protocol'):
                    driver.configuration(args)
            driver.atomic_json(args.output / 'manifest.json', dict(config=config))

    def test_reject_protocol_or_wrong_parent(self):
        for key, value in [('rounds', 100), ('opponent_recipe', 'current'), ('game_timeout', 60),
                ('seed', 422611030000), ('skip_evaluations', False), ('advantage_estimator', 'gae'), ('update_timeout', 3600)]:
            args = self.args(); setattr(args, key, value)
            with self.assertRaises(ValueError): driver.configuration(args)
        with patch.object(attention, 'PARENT_POLICY_SHA256', '0' * 64):
            with self.assertRaisesRegex(ValueError, 'selected policy'): driver.configuration(self.args())
        args = self.args(); args.fork_from = None; args.architecture = 'compact-attention'
        with self.assertRaisesRegex(ValueError, 'validated attention-ab-v1'): driver.configuration(args)

    def test_full_expansion_restore_and_tamper_detection(self):
        import numpy as np
        from patchwork_automaton.neural.compact_standard_model import CompactActorCritic
        from patchwork_automaton.neural.compact_identity_model import transfer_v1
        from patchwork_automaton.neural.compact_attention_model import CompactAttentionActorCritic
        from patchwork_automaton.neural.experiment import make_trainer, save_checkpoint, load_checkpoint
        from patchwork_automaton.neural.standard_policy import StandardPolicy
        from patchwork_automaton.neural.compact_ppo import CompactPPOTrainer
        old = CompactActorCritic(); old(old.example_inputs())
        model = transfer_v1(old)
        previous = json.loads((self.parent / 'state.json').read_text())['config']
        trainer = make_trainer(model, previous)
        for optimizer in (trainer.optimizer, trainer.critic_optimizer):
            optimizer.iterations.assign(321)
            for i, variable in enumerate(optimizer.variables[2:], 2):
                variable.assign(np.full(variable.shape, i / 1000, dtype='float32'))
        trainer.rng.random(27)
        expected_rng = deepcopy(trainer.rng.bit_generator.state)
        shutil.rmtree(self.parent)
        save_checkpoint(self.parent.parent, model, trainer, dict(round=50, config=previous), policy_type=StandardPolicy)
        report_path = self.parent.parent.parent / 'report.json'
        report = json.loads(report_path.read_text()); report['checkpoints']['50'] = driver.checkpoint_hashes(self.parent)
        driver.atomic_json(report_path, report)
        before = driver.checkpoint_hashes(self.parent)
        with patch.object(attention, 'PARENT_POLICY_SHA256', driver.sha256(self.parent / 'policy.keras')):
            args = self.args('attention'); config = driver.configuration(args)
            args.output.mkdir()
            driver.prepare_fork_checkpoint(args.output, config)
            cp = args.output / 'checkpoints/round-0000'
            first = attention.audit_transfer(cp, config)
            self.assertTrue(first['evidence']['optimizers']['actor']['new_moments_zero'])
            restored, resumed, state = load_checkpoint(cp.parent, policy_type=StandardPolicy)
            self.assertIsInstance(restored, CompactAttentionActorCritic)
            self.assertIsInstance(resumed, CompactPPOTrainer)
            self.assertEqual(resumed.rng.bit_generator.state, expected_rng)
            self.assertEqual((int(resumed.optimizer.iterations), int(resumed.critic_optimizer.iterations)), (321, 321))
            b = model.example_inputs()
            for key in ('logits', 'value'):
                np.testing.assert_array_equal(model(b)[key], restored(b)[key])
            self.assertEqual(driver.prepare_fork_checkpoint(args.output, config)['status'], 'prepared')
            converted = attention.compatible_opponent(model, config)
            self.assertEqual(len(converted.weights), len(restored.weights))
            for a, b in zip(converted.get_weights(), restored.get_weights()): np.testing.assert_array_equal(a, b)
            optimizer_path = cp / 'optimizer.npz'
            original_optimizer_bytes = optimizer_path.read_bytes()
            with np.load(optimizer_path, allow_pickle=False) as archive:
                arrays = {k: archive[k].copy() for k in archive.files}
            inherited = first['evidence']['optimizers']['actor']['inherited']
            old_index = next(v['target_index'] for v in inherited if v['kind'] == 'momentum')
            new_index = first['evidence']['optimizers']['actor']['new_parameter_indices'][0]
            for index, message in [(old_index, 'Inherited Adam slot'), (new_index, 'not zero')]:
                changed = {k: v.copy() for k, v in arrays.items()}
                changed[f'v{2 + 2 * index}'].flat[0] += 1.
                np.savez(optimizer_path, **changed)
                with self.assertRaisesRegex(ValueError, message): attention.audit_transfer(cp, config)
                optimizer_path.write_bytes(original_optimizer_bytes)
            record = json.loads((args.output / 'attention-transfer.json').read_text())
            record['optimizer_policy'] = 'modified'
            driver.atomic_json(args.output / 'attention-transfer.json', record)
            with self.assertRaisesRegex(ValueError, 'evidence hash'): attention.audit_transfer(cp, config)
        self.assertEqual(driver.checkpoint_hashes(self.parent), before)
