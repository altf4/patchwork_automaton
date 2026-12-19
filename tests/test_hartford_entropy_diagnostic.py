"""Statistical pairing, read-only normalization, and exact diagnostic branches."""
from copy import deepcopy
import importlib.util
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np

os.environ.setdefault('TF_CPP_MIN_LOG_LEVEL', '3')
os.environ.setdefault('TF_NUM_INTRAOP_THREADS', '2')
os.environ.setdefault('TF_NUM_INTEROP_THREADS', '1')
os.environ.setdefault('TF_ENABLE_ONEDNN_OPTS', '0')

SCRIPT = Path(__file__).parents[1] / 'docs/benchmarks/hartford-entropy-diagnostic-2026-11-06/probe.py'
SPEC = importlib.util.spec_from_file_location('hartford_entropy_probe', SCRIPT)
probe = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(probe)


class SurrogateTests(unittest.TestCase):
    def test_clipping_penalty_is_separate_from_unclipped_improvement(self):
        result = probe.surrogate_components(np.asarray([1.5, .5, .5, 1.5]),
                                            np.asarray([2., -2., 2., -2.]))
        np.testing.assert_allclose(result['unclipped_advantage_gain'], [1., 1., -1., -1.])
        np.testing.assert_allclose(result['clipped_advantage_gain'], [.4, .4, -1., -1.])
        np.testing.assert_allclose(result['clipping_penalty'], [.6, .6, 0., 0.])
        # Mean unclipped gain is zero; clipping alone makes the summary negative.
        self.assertEqual(float(np.mean(result['unclipped_advantage_gain'])), 0.)
        self.assertLess(float(np.mean(result['clipped_advantage_gain'])), 0.)
        self.assertTrue(np.all(result['clipping_penalty'] >= 0))

    def test_unchanged_policy_has_zero_gain_and_penalty(self):
        result = probe.surrogate_components(np.ones(3), np.asarray([-3., 0., 2.]))
        for value in result.values():
            np.testing.assert_array_equal(value, np.zeros(3))


class GradientGeometryTests(unittest.TestCase):
    def test_opposing_weighted_entropy_gradient_has_correct_sign_and_scale(self):
        result = probe.gradient_geometry(np.asarray([3., 4.]), np.asarray([-6., -8.]))
        self.assertAlmostEqual(result['reward_norm'], 5.)
        self.assertAlmostEqual(result['entropy_norm'], 10.)
        self.assertAlmostEqual(result['entropy_to_reward_norm_ratio'], 2.)
        self.assertAlmostEqual(result['dot_product'], -50.)
        self.assertAlmostEqual(result['cosine'], -1.)
        self.assertAlmostEqual(result['entropy_projection_on_reward'], -10.)
        self.assertAlmostEqual(result['opposing_projection_ratio'], 2.)
        self.assertAlmostEqual(result['total_norm'], 5.)

    def test_orthogonal_and_zero_gradients_are_distinguished(self):
        orthogonal = probe.gradient_geometry(np.asarray([3., 0.]), np.asarray([0., 4.]))
        self.assertAlmostEqual(orthogonal['cosine'], 0.)
        self.assertAlmostEqual(orthogonal['opposing_projection_ratio'], 0.)
        self.assertAlmostEqual(orthogonal['total_norm'], 5.)
        zero_reward = probe.gradient_geometry(np.zeros(2), np.ones(2))
        for key in ('entropy_to_reward_norm_ratio', 'cosine', 'entropy_projection_on_reward',
                    'opposing_projection_ratio'):
            self.assertIsNone(zero_reward[key])
        with self.assertRaises(ValueError):
            probe.gradient_geometry(np.asarray([np.nan]), np.ones(1))


class PairedBootstrapTests(unittest.TestCase):
    def rows(self):
        baseline = [dict(index=10, seed=100, choices=1, gain=1.),
                    dict(index=20, seed=200, choices=3, gain=9.)]
        zero = [dict(index=20, seed=200, choices=3, gain=15.),
                dict(index=10, seed=100, choices=1, gain=3.)]
        return baseline, zero

    def test_reordered_games_use_paired_choice_weighted_resampling(self):
        baseline, zero = self.rows()
        result = probe.paired_bootstrap(baseline, zero, 'gain', seed=17, resamples=200)
        self.assertEqual(result['direction'], 'zero_minus_0.01')
        self.assertEqual(result['games'], 2)
        self.assertAlmostEqual(result['mean'], 2.)
        np.testing.assert_allclose(result['ci95'], [2., 2.])
        self.assertAlmostEqual(result['se'], 0.)
        self.assertEqual(result, probe.paired_bootstrap(baseline, zero, 'gain', seed=17, resamples=200))
        reversed_effect = probe.paired_bootstrap(zero, baseline, 'gain', seed=17, resamples=200)
        self.assertAlmostEqual(reversed_effect['mean'], -2.)
        np.testing.assert_allclose(reversed_effect['ci95'], [-2., -2.])

    def test_rejects_unpaired_or_reweighted_game_results(self):
        baseline, zero = self.rows()
        variants = []
        for field, value in (('seed', 999), ('choices', 2), ('index', 999), ('gain', float('nan'))):
            changed = deepcopy(zero)
            changed[0][field] = value
            variants.append(changed)
        variants.extend((zero[:1], zero + [deepcopy(zero[0])]))
        for changed in variants:
            with self.subTest(changed=changed), self.assertRaises(ValueError):
                probe.paired_bootstrap(baseline, changed, 'gain', resamples=20)
        empty = [dict(index=1, seed=2, choices=0, gain=0.)]
        with self.assertRaises(ValueError):
            probe.paired_bootstrap(empty, empty, 'gain', resamples=20)


class PreservationTests(unittest.TestCase):
    def test_output_cannot_replace_or_descend_into_originals(self):
        with TemporaryDirectory() as folder:
            root = Path(folder)
            protected = root / 'original'
            for output in (root, protected, protected / 'probe'):
                with self.subTest(output=output), self.assertRaises(ValueError):
                    probe.validate_output(output, [protected])
            self.assertEqual(probe.validate_output(root / 'diagnostic', [protected]), root / 'diagnostic')
            (root / 'diagnostic').mkdir()
            with self.assertRaises(FileExistsError):
                probe.validate_output(root / 'diagnostic', [protected])

    def test_normalization_uses_only_training_choices_and_rejects_partition_leakage(self):
        from patchwork_automaton.neural.rollout_records import Sample
        training = [dict(index=1, seed=10, partition='training', trajectories=[
            dict(path='train-a', samples=2, reward=1.)]),
            dict(index=2, seed=20, partition='training', trajectories=[
                dict(path='train-b', samples=1, reward=-1.)])]
        heldout = [dict(index=3, seed=30, partition='validation', trajectories=[
            dict(path='heldout-extreme', samples=1, reward=1.)])]
        samples = {
            'train-a': [Sample(dict(candidate_mask=np.ones(2, bool)), np.zeros(0), True, 0, 0.),
                        Sample(dict(candidate_mask=np.ones(1, bool)), np.zeros(0), True, 0, -100.)],
            'train-b': [Sample(dict(candidate_mask=np.ones(2, bool)), np.zeros(0), True, 0, .5)],
            'heldout-extreme': [Sample(dict(candidate_mask=np.ones(2, bool)), np.zeros(0), True, 0, 1000.)],
        }
        reads = []
        def reader(path):
            reads.append(path)
            return iter(samples[path])
        with patch('patchwork_automaton.neural.experiment.read_trajectory', side_effect=reader):
            result = probe.training_normalization_checked(training, heldout, 1.)
        self.assertEqual(set(reads), {'train-a', 'train-b'})
        self.assertAlmostEqual(result['center'], -.25)
        self.assertAlmostEqual(result['scale'], 1.25)
        self.assertEqual(result['training_choices'], 2)
        variants = [deepcopy(heldout) for _ in range(3)]
        variants[0][0]['index'] = 1
        variants[1][0]['partition'] = 'training'
        variants[2][0]['trajectories'][0]['path'] = 'train-a'
        for invalid in variants:
            with self.subTest(invalid=invalid), self.assertRaises(ValueError):
                probe.training_normalization_checked(training, invalid, 1.)

    def test_actual_restore_preserves_adam_rng_and_traces_correct_entropy(self):
        import tensorflow as tf
        from examples.train_hartford_ppo import checkpoint_hashes, training_state
        from patchwork_automaton.neural.batching import record_batch
        from patchwork_automaton.neural.compact_identity_model import CompactIdentityActorCritic
        from patchwork_automaton.neural.experiment import make_trainer, save_checkpoint
        from patchwork_automaton.neural.rollout_records import Sample
        from patchwork_automaton.neural.standard_policy import StandardPolicy
        from test_compact_identity import record

        config = dict(algorithm='ppo', architecture='compact-identity-standard-v2',
                      learning_rate=.0001, value_learning_rate=.0003, entropy_weight=.01,
                      train_batch=2, seed=17, compact_input_mib=16)
        with tf.device('/CPU:0'), TemporaryDirectory() as folder:
            root = Path(folder)
            model = CompactIdentityActorCritic()
            model(model.example_inputs())
            trainer = make_trainer(model, config)
            for optimizer, steps in ((trainer.optimizer, 17), (trainer.critic_optimizer, 23)):
                optimizer.iterations.assign(steps)
                for i, variable in enumerate(optimizer.variables[2:], 2):
                    variable.assign(np.full(variable.shape, i / 1000, np.float32))
            trainer.rng.random(19)
            expected = training_state(model, trainer)
            parent = save_checkpoint(root / 'original/checkpoints', model, trainer,
                                     dict(round=8, config=config), policy_type=StandardPolicy)
            original_hashes = checkpoint_hashes(parent)
            sample = Sample(dict(_compact=record(), candidate_mask=np.ones(2, bool)),
                            np.zeros(0, np.float32), True, 0, 0.)
            metrics = {}
            for coefficient in (.01, 0.):
                branch = root / f'branch-{coefficient}'
                loaded, restored, state, proof = probe.restore_branch(parent, branch, coefficient)
                self.assertEqual(training_state(loaded, restored), expected)
                self.assertEqual(state['config'], dict(config, entropy_weight=coefficient))
                self.assertEqual(restored.entropy_weight, coefficient)
                batch = record_batch(loaded, [sample])
                old = tf.nn.log_softmax(loaded(batch)['logits'])[:, 0]
                metrics[coefficient] = np.asarray(restored.measure(
                    batch, np.asarray([0], np.int32), np.asarray([1.], np.float32),
                    old, np.asarray([1.], np.float32)))
                self.assertEqual(training_state(loaded, restored), expected)
            self.assertGreater(metrics[0.][3], 0.)
            self.assertAlmostEqual(metrics[0.][0] - metrics[.01][0], .01 * metrics[0.][3], places=6)
            self.assertEqual(checkpoint_hashes(parent), original_hashes)
            self.assertEqual(json.loads((parent / 'state.json').read_text())['config']['entropy_weight'], .01)

    def test_real_gradient_scan_weights_partial_batches_and_metrics_are_read_only(self):
        import tensorflow as tf
        from examples.train_hartford_ppo import training_state
        from patchwork_automaton.neural.batching import record_batch
        from patchwork_automaton.neural.compact_identity_model import CompactIdentityActorCritic
        from patchwork_automaton.neural.experiment import make_trainer
        from patchwork_automaton.neural.rollout_records import Sample, TrajectoryWriter
        from test_compact_identity import record

        config = dict(algorithm='ppo', architecture='compact-identity-standard-v2',
                      learning_rate=.0001, value_learning_rate=.0003, entropy_weight=.01,
                      train_batch=2, seed=17, compact_input_mib=16)
        with tf.device('/CPU:0'), TemporaryDirectory() as folder:
            model = CompactIdentityActorCritic()
            model(model.example_inputs())
            trainer = make_trainer(model, config)
            games = []
            for index, reward in enumerate((1., -1., 1.)):
                sample = Sample(dict(_compact=record(life=12-index, lands=index+1),
                                     candidate_mask=np.ones(2, bool)),
                                np.zeros(0, np.float32), True, index % 2, 0.)
                prediction = model(record_batch(model, [sample]))
                sample.value = float(prediction['value'][0, 0])
                sample.log_probs = tf.nn.log_softmax(prediction['logits']).numpy()[0]
                writer = TrajectoryWriter(Path(folder) / f'game-{index}.pkl.gz')
                writer.write(sample)
                writer.close()
                games.append(dict(index=index, seed=50+index, partition='training', trajectories=[
                    dict(path=str(writer.path), samples=1, reward=reward)]))
            norm = probe.training_normalization_checked(games, [], 1.)
            before = training_state(model, trainer)
            scans = []
            for size in (2, 3):
                with patch.object(probe, 'BATCH_SIZE', size):
                    scans.append(probe.gradient_decomposition(model, trainer, games, norm, lambda *a, **k: None))
            self.assertEqual(scans[0]['choices'], 3)
            self.assertEqual([row['choices'] for row in scans[0]['minibatches']], [2, 1])
            for key, value in scans[0]['aggregate'].items():
                if value is None:
                    self.assertIsNone(scans[1]['aggregate'][key])
                else:
                    np.testing.assert_allclose(value, scans[1]['aggregate'][key], rtol=2e-4, atol=2e-6)
            metrics = probe.custom_metrics(model, games, norm, .2, lambda *a, **k: None, 'test')
            self.assertEqual(metrics['choices'], 3)
            self.assertEqual(metrics['value_samples'], 3)
            self.assertAlmostEqual(metrics['unclipped_advantage_gain'], 0., places=5)
            self.assertAlmostEqual(metrics['clipping_penalty'], 0., places=5)
            self.assertAlmostEqual(metrics['raw_return_gain'], 0., places=5)
            self.assertGreater(metrics['entropy'], 0.)
            self.assertEqual(training_state(model, trainer), before)


class AdmissionTests(unittest.TestCase):
    def fixture(self, root):
        from examples import train_hartford_ppo as driver
        config = dict(adam_state='inherited', continuation_profile='adam-ab-v1',
                      architecture='compact-identity-standard-v2', algorithm='ppo',
                      entropy_weight=.01, games_per_round=5000, rounds=10, train_batch=512,
                      ppo_epochs=2, value_max_steps=785, compact_input_mib=1024,
                      update_timeout=1800., advantage_estimator='monte-carlo',
                      critic_target='terminal_outcome', seed=672611050000, opponent_recipe='diverse',
                      learning_rate=.0001, value_learning_rate=.0003, target_kl=.02,
                      max_state_kl=.5, ppo_clip=.2, advantage_scale_floor=1.,
                      concurrent_updates=True, critic_unroll=1, critic_update_scope='all',
                      advantage_baseline='critic', use_identity=True, use_rules=False,
                      validation_fraction=.2, skip_evaluations=True,
                      fork=dict(external_opponents={str(n): {'hashes': {'policy.keras': 'f' * 64}}
                                                    for n in (1025, 1050, 1075)}))
        report = dict(status='complete', completed_games=50000, config=config, checkpoints={}, rounds=[])
        for number in (8, 9, 10):
            checkpoint = root / 'checkpoints' / f'round-{number:04d}'
            checkpoint.mkdir(parents=True)
            for filename in driver.CHECKPOINT_FILES:
                (checkpoint / filename).write_text(filename)
            (checkpoint / 'state.json').write_text(json.dumps(dict(round=number, config=config)))
            report['checkpoints'][str(number)] = driver.checkpoint_hashes(checkpoint)
        for number in (9, 10):
            rows = driver.planned_training(config, number)
            for row in rows:
                if row['opponent_kind'] == 'frozen_neural':
                    version = str(row['opponent_version'])
                    external = config['fork']['external_opponents'].get(version)
                    hashes = external['hashes'] if external else report['checkpoints'][version]
                    row['opponent_checkpoint_sha256'] = hashes['policy.keras']
                row.update(status='draw', winner_seat=None, draw=True, learner_won=False,
                           adjudicated=True, trajectories=[])
            game = next(row for row in rows if row['partition'] == 'training')
            retained = root / f'round-{number}-retained.pkl.gz'
            retained.write_bytes(b'Hash-pinned fixture; admission must never unpickle it.')
            game['trajectories'] = [dict(path=str(retained), sha256=probe.sha(retained), samples=1,
                                         reward=0., player=game['learner_seat'], deck=game['learner_deck'])]
            path = root / f'round-{number}-games.json'
            path.write_text(json.dumps(rows))
            report['rounds'].append(dict(round=number, games_file=str(path), games_sha256=probe.sha(path)))
        (root / 'report.json').write_text(json.dumps(report))
        spec = dict(schema=1, original_output=str(root), datasets=[dict(round=9, checkpoint_round=8),
                    dict(round=10, checkpoint_round=9)], operation_seed=probe.OPERATION_SEED,
                    bootstrap_seed=probe.BOOTSTRAP_SEED, bootstrap_resamples=4000)
        return spec, report

    def test_exact_retained_panels_admitted_without_reading_or_updating_models(self):
        with TemporaryDirectory() as folder:
            root = Path(folder)
            spec, report = self.fixture(root)
            before = {str(path): probe.sha(path) for path in root.rglob('*') if path.is_file()}
            pins = {}
            panels, config = probe.admit(spec, pins)
            self.assertEqual(config, report['config'])
            self.assertEqual([(p['round'], p['checkpoint_round']) for p in panels], [(9, 8), (10, 9)])
            self.assertEqual([len(p['training']) for p in panels], [4000, 4000])
            self.assertEqual([len(p['validation']) for p in panels], [1000, 1000])
            self.assertIn(str(root / 'round-9-retained.pkl.gz'), pins)
            self.assertEqual({str(path): probe.sha(path) for path in root.rglob('*') if path.is_file()}, before)
            (root / 'round-9-retained.pkl.gz').write_bytes(b'changed')
            with self.assertRaisesRegex(ValueError, 'Protected input changed'):
                probe.admit(spec, {})

    def test_panel_selection_and_recipe_changes_are_rejected_before_model_loading(self):
        with TemporaryDirectory() as folder:
            root = Path(folder)
            spec, report = self.fixture(root)
            for field, value in (('datasets', [dict(round=10, checkpoint_round=9)]),
                                 ('bootstrap_seed', 1), ('bootstrap_resamples', 100), ('operation_seed', 1)):
                with self.subTest(field=field), self.assertRaises(ValueError):
                    probe.admit(dict(spec, **{field: value}), {})
            for field, value in (('adam_state', 'fresh'), ('entropy_weight', 0.), ('train_batch', 256),
                                 ('ppo_epochs', 1), ('value_max_steps', 157), ('compact_input_mib', 2048),
                                 ('update_timeout', 3600.), ('advantage_estimator', 'gae')):
                changed = deepcopy(report)
                changed['config'][field] = value
                (root / 'report.json').write_text(json.dumps(changed))
                with self.subTest(field=field), self.assertRaises(ValueError):
                    probe.admit(spec, {})


if __name__ == '__main__':
    unittest.main()
