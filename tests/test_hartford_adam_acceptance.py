"""Fail-closed guards for the disposable Adam acceptance runner."""
import importlib.util
import os
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

os.environ.setdefault('TF_CPP_MIN_LOG_LEVEL', '3')
os.environ.setdefault('TF_NUM_INTRAOP_THREADS', '2')
os.environ.setdefault('TF_NUM_INTEROP_THREADS', '1')


SCRIPT = Path(__file__).parents[1] / 'docs/benchmarks/hartford-identity-adam-ab-2026-11-05/acceptance.py'
SPEC = importlib.util.spec_from_file_location('hartford_adam_acceptance', SCRIPT)
acceptance = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(acceptance)


class AcceptanceGuardTests(unittest.TestCase):
    def test_rejects_writing_under_or_over_protected_inputs(self):
        with TemporaryDirectory() as folder:
            root = Path(folder)
            for relative in ('parent', 'parent/checkpoints/scratch', '.'):
                with self.subTest(relative=relative), self.assertRaisesRegex(ValueError, 'protected input'):
                    acceptance.validate_output(root / relative, [root / 'parent'])

    def test_separate_output_must_be_new(self):
        with TemporaryDirectory() as folder:
            root = Path(folder)
            proposed = root / 'acceptance'
            self.assertEqual(acceptance.validate_output(proposed, [root / 'parent']), proposed)
            proposed.mkdir()
            with self.assertRaisesRegex(FileExistsError, 'never overwrite'):
                acceptance.validate_output(proposed, [root / 'parent'])

    def test_requires_both_optimizers_to_advance_once(self):
        for after in (dict(actor=1, critic=2), dict(actor=0, critic=0), dict(actor=2, critic=2)):
            with self.subTest(after=after), self.assertRaisesRegex(ValueError, 'Both Adam iteration counters'):
                acceptance.require_increment(dict(actor=0, critic=0), after)

    def test_resume_must_keep_progress_in_both_counters(self):
        acceptance.require_increment(dict(actor=0, critic=0), dict(actor=1, critic=1))
        acceptance.require_increment(dict(actor=1, critic=1), dict(actor=2, critic=2))
        with self.assertRaisesRegex(ValueError, 'Both Adam iteration counters'):
            acceptance.require_increment(dict(actor=1, critic=1), dict(actor=1, critic=1))

    def test_hash_pins_detect_modified_original(self):
        with TemporaryDirectory() as folder:
            original = Path(folder) / 'original'
            original.write_text('pinned')
            pins = {str(original): acceptance.sha(original)}
            acceptance.verify(pins)
            original.write_text('changed')
            with self.assertRaisesRegex(ValueError, 'Pinned acceptance input changed'):
                acceptance.verify(pins)

    def test_actual_synthetic_step_survives_production_checkpoint_roundtrip(self):
        import numpy as np
        import tensorflow as tf
        from examples.train_hartford_ppo import training_state
        from patchwork_automaton.neural.compact_identity_model import CompactIdentityActorCritic
        from patchwork_automaton.neural.experiment import make_trainer, save_checkpoint, load_checkpoint
        from patchwork_automaton.neural.rollout_records import Sample
        from patchwork_automaton.neural.standard_policy import StandardPolicy
        from test_compact_identity import record

        config = dict(algorithm='ppo', architecture='compact-identity-standard-v2',
                      learning_rate=.0001, value_learning_rate=.0003, train_batch=2, seed=17,
                      compact_input_mib=16, adam_state='fresh')
        samples = [Sample(dict(_compact=record(life=life), candidate_mask=np.ones(2, bool)),
                          np.zeros(0, np.float32), True, index, 0.)
                   for index, life in enumerate((12, 9))]
        rewards = np.asarray([1., -1.], np.float32)
        with tf.device('/CPU:0'), TemporaryDirectory() as folder:
            model = CompactIdentityActorCritic()
            model(model.example_inputs())
            trainer = make_trainer(model, config)
            first = acceptance.synthetic_step(model, trainer, samples, rewards)
            self.assertEqual(first['iterations_after'], dict(actor=1, critic=1))
            saved = training_state(model, trainer)
            save_checkpoint(folder, model, trainer, dict(round=1, config=config), policy_type=StandardPolicy)
            model, trainer, state = load_checkpoint(folder, policy_type=StandardPolicy)
            self.assertEqual(training_state(model, trainer), saved)
            self.assertEqual(state['config']['adam_state'], 'fresh')
            second = acceptance.synthetic_step(model, trainer, samples, rewards)
            self.assertEqual(second['iterations_after'], dict(actor=2, critic=2))


if __name__ == '__main__':
    unittest.main()
