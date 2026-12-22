"""Outcome learning over fresh v4 engine trajectories.

The model and feature contract are unchanged. Temperature belongs to the PPO
distribution, including its gradients, entropy and exact KL checks; it does not
modify saved model logits or behavior-cloning objectives.
"""
from copy import deepcopy
from dataclasses import dataclass
import json
from pathlib import Path

import numpy as np
import tensorflow as tf

from ..neural.compact_ppo import CompactPPOTrainer
from ..neural.compact_standard_model import CompactActorCritic
from ..neural.inference_processes import weights_digest
from ..neural.ppo import value_prediction_diagnostics
from ..neural.rollout_records import read_trajectory
from .hartford_native_features import NativeDecision, PackedBuilder, VERSION
from .hartford_native_model import HartfordNativeActorCritic, TensorStore

CHUNK_SAMPLES = 8192


def _combine_value_metrics(rows):
    rows = [row for row in rows if row['samples']]
    count = sum(row['samples'] for row in rows)
    if not count:
        return dict(samples=0)
    def mean(key):
        return sum(row['samples'] * row[key] for row in rows) / count
    target_mean, prediction_mean = mean('target_mean'), mean('prediction_mean')
    target_second = sum(row['samples'] * (row['constant_baseline_mse'] + row['target_mean']**2)
                        for row in rows) / count
    prediction_second = sum(row['samples'] * (row['prediction_std']**2 + row['prediction_mean']**2)
                            for row in rows) / count
    target_variance = max(0., target_second - target_mean**2)
    prediction_variance = max(0., prediction_second - prediction_mean**2)
    residual_variance = max(0., mean('mse') - (target_mean - prediction_mean)**2)
    return dict(samples=count, mse=mean('mse'), zero_baseline_mse=mean('zero_baseline_mse'),
                constant_baseline_mse=target_variance, target_mean=target_mean,
                prediction_mean=prediction_mean, prediction_std=float(np.sqrt(prediction_variance)),
                explained_variance=1-residual_variance/target_variance if target_variance > 0 else None)


@dataclass
class _Rollout:
    store: TensorStore
    count: int
    returns: np.ndarray
    advancing: np.ndarray
    behavior_values: np.ndarray
    choices: np.ndarray
    game_ids: set
    input_bytes: int


class NativePPOTrainer(CompactPPOTrainer):
    """Guarded PPO with explicit native-version and on-policy admission."""

    def __init__(self, model, *, temperature=0.5, **kwargs):
        if not isinstance(model, HartfordNativeActorCritic) or model.input_format != VERSION:
            raise ValueError('Native PPO requires the current native Hartford model')
        if 'policy_temperature' in kwargs:
            raise ValueError('Use temperature to set the native sampling distribution')
        super().__init__(model, policy_temperature=temperature, **kwargs)

    def _state(self):
        return dict(model=weights_digest(self.model.get_weights()),
                    actor_optimizer=weights_digest([np.asarray(v) for v in self.optimizer.variables]),
                    critic_optimizer=weights_digest([np.asarray(v) for v in self.critic_optimizer.variables]),
                    rng=json.dumps(self.rng.bit_generator.state, sort_keys=True))

    def _load_files(self, trajectories):
        trajectories = list(trajectories)
        if not trajectories:
            raise ValueError('Expected nonempty native trajectories')
        builder = PackedBuilder(self.input_budget_bytes)
        returns, advancing, values, old = [], [], [], []
        paths, game_ids = set(), set()
        for trajectory in trajectories:
            if 'game_id' not in trajectory:
                raise ValueError('Native trajectories require whole-game identity')
            game_ids.add(str(trajectory['game_id']))
            path = str(Path(trajectory['path']).resolve())
            if path in paths:
                raise ValueError('Duplicate native trajectory path')
            paths.add(path)
            if trajectory.get('policy_temperature') != self.policy_temperature:
                raise ValueError('Trajectory sampling temperature differs from PPO')
            if trajectory.get('adjudicated') or trajectory.get('reward') not in (-1., 0., 1.):
                raise ValueError('Native PPO requires genuine terminal outcomes')
            count = 0
            for sample in read_trajectory(path):
                record = sample.arrays.get('_compact')
                if (not isinstance(record, NativeDecision) or record.input_format != VERSION
                        or record.identity_count != len(self.model.native_cards) or np.size(sample.memory)):
                    raise ValueError('Trajectory native feature contract differs')
                mask = np.asarray(sample.arrays['candidate_mask'])
                probabilities = sample.log_probs
                if (probabilities is None or np.shape(probabilities) != np.shape(mask)
                        or mask.ndim != 1 or len(mask) != len(record.roles) or not mask.all()
                        or not np.isfinite(probabilities).all() or not np.isfinite(sample.value)
                        or not np.isclose(np.exp(probabilities).sum(), 1., atol=1e-5)
                        or not 0 <= sample.action < len(mask)):
                    raise ValueError('Invalid frozen native behavior distribution')
                builder.append(record, action=sample.action)
                returns.append(trajectory['reward'])
                advancing.append(float(sample.advance))
                values.append(sample.value)
                old.append(np.asarray(probabilities, np.float32))
                count += 1
            if count != trajectory['samples'] or count == 0:
                raise ValueError('Incomplete or empty native trajectory')
        arrays = builder.finish()
        del builder
        returns = np.asarray(returns, np.float32)
        advancing = np.asarray(advancing, np.float32)
        values = np.asarray(values, np.float32)
        choices = np.diff(arrays['action_splits']) > 1
        arrays.update(returns=returns, advancing=advancing, behavior_log_probs=np.concatenate(old))
        input_bytes = sum(a.nbytes for a in arrays.values())
        if input_bytes > self.input_budget_bytes:
            raise ValueError('Native rollout exceeds its declared input budget')
        with tf.device(self.device):
            store = TensorStore(arrays)
        return _Rollout(store, len(returns), returns, advancing, values, choices, game_ids, input_bytes)

    def _batch(self, data, ids):
        with tf.device(self.device):
            ids = tf.convert_to_tensor(ids, tf.int32)
            batch = data.store.batch(ids)
            batch['advance_memory'] = tf.gather(data.store.data['advancing'], ids)[:, None]
            return batch, tf.gather(data.store.data['returns'], ids)

    def _file_chunks(self, trajectories):
        # Warmup and diagnostics need not put all 2,000 games on the GPU at
        # once. Chunk whole trajectory files by declared sample count; each
        # file is still validated in full and input bytes remain hard-bounded.
        pending, samples, paths = [], 0, set()
        for trajectory in trajectories:
            path = str(Path(trajectory['path']).resolve())
            if path in paths:
                raise ValueError('Duplicate native trajectory path')
            paths.add(path)
            if pending and samples + trajectory['samples'] > CHUNK_SAMPLES:
                yield self._load_files(pending)
                pending, samples = [], 0
            pending.append(trajectory)
            samples += trajectory['samples']
        if pending:
            yield self._load_files(pending)

    def _measure_files(self, data):
        predictions = np.empty(data.count, np.float32)
        kl_sum = entropy_sum = 0.
        max_kl = max_logp_error = max_probability_error = 0.
        choices = 0
        for start in range(0, data.count, self.batch_size):
            ids = np.arange(start, min(start + self.batch_size, data.count), dtype=np.int32)
            batch, _ = self._batch(data, ids)
            with tf.device(self.device):
                output = self.model(batch, training=False)
                new = self.policy_log_probs(output['logits'])
                old = CompactActorCritic.dense_logits(
                    tf.gather(data.store.data['behavior_log_probs'], batch['action_indices']), batch)
            legal = batch['candidate_mask'].numpy()
            old_array, new_array = old.numpy(), new.numpy()
            # Padding is not a candidate and its sentinel may differ after
            # scaling. Compare only actual candidates and normalize full rows.
            old_probability, new_probability = np.exp(old_array), np.exp(new_array)
            kl = np.maximum(np.sum(old_probability * (old_array - new_array), axis=1), 0.)
            selected = data.choices[ids]
            kl_sum += float(kl[selected].sum(dtype=np.float64))
            max_kl = max(max_kl, float(np.max(kl[selected], initial=0)))
            entropy = -np.sum(new_probability * new_array, axis=1)
            entropy_sum += float(entropy[selected].sum(dtype=np.float64))
            choices += int(selected.sum())
            max_logp_error = max(max_logp_error, float(np.max(np.abs(old_array[legal] - new_array[legal]), initial=0)))
            max_probability_error = max(max_probability_error, float(np.max(np.abs(old_probability - new_probability), initial=0)))
            predictions[ids] = np.asarray(output['value'])[:, 0]
        result = dict(samples=data.count, games=len(data.game_ids), choice_samples=choices,
                      mean_policy_kl=kl_sum / max(choices, 1), max_state_kl=max_kl,
                      entropy=entropy_sum / max(choices, 1), max_log_probability_error=max_logp_error,
                      max_probability_error=max_probability_error, policy_temperature=self.policy_temperature,
                      max_behavior_value_error=float(np.max(np.abs(predictions - data.behavior_values), initial=0)),
                      value=value_prediction_diagnostics(data.returns, predictions, data.advancing.astype(bool)),
                      behavior_value=value_prediction_diagnostics(data.returns, data.behavior_values, data.advancing.astype(bool)),
                      input_bytes=data.input_bytes)
        if not np.isfinite(predictions).all() or not all(np.isfinite(result[k]) for k in
                ('mean_policy_kl', 'max_state_kl', 'entropy', 'max_log_probability_error', 'max_probability_error')):
            raise FloatingPointError('Nonfinite native rollout diagnostics')
        return result

    def evaluate_files(self, trajectories):
        """Measure held-out whole-game trajectories without changing any state."""
        before = self._state()
        trajectories = list(trajectories)
        if not trajectories:
            raise ValueError('Expected nonempty native trajectories')
        rows = []
        for chunk in self._file_chunks(trajectories):
            rows.append(self._measure_files(chunk))
            del chunk
        choices = sum(row['choice_samples'] for row in rows)
        result = dict(samples=sum(row['samples'] for row in rows),
                      games=len({str(row['game_id']) for row in trajectories}), choice_samples=choices,
                      policy_temperature=self.policy_temperature, chunks=len(rows),
                      chunk_sample_target=CHUNK_SAMPLES)
        for key in ('mean_policy_kl', 'entropy'):
            result[key] = sum(row[key] * row['choice_samples'] for row in rows) / max(choices, 1)
        for key in ('max_state_kl', 'max_log_probability_error', 'max_probability_error',
                    'max_behavior_value_error', 'input_bytes'):
            result[key] = max(row[key] for row in rows)
        for key in ('value', 'behavior_value'):
            result[key] = _combine_value_metrics([row[key] for row in rows])
        if self._state() != before:
            raise RuntimeError('Native held-out evaluation changed training state')
        result['training_state_unchanged'] = True
        return result

    def update_files(self, trajectories):
        trajectories = list(trajectories)
        admission = self.evaluate_files(trajectories)
        self._admit_behavior(admission)
        with tf.device(self.device):
            result = super().update_files(trajectories)
        result.update(policy_temperature=self.policy_temperature, behavior_admission=admission)
        return result

    @staticmethod
    def _admit_behavior(admission):
        # CPU inference and GPU fitting may differ by floating-point roundoff.
        # Both frozen policy probabilities and critic values must be reproduced
        # before any update. Stale values would corrupt actor advantages even
        # when the actor itself has not changed since collection.
        if (admission['max_log_probability_error'] > 1e-3
                or admission['max_probability_error'] > 2e-5
                or admission['max_state_kl'] > 1e-5):
            raise ValueError('Native rollout behavior does not match the current actor')
        if admission['max_behavior_value_error'] > 1e-3:
            raise ValueError('Native rollout values do not match the current critic')

    def warmup_critic(self, training, validation, *, epochs=3, seed=0, batch_size=256):
        """Fit only value weights, selecting the initial or best held-out critic.

        The selected critic optimizer is restored with its weights. Actor,
        actor Adam and the PPO sampler remain byte-exact throughout. Warmup
        shuffling uses an independent RNG and no held-out game contributes a
        gradient. The caller retains the complete game/outcome receipts.
        """
        if type(epochs) is not int or epochs < 1 or type(batch_size) is not int or batch_size < 1:
            raise ValueError('Invalid critic warmup limits')
        training, validation = list(training), list(validation)
        training_ids = {str(t['game_id']) for t in training}
        validation_ids = {str(t['game_id']) for t in validation}
        if training_ids & validation_ids:
            raise ValueError('Critic warmup partitions overlap whole games')
        frozen_actor = weights_digest(self.model.actor.get_weights())
        frozen_optimizer = weights_digest([np.asarray(v) for v in self.optimizer.variables])
        frozen_rng = deepcopy(self.rng.bit_generator.state)
        training_admission = self.evaluate_files(training)
        initial = self.evaluate_files(validation)
        self._admit_behavior(training_admission)
        self._admit_behavior(initial)
        if not initial['value'].get('samples'):
            raise ValueError('Critic warmup holdout has no advancing observations')
        best_loss = initial['value']['mse']
        best_epoch = 0
        best_weights = self.model.critic.get_weights()
        best_optimizer = [np.asarray(v).copy() for v in self.critic_optimizer.variables]
        rng = np.random.default_rng(seed)
        history = []
        progress = getattr(self, 'progress_callback', None)
        for epoch in range(1, epochs + 1):
            steps = 0
            shuffled = [training[index] for index in rng.permutation(len(training))]
            for chunk in self._file_chunks(shuffled):
                order = rng.permutation(chunk.count)
                for start in range(0, chunk.count, batch_size):
                    batch, returns = self._batch(chunk, order[start:start + batch_size])
                    with tf.device(self.device):
                        self.critic_step(batch, returns)
                    steps += 1
                    if progress is not None and steps % 100 == 0:
                        progress(dict(phase='critic_warmup', epoch=epoch, steps=steps))
                del chunk
            measured = self.evaluate_files(validation)
            history.append(dict(epoch=epoch, steps=steps, validation=measured))
            if progress is not None:
                progress(dict(phase='critic_warmup_epoch_complete', epoch=epoch,
                              steps=steps, validation_mse=measured['value']['mse']))
            if measured['value']['mse'] < best_loss:
                best_loss = measured['value']['mse']
                best_epoch = epoch
                best_weights = self.model.critic.get_weights()
                best_optimizer = [np.asarray(v).copy() for v in self.critic_optimizer.variables]
        self.model.critic.set_weights(best_weights)
        for variable, value in zip(self.critic_optimizer.variables, best_optimizer, strict=True):
            variable.assign(value)
        if (weights_digest(self.model.actor.get_weights()) != frozen_actor
                or weights_digest([np.asarray(v) for v in self.optimizer.variables]) != frozen_optimizer
                or self.rng.bit_generator.state != frozen_rng):
            raise RuntimeError('Critic warmup changed the frozen actor or PPO sampler')
        selected = self.evaluate_files(validation)
        return dict(training_games=len(training_ids), validation_games=len(validation_ids),
                    training_samples=training_admission['samples'], validation_samples=initial['samples'],
                    training_admission=training_admission,
                    epochs=history, initial_validation=initial, selected_validation=selected,
                    best_epoch=best_epoch, best_validation_mse=best_loss,
                    actor_unchanged=True, actor_optimizer_unchanged=True, sampler_unchanged=True,
                    sample_order='whole_trajectory_shuffle_then_within_chunk_shuffle',
                    chunk_sample_target=CHUNK_SAMPLES,
                    policy_temperature=self.policy_temperature,
                    critic_optimizer_steps=int(self.critic_optimizer.iterations))
