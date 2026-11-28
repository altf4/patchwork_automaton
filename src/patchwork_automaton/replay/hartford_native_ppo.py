"""Outcome learning over fresh v4 engine trajectories.

The model and feature contract are unchanged. Temperature belongs to the PPO
distribution, including its gradients, entropy and exact KL checks; it does not
modify saved model logits or behavior-cloning objectives.
"""
from copy import deepcopy
from contextlib import contextmanager
from dataclasses import dataclass
import json
from pathlib import Path
import time

import numpy as np
import tensorflow as tf

from ..neural.compact_ppo import CompactPPOTrainer
from ..neural.compact_standard_model import CompactActorCritic
from ..neural.inference_processes import weights_digest
from ..neural.ppo import normalized_advantages, value_prediction_diagnostics
from ..neural.rollout_records import read_trajectory
from ..neural.rollback_rollouts import verify_outcome_file
from .hartford_native_features import NativeDecision, PackedBuilder, VERSION, DECKLIST_VERSION
from .hartford_native_model import HartfordNativeActorCritic, TensorStore
from .intermediate_credit import intermediate_targets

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
    game_ids: set
    input_bytes: int
    choices: np.ndarray | None = None
    advantages: np.ndarray | None = None

    def update_inputs(self):
        return (self.store, self.behavior_values, self.returns, self.advancing,
                self.choices, self.advantages, self.input_bytes)


class NativePPOTrainer(CompactPPOTrainer):
    """Guarded PPO with explicit native-version and on-policy admission."""

    def __init__(self, model, *, temperature=0.5, backup_weight=0., admission_batch_size=None,
                 intermediate_rewards=None, **kwargs):
        if not isinstance(model, HartfordNativeActorCritic) or model.input_format not in (VERSION, DECKLIST_VERSION):
            raise ValueError('Native PPO requires the current native Hartford model')
        if 'policy_temperature' in kwargs:
            raise ValueError('Use temperature to set the native sampling distribution')
        if not np.isfinite(backup_weight) or backup_weight < 0:
            raise ValueError('Backup weight must be finite and nonnegative')
        if intermediate_rewards is not None:
            if intermediate_rewards not in ('control', 'archetype'):
                raise ValueError('Unknown intermediate reward arm')
            if (backup_weight or kwargs.get('advantage_estimator') != 'gae'
                    or kwargs.get('gae_lambda', .95) != .95):
                raise ValueError('Intermediate rewards require matched GAE lambda .95 without backup penalties')
        super().__init__(model, policy_temperature=temperature, **kwargs)
        self.intermediate_rewards = intermediate_rewards
        self.backup_weight = float(backup_weight)
        self.admission_batch_size = admission_batch_size
        self._measure_batch_graph = None
        if backup_weight:
            from ..neural.batching import input_signature
            signature = input_signature(model.example_inputs())
            gradients = tuple(tf.TensorSpec(v.shape, tf.as_dtype(v.dtype)) for v in self.actor_variables)
            self.backup_gradients = tf.function(self._backup_gradients, input_signature=[signature], autograph=False)
            failure_signature = dict(signature,
                failure_old_logp=tf.TensorSpec([None], tf.float32),
                failure_weights=tf.TensorSpec([None], tf.float32),
                failure_owner=tf.TensorSpec([None], tf.int32),
                n_failures=tf.TensorSpec([], tf.int32),
                failure_behavior_log_probs=tf.TensorSpec([None], tf.float32))
            self.failure_gradients = tf.function(self._failure_gradients,
                input_signature=[failure_signature], autograph=False)
            self.apply_backup = tf.function(self._apply_actor_gradients, input_signature=[gradients], autograph=False)
            self.joint_step = tf.function(self._joint_step, input_signature=[*self.step.input_signature, gradients],
                                          autograph=False)

    def _state(self):
        return dict(model=weights_digest(self.model.get_weights()),
                    actor_optimizer=weights_digest([np.asarray(v) for v in self.optimizer.variables]),
                    critic_optimizer=weights_digest([np.asarray(v) for v in self.critic_optimizer.variables]),
                    rng=json.dumps(self.rng.bit_generator.state, sort_keys=True))

    def _load_files(self, trajectories, *, for_update=False, progress=None):
        trajectories = list(trajectories)
        if not trajectories:
            raise ValueError('Expected nonempty native trajectories')
        builder = PackedBuilder(self.input_budget_bytes)
        returns, advancing, values, old, raw_advantages = [], [], [], [], []
        paths, game_ids = set(), set()
        for trajectory in trajectories:
            verify_outcome_file(trajectory)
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
            if self.backup_weight and not trajectory.get('rollback_training'):
                raise ValueError('Staged self-play outcomes require a verified pruning receipt')
            if self.intermediate_rewards and trajectory.get('rollback_training') is not None:
                raise ValueError('Intermediate rewards require complete, unpruned seat trajectories')
            receipt = trajectory.get('intermediate_rewards')
            if self.intermediate_rewards:
                if (not isinstance(receipt, dict) or receipt.get('arm') != self.intermediate_rewards
                        or receipt.get('samples') != trajectory['samples'] or not trajectory.get('deck')
                        or receipt.get('deck') != trajectory['deck']):
                    raise ValueError('Intermediate reward receipt differs from the arm or seat trajectory')
            elif receipt is not None:
                raise ValueError('Intermediate reward trajectory supplied to an outcome-only trainer')
            potentials, revisions = [], []
            start = len(values)
            count = 0
            for sample in read_trajectory(path):
                record = sample.arrays.get('_compact')
                if (not isinstance(record, NativeDecision) or record.input_format != self.model.input_format
                        or getattr(record, 'visibility_mode', None) != self.model.visibility_mode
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
                if self.intermediate_rewards:
                    if '_reward_potential' not in sample.arrays or '_reward_revision' not in sample.arrays:
                        raise ValueError('Intermediate reward sample lacks a potential or revision')
                    potentials.append(sample.arrays['_reward_potential'])
                    revisions.append(sample.arrays['_reward_revision'])
                else:
                    returns.append(trajectory['reward'])
                advancing.append(float(sample.advance))
                values.append(sample.value)
                old.append(np.asarray(probabilities, np.float32))
                count += 1
                if progress is not None and len(values) % 10000 == 0:
                    progress.emit('packing', samples=len(values))
            if count != trajectory['samples'] or count == 0:
                raise ValueError('Incomplete or empty native trajectory')
            if self.intermediate_rewards:
                targets, credit = intermediate_targets(values[start:], potentials, revisions, trajectory['reward'],
                                                      arm=self.intermediate_rewards, lam=self.gae_lambda)
                returns.extend(targets)
                if for_update:
                    raw_advantages.extend(credit)
        arrays = builder.finish()
        del builder
        returns = np.asarray(returns, np.float32)
        advancing = np.asarray(advancing, np.float32)
        values = np.asarray(values, np.float32)
        choices = advantages = None
        if for_update:
            choices = np.diff(arrays['action_splits']) > 1
            if self.intermediate_rewards:
                advantages = normalized_advantages(raw_advantages, 0., choices, self.advantage_scale_floor)
            else:
                baseline = values if self.advantage_baseline == 'critic' else np.zeros_like(values)
                advantages = normalized_advantages(returns, baseline, choices, self.advantage_scale_floor)
            arrays['adv'] = advantages
        arrays.update(returns=returns, advancing=advancing, behavior_log_probs=np.concatenate(old))
        input_bytes = sum(a.nbytes for a in arrays.values())
        if input_bytes > self.input_budget_bytes:
            raise ValueError('Native rollout exceeds its declared input budget')
        with tf.device(self.device):
            store = TensorStore(arrays)
        return _Rollout(store, len(returns), returns, advancing, values, game_ids, input_bytes, choices, advantages)

    def _pack_update_files(self, trajectories, progress):
        if self.intermediate_rewards:
            return self._load_files(trajectories, for_update=True, progress=progress).update_inputs()
        return super()._pack_update_files(trajectories, progress)

    def _batch(self, data, ids):
        with tf.device(self.device):
            ids = tf.convert_to_tensor(ids, tf.int32)
            batch = data.store.batch(ids)
            batch['advance_memory'] = tf.gather(data.store.data['advancing'], ids)[:, None]
            return batch, tf.gather(data.store.data['returns'], ids)

    @staticmethod
    def _file_groups(trajectories):
        pending, samples, paths = [], 0, set()
        for trajectory in trajectories:
            path = str(Path(trajectory['path']).resolve())
            if path in paths:
                raise ValueError('Duplicate native trajectory path')
            paths.add(path)
            if pending and samples + trajectory['samples'] > CHUNK_SAMPLES:
                yield pending
                pending, samples = [], 0
            pending.append(trajectory)
            samples += trajectory['samples']
        if pending:
            yield pending

    def _file_chunks(self, trajectories):
        # Warmup and diagnostics keep only one whole-game group on the device.
        for group in self._file_groups(trajectories):
            yield self._load_files(group)

    def _measure_batch(self, packed, start, end):
        with tf.device(self.device):
            ids = tf.range(start, end)
            batch = TensorStore.batch_data(packed, ids)
            batch['advance_memory'] = tf.gather(packed['advancing'], ids)[:, None]
            output = self.model(batch, training=False)
            new = self.policy_log_probs(output['logits'])
            old = CompactActorCritic.dense_logits(
                tf.gather(packed['behavior_log_probs'], batch['action_indices']), batch)
            legal = batch['candidate_mask']
            splits = packed['action_splits']
            choices = tf.gather(splits, ids + 1) - tf.gather(splits, ids) > 1

            old_probability, new_probability = tf.exp(old), tf.exp(new)
            log_delta = old - new
            kl = tf.maximum(tf.reduce_sum(old_probability * log_delta, axis=1), 0.)
            chosen_kl = tf.where(choices, kl, 0.)
            entropy = -tf.reduce_sum(new_probability * new, axis=1)
            chosen_entropy = tf.where(choices, entropy, 0.)
            # Padded log probabilities have unequal sentinels after scaling,
            # while their probabilities both underflow to zero.
            log_error = tf.reduce_max(tf.where(legal, tf.abs(log_delta), 0.))
            probability_error = tf.reduce_max(tf.abs(old_probability - new_probability))
            summary = tf.stack([
                tf.reduce_sum(tf.cast(chosen_kl, tf.float64)),
                tf.reduce_sum(tf.cast(chosen_entropy, tf.float64)),
                tf.cast(tf.reduce_max(chosen_kl), tf.float64),
                tf.cast(log_error, tf.float64),
                tf.cast(probability_error, tf.float64),
                tf.cast(tf.math.count_nonzero(choices), tf.float64),
            ])
            return summary, output['value'][:, 0]

    def _measure_files(self, data, *, start=0, end=None, game_count=None, batch_size=None):
        packed = {key: value for key, value in data.store.data.items() if key != 'adv'}
        if self._measure_batch_graph is None:
            # Packed leading dimensions vary by chunk. A shape-polymorphic
            # signature shares one graph without capturing any chunk tensors.
            signature = {key: tf.TensorSpec((None, *value.shape[1:]), value.dtype)
                         for key, value in packed.items()}
            index = tf.TensorSpec([], tf.int32)
            self._measure_batch_graph = tf.function(self._measure_batch,
                input_signature=[signature, index, index], autograph=False)
        end = data.count if end is None else end
        batch_size = self.batch_size if batch_size is None else batch_size
        predictions = np.empty(end - start, np.float32)
        kl_sum = entropy_sum = 0.
        max_kl = max_logp_error = max_probability_error = 0.
        choices = 0
        for batch_start in range(start, end, batch_size):
            batch_end = min(batch_start + batch_size, end)
            summary, values = self._measure_batch_graph(packed, batch_start, batch_end)
            batch_kl, batch_entropy, worst_kl, worst_log, worst_probability, batch_choices = summary.numpy().tolist()
            if not np.isfinite((batch_kl, batch_entropy, worst_kl, worst_log, worst_probability)).all():
                raise FloatingPointError('Nonfinite native rollout diagnostics')
            kl_sum += batch_kl
            entropy_sum += batch_entropy
            max_kl = max(max_kl, worst_kl)
            max_logp_error = max(max_logp_error, worst_log)
            max_probability_error = max(max_probability_error, worst_probability)
            choices += int(batch_choices)
            predictions[batch_start - start:batch_end - start] = values.numpy()
        behavior_values = data.behavior_values[start:end]
        returns = data.returns[start:end]
        advancing = data.advancing[start:end].astype(bool)
        result = dict(samples=len(predictions), games=len(data.game_ids) if game_count is None else game_count,
                      choice_samples=choices,
                      mean_policy_kl=kl_sum / max(choices, 1), max_state_kl=max_kl,
                      entropy=entropy_sum / max(choices, 1), max_log_probability_error=max_logp_error,
                      max_probability_error=max_probability_error, policy_temperature=self.policy_temperature,
                      max_behavior_value_error=float(np.max(np.abs(predictions - behavior_values), initial=0)),
                      value=value_prediction_diagnostics(returns, predictions, advancing),
                      behavior_value=value_prediction_diagnostics(returns, behavior_values, advancing),
                      input_bytes=data.input_bytes)
        if not np.isfinite(predictions).all() or not all(np.isfinite(result[k]) for k in
                ('mean_policy_kl', 'max_state_kl', 'entropy', 'max_log_probability_error', 'max_probability_error')):
            raise FloatingPointError('Nonfinite native rollout diagnostics')
        return result

    def evaluate_files(self, trajectories, *, resident=None, progress=None):
        """Measure held-out whole-game trajectories without changing any state."""
        before = self._state()
        trajectories = list(trajectories)
        if not trajectories:
            raise ValueError('Expected nonempty native trajectories')
        rows = []
        if resident is None:
            for chunk in self._file_chunks(trajectories):
                rows.append(self._measure_files(chunk))
                del chunk
        else:
            batch_size = self.batch_size if self.admission_batch_size is None else self.admission_batch_size
            if type(batch_size) is not int or batch_size < 1:
                raise ValueError('Resident admission batch size must be a positive integer')
            start = 0
            for group in self._file_groups(trajectories):
                end = start + sum(trajectory['samples'] for trajectory in group)
                if end > resident.count:
                    raise ValueError('Resident rollout does not cover the admission schedule')
                game_count = len({str(trajectory['game_id']) for trajectory in group})
                rows.append(self._measure_files(resident, start=start, end=end, game_count=game_count,
                                                batch_size=batch_size))
                start = end
                if progress is not None:
                    progress.emit('behavior_admission', samples=start, total=resident.count)
            if start != resident.count:
                raise ValueError('Resident rollout does not cover the admission schedule')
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
        if resident is not None:
            result['input_storage'] = 'shared_resident_rollout'
            result['admission_batch_size'] = batch_size
        if self._state() != before:
            raise RuntimeError('Native held-out evaluation changed training state')
        result['training_state_unchanged'] = True
        return result

    def _backup_gradients(self, batch):
        from .block_cancel_loss import grouped_rejected_choice_loss
        with tf.GradientTape() as tape:
            # Use the original menu at the actual sampling temperature. This term has
            # neither a PPO ratio nor any return, advantage, value or critic graph.
            logits = self.model.actor(batch, training=True) / self.policy_temperature
            loss = grouped_rejected_choice_loss(logits, batch['action_owner'], batch['labels'])
            loss = tf.debugging.check_numerics(self.backup_weight * loss, 'Nonfinite backup loss')
        return tuple(tf.convert_to_tensor(g) for g in tape.gradient(loss, self.actor_variables,
                                                        unconnected_gradients=tf.UnconnectedGradients.ZERO))

    def _failure_terms(self, batch, *, training):
        logits = self.model.actor(batch, training=training) / self.policy_temperature
        owner, n = batch['action_owner'], batch['n_examples']
        peak = tf.math.unsorted_segment_max(logits, owner, n)
        centered = logits - tf.gather(peak, owner)
        mass = tf.math.unsorted_segment_sum(tf.exp(centered), owner, n)
        logp = centered - tf.gather(tf.math.log(mass), owner)
        chosen = tf.gather(logp, batch['labels'])
        ratio = tf.exp(chosen - batch['failure_old_logp'])
        # A failed attempt has fixed advantage -1. Each incident has total weight
        # one across its sampled decisions, irrespective of payment/reset length.
        loss = tf.reduce_sum(batch['failure_weights'] * tf.maximum(
            ratio, tf.clip_by_value(ratio, 1-self.clip_ratio, 1+self.clip_ratio)))
        return loss / tf.cast(batch['n_failures'], tf.float32), logp, chosen

    def _failure_gradients(self, batch):
        with tf.GradientTape() as tape:
            loss, _, _ = self._failure_terms(batch, training=True)
            loss = tf.debugging.check_numerics(self.backup_weight * loss, 'Nonfinite failed-attempt loss')
        return tuple(tf.convert_to_tensor(g) for g in tape.gradient(loss, self.actor_variables,
                                                        unconnected_gradients=tf.UnconnectedGradients.ZERO))

    def _apply_actor_gradients(self, gradients):
        from ..neural.ppo import _assert_finite_gradients
        with tf.control_dependencies([_assert_finite_gradients(gradients, 'Nonfinite self-play actor gradient')]):
            gradients, norm = tf.clip_by_global_norm(gradients, self.clip_norm)
            self.optimizer.apply_gradients(zip(gradients, self.actor_variables))
        return norm

    def _joint_step(self, batch, actions, returns, old_logp, advantages, backup_gradients):
        with tf.GradientTape() as tape:
            output = self.model.actor_output(batch, training=True)
            terms = self._terms_from_output(output, self.policy_log_probs(output['logits']),
                                            batch, actions, returns, old_logp, advantages)
            loss = terms[1] - self.entropy_weight * terms[3]
        gradients = tape.gradient(loss, self.actor_variables, unconnected_gradients=tf.UnconnectedGradients.ZERO)
        return self._apply_actor_gradients(tuple(tf.convert_to_tensor(g) + aux for g, aux
                                                 in zip(gradients, backup_gradients, strict=True)))

    def _backup_batch_gradient(self, examples, ids):
        # Real rollouts can have many more backed-up choices than terminal samples.
        # Bound accelerator memory while retaining the exact mean over this batch.
        total = None
        for chunk in examples.chunks(ids, self.batch_size):
            gradient = self.failure_gradients if getattr(examples, 'failed_attempts', False) else self.backup_gradients
            grad = gradient(examples.batch(chunk))
            weighted = tuple(g * (len(chunk) / len(ids)) for g in grad)
            total = weighted if total is None else tuple(a + b for a, b in zip(total, weighted, strict=True))
        return total

    def _backup_metrics(self, examples, *, freeze=False, reference=None):
        if getattr(examples, 'failed_attempts', False):
            return self._failure_metrics(examples, freeze=freeze, reference=reference)
        from .block_cancel_loss import grouped_rejected_choice_loss
        bad_sum = loss_sum = kl_sum = worst = 0.
        frozen = []
        for chunk_index, ids in enumerate(examples.chunks(np.arange(examples.count, dtype=np.int32), self.batch_size)):
            batch = examples.batch(ids)
            logits = self.model.actor(batch, training=False) / self.policy_temperature
            owner, n = batch['action_owner'], batch['n_examples']
            loss = grouped_rejected_choice_loss(logits, owner, batch['labels'])
            peak = tf.math.unsorted_segment_max(logits, owner, n)
            centered = logits - tf.gather(peak, owner)
            mass = tf.math.unsorted_segment_sum(tf.exp(centered), owner, n)
            logp = centered - tf.gather(tf.math.log(mass), owner)
            bad = tf.gather(logp, batch['labels'])
            loss_sum += float(loss) * len(ids)
            bad_sum += float(tf.reduce_sum(tf.exp(bad)))
            if freeze:
                frozen.append(logp.numpy())
            if reference is not None:
                old = tf.convert_to_tensor(reference[chunk_index])
                kl = tf.maximum(tf.math.unsorted_segment_sum(tf.exp(old) * (old - logp), owner, n), 0.)
                kl_sum += float(tf.reduce_sum(kl))
                worst = max(worst, float(tf.reduce_max(kl)))
        if not np.isfinite([loss_sum, bad_sum, kl_sum, worst]).all():
            raise FloatingPointError('Nonfinite backup supervision diagnostics')
        return (dict(mean_rejected_probability=bad_sum / examples.count, loss=loss_sum / examples.count),
                frozen, (kl_sum / examples.count, worst))

    def _failure_metrics(self, examples, *, freeze=False, reference=None):
        frozen = []
        loss_sum = kl_sum = probability_sum = 0.
        worst = error = 0.
        for chunk_index, ids in enumerate(examples.chunks(np.arange(examples.count,dtype=np.int32),self.batch_size)):
            batch = examples.batch(ids)
            loss, logp, chosen = self._failure_terms(batch, training=False)
            loss_sum += float(loss) * len(ids)
            weights = batch['failure_weights']
            probability_sum += float(tf.reduce_sum(tf.exp(chosen) * weights))
            old_behavior = batch['failure_behavior_log_probs']
            error = max(error,float(tf.reduce_max(tf.abs(logp-old_behavior))))
            if freeze:
                frozen.append(logp.numpy())
            if reference is not None:
                old = tf.convert_to_tensor(reference[chunk_index])
                kl = tf.maximum(tf.math.unsorted_segment_sum(tf.exp(old)*(old-logp),
                    batch['action_owner'],batch['n_examples']),0.)
                kl_sum += float(tf.reduce_sum(kl*weights))
                worst = max(worst,float(tf.reduce_max(kl)))
        if not np.isfinite([loss_sum,kl_sum,probability_sum,worst,error]).all():
            raise FloatingPointError('Nonfinite failed-attempt supervision diagnostics')
        return (dict(loss=loss_sum/examples.count,
                     mean_selected_probability=probability_sum/examples.count,
                     max_behavior_log_probability_error=error),
                frozen,(kl_sum/examples.count,worst))

    def _penalty_gradient(self, groups, epoch, index, batches):
        selected = [(group,group.select(epoch,index,batches)) for group in groups]
        count = sum(len(ids) for _,ids in selected)
        if not count:
            return None
        total = None
        for group,ids in selected:
            if not len(ids):
                continue
            grad = self._backup_batch_gradient(group,ids)
            weighted = tuple(g*(len(ids)/count) for g in grad)
            total = weighted if total is None else tuple(a+b for a,b in zip(total,weighted,strict=True))
        return total

    def _penalty_metrics(self, groups, *, freeze=False, reference=None):
        rows, frozen, drifts = [], [], []
        for i,group in enumerate(groups):
            options = dict(freeze=freeze,reference=reference[i] if reference is not None else None)
            metrics,old,drift = (self._backup_metrics(group,**options) if freeze or reference is not None
                                else self._backup_metrics(group))
            rows.append(metrics)
            frozen.append(old)
            drifts.append(drift)
        if len(groups)==1:
            return rows[0], frozen, drifts[0]
        count = sum(group.count for group in groups)
        metrics = dict(loss=sum(row['loss']*group.count for group,row in zip(groups,rows))/count,
                       components=[dict(group.describe(),**row) for group,row in zip(groups,rows)])
        drift = (sum(d[0]*g.count for d,g in zip(drifts,groups))/count,max(d[1] for d in drifts))
        return metrics,frozen,drift

    def _backup_only(self, groups, reference):
        """No terminal outcomes in this partition. Guard actor proposals on the original menus."""
        from ..neural.streaming_ppo import _guard_status
        steps = 0
        batches = (sum(g.count for g in groups) + self.batch_size - 1) // self.batch_size
        proposals = []
        final_drift = (0., 0.)
        for epoch in range(self.epochs):
            saved = self.snapshot()
            for attempt in range(self.backtracks + 1):
                self.optimizer.learning_rate.assign(self.learning_rate * .5**attempt)
                epoch_steps = 0
                for i in range(batches):
                    gradients = self._penalty_gradient(groups,epoch,i,batches)
                    if gradients is not None:
                        self.apply_backup(gradients)
                        epoch_steps += 1
                metrics, _, drift = self._penalty_metrics(groups, reference=reference)
                accepted, finite, reasons = _guard_status([metrics['loss']], drift, self.target_kl, self.max_state_kl)
                proposals.append(dict(epoch=epoch+1, attempt=attempt, accepted=accepted, finite=finite,
                                      rejection_reasons=reasons, mean_kl=drift[0], max_state_kl=drift[1]))
                if accepted:
                    steps += epoch_steps
                    final_drift = drift
                    break
                self.restore(saved)
            if not accepted:
                break
        return dict(samples=0, accepted_steps=steps, optimizer_steps=int(self.optimizer.iterations),
                    critic_optimizer_steps=int(self.critic_optimizer.iterations), critic_steps=0,
                    terminal_rewards_only=True, behavior_admission=None, guard_proposals=proposals,
                    exact_kl=final_drift[0], max_state_kl=final_drift[1], update_schedule='backup_actor_only')

    @contextmanager
    def _atomic_backup_update(self):
        # Streamed labels are re-verified on each read. If one vanishes or
        # changes mid-epoch, the caller can retry from the exact admitted state.
        actor = self.snapshot()
        critic_variables = (*self.model.critic.variables, *self.critic_optimizer.variables)
        critic = tuple(tf.identity(v) for v in critic_variables)
        rng = deepcopy(self.rng.bit_generator.state)
        try:
            yield
        except Exception:
            self.restore(actor)
            for variable, value in zip(critic_variables, critic, strict=True):
                variable.assign(value)
            self.rng.bit_generator.state = rng
            raise

    def update_files(self, trajectories, *, backup_events=(), failed_attempts=()):
        trajectories, backup_events, failed_attempts = list(trajectories), list(backup_events), list(failed_attempts)
        if (backup_events or failed_attempts) and not self.backup_weight:
            raise ValueError('Training backup events require a positive backup weight')
        if not trajectories and not backup_events and not failed_attempts:
            raise ValueError('Expected nonempty native trajectories or verified backup events')
        if self.backup_weight and any(t.get('partition') != 'training' for t in trajectories):
            raise ValueError('Staged actor and critic updates require the training partition')
        from .rl_backup_examples import RoundBackupExamples
        from .attempt_failure_examples import AttemptFailureExamples
        groups = []
        if backup_events:
            groups.append(RoundBackupExamples(backup_events,self.model,self.input_budget_bytes))
        if failed_attempts:
            groups.append(AttemptFailureExamples(failed_attempts,self.model,self.input_budget_bytes))
        from .attempt_failure_trajectories import incident_key
        direct_incidents = {incident_key(d['game_index'],d['seat'],d['attempt_id'],d['committed_revision'])
                            for d in backup_events}
        if groups and failed_attempts and direct_incidents & groups[-1].incidents:
            raise ValueError('One backup incident cannot receive both direct and failed-attempt penalties')
        if self.backup_weight and trajectories:
            versions = {t.get('behavior_version') for t in trajectories}
            checkpoints = {t.get('learner_checkpoint_sha256') for t in trajectories}
            if (None in versions or len(versions) != 1 or len(checkpoints) != 1 or
                    any(not isinstance(h, str) or len(h) != 64 for h in checkpoints) or
                    any(g.versions != versions or g.learner_hashes != checkpoints for g in groups)):
                raise ValueError('Staged outcome and backup inputs must share the frozen behavior version and checkpoint')
        if groups and (len(set.union(*(g.versions for g in groups))) != 1
                       or len(set.union(*(g.learner_hashes for g in groups))) != 1):
            raise ValueError('Backup inputs must share one frozen behavior version and checkpoint')
        # The resident path supports outcome-only Monte Carlo and the matched
        # intermediate-reward experiment. Legacy GAE has its own rollback cuts.
        single_pack = (getattr(self, 'single_pack_rollout', True) and trajectories
                       and not self.backup_weight and not groups
                       and (self.advantage_estimator == 'monte-carlo' or self.intermediate_rewards)
                       and all(row.get('partition') == 'training' and 'behavior_version' in row
                               and 'learner_checkpoint_sha256' in row and row.get('rollback_training') is None
                               for row in trajectories))
        admission = self.evaluate_files(trajectories) if trajectories and not single_pack else None
        if admission:
            self._admit_behavior(admission)

        def prepare_resident(rows, progress):
            nonlocal admission
            started = time.monotonic()
            data = self._load_files(rows, for_update=True, progress=progress)
            packing_seconds = time.monotonic() - started
            progress.emit('behavior_admission', force=True, samples=0, total=data.count)
            admission = self.evaluate_files(rows, resident=data, progress=progress)
            self._admit_behavior(admission)
            return data.update_inputs(), packing_seconds

        with tf.device(self.device):
            if not groups:
                result = super().update_files(trajectories, _prepare_rollout=prepare_resident if single_pack else None)
                if self.backup_weight:
                    result['backup_auxiliary'] = dict(weight=self.backup_weight, unique_events=0,
                                                      accepted_unique_events=0, accepted_example_exposures=0)
            else:
                before, reference, _ = self._penalty_metrics(groups, freeze=True)
                for group in groups:
                    if getattr(group,'failed_attempts',False):
                        admission_failure,_,_ = self._failure_metrics(group)
                        if admission_failure['max_behavior_log_probability_error'] > 1e-3:
                            raise ValueError('Failed-attempt behavior differs from the current actor')
                def actor_step(epoch, index, batches, *args):
                    gradients = self._penalty_gradient(groups,epoch,index,batches)
                    if gradients is None:
                        return self.step(*args)
                    return self.joint_step(*args, gradients)
                def actor_guard(metrics,drift):
                    auxiliary,_,auxiliary_drift = self._penalty_metrics(groups,reference=reference)
                    return (np.r_[metrics,auxiliary['loss']],
                            (max(drift[0],auxiliary_drift[0]),max(drift[1],auxiliary_drift[1])))
                with self._atomic_backup_update():
                    result = (super().update_files(trajectories,actor_batch_step=actor_step,actor_guard=actor_guard)
                              if trajectories else self._backup_only(groups, reference))
                    after, _, _ = self._penalty_metrics(groups)
                accepted_epochs = sum(p['accepted'] for p in result['guard_proposals'])
                count = sum(g.count for g in groups)
                description = (groups[0].describe() if len(groups)==1 else
                               dict(unique_events=count,components=[g.describe() for g in groups]))
                result['backup_auxiliary'] = dict(description, weight=self.backup_weight,
                    accepted_unique_events=count if accepted_epochs else 0,
                    accepted_example_exposures=count * accepted_epochs,
                    attempted_example_exposures=count * len(result['guard_proposals']),
                    before=before, after=after,
                    loss='direct rejected-choice loss or mean per incident negative-one clipped PPO')
        result.update(policy_temperature=self.policy_temperature, behavior_admission=admission)
        if self.intermediate_rewards:
            result.update(intermediate_rewards=self.intermediate_rewards,
                          terminal_rewards_only=self.intermediate_rewards == 'control',
                          critic_target='terminal_outcome_minus_centered_potential',
                          advantage_time_unit='sampled_engine_revision')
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
        if self.backup_weight and (any(t.get('partition') != 'training' for t in training) or
                                  any(t.get('partition') != 'validation' for t in validation)):
            raise ValueError('Staged critic warmup requires the declared whole-game partitions')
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
