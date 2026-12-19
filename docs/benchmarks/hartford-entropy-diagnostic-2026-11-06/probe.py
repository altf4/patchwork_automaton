"""Offline entropy diagnostic on two preregistered, unchanged retained rollouts.

This script never collects games. Each branch restores a disposable copy of
the original model, both Adam archives and RNG, then performs one normal PPO
update. Holdouts never participate in gradients or advantage normalization.
"""
import argparse
from copy import deepcopy
import gc
import hashlib
import itertools
import json
import math
from pathlib import Path
import shutil
import sys
import time
import traceback

import numpy as np

sys.dont_write_bytecode = True
PANELS = ((9, 8), (10, 9))
BRANCHES = (('entropy-0.01', .01), ('entropy-0', 0.))
BATCH_SIZE = 512
BOOTSTRAP_SEED = 682611060
OPERATION_SEED = 672611060
RESAMPLES = 4000
CHOICE_METRICS = ('unclipped_advantage_gain', 'clipped_advantage_gain', 'clipping_penalty', 'raw_return_gain',
                  'entropy', 'normalized_entropy', 'top_probability', 'effective_actions', 'kl')


def read(path):
    return json.loads(Path(path).read_text())


def sha(path):
    with Path(path).open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def write(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open('x') as stream:
        json.dump(value, stream, indent=2, sort_keys=True, allow_nan=False)
        stream.write('\n')


def verify(pins):
    for path, digest in pins.items():
        if sha(path) != digest:
            raise ValueError('Protected input changed: ' + str(path))


def canonical_hash(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(',', ':'), allow_nan=False).encode()).hexdigest()


def validate_output(output, protected):
    output = Path(output).resolve()
    for path in protected:
        path = Path(path).resolve()
        if output == path or path in output.parents or output in path.parents:
            raise ValueError('Diagnostic output overlaps a protected input: ' + str(path))
    if output.exists():
        raise FileExistsError('Never overwrite an existing diagnostic: ' + str(output))
    return output


def surrogate_components(ratio, advantage, clip_ratio=.2):
    ratio, advantage = np.broadcast_arrays(np.asarray(ratio, np.float64), np.asarray(advantage, np.float64))
    if (not 0 < clip_ratio < 1 or not np.isfinite(ratio).all() or not np.isfinite(advantage).all()
            or np.any(ratio < 0)):
        raise ValueError('Invalid frozen surrogate inputs')
    unclipped = (ratio - 1.) * advantage
    clipped = np.minimum(ratio * advantage, np.clip(ratio, 1 - clip_ratio, 1 + clip_ratio) * advantage) - advantage
    return dict(unclipped_advantage_gain=unclipped, clipped_advantage_gain=clipped,
                clipping_penalty=np.maximum(unclipped - clipped, 0.))


def gradient_geometry(reward, entropy):
    reward, entropy = np.asarray(reward, np.float64).ravel(), np.asarray(entropy, np.float64).ravel()
    if reward.shape != entropy.shape or not np.isfinite(reward).all() or not np.isfinite(entropy).all():
        raise ValueError('Nonfinite or misaligned loss gradients')
    rn, en = float(np.linalg.norm(reward)), float(np.linalg.norm(entropy))
    dot = float(np.dot(reward, entropy))
    return dict(reward_norm=rn, entropy_norm=en, entropy_to_reward_norm_ratio=en / rn if rn else None,
        dot_product=dot, cosine=float(np.clip(dot / (rn * en), -1., 1.)) if rn and en else None,
        entropy_projection_on_reward=dot / rn if rn else None,
        opposing_projection_ratio=max(0., -dot) / rn**2 if rn else None,
        total_norm=float(np.linalg.norm(reward + entropy)))


def paired_bootstrap(first_rows, second_rows, numerator, denominator='choices', *,
                     seed=BOOTSTRAP_SEED, resamples=RESAMPLES):
    """Paired ratio-of-sums: zero entropy minus .01, resampling whole games."""
    def keyed(rows):
        result = {row['index']: row for row in rows}
        if len(result) != len(rows):
            raise ValueError('Duplicate whole-game identity')
        return result
    first, second = keyed(first_rows), keyed(second_rows)
    if not first or first.keys() != second.keys() or resamples < 2:
        raise ValueError('Paired bootstrap requires matching nonempty games')
    delta, counts = [], []
    for index in sorted(first):
        a, b = first[index], second[index]
        if a['seed'] != b['seed'] or a[denominator] != b[denominator] or a[denominator] < 0:
            raise ValueError('Paired whole-game identity or denominator changed')
        delta.append(b[numerator] - a[numerator])
        counts.append(a[denominator])
    delta, counts = np.asarray(delta, np.float64), np.asarray(counts, np.float64)
    if not np.isfinite(delta).all() or not np.isfinite(counts).all() or counts.sum() <= 0:
        raise ValueError('Invalid paired bootstrap totals')
    rng = np.random.default_rng(seed)
    means = []
    for start in range(0, resamples, 100):
        indices = rng.integers(len(delta), size=(min(100, resamples - start), len(delta)))
        denominators = counts[indices].sum(axis=1)
        if np.any(denominators == 0):
            raise ValueError('A whole-game bootstrap draw has no eligible samples')
        means.extend((delta[indices].sum(axis=1) / denominators).tolist())
    return dict(mean=float(delta.sum() / counts.sum()), ci95=np.quantile(means, [.025, .975]).tolist(),
                se=float(np.std(means, ddof=1)), games=len(delta), nonempty_games=int(np.count_nonzero(counts)),
                resamples=resamples, seed=seed, direction='zero_minus_0.01',
                unit='ratio of summed per-game numerators to summed eligible decisions', denominator=denominator)


def training_normalization_checked(training, validation, scale_floor):
    from patchwork_automaton.neural.validation import training_normalization
    groups, indices, seeds = [], [], []
    paths = []
    for games, partition in ((training, 'training'), (validation, 'validation')):
        keys = {(game['index'], game['seed']) for game in games}
        ids = {game['index'] for game in games}
        random_seeds = {game['seed'] for game in games}
        if (len(keys) != len(games) or len(ids) != len(games) or len(random_seeds) != len(games)
                or any(game['partition'] != partition for game in games)):
            raise ValueError('Invalid whole-game partition')
        groups.append(keys)
        indices.append(ids)
        seeds.append(random_seeds)
        paths.append({t['path'] for game in games for t in game.get('trajectories', ())})
    if groups[0] & groups[1] or indices[0] & indices[1] or seeds[0] & seeds[1] or paths[0] & paths[1]:
        raise ValueError('Training and holdout partitions overlap')
    return training_normalization(training, scale_floor)


def restore_branch(parent, output, entropy_weight):
    """Caller chooses device. Change only private config before function tracing."""
    from examples.train_hartford_ppo import CHECKPOINT_FILES, atomic_json, checkpoint_hashes, training_state
    from patchwork_automaton.neural.experiment import load_checkpoint
    from patchwork_automaton.neural.standard_policy import StandardPolicy
    if entropy_weight not in (0., .01):
        raise ValueError('Only the preregistered entropy coefficients are admitted')
    parent, output = Path(parent), Path(output)
    original_hashes = checkpoint_hashes(parent)
    original = read(parent / 'state.json')
    if parent.name != f"round-{original['round']:04d}":
        raise ValueError('Original checkpoint name and state disagree')
    output = validate_output(output, [parent])
    checkpoint = output / 'checkpoints' / parent.name
    checkpoint.mkdir(parents=True)
    for name in CHECKPOINT_FILES:
        shutil.copyfile(parent / name, checkpoint / name)
    private_state = deepcopy(original)
    private_state['config']['entropy_weight'] = entropy_weight
    atomic_json(checkpoint / 'state.json', private_state)
    atomic_json(checkpoint.parent / 'latest.json', dict(checkpoint=checkpoint.name))
    model, trainer, state = load_checkpoint(checkpoint.parent, policy_type=StandardPolicy)
    if state != private_state or trainer.entropy_weight != entropy_weight:
        raise ValueError('Private branch did not restore the intended coefficient')
    for name, optimizer, step_key in [('optimizer.npz', trainer.optimizer, 'optimizer_steps'),
                                      ('critic-optimizer.npz', trainer.critic_optimizer, 'critic_optimizer_steps')]:
        with np.load(parent / name, allow_pickle=False) as archive:
            if set(archive.files) != {f'v{i}' for i in range(len(optimizer.variables))}:
                raise ValueError('Original optimizer layout changed')
            for i, variable in enumerate(optimizer.variables):
                np.testing.assert_array_equal(variable.numpy(), archive[f'v{i}'])
        if int(optimizer.iterations) != original[step_key]:
            raise ValueError('Original Adam iteration counter changed')
    if trainer.rng.bit_generator.state != original['trainer_rng_state']:
        raise ValueError('Original trainer RNG changed')
    actual = checkpoint_hashes(checkpoint)
    if any(actual[name] != digest for name, digest in original_hashes.items() if name != 'state.json'):
        raise ValueError('Copying the original model or optimizer changed its bytes')
    current = training_state(model, trainer)
    proof = dict(original_checkpoint=str(parent), original_checkpoint_hashes=original_hashes,
        branch_checkpoint_hashes=actual, model_sha256=current[0], actor_adam_sha256=current[1],
        critic_adam_sha256=current[2], rng_state=current[3], optimizer_steps=original['optimizer_steps'],
        critic_optimizer_steps=original['critic_optimizer_steps'], all_original_arrays_exact=True,
        original_model_manifest_exact=True, configuration_change={'entropy_weight': entropy_weight},
        coefficient_set_before_tracing=True)
    if checkpoint_hashes(parent) != original_hashes:
        raise ValueError('Original checkpoint changed during restore')
    return model, trainer, state, proof


def sample_batches(games):
    from patchwork_automaton.neural.rollout_records import read_trajectory
    def items():
        for game in games:
            for trajectory in game.get('trajectories', ()):
                if trajectory['reward'] not in (-1., 0., 1.):
                    raise ValueError('Only unchanged terminal win/loss/draw targets are admitted')
                seen = 0
                for sample in read_trajectory(trajectory['path']):
                    mask = sample.arrays['candidate_mask']
                    old = np.asarray(sample.log_probs)
                    if ('_compact' not in sample.arrays or np.size(sample.memory) or not mask.all()
                            or old.shape != mask.shape or not np.isfinite(old).all()
                            or not np.isfinite(sample.value) or not np.isclose(np.exp(old).sum(), 1., atol=1e-5)
                            or not 0 <= sample.action < len(mask)):
                        raise ValueError('Invalid original compact behavior record')
                    seen += 1
                    yield game, trajectory, sample
                if seen != trajectory['samples']:
                    raise ValueError('Incomplete retained trajectory')
    stream = items()
    while chunk := list(itertools.islice(stream, BATCH_SIZE)):
        yield chunk


def gradient_decomposition(model, trainer, training, normalization, progress):
    """Unclipped parameter gradients of the two loss terms, before Adam/global clip."""
    import tensorflow as tf
    from patchwork_automaton.neural.batching import record_batch, input_signature, model_example_batch
    from patchwork_automaton.neural.ppo import clipped_surrogate
    signature = [input_signature(model_example_batch(model)), tf.TensorSpec([None], tf.int32),
                 tf.TensorSpec([None], tf.float32), tf.TensorSpec([None], tf.float32)]
    @tf.function(input_signature=signature, autograph=False)
    def gradients(inputs, actions, old_chosen, advantages):
        with tf.GradientTape(persistent=True) as tape:
            logits = model.actor_output(inputs, training=True)['logits']
            logp = tf.nn.log_softmax(logits)
            choices = tf.cast(tf.reduce_sum(tf.cast(inputs['candidate_mask'], tf.int32), axis=1) > 1, tf.float32)
            chosen = tf.gather(logp, actions, axis=1, batch_dims=1)
            count = tf.reduce_sum(choices)
            reward = -tf.math.divide_no_nan(tf.reduce_sum(
                clipped_surrogate(chosen, old_chosen, advantages, trainer.clip_ratio) * choices), count)
            entropy = -tf.reduce_sum(tf.exp(logp) * logp, axis=1)
            entropy_loss = -.01 * tf.math.divide_no_nan(tf.reduce_sum(entropy * choices), count)
        def dense(loss):
            values = tape.gradient(loss, trainer.actor_variables)
            return tf.concat([tf.reshape(tf.zeros_like(variable) if value is None else tf.convert_to_tensor(value), [-1])
                              for value, variable in zip(values, trainer.actor_variables)], axis=0)
        return dense(reward), dense(entropy_loss), reward, entropy_loss
    reward_sum = entropy_sum = None
    rows, total, loss_sums = [], 0, np.zeros(2, np.float64)
    started = time.monotonic()
    for number, chunk in enumerate(sample_batches(training), 1):
        records = [sample for _, _, sample in chunk]
        choices = sum(len(sample.arrays['candidate_mask']) > 1 for sample in records)
        if not choices:
            continue
        inputs = record_batch(model, records)
        returns = np.asarray([trajectory['reward'] for _, trajectory, _ in chunk], np.float32)
        values = np.asarray([sample.value for sample in records], np.float32)
        advantages = np.asarray((returns - values - normalization['center']) / normalization['scale'], np.float32)
        old = np.asarray([sample.log_probs[sample.action] for sample in records], np.float32)
        result = gradients(inputs, np.asarray([sample.action for sample in records], np.int32), old, advantages)
        reward, entropy = (np.asarray(value, np.float64) for value in result[:2])
        if reward_sum is None:
            reward_sum, entropy_sum = np.zeros_like(reward), np.zeros_like(entropy)
        reward_sum += choices * reward
        entropy_sum += choices * entropy
        total += choices
        loss_sums += np.asarray(result[2:], np.float64) * choices
        rows.append(dict(batch=number, samples=len(records), choices=choices, **gradient_geometry(reward, entropy)))
        if number % 20 == 0:
            progress('training_gradient_scan', batches=number, choices=total, scan_elapsed_seconds=time.monotonic() - started)
    if total != normalization['training_choices'] or not total:
        raise ValueError('Training gradient scan did not cover exactly the normalized training choices')
    aggregate = gradient_geometry(reward_sum / total, entropy_sum / total)
    return dict(aggregate=aggregate, minibatches=rows, choices=total, parameters=len(reward_sum),
        entropy_weight=.01, loss_terms={'reward': float(loss_sums[0] / total), 'weighted_entropy': float(loss_sums[1] / total)},
        reduction='sum(batch mean gradient * batch choice count) / all training choices',
        signs='reward = grad(-clipped advantage surrogate); entropy = grad(-0.01 * entropy)',
        scope='Raw parameter gradients before global-norm clipping and Adam preconditioning; not parameter-step dominance',
        elapsed_seconds=time.monotonic() - started)


def custom_metrics(model, games, normalization, clip_ratio, progress, phase):
    import tensorflow as tf
    from patchwork_automaton.neural.validation import GameValidator
    from patchwork_automaton.neural.batching import record_batch
    validator = GameValidator(model, batch_size=BATCH_SIZE, clip_ratio=clip_ratio)
    rows = {game['index']: dict(index=game['index'], seed=game['seed'], samples=0, choices=0, value_samples=0,
                              value_mse=0., **{key: 0. for key in CHOICE_METRICS}) for game in games}
    for number, chunk in enumerate(sample_batches(games), 1):
        records = [sample for _, _, sample in chunk]
        inputs = record_batch(model, records)
        values, logp, _ = (np.asarray(value) for value in validator.forward(inputs))
        if not np.isfinite(values).all() or not np.isfinite(logp).all():
            raise ValueError('Nonfinite diagnostic forward pass')
        for i, (game, trajectory, sample) in enumerate(chunk):
            row = rows[game['index']]
            row['samples'] += 1
            if sample.advance:
                row['value_samples'] += 1
                row['value_mse'] += float((float(values[i]) - trajectory['reward'])**2)
            legal = len(sample.arrays['candidate_mask'])
            if legal <= 1:
                continue
            old, current = np.asarray(sample.log_probs, np.float64), logp[i, :legal].astype(np.float64)
            probability = np.exp(current)
            entropy = float(-np.sum(probability * current))
            ratio = float(np.exp(current[sample.action] - old[sample.action]))
            advantage = (trajectory['reward'] - sample.value - normalization['center']) / normalization['scale']
            components = surrogate_components(ratio, advantage, clip_ratio)
            row['choices'] += 1
            for key, value in components.items():
                row[key] += float(value)
            row['raw_return_gain'] += (ratio - 1.) * trajectory['reward']
            row['entropy'] += entropy
            row['normalized_entropy'] += entropy / math.log(legal)
            row['top_probability'] += float(probability.max())
            row['effective_actions'] += math.exp(entropy)
            row['kl'] += max(0., float(np.sum(np.exp(old) * (old - current))))
        if number % 100 == 0:
            progress(phase, batches=number)
    values = list(rows.values())
    choices, advancing = (sum(row[key] for row in values) for key in ('choices', 'value_samples'))
    summary = {key: sum(row[key] for row in values) / choices if choices else None for key in CHOICE_METRICS}
    summary.update(value_mse=sum(row['value_mse'] for row in values) / advancing if advancing else None,
        attempted_games=len(games), terminal_games=sum(bool(game.get('trajectories')) for game in games),
        games_with_choices=sum(row['choices'] > 0 for row in values), choices=choices, value_samples=advancing,
        effective_actions_definition='choice-weighted mean of exp(per-state entropy)',
        normalized_entropy_definition='choice-weighted mean of H/log(number of legal actions), choices > 1', games=values)
    return summary


def finite_state(model, trainer):
    for owner in (model, trainer.optimizer, trainer.critic_optimizer):
        if any(not np.isfinite(variable.numpy()).all() for variable in owner.variables):
            raise ValueError('Nonfinite disposable model or optimizer state')


def reproduction(model, trainer, update, validation, committed, committed_checkpoint):
    from patchwork_automaton.neural.standard_policy import StandardPolicy
    from patchwork_automaton.neural.devices import device_scope
    with device_scope('cpu'):
        target = StandardPolicy.load(Path(committed_checkpoint) / 'policy.keras').model
    atol, rtol = 5e-5, 5e-4
    def compare_arrays(first, second):
        squared = maximum = 0.
        count = 0
        close = True
        for a, b in zip(first, second, strict=True):
            a, b = np.asarray(a, np.float64), np.asarray(b, np.float64)
            if a.shape != b.shape:
                raise ValueError('Committed control model shape changed')
            difference = a - b
            maximum = max(maximum, float(np.max(np.abs(difference))))
            squared += float(np.sum(difference**2))
            count += a.size
            close = close and bool(np.allclose(a, b, atol=atol, rtol=rtol))
        return dict(max_absolute_error=maximum, rmse=math.sqrt(squared / count), within_tolerance=close)
    weights = {name: compare_arrays(a.get_weights(), b.get_weights()) for name, a, b in
               [('model', model, target), ('actor', model.actor, target.actor), ('critic', model.critic, target.critic)]}
    def scalar(a, b):
        return dict(actual=float(a), committed=float(b), difference=float(a - b),
                    within_tolerance=bool(np.isclose(a, b, atol=atol, rtol=rtol)))
    updates = {key: scalar(update[key], committed['update'][key]) for key in
               ('policy_loss', 'value_loss', 'entropy', 'exact_kl', 'max_state_kl', 'accepted_steps', 'critic_steps', 'rejected_epochs')}
    validations = {key: scalar(validation[key]['mean'], committed['validation'][key]['mean']) for key in
                   ('policy_surrogate_gain', 'value_mse', 'value_mse_change')}
    state = read(Path(committed_checkpoint) / 'state.json')
    return dict(applicable=True, atol=atol, rtol=rtol, tolerance_is_diagnostic_only=True, weights=weights,
        update_metrics=updates, validator_metrics=validations,
        optimizer_steps_equal=int(trainer.optimizer.iterations) == state['optimizer_steps'],
        critic_optimizer_steps_equal=int(trainer.critic_optimizer.iterations) == state['critic_optimizer_steps'],
        rng_state_equal=trainer.rng.bit_generator.state == state['trainer_rng_state'],
        note='GPU reduction and concurrent execution can differ; mismatches are reported, never hidden or treated as bitwise reproduction.')


def admit(spec, pins):
    from examples.train_hartford_ppo import checkpoint_hashes, planned_training
    from patchwork_automaton.rl.standard_ppo import validate_collection
    if (spec.get('schema') != 1 or tuple((d['round'], d['checkpoint_round']) for d in spec['datasets']) != PANELS
            or spec.get('operation_seed', OPERATION_SEED) != OPERATION_SEED
            or spec.get('bootstrap_seed', BOOTSTRAP_SEED) != BOOTSTRAP_SEED
            or spec.get('bootstrap_resamples', RESAMPLES) != RESAMPLES):
        raise ValueError('Only preregistered round9/CP8 and round10/CP9 panels are admitted')
    original = Path(spec['original_output']).resolve()
    report_path = original / 'report.json'
    report = read(report_path)
    pins[str(report_path)] = sha(report_path)
    config = report['config']
    expected = dict(adam_state='inherited', continuation_profile='adam-ab-v1', architecture='compact-identity-standard-v2',
        entropy_weight=.01, games_per_round=5000, rounds=10, train_batch=512, ppo_epochs=2, value_max_steps=785,
        compact_input_mib=1024, update_timeout=1800., advantage_estimator='monte-carlo', critic_target='terminal_outcome',
        learning_rate=.0001, value_learning_rate=.0003, ppo_clip=.2, target_kl=.02, max_state_kl=.5,
        advantage_scale_floor=1., concurrent_updates=True, critic_update_scope='all', critic_unroll=1)
    if report['status'] != 'complete' or report['completed_games'] != 50000 or any(config.get(k) != v for k, v in expected.items()):
        raise ValueError('Diagnostic requires the unchanged completed inherited arm and production recipe')
    panels = []
    for number, parent_number in PANELS:
        row = next(row for row in report['rounds'] if row['round'] == number)
        parent = original / 'checkpoints' / f'round-{parent_number:04d}'
        committed = original / 'checkpoints' / f'round-{number:04d}'
        for directory, key in ((parent, parent_number), (committed, number)):
            hashes = checkpoint_hashes(directory)
            if hashes != report['checkpoints'][str(key)] or read(directory / 'state.json')['config'] != config:
                raise ValueError('Original checkpoint differs from committed report')
            pins.update({str(directory / name): digest for name, digest in hashes.items()})
        path = Path(row['games_file'])
        if sha(path) != row['games_sha256']:
            raise ValueError('Retained games do not match the committed round')
        pins[str(path)] = row['games_sha256']
        games = read(path)
        planned = planned_training(config, number)
        external = config['fork']['external_opponents']
        for game in planned:
            if game['opponent_kind'] == 'frozen_neural':
                version = game['opponent_version']
                game['opponent_checkpoint_sha256'] = (external[str(version)]['hashes']['policy.keras'] if str(version) in external
                                                     else report['checkpoints'][str(version)]['policy.keras'])
        validate_collection(games, planned, parent_number)
        training = [game for game in games if game['partition'] == 'training']
        validation = [game for game in games if game['partition'] == 'validation']
        if len(training) != 4000 or len(validation) != 1000:
            raise ValueError('Original whole-game 4000/1000 split changed')
        for game in games:
            for trajectory in game.get('trajectories', ()):
                if trajectory['path'] in pins and pins[trajectory['path']] != trajectory['sha256']:
                    raise ValueError('Conflicting trajectory provenance')
                pins[trajectory['path']] = trajectory['sha256']
        panels.append(dict(round=number, checkpoint_round=parent_number, parent=parent, committed=committed,
            committed_result=row, training=training, validation=validation,
            dataset=dict(training_games=4000, holdout_games=1000, games_file=str(path), games_sha256=row['games_sha256'],
                identity_sha256=canonical_hash([(g['index'], g['seed'], g['partition']) for g in games]),
                training_identity_sha256=canonical_hash([(g['index'], g['seed']) for g in training]),
                holdout_identity_sha256=canonical_hash([(g['index'], g['seed']) for g in validation]),
                training_terminal_games=sum(bool(g.get('trajectories')) for g in training),
                holdout_terminal_games=sum(bool(g.get('trajectories')) for g in validation),
                behavior_version=parent_number, original_behavior_logprobs_values_returns=True)))
    verify(pins)
    return panels, config


def run(args):
    started = time.monotonic()
    spec = read(args.spec)
    pins = dict(spec['protected_files'])
    pins[str(args.spec.resolve())] = sha(args.spec)
    pins[str(Path(__file__).resolve())] = sha(__file__)
    output = validate_output(args.output, [spec['original_output'], *pins])
    output.mkdir(parents=True)
    def progress(phase, **fields):
        event = dict(phase=phase, elapsed_seconds=time.monotonic() - started, **fields)
        with (output / 'progress.jsonl').open('a') as stream:
            stream.write(json.dumps(event, allow_nan=False) + '\n')
        print(json.dumps(event, allow_nan=False), flush=True)
    result = dict(schema=1, status='failed', passed=False, new_games=0, production_updates=0,
        disposable_ppo_updates=0, frozen_rollouts=True, panels={}, operation_seed=OPERATION_SEED,
        bootstrap_seed=BOOTSTRAP_SEED, bootstrap_resamples=RESAMPLES, deterministic_tf_mode_added=False,
        limitations=['Retained-rollout diagnostics are not new policy-strength or win-rate measurements.',
            'Round9 and round10 are correlated panels from one training run, not independent replications.',
            'Raw gradients precede global clipping and Adam preconditioning; norm ratios are not optimizer-step dominance.',
            'Clipped surrogate gain equals unclipped advantage gain minus a nonnegative clipping penalty; a negative clipped metric alone is not proof of reward regression.',
            'Paired bootstrap resamples whole attempted games with shared branch draws; games with no eligible decisions contribute zero numerator and denominator.',
            'The coefficient may change KL guard decisions, backtracking and accepted learning rates; the contrast is the complete normal PPO update.'])
    try:
        progress('admission')
        verify(pins)
        panels, config = admit(spec, pins)
        write(output / 'input-hashes.json', pins)
        from patchwork_automaton.neural.devices import configure_runtime, device_scope, assert_model_device
        configure_runtime('gpu')
        import keras
        from examples.train_hartford_ppo import training_state, checkpoint_hashes
        from patchwork_automaton.neural.experiment import save_checkpoint
        from patchwork_automaton.neural.standard_policy import StandardPolicy
        from patchwork_automaton.neural.validation import GameValidator
        for panel in panels:
            label = f"round-{panel['round']:04d}"
            progress('training_normalization', panel=label)
            normalization = training_normalization_checked(panel['training'], panel['validation'], config['advantage_scale_floor'])
            recorded_normalization = panel['committed_result']['validation']['normalization']
            if normalization != recorded_normalization:
                raise ValueError('Recomputed training-only normalization differs from the committed round')
            entry = dict(round=panel['round'], checkpoint_round=panel['checkpoint_round'], dataset=panel['dataset'],
                         normalization=normalization, branches={})
            entry['dataset']['training_choices'] = normalization['training_choices']
            result['panels'][label] = entry
            common_state = None
            for name, coefficient in BRANCHES:
                progress('restore', panel=label, branch=name)
                keras.utils.set_random_seed(OPERATION_SEED)
                branch_root = output / label / name
                with device_scope('gpu'):
                    model, trainer, state, proof = restore_branch(panel['parent'], branch_root, coefficient)
                assert_model_device(model, 'gpu')
                finite_state(model, trainer)
                initial = training_state(model, trainer)
                if common_state is not None and initial != common_state:
                    raise ValueError('Entropy branches did not restore identical original model, both Adam states and RNG')
                common_state = initial
                branch = dict(entropy_weight=coefficient, initial_state_proof=proof)
                entry['branches'][name] = branch
                with device_scope('gpu'):
                    if name == 'entropy-0.01':
                        progress('training_gradient_scan', panel=label, branch=name)
                        entry['gradient_decomposition'] = gradient_decomposition(model, trainer, panel['training'], normalization,
                            lambda phase, **kw: progress(phase, panel=label, branch=name, **kw))
                    for partition, games in (('training', panel['training']), ('holdout', panel['validation'])):
                        progress(partition + '_before', panel=label, branch=name)
                        branch[partition] = dict(before=custom_metrics(model, games, normalization, trainer.clip_ratio,
                            lambda phase, **kw: progress(phase, panel=label, branch=name, **kw), partition + '_before'))
                    validator = GameValidator(model, batch_size=BATCH_SIZE, clip_ratio=trainer.clip_ratio)
                    branch['game_validator'] = dict(before=validator.evaluate(panel['validation'], normalization))
                    if training_state(model, trainer) != initial:
                        raise ValueError('Pre-update diagnostic scans mutated model, optimizers or RNG')
                    trainer.progress_callback = lambda event: progress('normal_ppo_update', panel=label, branch=name, update=event)
                    trainer.update_timeout_seconds = 1800.
                    progress('normal_ppo_update_start', panel=label, branch=name)
                    update_started = time.monotonic()
                    branch['update'] = trainer.update_files([t for game in panel['training'] for t in game.get('trajectories', ())])
                    branch['update_seconds'] = time.monotonic() - update_started
                    result['disposable_ppo_updates'] += 1
                    finite_state(model, trainer)
                    evolved = training_state(model, trainer)
                    for partition, games in (('training', panel['training']), ('holdout', panel['validation'])):
                        progress(partition + '_after', panel=label, branch=name)
                        branch[partition]['after'] = custom_metrics(model, games, normalization, trainer.clip_ratio,
                            lambda phase, **kw: progress(phase, panel=label, branch=name, **kw), partition + '_after')
                    branch['game_validator']['after'] = validator.evaluate(panel['validation'], normalization)
                    if training_state(model, trainer) != evolved:
                        raise ValueError('Post-update diagnostic scans mutated model, optimizers or RNG')
                    branch['control_reproduction'] = (reproduction(model, trainer, branch['update'], branch['game_validator']['after'],
                        panel['committed_result'], panel['committed']) if coefficient == .01 else dict(applicable=False))
                    saved_state = dict(round=panel['round'], config=state['config'], offline_diagnostic=True,
                                       original_checkpoint=str(panel['parent']), original_games_sha256=panel['dataset']['games_sha256'])
                    saved = save_checkpoint(branch_root / 'checkpoints', model, trainer, saved_state, policy_type=StandardPolicy)
                    branch['checkpoint_hashes'] = checkpoint_hashes(saved)
                    branch['final_state_hashes'] = dict(model=evolved[0], actor_adam=evolved[1], critic_adam=evolved[2], rng=evolved[3])
                verify(pins)
                write(branch_root / 'metrics.json', branch)
                progress('branch_complete', panel=label, branch=name, update_seconds=branch['update_seconds'])
                del model, trainer, validator
                keras.backend.clear_session()
                gc.collect()
            first, second = (entry['branches'][name]['holdout']['after']['games'] for name, _ in BRANCHES)
            entry['paired_holdout'] = {metric: paired_bootstrap(first, second, metric,
                denominator='value_samples' if metric == 'value_mse' else 'choices')
                for metric in (*CHOICE_METRICS, 'value_mse')}
            write(output / label / 'panel.json', entry)
            progress('panel_complete', panel=label)
        verify(pins)
        result.update(status='passed', passed=True, preservation=dict(files=len(pins), unchanged=True))
    except BaseException as error:
        result.update(error_type=type(error).__name__, error=str(error), traceback=traceback.format_exc())
        try:
            verify(pins)
            result['preservation'] = dict(files=len(pins), unchanged=True)
        except BaseException as preservation_error:
            result['preservation'] = dict(files=len(pins), unchanged=False, error=str(preservation_error))
        raise
    finally:
        result['elapsed_seconds'] = time.monotonic() - started
        write(output / 'result.json', result)
        progress('complete' if result['passed'] else 'failed')
    return result


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--spec', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    run(parser.parse_args())
