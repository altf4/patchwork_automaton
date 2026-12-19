"""Disposable critic fit on retained games, split by whole game; no gameplay.

This is a small optimization/representation diagnostic, not a strength estimate
or an architecture-selection test. It never writes a production checkpoint.
"""
import gc
import time
from pathlib import Path

import numpy as np

from audit_training import read, sha


def run(launch, output):
    import tensorflow as tf
    import keras
    from patchwork_automaton.neural.batching import record_batch, input_signature
    from patchwork_automaton.neural.devices import device_scope
    from patchwork_automaton.neural.rollout_records import read_trajectory
    from patchwork_automaton.neural.standard_policy import StandardPolicy

    output = Path(output)
    if output.exists():
        raise FileExistsError('Preserve existing diagnostic evidence')
    root = Path(launch['previous_experiment']) / 'control'
    report = read(root / 'report.json')
    pins = {str(root / 'report.json'): sha(root / 'report.json')}
    partitions = {'train': [], 'validation': []}
    identities = {'train': [], 'validation': []}
    rng = np.random.default_rng(20261104)
    # cleanup_rollouts retains only the current and previous committed rounds.
    # Use that documented retained window, not summary paths for pruned data.
    for number in (49, 50):
        row = report['rounds'][number - 1]
        path = Path(row['games_file'])
        if sha(path) != row['games_sha256']:
            raise ValueError('Committed saved-game file changed')
        pins[str(path)] = row['games_sha256']
        # Original experiment holdouts remain untouched. These are additional
        # diagnostic-only whole-game splits of already completed training data.
        games = [g for g in read(path) if g['partition'] == 'training']
        chosen = rng.choice(len(games), 48, replace=False)
        for position, index in enumerate(chosen):
            game = games[index]
            partition = 'train' if position < 32 else 'validation'
            identities[partition].append((number, game['index']))
            for trajectory in game['trajectories']:
                p = Path(trajectory['path'])
                if sha(p) != trajectory['sha256']:
                    raise ValueError('Saved trajectory changed')
                pins[str(p)] = trajectory['sha256']
                records = [r for r in read_trajectory(p) if r.advance]
                if not records:
                    raise ValueError('Saved trajectory has no value samples')
                selected = np.unique(np.linspace(0, len(records) - 1, min(8, len(records)), dtype=int))
                partitions[partition].extend((records[i], trajectory['reward']) for i in selected)
    if set(identities['train']) & set(identities['validation']):
        raise ValueError('Whole-game diagnostic split overlaps')
    results = {}
    for arm in ('control', 'attention'):
        started = time.monotonic()
        checkpoint = Path(launch['arms'][arm]['output']) / 'checkpoints/round-0000/policy.keras'
        pins[str(checkpoint)] = sha(checkpoint)
        with device_scope('gpu'):
            model = StandardPolicy.load(checkpoint).model
            optimizer = keras.optimizers.Adam(learning_rate=0.001)
            optimizer.build(model.critic.trainable_variables)
            example = record_batch(model, [partitions['train'][0][0]])

            @tf.function(input_signature=[input_signature(example), tf.TensorSpec([None], tf.float32)], autograph=False)
            def step(batch, target):
                with tf.GradientTape() as tape:
                    prediction = tf.reshape(model.critic(batch), [-1])
                    loss = tf.reduce_mean(tf.square(prediction - target))
                gradients = tape.gradient(loss, model.critic.trainable_variables)
                for gradient in gradients:
                    if gradient is None:
                        raise ValueError('Disconnected critic variable')
                    tf.debugging.assert_all_finite(tf.convert_to_tensor(gradient), 'Nonfinite diagnostic gradient')
                optimizer.apply_gradients(zip(gradients, model.critic.trainable_variables))
                return loss

            def batches(rows, order=None):
                order = np.arange(len(rows)) if order is None else order
                for offset in range(0, len(order), 32):
                    selected = [rows[i] for i in order[offset:offset + 32]]
                    yield record_batch(model, [r for r, _ in selected]), np.asarray([v for _, v in selected], np.float32)

            def measure(rows):
                errors = []
                for batch, target in batches(rows):
                    prediction = np.asarray(model.critic(batch)).reshape(-1)
                    if not np.isfinite(prediction).all():
                        raise ValueError('Nonfinite diagnostic prediction')
                    errors.extend((prediction - target) ** 2)
                return float(np.mean(errors))

            before = {p: measure(rows) for p, rows in partitions.items()}
            order_rng = np.random.default_rng(20261105)
            for _ in range(4):
                for batch, target in batches(partitions['train'], order_rng.permutation(len(partitions['train']))):
                    step(batch, target)
            after = {p: measure(rows) for p, rows in partitions.items()}
            if any(not np.isfinite(v.numpy()).all() for v in model.critic.variables):
                raise ValueError('Nonfinite fitted critic')
            results[arm] = dict(before_mse=before, after_mse=after,
                optimizer_steps=int(optimizer.iterations.numpy()), elapsed_seconds=time.monotonic() - started)
        del model, optimizer
        gc.collect()
    for path, expected in pins.items():
        if sha(path) != expected:
            raise ValueError('Diagnostic mutated an input artifact: ' + path)
    result = dict(passed=True, purpose='Finite-gradient and bounded fitting diagnostic; not policy strength',
        source_rounds=[49, 50], source_partition='previous control training games only',
        whole_game_split=identities, samples={p: len(rows) for p, rows in partitions.items()},
        fresh_diagnostic_adam=True, learning_rate=0.001, epochs=4, batch_size=32,
        models_are_disposable=True, production_updates=0, new_games=0,
        limitations='Small fixed sample; held-out MSE is descriptive and does not gate architecture selection.',
        arms=results, artifact_hashes_before_and_after=pins)
    from examples.train_hartford_ppo import atomic_json
    atomic_json(output, result)
    return result
