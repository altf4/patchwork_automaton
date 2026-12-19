"""Disposable GPU Adam-state plumbing over retained observations; no new games.

This is not an on-policy PPO update or a strength/learning measurement. Old
observations/actions/rewards are reused, with current CP0 probabilities and
values frozen in memory solely to exercise real gradient kernels. Production
checkpoints and retained trajectories are read-only inputs. Full 5K update
capacity is covered by the separately pinned capacity preflight.
"""
import argparse
from copy import deepcopy
import hashlib
import json
from pathlib import Path
import sys
import time
import traceback

sys.dont_write_bytecode = True


def read(path):
    return json.loads(Path(path).read_text())


def sha(path):
    with Path(path).open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def write(path, value):
    with Path(path).open('x') as stream:
        json.dump(value, stream, indent=2, sort_keys=True, allow_nan=False)
        stream.write('\n')


def verify(pins):
    for path, digest in pins.items():
        if sha(path) != digest:
            raise ValueError('Pinned acceptance input changed: ' + str(path))


def validate_output(output, protected):
    output = Path(output).resolve()
    for path in protected:
        path = Path(path).resolve()
        if output == path or path in output.parents or output in path.parents:
            raise ValueError('Acceptance output overlaps a protected input: ' + str(path))
    if output.exists():
        raise FileExistsError('Inspect existing acceptance evidence; never overwrite: ' + str(output))
    return output


def counters(trainer):
    return {'actor': int(trainer.optimizer.iterations),
            'critic': int(trainer.critic_optimizer.iterations)}


def require_increment(before, after, increment=1):
    if set(before) != {'actor', 'critic'} or after != {key: value + increment for key, value in before.items()}:
        raise ValueError('Both Adam iteration counters must advance exactly once per synthetic step')


def retained_samples(report_path, round_number, limit, pins):
    """Read a bounded prefix of existing training files, never invoke gameplay."""
    import numpy as np
    from patchwork_automaton.neural.rollout_records import read_trajectory

    pins[str(report_path)] = sha(report_path)
    report = read(report_path)
    matching = [row for row in report['rounds'] if row['round'] == round_number]
    if len(matching) != 1:
        raise ValueError('Expected exactly one committed retained round')
    row = matching[0]
    games_path = Path(row['games_file'])
    if sha(games_path) != row['games_sha256']:
        raise ValueError('Retained games differ from their committed report')
    pins[str(games_path)] = row['games_sha256']
    samples, rewards, used = [], [], []
    for game in read(games_path):
        if game['partition'] != 'training':
            continue
        for trajectory in game['trajectories']:
            path = Path(trajectory['path'])
            if sha(path) != trajectory['sha256']:
                raise ValueError('Retained trajectory changed: ' + str(path))
            pins[str(path)] = trajectory['sha256']
            if trajectory['reward'] not in (-1., 0., 1.):
                raise ValueError('Invalid retained terminal reward')
            added = 0
            iterator = read_trajectory(path)
            try:
                for sample in iterator:
                    mask = sample.arrays.get('candidate_mask')
                    if ('_compact' not in sample.arrays or np.size(sample.memory)
                            or mask is None or not np.asarray(mask).all()
                            or not 0 <= sample.action < len(mask)):
                        raise ValueError('Expected a valid stateless compact retained observation')
                    # Choice + advancing states exercise both nonempty gradient paths.
                    if len(mask) <= 1 or not sample.advance:
                        continue
                    samples.append(sample)
                    rewards.append(trajectory['reward'])
                    added += 1
                    if len(samples) == limit or added == min(16, limit):
                        break
            finally:
                iterator.close()
            used.append(dict(game_index=game['index'], path=str(path), sha256=trajectory['sha256'], samples=added))
            if len(samples) == limit:
                return samples, np.asarray(rewards, np.float32), used
    raise ValueError(f'Expected {limit} retained advancing choice states; found {len(samples)}')


def assert_finite_state(model, trainer):
    import numpy as np

    for owner in (model, trainer.optimizer, trainer.critic_optimizer):
        if any(not np.isfinite(variable.numpy()).all() for variable in owner.variables):
            raise ValueError('Nonfinite disposable model or Adam state')


def synthetic_step(model, trainer, samples, rewards):
    """One actual actor and critic update; deliberately not a PPO acceptance score."""
    import numpy as np
    import tensorflow as tf
    from patchwork_automaton.neural.batching import record_batch
    from patchwork_automaton.neural.inference_processes import weights_digest
    from patchwork_automaton.neural.ppo import normalized_advantages

    before = counters(trainer)
    actor_before = weights_digest(model.actor.get_weights())
    critic_before = weights_digest(model.critic.get_weights())
    # Consume the saved trainer RNG so the checkpoint round trip verifies its
    # evolved state as well as the optimizer counters and moments.
    order = trainer.rng.permutation(len(samples))
    selected = [samples[index] for index in order]
    batch = record_batch(model, selected)
    output = model(batch, training=False)
    log_probs = tf.nn.log_softmax(output['logits'])
    actions = np.asarray([sample.action for sample in selected], np.int32)
    chosen = tf.gather(log_probs, actions, axis=1, batch_dims=1)
    targets = rewards[order]
    values = np.asarray(output['value'])[:, 0]
    advantages = normalized_advantages(targets, values, np.ones(len(samples), bool), trainer.advantage_scale_floor)
    actor_norm = float(trainer.step(batch, actions, targets, chosen, advantages))
    critic_norm = float(trainer.critic_step(batch, targets))
    if not np.isfinite([actor_norm, critic_norm]).all() or min(actor_norm, critic_norm) <= 0:
        raise ValueError('Expected finite nonzero gradients for both actual update kernels')
    require_increment(before, counters(trainer))
    assert_finite_state(model, trainer)
    if (actor_before == weights_digest(model.actor.get_weights())
            or critic_before == weights_digest(model.critic.get_weights())):
        raise ValueError('An actual actor or critic update left all parameters unchanged')
    for optimizer in (trainer.optimizer, trainer.critic_optimizer):
        if not any(np.any(variable.numpy()) for variable in optimizer.variables[2:]):
            raise ValueError('An actual update failed to populate Adam moments')
    return dict(iterations_before=before, iterations_after=counters(trainer),
                actor_gradient_norm=actor_norm, critic_gradient_norm=critic_norm,
                actor_parameters_changed=True, critic_parameters_changed=True,
                rng_permutation_sha256=hashlib.sha256(order.tobytes()).hexdigest())


def run(args):
    started = time.monotonic()
    launch = read(args.launch)
    if set(launch['arms']) != {'inherited', 'fresh'}:
        raise ValueError('Exactly inherited and fresh Adam arms are required')
    retained_report = args.retained_report or Path(launch['arms']['inherited']['config']['fork']['parent_report'])
    protected = [Path(arm['output']) for arm in launch['arms'].values()]
    protected += [Path(arm['config']['fork']['parent_checkpoint']).parent.parent for arm in launch['arms'].values()]
    protected += [retained_report.parent]
    output = validate_output(args.output or Path(launch['output']) / 'acceptance-v1', protected)
    output.mkdir(parents=True)
    pins = {str(args.launch): sha(args.launch), str(Path(__file__).resolve()): sha(__file__)}
    pins.update(launch.get('preserved_files', {}))
    pins.update(launch.get('engine_files', {}))
    pins.update({str(Path(launch['project']) / path): digest for path, digest in launch.get('source_hashes', {}).items()})
    result = dict(passed=False, status='failed', new_games=0, replayed_games=0,
                  production_games=0, production_updates=0, production_artifact_writes=0,
                  policy_strength_evaluation=False, full_ppo_update=False,
                  validation_kind='synthetic saved-observation gradient and checkpoint plumbing',
                  note='Retained observations/actions/rewards with current-policy behavior frozen in memory; no learning result.')
    try:
        verify(pins)
        from patchwork_automaton.neural.devices import configure_runtime, device_scope, assert_model_device
        configure_runtime('gpu')
        import numpy as np
        import tensorflow as tf
        from examples.train_hartford_ppo import checkpoint_hashes, training_state
        from patchwork_automaton.neural.batching import record_batch
        from patchwork_automaton.neural.experiment import load_checkpoint, save_checkpoint
        from patchwork_automaton.neural.standard_policy import StandardPolicy
        from patchwork_automaton.rl.hartford_adam_ab import audit_transfer

        loaded, initial, transfers = {}, {}, {}
        for name, arm in launch['arms'].items():
            root = Path(arm['output'])
            checkpoint = root / 'checkpoints/round-0000'
            if read(root / 'checkpoints/latest.json') != {'checkpoint': 'round-0000'}:
                raise ValueError('Acceptance must run before production training begins')
            initial[name] = checkpoint_hashes(checkpoint)
            if initial[name] != arm['initial_checkpoint_hashes']:
                raise ValueError('Prepared checkpoint differs from launch pins: ' + name)
            for path in list(checkpoint.iterdir()) + [root / 'checkpoints/latest.json', root / 'report.json', root / 'manifest.json', root / 'fork-provenance.json']:
                if path.is_file():
                    pins[str(path)] = sha(path)
            if arm['config']['adam_state'] != name:
                raise ValueError('Arm name and optimizer treatment disagree')
            transfers[name] = audit_transfer(checkpoint, arm['config'])
            with device_scope('gpu'):
                model, trainer, state = load_checkpoint(root / 'checkpoints', policy_type=StandardPolicy)
            assert_model_device(model, 'gpu')
            if state['round'] != 0 or state['config'] != arm['config']:
                raise ValueError('Restored the wrong prepared checkpoint')
            assert_finite_state(model, trainer)
            loaded[name] = model, trainer, state
            print(json.dumps(dict(phase='restored_checkpoint_zero', arm=name, iterations=counters(trainer))), flush=True)

        inherited, fresh = loaded['inherited'], loaded['fresh']
        for a, b in zip(inherited[0].get_weights(), fresh[0].get_weights(), strict=True):
            np.testing.assert_array_equal(a, b)
        if inherited[2]['trainer_rng_state'] != fresh[2]['trainer_rng_state']:
            raise ValueError('Initial saved trainer RNG states differ')
        if inherited[1].rng.bit_generator.state != fresh[1].rng.bit_generator.state:
            raise ValueError('Initial restored trainer RNG states differ')
        if counters(fresh[1]) != {'actor': 0, 'critic': 0} or min(counters(inherited[1]).values()) <= 0:
            raise ValueError('Initial fresh/inherited iteration treatment is wrong')

        samples, rewards, retained = retained_samples(retained_report, args.retained_round, args.samples, pins)
        write(output / 'input-hashes.json', pins)
        initial_states = {name: training_state(model, trainer) for name, (model, trainer, _) in loaded.items()}
        with device_scope('gpu'):
            batch = record_batch(inherited[0], samples)
            predicted = {name: model(batch, training=False) for name, (model, _, _) in loaded.items()}
        numerical = {}
        for key in ('logits', 'value'):
            actual, expected = (np.asarray(predicted[name][key]) for name in ('inherited', 'fresh'))
            if not np.isfinite(actual).all() or not np.isfinite(expected).all():
                raise ValueError('Nonfinite initial GPU output')
            np.testing.assert_allclose(actual, expected, rtol=5e-6, atol=2e-6, equal_nan=False)
            numerical[key] = dict(max_absolute_error=float(np.max(np.abs(actual - expected))), rtol=5e-6, atol=2e-6)
        for name, (model, trainer, _) in loaded.items():
            if training_state(model, trainer) != initial_states[name]:
                raise ValueError('Read-only initial output probe changed training state')

        updates = {}
        for name, (model, trainer, state) in loaded.items():
            with device_scope('gpu'):
                print(json.dumps(dict(phase='synthetic_first_update', arm=name)), flush=True)
                first = synthetic_step(model, trainer, samples, rewards)
                saved = training_state(model, trainer)
                ephemeral_state = dict(deepcopy(state), round=1, acceptance_only=True,
                                       synthetic_updates=True, new_games=0)
                checkpoint_root = output / name / 'checkpoints'
                checkpoint = save_checkpoint(checkpoint_root, model, trainer, ephemeral_state, policy_type=StandardPolicy)
                resumed_model, resumed_trainer, resumed_state = load_checkpoint(checkpoint_root, policy_type=StandardPolicy)
                assert_model_device(resumed_model, 'gpu')
                if training_state(resumed_model, resumed_trainer) != saved:
                    raise ValueError('Production save/restore changed updated model, Adam or trainer RNG')
                if resumed_state['config'] != state['config'] or resumed_state['round'] != 1:
                    raise ValueError('Production save/restore changed treatment configuration')
                print(json.dumps(dict(phase='synthetic_post_resume_update', arm=name,
                                      iterations=counters(resumed_trainer))), flush=True)
                second = synthetic_step(resumed_model, resumed_trainer, samples, rewards)
            require_increment(first['iterations_after'], second['iterations_after'])
            updates[name] = dict(first_update=first, post_resume_update=second,
                                 roundtrip_model_adam_rng_exact=True,
                                 reset_not_reapplied_on_resume=True,
                                 disposable_checkpoint_hashes=checkpoint_hashes(checkpoint))

        if updates['fresh']['post_resume_update']['iterations_after'] != {'actor': 2, 'critic': 2}:
            raise ValueError('Fresh Adam did not resume from evolved step one state')
        for name, arm in launch['arms'].items():
            if audit_transfer(Path(arm['output']) / 'checkpoints/round-0000', arm['config']) != transfers[name]:
                raise ValueError('Initial transfer changed during acceptance')
        verify(pins)
        result.update(passed=True, status='passed', exact_initial_loaded_weights=True,
                      exact_initial_rng=True, gpu_placement=True, initial_gpu_numerical_comparison=numerical,
                      transfer_audits=transfers, initial_checkpoints=initial,
                      synthetic_update_plumbing=updates, retained_observation_samples=len(samples),
                      retained_trajectories=retained, input_files_verified=len(pins), inputs_unchanged=True,
                      gpu_memory=tf.config.experimental.get_memory_info('GPU:0'))
    except BaseException as error:
        result.update(error_type=type(error).__name__, error=str(error), traceback=traceback.format_exc())
        raise
    finally:
        result['elapsed_seconds'] = time.monotonic() - started
        write(output / 'result.json', result)
        print(json.dumps({key: result.get(key) for key in ('passed', 'status', 'new_games', 'production_updates', 'elapsed_seconds', 'error')}), flush=True)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--launch', type=Path, required=True)
    parser.add_argument('--retained-report', type=Path,
                        help='Defaults to the pinned parent report; its retained round supplies observations only')
    parser.add_argument('--retained-round', type=int, default=50)
    parser.add_argument('--samples', type=int, default=64)
    parser.add_argument('--output', type=Path)
    args = parser.parse_args()
    if not 2 <= args.samples <= 256 or args.retained_round < 1:
        parser.error('Use 2..256 retained observations and a positive retained round')
    run(args)


if __name__ == '__main__':
    main()
