"""Fresh-optimizer native-v4 PPO fine-tuning with immutable parent controls.

Run this separately from the older identity continuation driver. Its fixed
50-round protocol is admitted explicitly; --smoke uses disposable, disjoint
40-game cohorts and can never resume into the formal experiment.
"""
import argparse
import asyncio
from collections import Counter
import fcntl
import gc
import json
import os
from pathlib import Path
import shutil
import time

from patchwork_automaton.hartford.native_ppo_experiment import (
    CHECKPOINT_FILES, assert_complete_checkpoint, cohort_counts, configuration,
    diagnostic_gate, digest_object, hashes, learning_rows, pin_json, planned,
    read, reserve, restore_report, verify_historical,
)
from patchwork_automaton.rl.hartford_evaluation import atomic_json, sha256
from patchwork_automaton.rl.standard_ppo import validate_collection


PROJECT = Path(__file__).resolve().parents[1]
POST_HANDOFF_FIELDS = frozenset(('worker_cpu_seconds', 'worker_pid',
    'worker_inference_seconds', 'worker_inference_requests',
    'opponent_inference_seconds', 'opponent_inference_requests'))


def source_pins():
    paths = set()
    for folder in ('src', 'examples'):
        paths.update((PROJECT / folder).rglob('*.py'))
    paths.update((PROJECT / 'src/patchwork_automaton/data').glob('*.json'))
    paths.update((PROJECT / 'src/patchwork_automaton/data').glob('*.json.gz'))
    return {str(path.relative_to(PROJECT)): sha256(path) for path in sorted(paths)}


def state_digest(model, trainer):
    import numpy as np
    from patchwork_automaton.neural.inference_processes import weights_digest
    return dict(model=weights_digest(model.get_weights()),
                actor_optimizer=weights_digest([np.asarray(v) for v in trainer.optimizer.variables]),
                critic_optimizer=weights_digest([np.asarray(v) for v in trainer.critic_optimizer.variables]),
                rng=digest_object(trainer.rng.bit_generator.state))


def actor_digest(model):
    from patchwork_automaton.neural.inference_processes import weights_digest
    return weights_digest(model.actor.get_weights())


def finite_state(model, trainer):
    import numpy as np
    for value in [*model.get_weights(), *trainer.optimizer.variables, *trainer.critic_optimizer.variables]:
        if not np.isfinite(np.asarray(value)).all():
            raise FloatingPointError('Nonfinite model or optimizer state')


def normalize_row(row):
    if row.get('status') == 'cutoff' and row.get('reason') == 'decision_limit':
        if row.get('trajectories'):
            raise ValueError('Decision-limit cutoff unexpectedly claims terminal trajectories')
        return dict(row, status='draw', draw=True, adjudicated=True,
                    winner_seat=None, winner_deck=None, learner_won=False)
    return row


def read_collection(directory, schedule, version):
    """Adopt only complete, checksummed handoffs; never rerun a completed game."""
    directory = Path(directory)
    expected = {row['index']: row for row in schedule}
    rows = {}
    handoff_ids = set()
    result_dir = directory / 'results'
    handoff_dir = directory / 'handoffs'
    for path in result_dir.glob('game-*.json'):
        row = read(path)
        if row['index'] not in expected or row['index'] in rows:
            raise ValueError('Unexpected or duplicate collection result')
        if path.name != f"game-{row['index']:06d}.json":
            raise ValueError('Collection result filename differs from its identity')
        rows[row['index']] = row
    for path in handoff_dir.glob('game-*.json'):
        handoff = read(path)
        if digest_object(handoff['row']) != handoff['sha256']:
            raise ValueError('Completed game handoff checksum differs')
        row = normalize_row(handoff['row'])
        index = row['index']
        handoff_ids.add(index)
        if index not in expected or path.name != f'game-{index}.json':
            raise ValueError('Unexpected completed handoff identity')
        row = dict(row, actions=None)
        for trajectory in row.get('trajectories', ()):
            trajectory['sha256'] = sha256(trajectory['path'])
        if index in rows:
            # The worker appends execution metrics only after the game runner
            # durably publishes its handoff. All game/provenance fields must
            # still agree exactly; only those named post-handoff metrics differ.
            published = {key: value for key, value in rows[index].items() if key not in POST_HANDOFF_FIELDS}
            if published != row:
                raise ValueError('Published result differs from completed handoff')
        else:
            pin_json(result_dir / f'game-{index:06d}.json', row)
            rows[index] = row
    if set(rows) != handoff_ids:
        raise ValueError('Published result is missing its completed handoff')
    for index, row in rows.items():
        validate_collection([row], [expected[index]], version)
        for trajectory in row['trajectories']:
            if sha256(trajectory['path']) != trajectory['sha256']:
                raise ValueError('Recorded trajectory checksum differs')
    return rows


async def collect(model, trainer, schedule, directory, version, config, progress):
    from patchwork_automaton.neural.devices import device_scope
    from patchwork_automaton.neural.inference_processes import weights_digest
    from patchwork_automaton.neural.standard_policy import StandardPolicy
    from patchwork_automaton.rl.standard_selfplay_processes import StandardSelfplayCollector

    directory = Path(directory)
    before = state_digest(model, trainer)
    pin_json(directory / 'schedule.json', schedule)
    rows = read_collection(directory, schedule, version)
    expected = {row['index']: row for row in schedule}
    # A frozen weight bank has one model architecture. Keep the native current
    # policy and original identity opponents in separate inference groups.
    for group_name, historical in (('native_and_scripts', False), ('historical_identity', True)):
        missing = [row for row in schedule if row['index'] not in rows
                   and (row.get('opponent_version') in (1025, 1050, 1075)) == historical]
        if not missing:
            continue
        reserve(directory, config['reserve_gib'])
        if historical:
            weights = {}
            for opponent in sorted({row['opponent_version'] for row in missing}):
                entry = config['historical_opponents'][str(opponent)]
                assert_complete_checkpoint(entry['path'], entry['hashes'])
                with device_scope('cpu'):
                    loaded = StandardPolicy.load(Path(entry['path']) / 'policy.keras').model
                    loaded.historical_runtime_projection = config['historical_runtime_projection']
                    weights[opponent] = loaded.get_weights()
                if 'opponent_model' not in locals():
                    opponent_model = loaded
                else:
                    del loaded
            opponent_version = min(weights)
        else:
            opponent_model = model
            weights = {version: model.get_weights()}
            opponent_version = version
        digests = {number: weights_digest(value) for number, value in weights.items()}
        collector = StandardSelfplayCollector(model, opponent_model, workers=config['workers'],
            inference_processes=config.get('inference_processes', 1),
            opponent_inference_processes=config.get('opponent_inference_processes', 1))
        try:
            await collector.start(version=version, opponent_version=opponent_version, opponent_weights=weights)
            if collector.replicas[1].version_digests != digests:
                raise ValueError('Frozen opponent bank differs')

            def completed(row):
                row = dict(normalize_row(row), actions=None)
                index = row['index']
                if index in rows or index not in expected:
                    raise ValueError('Duplicate or unexpected game completion')
                for trajectory in row.get('trajectories', ()):
                    trajectory['sha256'] = sha256(trajectory['path'])
                # Retain failure evidence before validation fails closed.
                pin_json(directory / 'results' / f'game-{index:06d}.json', row)
                validate_collection([row], [expected[index]], version)
                rows[index] = row
                free = reserve(directory, config['reserve_gib'])
                if len(rows) % 20 == 0 or len(rows) == len(schedule):
                    progress('collection', completed=len(rows), total=len(schedule),
                             group=group_name, free_bytes=free)

            jobs = [dict(index=row['index'], seed=row['seed'], game=row,
                         **({'opponent_weights_sha256': digests[row['opponent_version']]}
                            if row['opponent_kind'] == 'frozen_neural' else {})) for row in missing]
            await collector.run_schedule(jobs, progress=completed, game_runner='standard_ppo',
                output=directory / 'trajectories', diagnostics=directory / 'adjudications',
                completed_result_directory=str(directory / 'handoffs'), version=version,
                game_timeout=config['game_timeout'], max_turns=50, max_decisions=6000,
                greedy=False, temperature=config['policy_temperature'])
            if config.get('record_inference_stats'):
                pin_json(directory / 'inference' / (group_name + '.json'), collector.stats())
        finally:
            await collector.close()
        del collector, weights, opponent_model
        gc.collect()
    result = [rows[row['index']] for row in sorted(schedule, key=lambda row: row['index'])]
    validate_collection(result, schedule, version)
    if state_digest(model, trainer) != before:
        raise AssertionError('Collection changed learner or optimizer state')
    return result


def pin_opponents(schedule, current_path, historical):
    current_hash = sha256(current_path)
    result = []
    for row in schedule:
        row = dict(row)
        if row['opponent_kind'] == 'frozen_neural':
            entry = historical.get(str(row['opponent_version']))
            row['opponent_checkpoint_sha256'] = entry['hashes']['policy.keras'] if entry else current_hash
        result.append(row)
    return result


def usable_trajectories(rows, config, partition):
    selected = learning_rows([row for row in rows if row['partition'] == partition],
                             config['policy_temperature'])
    return [trajectory for row in selected for trajectory in row['trajectories']]


def cleanup_own_trajectories(root, committed):
    """Keep every schedule/result/handoff; remove only old committed sample files."""
    root = Path(root).resolve()
    removed = []
    for directory in root.glob('round-[0-9][0-9][0-9][0-9]'):
        if directory.is_symlink() or not directory.is_dir():
            continue
        number = int(directory.name.split('-')[1])
        if number >= committed - 1 or not (directory / 'committed.json').is_file():
            continue
        target = directory / 'trajectories'
        if target.is_dir():
            if target.is_symlink() or target.resolve().parent != directory.resolve():
                raise ValueError('Unsafe owned trajectory cleanup path')
            shutil.rmtree(target)
            removed.append(number)
    return sorted(removed)


async def run(args):
    from examples.evaluate_arena_imitation import runtime_pins
    from patchwork_automaton.neural.batching import model_example_batch
    from patchwork_automaton.neural.devices import configure_runtime, device_scope, assert_model_device
    from patchwork_automaton.neural.experiment import load_checkpoint, make_trainer, save_checkpoint
    from patchwork_automaton.neural.standard_policy import StandardPolicy
    from patchwork_automaton.neural.inference_processes import weights_digest
    from patchwork_automaton.hartford.runtime_213 import RUNTIME_REVISION, RUNTIME_SCHEMA
    import keras
    import numpy as np

    configure_runtime(args.device, hide_gpu=args.device == 'cpu')
    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=True)
    if not args.resume and any((output / name).exists() for name in ('manifest.json', 'report.json', 'checkpoints', 'initial')):
        raise FileExistsError('An existing native PPO run requires --resume')
    lock = (output / 'run.lock').open('a')
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    config = configuration(args, verify_historical(read(args.historical)))
    runtime = runtime_pins()
    if runtime['revision'] != RUNTIME_REVISION or runtime['observation_schema'] != RUNTIME_SCHEMA:
        raise ValueError('Native PPO requires the validated runtime213 revision')
    sources = source_pins()
    pin_json(output / 'manifest.json', dict(config=config, runtime=runtime, source=sources))
    reserve(output, config['reserve_gib'])
    report_path = output / 'report.json'
    report = read(report_path) if report_path.exists() else dict(
        config=config, status='initializing', rounds=[], checkpoints={}, completed_games=0,
        started_unix=time.time())
    if report['config'] != config:
        raise ValueError('Resume configuration differs')
    root = output / 'checkpoints'

    def progress(phase, **values):
        atomic_json(output / 'progress.json', dict(phase=phase, updated_unix=time.time(), **values))
        print(json.dumps(dict(phase=phase, **values), allow_nan=False), flush=True)

    def unchanged_inputs():
        if (source_pins() != sources or runtime_pins() != runtime
                or sha256(args.parent) != config['parent_sha256']
                or sha256(args.parent.with_suffix('.manifest.json')) != config['parent_manifest_sha256']):
            raise ValueError('Frozen source, runtime or parent changed')
        verify_historical(config['historical_opponents'])

    try:
        # Preserve an exact control, including its original untrained critic.
        control = output / 'control'
        control.mkdir(exist_ok=True)
        for source, name, expected_hash in (
            (args.parent, 'policy.keras', config['parent_sha256']),
            (args.parent.with_suffix('.manifest.json'), 'policy.manifest.json', config['parent_manifest_sha256'])):
            target = control / name
            if not target.exists():
                shutil.copy2(source, target)
            if sha256(target) != expected_hash:
                raise ValueError('Frozen control differs from original parent')
        completed = restore_report(report, root, config)
        if completed is None:
            initial = output / 'initial'
            if not (initial / 'round-0000').exists():
                keras.utils.set_random_seed(config['weight_seed'])
                with device_scope(args.device):
                    model = StandardPolicy.load(control / 'policy.keras').model
                    model(model_example_batch(model), training=False)
                    trainer = make_trainer(model, config)
                    trainer.compile()
                if int(trainer.optimizer.iterations) or int(trainer.critic_optimizer.iterations):
                    raise AssertionError('Fine-tuning must initialize fresh optimizers')
                initial_path = save_checkpoint(initial, model, trainer, dict(round=0, config=config),
                                               policy_type=StandardPolicy)
                pin_json(output / 'initial.json', dict(hashes=hashes(initial_path),
                         actor_sha256=actor_digest(model), state=state_digest(model, trainer)))
            else:
                initial_receipt_path = output / 'initial.json'
                initial_receipt = read(initial_receipt_path) if initial_receipt_path.exists() else None
                assert_complete_checkpoint(initial / 'round-0000', initial_receipt['hashes'] if initial_receipt else None)
                with device_scope(args.device):
                    model, trainer, state = load_checkpoint(initial, policy_type=StandardPolicy)
                if state['config'] != config or state['round'] != 0:
                    raise ValueError('Initial checkpoint configuration differs')
                if initial_receipt is None:
                    # The atomic checkpoint may precede its receipt publication.
                    # Admit that window only by reproducing the original model
                    # and the fresh-zero optimizer/RNG initialization exactly.
                    with device_scope('cpu'):
                        original = StandardPolicy.load(control / 'policy.keras').model
                        fresh = make_trainer(original, config)
                        fresh.compile()
                    if state_digest(model, trainer) != state_digest(original, fresh):
                        raise ValueError('Unpublished initial checkpoint is not the fresh parent state')
                    del original, fresh
                    initial_receipt = dict(hashes=hashes(initial / 'round-0000'),
                        actor_sha256=actor_digest(model), state=state_digest(model, trainer))
                    pin_json(initial_receipt_path, initial_receipt)
                if state_digest(model, trainer) != initial_receipt['state']:
                    raise ValueError('Initial checkpoint or optimizer state differs')
            assert_model_device(model, args.device)
            trainer.update_timeout_seconds = config['update_timeout']
            parent_actor = actor_digest(model)
            warmup_rows = []
            for number in range(1, max(1, config['warmup_games'] // 1000) + 1):
                schedule = pin_opponents(planned(config, number, warmup=True),
                                          initial / 'round-0000/policy.keras', config['historical_opponents'])
                rows = await collect(model, trainer, schedule,
                    output / 'warmup' / f'round-{number:04d}', 0, config,
                    lambda phase, **kw: progress('warmup_' + phase, round=number, **kw))
                warmup_rows.extend(rows)
            training = usable_trajectories(warmup_rows, config, 'training')
            validation = usable_trajectories(warmup_rows, config, 'validation')
            if not training or not validation:
                raise ValueError('Warmup needs natural terminal games in both fixed partitions')
            unchanged_inputs()
            progress('critic_warmup', training_games=len(training), validation_games=len(validation))
            trainer.progress_callback = lambda event: progress('critic_warmup', update=event)
            selection = await asyncio.to_thread(trainer.warmup_critic, training, validation,
                epochs=config['warmup_epochs'], seed=config['weight_seed'] + 7000,
                batch_size=config['warmup_batch_size'])
            if actor_digest(model) != parent_actor or int(trainer.optimizer.iterations):
                raise AssertionError('Critic warmup changed actor or actor optimizer')
            warmup_receipt = dict(selection=selection, cohorts=cohort_counts(warmup_rows),
                training_terminal_games=len(training), validation_terminal_games=len(validation),
                actor_unchanged=True, actor_sha256=parent_actor,
                actor_optimizer_steps=int(trainer.optimizer.iterations),
                critic_optimizer_steps=int(trainer.critic_optimizer.iterations))
            games_file = output / 'warmup' / 'games.json'
            pin_json(games_file, warmup_rows)
            warmup_receipt.update(games_file=str(games_file), games_sha256=sha256(games_file))
            warmup_receipt['handoff_hashes'] = {str(path.relative_to(output)): sha256(path)
                for path in sorted((output / 'warmup').glob('round-*/handoffs/game-*.json'))}
            checkpoint = save_checkpoint(root, model, trainer,
                dict(round=0, config=config, warmup=warmup_receipt), policy_type=StandardPolicy)
            report.update(warmup=warmup_receipt)
            report['checkpoints']['0'] = hashes(checkpoint)
            pin_json(output / 'warmup.json', warmup_receipt)
            completed = 0
        else:
            with device_scope(args.device):
                model, trainer, state = load_checkpoint(root, policy_type=StandardPolicy)
            if state['round'] != completed:
                raise ValueError('Restored incorrect PPO round')
            pin_json(output / 'warmup.json', report['warmup'])
        assert_model_device(model, args.device)
        trainer.update_timeout_seconds = config['update_timeout']
        finite_state(model, trainer)
        if completed >= config['diagnostic_gate_round']:
            pin_json(output / 'diagnostic-gate.json', diagnostic_gate(report))
        report.update(status='running', error=None)
        atomic_json(report_path, report)
        boundary = args.stop_after_round or config['rounds']
        if config['smoke'] and args.stop_after_round is not None:
            raise ValueError('Smoke acceptance cannot use a formal execution boundary')
        for number in range(completed + 1, min(boundary, config['rounds']) + 1):
            reserve(output, config['reserve_gib'])
            unchanged_inputs()
            schedule = pin_opponents(planned(config, number),
                root / f'round-{number-1:04d}/policy.keras', config['historical_opponents'])
            directory = output / 'rollouts' / f'round-{number:04d}'
            started = time.monotonic()
            rows = await collect(model, trainer, schedule, directory, number - 1, config,
                lambda phase, **kw: progress(phase, round=number, **kw))
            collection_seconds = time.monotonic() - started
            training = usable_trajectories(rows, config, 'training')
            validation = usable_trajectories(rows, config, 'validation')
            if not training or not validation:
                raise ValueError('Round needs natural terminal games in both fixed partitions')
            trainer.progress_callback = lambda event: progress('gpu_update', round=number, update=event)
            before = state_digest(model, trainer)
            started = time.monotonic()
            update = await asyncio.to_thread(trainer.update_files, training)
            update_seconds = time.monotonic() - started
            finite_state(model, trainer)
            frozen = state_digest(model, trainer)
            progress('holdout_validation', round=number)
            heldout = await asyncio.to_thread(trainer.evaluate_files, validation)
            if state_digest(model, trainer) != frozen:
                raise AssertionError('Whole-game holdout changed model, optimizers or RNG')
            games_path = output / 'rounds' / f'round-{number:04d}' / 'games.json'
            pin_json(games_path, rows)
            durable_schedule = games_path.with_name('schedule.json')
            pin_json(durable_schedule, schedule)
            result = dict(round=number, games_file=str(games_path), games_sha256=sha256(games_path),
                schedule_file=str(durable_schedule), schedule_sha256=sha256(durable_schedule),
                handoff_directory=str(directory / 'handoffs'),
                handoff_hashes={path.name: sha256(path) for path in sorted((directory / 'handoffs').glob('game-*.json'))},
                cohorts=cohort_counts(rows),
                training_terminal_games=len(training), validation_terminal_games=len(validation),
                update=update, validation=heldout, validation_read_only=True,
                collection_seconds=collection_seconds, update_seconds=update_seconds,
                before=before, after=frozen, actor_optimizer_steps=int(trainer.optimizer.iterations),
                critic_optimizer_steps=int(trainer.critic_optimizer.iterations),
                free_bytes=reserve(output, config['reserve_gib']))
            unchanged_inputs()
            checkpoint = save_checkpoint(root, model, trainer,
                dict(round=number, config=config, warmup=report['warmup'], round_result=result),
                policy_type=StandardPolicy)
            report['checkpoints'][str(number)] = hashes(checkpoint)
            report['rounds'].append(result)
            report['completed_games'] = number * config['games_per_round']
            atomic_json(report_path, report)
            pin_json(directory / 'committed.json', dict(round=number, checkpoint=str(checkpoint),
                                                        hashes=report['checkpoints'][str(number)]))
            cleanup_own_trajectories(output / 'rollouts', number)
            if number == config['diagnostic_gate_round']:
                pin_json(output / 'diagnostic-gate.json', diagnostic_gate(report))
            gc.collect()
        if boundary < config['rounds'] and report['completed_games'] < config['rounds'] * config['games_per_round']:
            report.update(status='pilot_complete', execution_boundary=boundary)
            atomic_json(report_path, report)
            progress('pilot_complete', completed_games=report['completed_games'], round=boundary)
            return dict(success=True, execution_boundary=boundary, completed_games=report['completed_games'])
        # Exercise the same path used by an interrupted production resume.
        expected_state = state_digest(model, trainer)
        expected_actor = actor_digest(model)
        del model, trainer
        gc.collect()
        with device_scope(args.device):
            reloaded, restored, state = load_checkpoint(root, policy_type=StandardPolicy)
        if state_digest(reloaded, restored) != expected_state or actor_digest(reloaded) != expected_actor:
            raise AssertionError('Final checkpoint reload changed weights, optimizers or RNG')
        finite_state(reloaded, restored)
        unchanged_inputs()
        gate = diagnostic_gate(report)
        pin_json(output / 'diagnostic-gate.json', gate)
        completion = dict(success=True, protocol=config['protocol'], smoke=config['smoke'],
            completed_rounds=config['rounds'], completed_games=report['completed_games'],
            warmup_games=config['warmup_games'], endpoint=hashes(root / f"round-{config['rounds']:04d}"),
            parent_sha256=config['parent_sha256'], parent_manifest_sha256=config['parent_manifest_sha256'],
            reload_exact=True, diagnostic_gate_sha256=sha256(output / 'diagnostic-gate.json'),
            actor_sha256=expected_actor, state=expected_state)
        pin_json(output / 'completion.json', completion)
        report.update(status='complete', completion=completion, finished_unix=time.time())
        atomic_json(report_path, report)
        progress('complete', completed_games=report['completed_games'])
        return completion
    except BaseException as error:
        report.update(status='failed', error=f'{type(error).__name__}: {error}')
        atomic_json(report_path, report)
        raise
    finally:
        lock.close()


def parser():
    result = argparse.ArgumentParser(description=__doc__)
    result.add_argument('--parent', required=True, type=Path)
    result.add_argument('--parent-sha256', required=True)
    result.add_argument('--historical', required=True, type=Path)
    result.add_argument('--output', required=True, type=Path)
    result.add_argument('--seed', required=True, type=int)
    result.add_argument('--weight-seed', type=int, default=42)
    result.add_argument('--rounds', type=int, default=50)
    result.add_argument('--temperature', type=float, default=.5)
    result.add_argument('--warmup-games', type=int, default=2000)
    result.add_argument('--reserve-gib', type=int, default=100)
    result.add_argument('--workers', type=int, default=48)
    result.add_argument('--input-mib', type=int, default=512)
    result.add_argument('--game-timeout', type=float, default=60)
    result.add_argument('--update-timeout', type=float, default=3600)
    result.add_argument('--device', choices=('cpu', 'gpu'), default='gpu')
    result.add_argument('--smoke', action='store_true')
    result.add_argument('--stop-after-round', type=int, choices=(10, 50),
                        help='Execution boundary only; frozen training protocol still ends at round 50')
    result.add_argument('--resume', action='store_true')
    return result


def main():
    args = parser().parse_args()
    os.environ.setdefault('KERAS_BACKEND', 'tensorflow')
    os.environ.setdefault('TF_NUM_INTRAOP_THREADS', '2')
    os.environ.setdefault('TF_NUM_INTEROP_THREADS', '2')
    os.environ.setdefault('PATCHWORK_ROLLOUT_STORAGE', 'pickle')
    asyncio.run(run(args))


if __name__ == '__main__':
    main()
