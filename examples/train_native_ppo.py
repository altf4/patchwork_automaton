"""Hartford PPO from a frozen imitation parent. Select staged-selfplay for PR 687 v6.

The staged recipe pairs the current policy with itself on the ten Hartford decks.
Smoke uses separate 40-game warmup and update schedules (--rounds 1 --warmup-games 40).
The legacy-v4 recipe uses its own v4 source and historical identity checkpoints.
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
import subprocess
import sys
import time

from patchwork_automaton.replay.native_ppo_experiment import (
    CHECKPOINT_FILES, DECKLIST_PROTOCOL, GAME_OUTCOME_PROTOCOLS, STAGED_PROTOCOLS, STAGED_PROTOCOL, assert_complete_checkpoint, cohort_counts, configuration,
    continuation_configuration, diagnostic_gate, digest_object, hashes, initialize_continuation,
    learning_rows, pin_json, planned, read, reserve, restore_report, verify_continuation,
    verify_historical, verify_runtime,
)
from patchwork_automaton.rl.hartford_evaluation import atomic_json, sha256
from patchwork_automaton.rl.standard_ppo import validate_collection


PROJECT = Path(__file__).resolve().parents[1]
POST_HANDOFF_FIELDS = frozenset(('worker_cpu_seconds', 'worker_pid',
    'worker_inference_seconds', 'worker_inference_requests',
    'opponent_inference_seconds', 'opponent_inference_requests'))


def source_pins(*, outcome_only=False):
    paths = set()
    for folder in ('src', 'examples'):
        paths.update((PROJECT / folder).rglob('*.py'))
    paths.update((PROJECT / 'src/patchwork_automaton/data').glob('*.json'))
    paths.update((PROJECT / 'src/patchwork_automaton/data').glob('*.json.gz'))
    pins = {str(path.relative_to(PROJECT)): sha256(path) for path in sorted(paths)}
    if not outcome_only:
        for name in ('prepare-labels.py','verify-penalties.py','verify-round.py','verify-coverage.py',
                     'run-acceptance.sh','launch.sh'):
            pins['../' + name] = sha256(PROJECT.parent / name)
    return pins


def proof_configuration(config, acceptance):
    if config['protocol'] != STAGED_PROTOCOL:
        if acceptance is not None:
            raise ValueError('Penalty acceptance requires schema-227 staged self-play')
        return config
    if acceptance is None:
        raise ValueError('Staged training requires a verified backup replay receipt')
    path = acceptance.resolve(strict=True)
    receipt = read(path)
    checks=receipt.get('replay_checks',[])
    if (not checks or any(not group.get('checked') for group in checks)
            or receipt.get('status') != 'passed' or receipt.get('format') != 'native-penalty-acceptance-v2'
            or receipt.get('source_digest') != digest_object(source_pins())
            or receipt.get('runtime_revision') != config['runtime_revision']
            or receipt.get('parent_sha256') != config['parent_sha256']
            or receipt.get('payment_reset_limit') != 3):
        raise ValueError('Penalty replay acceptance differs from the proposed runtime, source or imitation parent')
    coverage_path = path.with_name('coverage-acceptance.json')
    coverage = read(coverage_path)
    if (coverage.get('status') != 'passed' or coverage.get('source_digest') != digest_object(source_pins())
            or not isinstance(coverage.get('observed_incidents'),int) or coverage['observed_incidents'] <= 0
            or coverage.get('penalized_incidents') != coverage['observed_incidents']
            or coverage.get('uncovered_incidents') != 0
            or coverage.get('optimizer_updates') != 0 or not coverage.get('actor_unchanged')):
        raise ValueError('Penalty coverage acceptance differs from the verified original incident cohort')
    return dict(config, learning_rate=2e-7, backup_supervision='causal_choice_or_failed_attempt_v3', payment_reset_limit=3,
                penalty_acceptance=str(path), penalty_acceptance_sha256=sha256(path),
                coverage_acceptance=str(coverage_path),coverage_acceptance_sha256=sha256(coverage_path))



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
        if not row.get('outcome_only'):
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
    staged = config['protocol'] in STAGED_PROTOCOLS
    selfplay = staged and config['protocol'] != DECKLIST_PROTOCOL
    groups = [('current_selfplay', False)] if selfplay else [('native_and_scripts', False), ('historical_identity', True)]
    for group_name, historical in groups:
        missing = [row for row in schedule if row['index'] not in rows
                   and (selfplay or (row.get('opponent_version') in (1025, 1050, 1075)) == historical)]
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
                row = normalize_row(row)
                if not row.get('outcome_only'):
                    row = dict(row, actions=None)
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
                game_timeout=config['game_timeout'], max_turns=config['max_turns'], max_decisions=config['max_decisions'],
                greedy=False, temperature=config['policy_temperature'],
                **({'staged_failure_budget':config['staged_failure_budget'],
                    'combat_declaration_guard':config['combat_declaration_guard'],
                    'payment_reset_limit':config['payment_reset_limit']}
                   if staged else {}))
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
        if 'decklist_modes' in row:
            row['learner_checkpoint_sha256'] = current_hash
        elif 'backup_seats' in row or row.get('outcome_only'):
            if (historical or row['opponent_kind'] != 'frozen_neural'
                    or row['opponent_version'] != row['behavior_version']
                    or any(row.get(k, current_hash) != current_hash for k in
                           ('learner_checkpoint_sha256', 'opponent_checkpoint_sha256'))):
                raise ValueError('A staged self-play opponent must be the current round-start policy')
            row['learner_checkpoint_sha256'] = current_hash
        if row['opponent_kind'] == 'frozen_neural':
            entry = historical.get(str(row['opponent_version']))
            row['opponent_checkpoint_sha256'] = entry['hashes']['policy.keras'] if entry else current_hash
        result.append(row)
    return result


def staged_environment(args):
    """Select a pinned engine playback and the native encoder before starting workers."""
    from patchwork_automaton.replay.runtime_227 import RUNTIME_REVISION
    outcome_only = getattr(args, 'outcome_only', False) or getattr(args, 'intermediate_rewards', None) is not None
    selected = getattr(args, 'playback', None)
    if outcome_only:
        selected = selected or os.environ.get('PATCHWORK_STANDARD_PLAYBACK', 'direct')
    elif selected == 'direct':
        raise ValueError('The admitted staged Direct runtime is for outcome-only self-play')
    os.environ.update(PATCHWORK_RUSTMAGE_RUNTIME_REVISION=RUNTIME_REVISION,
                      PATCHWORK_STANDARD_PLAYBACK=selected or 'python', PATCHWORK_OBSERVATION_PIPELINE='python',
                      PATCHWORK_NATIVE_ENCODER='rust')
    if outcome_only:
        os.environ.update(PATCHWORK_PAYMENT_MENU_ARM='native', AUTOTAP_ARM='on',
                          PATCHWORK_ARENA_POLL_INFERENCE='1', PATCHWORK_CPU_INFERENCE_INTRA_THREADS='1')
    for option, env_key in [('rustmage_root', 'RUSTMAGE_ROOT'), ('rustmage_library', 'RUSTMAGE_LIBRARY'),
                            ('encoder_library', 'PATCHWORK_NATIVE_ENCODER_LIBRARY')]:
        value = getattr(args, option, None)
        if value is not None:
            os.environ[env_key] = str(value.resolve())


def runtime_receipt(config):
    from examples.evaluate_arena_imitation import runtime_pins
    pins = runtime_pins()
    if config['protocol'] in STAGED_PROTOCOLS:
        from patchwork_automaton.rl.standard_imitation import playback_mode
        from patchwork_automaton.replay.native_playback import library_path
        pins['playback_pipeline'] = playback_mode()
        pins['encoder_library_sha256'] = sha256(library_path())
    verify_runtime(config, pins)
    return pins


def usable_trajectories(rows, config, partition):
    selected = learning_rows([row for row in rows if row['partition'] == partition],
                             config['policy_temperature'])
    return [trajectory for row in selected for trajectory in row['trajectories']]


async def warm_outcome_critic(model, trainer, training, config, progress):
    # This temporary split stays inside the first round's training cohort.
    heldout = training[::10]
    heldout_ids = {trajectory['game_id'] for trajectory in heldout}
    fitting = [trajectory for trajectory in training if trajectory['game_id'] not in heldout_ids]
    if not fitting or not heldout:
        raise ValueError('First round needs distinct training games for critic warmup and critic selection')
    parent_actor = actor_digest(model)
    progress('critic_warmup', round=1, training_games=len(fitting), validation_games=len(heldout))
    trainer.progress_callback = lambda event: progress('critic_warmup', round=1, update=event)
    selection = await asyncio.to_thread(trainer.warmup_critic, fitting, heldout,
        epochs=config['warmup_epochs'], seed=config['weight_seed'] + 7000,
        batch_size=config['warmup_batch_size'])
    if actor_digest(model) != parent_actor or int(trainer.optimizer.iterations):
        raise AssertionError('Critic warmup changed actor or actor optimizer')
    return dict(selection=selection, source_round=1, selection_uses_training_cohort_only=True,
                internal_validation_game_ids=sorted(heldout_ids), actor_sha256=parent_actor,
                actor_optimizer_steps=int(trainer.optimizer.iterations),
                critic_optimizer_steps=int(trainer.critic_optimizer.iterations))


def score_only_holdout(rows):
    actions = Counter()
    casts = failed_attempts = 0
    for row in rows:
        actions.update(row.get('actions') or {})
        casts += sum((row.get('autotap_ab') or {}).get('casts_by_seat', ()))
        for key in ('autotap_ab', 'opponent_autotap_ab'):
            failed_attempts += (row.get(key) or {}).get('learner_failed_attempts', 0)
    return dict(score_only=True, outcomes=cohort_counts(rows), completed_casts=casts,
                failed_attempts=failed_attempts, passes=actions['p0:Pass'] + actions['p1:Pass'],
                decisions=sum(row.get('decisions', 0) for row in rows))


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
    from patchwork_automaton.neural.batching import model_example_batch
    from patchwork_automaton.neural.devices import configure_runtime, device_scope, assert_model_device
    from patchwork_automaton.neural.experiment import load_checkpoint, make_trainer, save_checkpoint
    from patchwork_automaton.neural.standard_policy import StandardPolicy
    from patchwork_automaton.neural.inference_processes import weights_digest
    import keras
    import numpy as np

    staged = getattr(args, 'protocol', 'legacy-v4') == 'staged-selfplay'
    if getattr(args, 'decklist_plan', None):
        from .experiment_decklist_visibility import verify_study
        verify_study(args.decklist_plan)
        staged_environment(args)
        historical = verify_historical(args.decklist_plan['historical_opponents'])
    elif staged:
        if args.historical is not None:
            raise ValueError('Staged self-play uses only the current v6 policy')
        staged_environment(args)
        historical = {}
    else:
        if args.historical is None:
            raise ValueError('The legacy-v4 protocol requires --historical and the original frozen v4 driver')
        historical = verify_historical(read(args.historical))
    config = proof_configuration(configuration(args, historical), args.penalty_acceptance)
    config = continuation_configuration(config, getattr(args, 'continue_from', None))
    outcome_only = config['protocol'] in GAME_OUTCOME_PROTOCOLS
    runtime = runtime_receipt(config)
    configure_runtime(args.device, hide_gpu=args.device == 'cpu')
    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=True)
    lock = (output / 'run.lock').open('a')
    try:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        if not args.resume and any((output / name).exists() for name in ('manifest.json', 'report.json', 'checkpoints', 'initial')):
            raise FileExistsError('An existing native PPO run requires --resume')
        sources = source_pins(outcome_only=outcome_only)
        pin_json(output / 'manifest.json', dict(config=config, runtime=runtime, source=sources))
        reserve(output, config['reserve_gib'])
        report_path = output / 'report.json'
        report = read(report_path) if report_path.exists() else dict(
            config=config, status='initializing', rounds=[], checkpoints={}, completed_games=0,
            started_unix=time.time())
        if report['config'] != config:
            raise ValueError('Resume configuration differs')
    except BaseException:
        lock.close()
        raise
    root = output / 'checkpoints'

    def progress(phase, **values):
        atomic_json(output / 'progress.json', dict(phase=phase, updated_unix=time.time(), **values))
        print(json.dumps(dict(phase=phase, **values), allow_nan=False), flush=True)

    def unchanged_inputs():
        verify_continuation(config)
        if (source_pins(outcome_only=outcome_only) != sources or runtime_receipt(config) != runtime
                or sha256(args.parent) != config['parent_sha256']
                or sha256(args.parent.with_suffix('.manifest.json')) != config['parent_manifest_sha256']):
            raise ValueError('Frozen source, runtime or parent changed')
        if 'penalty_acceptance' in config and sha256(config['penalty_acceptance']) != config['penalty_acceptance_sha256']:
            raise ValueError('Penalty replay receipt changed after launch')
        if 'coverage_acceptance' in config and sha256(config['coverage_acceptance']) != config['coverage_acceptance_sha256']:
            raise ValueError('Penalty coverage receipt changed after launch')
        if not staged or config['protocol'] == DECKLIST_PROTOCOL:
            verify_historical(config['historical_opponents'])

    def load_initial_model():
        model = StandardPolicy.load(output / 'control' / 'policy.keras').model
        if config['protocol'] == DECKLIST_PROTOCOL:
            from patchwork_automaton.replay.hartford_native_model import transfer_decklist
            return transfer_decklist(model, config['visibility_mode'])
        return model

    try:
        # Preserve the exact parent policy, including its saved critic.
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
        if completed is None and 'continuation' in config:
            checkpoint = initialize_continuation(root, config)
            report['checkpoints']['0'] = hashes(checkpoint)
            completed = restore_report(report, root, config)
            if completed != 0:
                raise AssertionError('Continuation did not initialize at local round zero')
        if completed is None:
            initial = output / 'initial'
            if not (initial / 'round-0000').exists():
                keras.utils.set_random_seed(config['weight_seed'])
                with device_scope(args.device):
                    model = load_initial_model()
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
                        original = load_initial_model()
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
            if outcome_only:
                checkpoint = save_checkpoint(root, model, trainer, dict(round=0, config=config),
                                             policy_type=StandardPolicy)
                report['checkpoints']['0'] = hashes(checkpoint)
            else:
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
            if 'continuation' in config:
                pin_json(output / 'continuation.json', report['continuation'])
                if completed == 0:
                    lineage = config['continuation']
                    restored_state = state_digest(model, trainer)
                    if (restored_state != lineage['source_state']
                            or actor_digest(model) != lineage['source_actor_sha256']):
                        raise AssertionError('Continuation changed model, optimizers or RNG')
                    pin_json(output / 'initialization-verified.json', dict(
                        success=True, source_checkpoint=lineage['source_checkpoint'],
                        state=restored_state, actor_sha256=actor_digest(model),
                        actor_optimizer_steps=int(trainer.optimizer.iterations),
                        critic_optimizer_steps=int(trainer.critic_optimizer.iterations),
                        new_warmup_games=0))
            elif not outcome_only:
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
            update_options = {}
            backup_input_receipt = None
            if outcome_only and not training:
                raise ValueError('Round needs natural terminal training trajectories')
            warmup_round = outcome_only and number == config['critic_warmup_round']
            if warmup_round:
                report['warmup'] = await warm_outcome_critic(model, trainer, training, config, progress)
            if config['protocol'] == STAGED_PROTOCOL:
                fingerprint = config['feature_fingerprint']
                from patchwork_automaton.replay.causal_outcomes import prune_causal_outcomes
                round_output = output / 'rounds' / f'round-{number:04d}'
                pin_json(round_output / 'games.json', rows)
                pin_json(round_output / 'schedule.json', schedule)
                progress('verifying_penalty_evidence', round=number)
                subprocess.run([sys.executable, str(PROJECT.parent / 'prepare-labels.py'),
                                str(round_output), str(directory), str(number - 1), fingerprint],
                               env={**os.environ, 'CUDA_VISIBLE_DEVICES': ''}, check=True)
                proof_path = round_output / 'causal-inputs.json'
                proof = read(proof_path)
                backups, evidence = proof['labels'], proof['summary']
                failures,coverage = proof['failed_attempts'],proof['coverage']
                observed=evidence['counts'].get('backup_incidents',0)
                if (coverage['observed_incidents']!=observed or coverage['penalized_incidents']!=observed
                        or coverage['uncovered_incidents']!=0 or len(backups)+len(failures)!=observed):
                    raise ValueError('Every observed backup incident must have exactly one admitted penalty')
                exclusions = evidence['outcome_exclusions']+coverage['outcome_exclusions']
                training, pruning = prune_causal_outcomes(training, exclusions, rows=rows,
                    output_directory=directory / 'trajectories' / 'proof-pruned')
                backup_file = output / 'rounds' / f'round-{number:04d}' / 'backup-inputs.json'
                backup_manifest = dict(round=number,behavior_version=number-1,schedule_sha256=digest_object(schedule),
                    games=[dict(index=r['index'], seed=r['seed'], **r['backup_auxiliary']) for r in rows
                           if 'backup_auxiliary' in r], labels=backups,
                    attribution={k:v for k,v in evidence.items() if k != 'outcome_exclusions'},
                    failed_attempts=failures,
                    coverage={k:v for k,v in coverage.items() if k!='outcome_exclusions'},
                    outcome_pruning=pruning, proof_file=str(proof_path), proof_sha256=sha256(proof_path))
                pin_json(backup_file, backup_manifest)
                backup_input_receipt = dict(path=str(backup_file.resolve()), sha256=sha256(backup_file),
                                            supervised_games=len(backup_manifest['games']),labels=len(backups))
                update_options['backup_events'] = backups
                update_options['failed_attempts'] = failures
            if not outcome_only and (
                    not (training or update_options.get('backup_events') or update_options.get('failed_attempts'))
                    or not validation):
                raise ValueError('Round needs training decisions and natural validation trajectories')
            trainer.progress_callback = lambda event: progress('gpu_update', round=number, update=event)
            before = state_digest(model, trainer)
            started = time.monotonic()
            if warmup_round:
                # A PPO update would reject critic values recorded before warmup.
                # The next round samples with the committed warm critic.
                update = dict(phase='critic_warmup_only', selection=report['warmup']['selection'])
            else:
                update = await asyncio.to_thread(trainer.update_files, training, **update_options)
            update_seconds = time.monotonic() - started
            finite_state(model, trainer)
            frozen = state_digest(model, trainer)
            progress('holdout_validation', round=number)
            if outcome_only:
                if validation:
                    raise AssertionError('Score-only whole-game holdouts published trajectories')
                reserved = [row for row in rows if row['partition'] == 'validation']
                heldout = score_only_holdout(reserved)
            else:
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
                training_terminal_games=len({t['game_id'] for t in training}),
                validation_terminal_games=len({t['game_id'] for t in validation}),
                **({'backup_inputs':backup_input_receipt} if backup_input_receipt else {}),
                update=update, validation=heldout, validation_read_only=True,
                collection_seconds=collection_seconds, update_seconds=update_seconds,
                before=before, after=frozen, actor_optimizer_steps=int(trainer.optimizer.iterations),
                critic_optimizer_steps=int(trainer.critic_optimizer.iterations),
                free_bytes=reserve(output, config['reserve_gib']))
            if warmup_round:
                result['critic_warmup'] = report['warmup']
            if outcome_only:
                result['training_target'] = config.get('critic_target', 'verified_terminal_game_outcome')
            unchanged_inputs()
            checkpoint = save_checkpoint(root, model, trainer,
                dict(round=number, config=config, round_result=result,
                     **({'continuation': report['continuation']} if 'continuation' in report
                        else {'warmup': report['warmup']})),
                policy_type=StandardPolicy)
            report['checkpoints'][str(number)] = hashes(checkpoint)
            report['rounds'].append(result)
            report['completed_games'] += len(rows)
            atomic_json(report_path, report)
            pin_json(directory / 'committed.json', dict(round=number, checkpoint=str(checkpoint),
                                                        hashes=report['checkpoints'][str(number)]))
            cleanup_own_trajectories(output / 'rollouts', number)
            if number == config['diagnostic_gate_round']:
                pin_json(output / 'diagnostic-gate.json', diagnostic_gate(report))
            gc.collect()
        if boundary < config['rounds'] and len(report['rounds']) < config['rounds']:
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
        if outcome_only:
            expected_games = config['rounds'] * config['games_per_round'] - config['reserved_endpoint_games']
            if report['completed_games'] != expected_games:
                raise AssertionError('Self-play collection differs from the fixed game budget')
            completion['reserved_endpoint_games'] = config['reserved_endpoint_games']
            completion['scheduled_training_games'] = config['rounds'] * config['training_games_per_round']
            completion['scheduled_mirror_holdouts'] = config['holdout_rounds'] * config['validation_games_per_round']
            completion['scheduled_critic_warmup_games'] = config['training_games_per_round']
            completion['scheduled_actor_training_games'] = (config['rounds'] - 1) * config['training_games_per_round']
            completion['rewards'] = config['rewards']
            if 'intermediate_rewards' in config:
                completion['intermediate_rewards'] = config['intermediate_rewards']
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
    result.add_argument('--continue-from', type=Path,
                        help='Completed native PPO run whose exact endpoint and optimizers initialize this stage; requires --warmup-games 0')
    result.add_argument('--protocol', choices=('legacy-v4', 'staged-selfplay'), default='legacy-v4')
    rewards = result.add_mutually_exclusive_group()
    rewards.add_argument('--outcome-only', action='store_true',
                        help='Use natural terminal outcomes only and keep staged gameplay guards enabled')
    rewards.add_argument('--intermediate-rewards', choices=('archetype', 'control'),
                        help='Run matched Hartford GAE with deck-specific potentials or zero shaping')
    result.add_argument('--historical', type=Path, help='Legacy-v4 historical identity checkpoint manifest')
    result.add_argument('--penalty-acceptance', type=Path, help='Passing native replay and optimizer-input checks')
    result.add_argument('--backup-weight', type=float, help='Staged self-play auxiliary unlikelihood coefficient (default 0.1)')
    result.add_argument('--rustmage-root', type=Path, help='PR 687 checkout containing python/rustmage.py (or RUSTMAGE_ROOT)')
    result.add_argument('--rustmage-library', type=Path, help='PR 687 librustmage.so (or RUSTMAGE_LIBRARY)')
    result.add_argument('--encoder-library', type=Path, help='Released v6 live encoder (or PATCHWORK_NATIVE_ENCODER_LIBRARY)')
    result.add_argument('--playback', choices=('direct', 'python'),
                        help='Schema-227 outcome-only engine playback (default: Direct)')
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
    result.add_argument('--stop-after-round', type=int, choices=(1, 10, 50),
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
