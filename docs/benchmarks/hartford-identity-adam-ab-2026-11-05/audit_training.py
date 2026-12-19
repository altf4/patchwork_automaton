"""Read-only verification of the matched inherited and fresh Adam arms."""
from collections import Counter
from datetime import datetime
import fcntl
import hashlib
import io
import json
import math
from pathlib import Path
import statistics
import zipfile


def read(path):
    return json.loads(Path(path).read_text())


def sha(path):
    with Path(path).open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def static_files(launch):
    files = dict(launch['preserved_files'])
    prior = launch.get('prior_experiment_preservation')
    if prior:
        if sha(prior['path']) != prior['sha256']:
            raise ValueError('Prior experiment preservation manifest changed')
        files[prior['path']] = prior['sha256']
        for path, digest in read(prior['path'])['files'].items():
            if path in files and files[path] != digest:
                raise ValueError('Conflicting preservation pins: ' + path)
            files[path] = digest
    for path, digest in {**launch['engine_files'],
            **{str(Path(launch['project']) / name): digest
               for name, digest in launch['source_hashes'].items()}}.items():
        if path in files and files[path] != digest:
            raise ValueError('Conflicting source or engine pin: ' + path)
        files[path] = digest
    return files


def verify_files(files):
    for path, digest in files.items():
        if sha(path) != digest:
            raise ValueError(f'Pinned artifact changed: {path}')


def validate_matched_configs(launch):
    from patchwork_automaton.rl.hartford_adam_ab import (
        ARM_STATES, GAMES_PER_ARM, GAMES_PER_ROUND, PROFILE, ROUNDS,
        PARENT_POLICY_SHA256, PARENT_LINEAGE, PARENT_EXPOSURE)

    if set(launch['arms']) != set(ARM_STATES):
        raise ValueError('Exactly the inherited and fresh Adam arms are required')
    common = []
    for name in ARM_STATES:
        config = dict(launch['arms'][name]['config'])
        fork = config['fork']
        if (config.pop('adam_state') != name or config['games_per_round'] != GAMES_PER_ROUND
                or config['rounds'] != ROUNDS or ROUNDS * GAMES_PER_ROUND != GAMES_PER_ARM
                or config['value_max_steps'] != 785 or config['seed'] != 672611050000
                or config['continuation_profile'] != PROFILE or not config['skip_evaluations']
                or config['opponent_recipe'] != 'diverse' or config['advantage_estimator'] != 'monte-carlo'
                or fork['parent_hashes']['policy.keras'] != PARENT_POLICY_SHA256
                or launch['parent_policy_sha256'] != PARENT_POLICY_SHA256
                or fork['parent_lineage_checkpoint'] != PARENT_LINEAGE
                or fork['parent_total_exposure_games'] != PARENT_EXPOSURE):
            raise ValueError(f'Wrong batch, optimizer budget or training protocol: {name}')
        common.append(config)
    if common[0] != common[1]:
        raise ValueError('Training arms differ beyond their initial Adam state')


def audit_schedules(launch):
    from examples.train_hartford_ppo import planned_training

    validate_matched_configs(launch)
    inherited = launch['arms']['inherited']['config']
    fresh = launch['arms']['fresh']['config']
    seeds = set()
    for number in range(1, inherited['rounds'] + 1):
        planned = planned_training(inherited, number)
        if (planned != planned_training(fresh, number) or len(planned) != 5000
                or Counter(row['partition'] for row in planned) != {'training': 4000, 'validation': 1000}):
            raise ValueError('Adam arms do not share the identical whole-game collection schedule')
        for row in planned:
            if row['seed'] in seeds or row['behavior_version'] != number - 1:
                raise ValueError('A collection game changed identity or behavior checkpoint')
            seeds.add(row['seed'])
    if seeds != set(range(inherited['seed'], inherited['seed'] + 50000)):
        raise ValueError('Schedule does not cover the complete matched seed range')
    return dict(passed=True, matched_games_per_arm=len(seeds), seed_min=min(seeds), seed_max=max(seeds))


def finite_checkpoint(folder, template=None):
    import h5py
    import numpy as np

    state = read(folder / 'state.json')
    rng = np.random.default_rng()
    rng.bit_generator.state = state['trainer_rng_state']
    for name, field in (('optimizer.npz', 'optimizer_steps'), ('critic-optimizer.npz', 'critic_optimizer_steps')):
        with np.load(folder / name, allow_pickle=False) as arrays:
            if (len(arrays.files) < 4 or len(arrays.files) % 2
                    or set(arrays.files) != {f'v{i}' for i in range(len(arrays.files))}
                    or arrays['v0'].shape != () or arrays['v0'].dtype.kind not in 'iu'
                    or arrays['v1'].shape != () or arrays['v1'].dtype.kind != 'f' or arrays['v1'] <= 0
                    or type(state[field]) is not int or state[field] < 0
                    or int(arrays['v0']) != state[field]
                    or any(not np.isfinite(arrays[key]).all() for key in arrays.files)):
                raise ValueError(f'Invalid saved Adam state: {folder / name}')
            for index in range(2, len(arrays.files), 2):
                first, second = arrays[f'v{index}'], arrays[f'v{index + 1}']
                if first.shape != second.shape or first.dtype != second.dtype or first.dtype.kind != 'f':
                    raise ValueError(f'Invalid Adam moment pair: {folder / name}')
            if template is not None:
                with np.load(template / name, allow_pickle=False) as original:
                    if (set(original.files) != set(arrays.files)
                            or any(original[key].shape != arrays[key].shape or original[key].dtype != arrays[key].dtype
                                   for key in arrays.files)):
                        raise ValueError(f'Adam slot layout changed: {folder / name}')
    count = 0
    with zipfile.ZipFile(folder / 'policy.keras') as archive:
        with h5py.File(io.BytesIO(archive.read('model.weights.h5')), 'r') as model:
            def inspect(name, item):
                nonlocal count
                if isinstance(item, h5py.Dataset) and np.issubdtype(item.dtype, np.number):
                    if not np.isfinite(item[()]).all():
                        raise ValueError(f'Nonfinite model weights: {folder}/{name}')
                    count += 1
            model.visititems(inspect)
    if not count:
        raise ValueError(f'Missing model weights: {folder}')
    return count


def validate_initial(launch, name):
    from examples.train_hartford_ppo import checkpoint_hashes
    from patchwork_automaton.rl.hartford_adam_ab import audit_transfer

    arm = launch['arms'][name]
    root = Path(arm['output'])
    initial = root / 'checkpoints/round-0000'
    if checkpoint_hashes(initial) != arm['initial_checkpoint_hashes']:
        raise ValueError('Initial checkpoint changed')
    fork = arm['config']['fork']
    state = read(initial / 'state.json')
    parent = read(Path(fork['parent_checkpoint']) / 'state.json')
    if (state['round'] != 0 or state['config'] != arm['config']
            or state['lineage_checkpoint'] != fork['parent_lineage_checkpoint']
            or state['parent_state_sha256'] != fork['parent_hashes']['state.json']
            or state['trainer_rng_state'] != parent['trainer_rng_state']
            or any(arm['initial_checkpoint_hashes'][key] != fork['parent_hashes'][key]
                   for key in ('policy.keras', 'policy.manifest.json'))):
        raise ValueError('Initial policy or RNG differs from the frozen parent')
    audit_transfer(initial, arm['config'])
    finite_checkpoint(initial)
    return state


def check_finite_metrics(value):
    if isinstance(value, dict):
        for item in value.values():
            check_finite_metrics(item)
    elif isinstance(value, list):
        for item in value:
            check_finite_metrics(item)
    elif isinstance(value, float) and not math.isfinite(value):
        raise ValueError('Nonfinite training metrics')


def diagnostics(report):
    """Measured run costs and unweighted round-level whole-game holdout metrics."""
    rows = report['rounds']
    if len(rows) != 10:
        raise ValueError('Diagnostics require the ten committed 5K updates')
    check_finite_metrics(rows)
    phases = {key: sum(row[key] for row in rows)
              for key in ('collection_seconds', 'update_seconds', 'validation_seconds')}
    if phases['collection_seconds'] <= 0 or any(row[key] < 0 for row in rows for key in phases):
        raise ValueError('Negative measured training time')
    elapsed = (datetime.fromisoformat(report['finished_at']) - datetime.fromisoformat(report['started_at'])).total_seconds()
    if elapsed <= 0:
        raise ValueError('Invalid recorded training wall time')
    curve = [dict(round=row['round'], collection_games=row['round'] * 5000,
                  holdout_mse_before=row['validation']['value_before']['mse'],
                  holdout_mse_after=row['validation']['value_after']['mse'],
                  holdout_policy_gain=row['validation']['policy_surrogate_gain']['mean'],
                  rejected_epochs=row['update']['rejected_epochs'],
                  accepted_actor_steps=row['update']['accepted_steps'], critic_steps=row['update']['critic_steps'],
                  **{key: row[key] for key in phases}) for row in rows]
    return dict(wall_seconds=elapsed, measured_phase_seconds=sum(phases.values()), phases=phases,
                collection_games_per_measured_second=50000 / phases['collection_seconds'],
                mean_round_holdout_mse_before=statistics.fmean(row['holdout_mse_before'] for row in curve),
                mean_round_holdout_mse_after=statistics.fmean(row['holdout_mse_after'] for row in curve),
                mean_round_holdout_policy_gain=statistics.fmean(row['holdout_policy_gain'] for row in curve),
                rejected_epochs=sum(row['rejected_epochs'] for row in curve),
                updates_with_rejections=sum(row['rejected_epochs'] > 0 for row in curve),
                accepted_actor_steps=sum(row['accepted_actor_steps'] for row in curve),
                critic_steps=sum(row['critic_steps'] for row in curve), curve=curve,
                resources=dict(minimum_available_ram_bytes=min(row['resources']['minimum_available_ram_bytes'] for row in rows),
                               minimum_free_disk_bytes=min(row['resources']['minimum_free_disk_bytes'] for row in rows),
                               peak_temporary_disk_bytes=max(row['resources']['peak_temporary_disk_bytes'] for row in rows)))


def audit_arm(launch, name):
    from examples.train_hartford_ppo import checkpoint_hashes, planned_training, source_manifest
    from patchwork_automaton.rl.standard_ppo import validate_collection

    arm = launch['arms'][name]
    root = Path(arm['output'])
    config = arm['config']
    rounds, size = config['rounds'], config['games_per_round']
    with (root / 'run.lock').open('r') as lock:
        fcntl.flock(lock, fcntl.LOCK_SH | fcntl.LOCK_NB)
        report = read(root / 'report.json')
        manifest = read(root / 'manifest.json')
        final = f'round-{rounds:04d}'
        if (report['status'] != 'complete' or report['completed_games'] != 50000
                or report['lineage_checkpoint'] != config['fork']['parent_lineage_checkpoint'] + rounds
                or report['total_exposure_games'] != config['fork']['parent_total_exposure_games'] + 50000
                or report['config'] != config or manifest['config'] != config
                or manifest['pins']['source'] != source_manifest(launch['project'])
                or manifest['pins']['readiness']['engine'] != launch['engine']
                or report['evaluation_games'] != 0 or report['evaluations']
                or [row['round'] for row in report['rounds']] != list(range(1, rounds + 1))
                or read(root / 'checkpoints/latest.json') != {'checkpoint': final}
                or set(report['checkpoints']) != set(map(str, range(rounds + 1)))
                or {p.name for p in (root / 'checkpoints').glob('round-*') if p.is_dir()}
                    != {f'round-{n:04d}' for n in range(rounds + 1)}):
            raise ValueError(f'Incomplete arm or invalid training history: {name}')
        initial = validate_initial(launch, name)
        previous = initial
        seeds, outcomes, partitions, adjudications = set(), Counter(), Counter(), Counter()
        phases = Counter()
        for number, result in enumerate(report['rounds'], 1):
            folder = root / 'checkpoints' / f'round-{number:04d}'
            if checkpoint_hashes(folder) != report['checkpoints'][str(number)]:
                raise ValueError(f'Changed checkpoint: {folder}')
            finite_checkpoint(folder, root / 'checkpoints/round-0000')
            state = read(folder / 'state.json')
            if state['round'] != number or state['config'] != config or state['round_result'] != result:
                raise ValueError('Committed report differs from its checkpoint')
            if sha(result['games_file']) != result['games_sha256']:
                raise ValueError('Committed game summaries changed')
            update = result['update']
            if (update['advantage_estimator'] != 'monte-carlo' or update['advantage_gamma'] != 1.
                    or update['critic_target'] != 'terminal_outcome' or update['gae_lambda'] is not None
                    or update['value_max_steps'] != config['value_max_steps']
                    or result['validation_read_only'] is not True):
                raise ValueError('Round optimization or validation changed')
            for field, delta in (('optimizer_steps', 'accepted_steps'), ('critic_optimizer_steps', 'critic_steps')):
                if (type(update[delta]) is not int or update[delta] < 0
                        or update[field] != state[field] or state[field] != previous[field] + update[delta]):
                    raise ValueError('Adam iterations reset or differ from committed optimizer work')
            previous = state
            check_finite_metrics(update)
            check_finite_metrics(result['validation'])
            planned = planned_training(config, number)
            for game in planned:
                if game['opponent_kind'] == 'frozen_neural':
                    version = str(game['opponent_version'])
                    external = config['fork']['external_opponents'].get(version)
                    hashes = external['hashes'] if external else report['checkpoints'][version]
                    game['opponent_checkpoint_sha256'] = hashes['policy.keras']
            rows = read(result['games_file'])
            validate_collection(rows, planned, number - 1)
            partition = {'training': size * 4 // 5, 'validation': size // 5}
            if (len(rows) != size or Counter(row['partition'] for row in rows) != partition
                    or result['training_games'] != partition['training'] or result['validation_games'] != partition['validation']):
                raise ValueError('Wrong batch size or whole-game split')
            for row in rows:
                if row['seed'] in seeds:
                    raise ValueError('Duplicate collection seed')
                seeds.add(row['seed'])
                partitions[row['partition']] += 1
                outcomes['draw' if row['draw'] else 'win' if row['learner_won'] else 'loss'] += 1
                if row.get('adjudicated'):
                    adjudications[row['reason']] += 1
            for field in ('collection_seconds', 'update_seconds', 'validation_seconds'):
                phases[field] += result[field]
        if (seeds != set(range(config['seed'], config['seed'] + 50000))
                or list((root / 'rollouts').glob('round-*/failures/*.json'))
                or list((root / 'evaluation').rglob('game-*.json'))):
            raise ValueError('Wrong collection identities, unresolved failures or intermediate evaluations')
        return dict(passed=True, output=str(root), games=len(seeds), partitions=dict(partitions),
                    checkpoints=rounds + 1, local_checkpoint=rounds, lineage_checkpoint=report['lineage_checkpoint'],
                    final_policy_sha256=report['checkpoints'][str(rounds)]['policy.keras'], evaluation_games=0,
                    seed_min=min(seeds), seed_max=max(seeds), outcomes=dict(outcomes),
                    adjudications=dict(adjudications), phases=dict(phases),
                    adam_state=name, adam_state_transfer=read(root / 'adam-state-transfer.json'),
                    total_exposure_games=report['total_exposure_games'], diagnostics=diagnostics(report),
                    optimizer_steps_continuous=True, final_optimizer_steps=previous['optimizer_steps'],
                    final_critic_optimizer_steps=previous['critic_optimizer_steps'],
                    initial_optimizer_steps=initial['optimizer_steps'],
                    initial_critic_optimizer_steps=initial['critic_optimizer_steps'])
