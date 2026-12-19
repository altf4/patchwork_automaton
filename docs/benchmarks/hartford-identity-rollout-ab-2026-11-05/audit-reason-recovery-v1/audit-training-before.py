"""Read-only verification of the matched 1K and 5K continuation arms."""
from collections import Counter
import fcntl
import hashlib
import io
import json
import math
from pathlib import Path
import zipfile


def read(path):
    return json.loads(Path(path).read_text())


def sha(path):
    with Path(path).open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def static_files(launch):
    return {**launch['preserved_files'], **launch['engine_files'],
            **{str(Path(launch['project']) / name): digest
               for name, digest in launch['source_hashes'].items()}}


def verify_files(files):
    for path, digest in files.items():
        if sha(path) != digest:
            raise ValueError(f'Pinned artifact changed: {path}')


def validate_matched_configs(launch):
    from patchwork_automaton.rl.hartford_rollout_ab import ARM_SIZES, GAMES_PER_ARM, PROFILE

    if set(launch['arms']) != set(ARM_SIZES):
        raise ValueError('Exactly the two rollout arms are required')
    common = []
    for name, size in ARM_SIZES.items():
        config = dict(launch['arms'][name]['config'])
        if (config.pop('games_per_round') != size or config.pop('rounds') * size != GAMES_PER_ARM
                or config.pop('value_max_steps') != 157 * (size // 1000)
                or config['continuation_profile'] != PROFILE or not config['skip_evaluations']
                or config['opponent_recipe'] != 'diverse' or config['advantage_estimator'] != 'monte-carlo'):
            raise ValueError(f'Wrong batch, optimizer budget or training protocol: {name}')
        common.append(config)
    if common[0] != common[1]:
        raise ValueError('Training arms differ beyond their rollout size and corresponding critic cap')


def audit_schedules(launch):
    from examples.train_hartford_ppo import planned_training

    validate_matched_configs(launch)
    control = launch['arms']['control']['config']
    large = launch['arms']['large']['config']
    seeds = set()
    for number in range(1, large['rounds'] + 1):
        grouped = planned_training(large, number)
        if len(grouped) != 5000 or Counter(row['partition'] for row in grouped) != {'training': 4000, 'validation': 1000}:
            raise ValueError('Invalid grouped whole-game partition')
        for offset in range(5):
            small = planned_training(control, (number - 1) * 5 + offset + 1)
            for original, combined in zip(small, grouped[offset * 1000:(offset + 1) * 1000], strict=True):
                expected = dict(original, behavior_version=number - 1)
                if original['opponent_version'] == original['behavior_version']:
                    expected['opponent_version'] = number - 1
                if expected != combined or combined['seed'] in seeds:
                    raise ValueError('A grouped game changed identity, order or protocol')
                seeds.add(combined['seed'])
    if seeds != set(range(control['seed'], control['seed'] + 50000)):
        raise ValueError('Schedule does not cover the complete matched seed range')
    return dict(passed=True, matched_games_per_arm=len(seeds), seed_min=min(seeds), seed_max=max(seeds))


def finite_checkpoint(folder):
    import h5py
    import numpy as np

    state = read(folder / 'state.json')
    rng = np.random.default_rng()
    rng.bit_generator.state = state['trainer_rng_state']
    for name, field in (('optimizer.npz', 'optimizer_steps'), ('critic-optimizer.npz', 'critic_optimizer_steps')):
        with np.load(folder / name, allow_pickle=False) as arrays:
            if (not arrays.files or int(arrays['v0']) != state[field]
                    or any(not np.isfinite(arrays[key]).all() for key in arrays.files)):
                raise ValueError(f'Invalid saved Adam state: {folder / name}')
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

    arm = launch['arms'][name]
    root = Path(arm['output'])
    initial = root / 'checkpoints/round-0000'
    if checkpoint_hashes(initial) != arm['initial_checkpoint_hashes']:
        raise ValueError('Initial checkpoint changed')
    fork = arm['config']['fork']
    state = read(initial / 'state.json')
    parent = read(Path(fork['parent_checkpoint']) / 'state.json')
    if (state['lineage_checkpoint'] != fork['parent_lineage_checkpoint']
            or state['parent_state_sha256'] != fork['parent_hashes']['state.json']
            or any(state[key] != parent[key] for key in ('optimizer_steps', 'critic_optimizer_steps', 'trainer_rng_state'))
            or any(arm['initial_checkpoint_hashes'][key] != digest
                   for key, digest in fork['parent_hashes'].items() if key != 'state.json')):
        raise ValueError('Initial policy, optimizer or RNG differs from the frozen parent')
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
        seeds, outcomes, partitions, adjudications = set(), Counter(), Counter(), Counter()
        phases = Counter()
        for number, result in enumerate(report['rounds'], 1):
            folder = root / 'checkpoints' / f'round-{number:04d}'
            if checkpoint_hashes(folder) != report['checkpoints'][str(number)]:
                raise ValueError(f'Changed checkpoint: {folder}')
            finite_checkpoint(folder)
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
                    adjudications[row['adjudication_reason']] += 1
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
                    initial_optimizer_steps=initial['optimizer_steps'],
                    initial_critic_optimizer_steps=initial['critic_optimizer_steps'])
