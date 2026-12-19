"""Read-only audit of independent continuation arms and their preserved parent."""
import argparse
from collections import Counter
from datetime import datetime, timezone
import hashlib
import io
import json
from pathlib import Path
import zipfile


def sha(path):
    with Path(path).open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def read(path):
    return json.loads(Path(path).read_text())


def arm_source_project(launch, name):
    """A completed control retains the source which actually trained it."""
    return Path(launch['arms'][name].get('source_project', launch['project']))


def verify_attention_validation(launch, evidence):
    """Bind numerical/performance acceptance to the actual production model code."""
    if (sha(evidence['path']) != evidence['sha256']
            or launch['preserved_files'].get(evidence['path']) != evidence['sha256']):
        raise ValueError('Passing batched attention validation is missing or changed')
    validation = read(evidence['path'])
    relative = 'src/patchwork_automaton/neural/compact_attention_model.py'
    model_path = str(Path(launch['project']) / relative)
    model_hash = launch['source_hashes'].get(relative)
    if (validation.get('passed') is not True
            or validation.get('numerical_equivalence_passed') is not True
            or not model_hash or sha(model_path) != model_hash
            or validation.get('model_sha256') != model_hash):
        raise ValueError('Passing batched attention validation does not match production model source')
    benchmark_path = validation['benchmark']
    benchmark_hash = validation['benchmark_sha256']
    if (sha(benchmark_path) != benchmark_hash
            or launch['preserved_files'].get(benchmark_path) != benchmark_hash):
        raise ValueError('Pinned attention benchmark changed')
    benchmark = read(benchmark_path)
    if (benchmark.get('passed') is not True
            or benchmark.get('numerical_equivalence_passed') is not True
            or set(benchmark.get('full_update', {})) != {'reference', 'candidate'}):
        raise ValueError('Attention benchmark lacks both complete validated updates')
    for category in ('implementations', 'cpu_implementations', 'full_update'):
        if set(benchmark.get(category, {})) != {'reference', 'candidate'}:
            raise ValueError('Missing reference/candidate attention validation: ' + category)
        for variant, result in benchmark[category].items():
            if (result.get('passed') is not True or result.get('new_games') != 0
                    or result.get('production_updates') != 0
                    or result.get('artifact_hashes_before_and_after', {}).get(model_path) != model_hash):
                raise ValueError('Attention validation used different model code: ' + category + '/' + variant)
    reference, candidate = (benchmark['full_update'][name] for name in ('reference', 'candidate'))
    if (reference['initial_state'] != candidate['initial_state']
            or reference['artifact_hashes_before_and_after'] != candidate['artifact_hashes_before_and_after']
            or reference.get('input_games') != 800 or candidate.get('input_games') != 800):
        raise ValueError('Full-update benchmark inputs or starting optimizer/RNG state differed')
    guard = Path(validation['guard']) / 'guard-status.json'
    if (launch['preserved_files'].get(str(guard)) != sha(guard)
            or read(guard).get('guard_exit_code') != 0 or validation.get('guard_exit_code') != 0):
        raise ValueError('Attention validation guard did not exit normally')
    return validation


def verify_attention_redo(launch):
    """Validate the explicit new attempt without rewriting historical provenance."""
    if launch.get('inference_recovery') is not None:
        from ipc_recovery import context
        # Both completed arms keep the source that actually trained them.
        _, launch = context(launch)
    spec = launch.get('attention_redo')
    if spec is None:
        return None
    path = spec['record']
    if (sha(path) != spec['sha256']
            or launch['preserved_files'].get(path) != spec['sha256']):
        raise ValueError('Attention redo amendment is not pinned or changed')
    record = read(path)
    if (record.get('schema') != 1 or record.get('kind') != 'batched-attention-full-redo-v1'
            or record.get('user_authorized_full_redo') is not True):
        raise ValueError('Missing explicit attention full-redo authorization')
    previous_path = record['previous_launch']
    if (sha(previous_path) != record['previous_launch_sha256']
            or launch['preserved_files'].get(previous_path) != record['previous_launch_sha256']):
        raise ValueError('Original attention launch changed')
    previous = read(previous_path)
    original = Path(record['original_output'])
    current = Path(record['new_output'])
    if (original == current or str(original) != previous['arms']['attention']['output']
            or str(current) != launch['arms']['attention']['output']
            or launch['arms']['control']['output'] != previous['arms']['control']['output']):
        raise ValueError('Redo must use a new attention output and the completed control')
    if (arm_source_project(launch, 'control') != arm_source_project(previous, 'control')
            or arm_source_project(launch, 'attention') != Path(launch['project'])
            or launch['project'] == previous['project']):
        raise ValueError('Redo source provenance does not separate old and new training')
    for name in ('control', 'attention'):
        if launch['arms'][name]['config'] != previous['arms'][name]['config']:
            raise ValueError('Redo changed the training protocol: ' + name)
        if (launch['arms'][name]['initial_checkpoint_hashes']
                != previous['arms'][name]['initial_checkpoint_hashes']):
            raise ValueError('Redo changed original checkpoint zero: ' + name)
    if record['initial_checkpoint_hashes'] != previous['arms']['attention']['initial_checkpoint_hashes']:
        raise ValueError('Redo amendment names a different checkpoint zero')
    for relative, digest in previous['source_hashes'].items():
        old_source = str(Path(previous['project']) / relative)
        if launch['preserved_files'].get(old_source) != digest:
            raise ValueError('Historical source is not preserved: ' + old_source)
    pinned = record.get('preserved_files', {})
    original_files = {str(p) for p in original.rglob('*') if p.is_file()}
    if not original_files or original_files != {p for p in pinned if Path(p).is_relative_to(original)}:
        raise ValueError('Original attention attempt file inventory changed or is incomplete')
    for filename, digest in pinned.items():
        if launch['preserved_files'].get(filename) != digest or sha(filename) != digest:
            raise ValueError('Original attempt preservation changed: ' + filename)
    validation = record['validation']
    verify_attention_validation(launch, validation)
    original_report = read(original / 'report.json')
    return dict(record=path, record_sha256=spec['sha256'],
        previous_launch=previous_path, previous_launch_sha256=record['previous_launch_sha256'],
        original_output=str(original), new_output=str(current),
        original_attempt_preserved=True,
        superseded_committed_games=original_report['completed_games'],
        original_checkpoint_zero_reused_exactly=True,
        old_attempt_games_included_in_redo=0, validation=validation)


def verify_static(launch):
    files = dict(launch['preserved_files'])
    files.update({str(Path(launch['project']) / name): digest
                  for name, digest in launch['source_hashes'].items()})
    files.update(launch['engine_files'])
    for path, digest in files.items():
        if sha(path) != digest:
            raise ValueError('Preserved artifact changed: ' + path)
    verify_attention_redo(launch)
    if launch.get('inference_recovery') is not None:
        from ipc_recovery import verify_artifacts
        verify_artifacts(launch)
    return len(files)


def finite_checkpoint(folder, architecture=None):
    import h5py
    import numpy as np
    for name in ('optimizer.npz', 'critic-optimizer.npz'):
        with np.load(folder / name, allow_pickle=False) as arrays:
            if not arrays.files or any(not np.isfinite(arrays[k]).all() for k in arrays.files):
                raise ValueError('Invalid optimizer arrays: ' + str(folder / name))
    count = 0
    with zipfile.ZipFile(folder / 'policy.keras') as archive:
        if architecture is not None:
            expected = {'compact-identity-standard-v2': 'CompactIdentityActorCritic',
                        'compact-attention-standard-v1': 'CompactAttentionActorCritic'}
            model_config = json.loads(archive.read('config.json'))
            if model_config.get('class_name') != expected.get(architecture):
                raise ValueError('Saved model architecture differs: ' + str(folder))
        with h5py.File(io.BytesIO(archive.read('model.weights.h5')), 'r') as model:
            def check(name, item):
                nonlocal count
                if isinstance(item, h5py.Dataset) and np.issubdtype(item.dtype, np.number):
                    count += 1
                    if not np.isfinite(item[()]).all():
                        raise ValueError('Nonfinite model array: ' + name)
            model.visititems(check)
    state = read(folder / 'state.json')
    if not count or 'trainer_rng_state' not in state:
        raise ValueError('Missing model or trainer RNG')
    return count


def validate_arm_config(config, name):
    if (not config['skip_evaluations'] or config['rounds'] != 50
            or config['opponent_recipe'] != 'diverse'
            or config['advantage_estimator'] != 'monte-carlo'
            or config.get('gae_lambda') != .95 or config.get('advantage_gamma') != 1.
            or config.get('critic_target') != 'terminal_outcome'
            or config.get('continuation_profile') != 'attention-ab-v1'
            or config.get('architecture') != ('compact-attention-standard-v1' if name == 'attention' else 'compact-identity-standard-v2')
            or config.get('attention_arm') != name
            or config.get('attention_width') != 32 or config.get('attention_heads') != 2
            or config.get('attention_seed') != 562611040
            or config.get('initialization') != ('expand_identity_preserve_adam_rng' if name == 'attention' else 'continue_full_identity_checkpoint')
            or config.get('seed') != 552611040000):
        raise ValueError('Changed architecture or training protocol: ' + name)


def validate_matched_configs(launch):
    if set(launch['arms']) != {'control', 'attention'}:
        raise ValueError('Exactly control and attention arms are required')
    configs = []
    for name in ('control', 'attention'):
        config = dict(launch['arms'][name]['config'])
        validate_arm_config(config, name)
        for key in ('architecture', 'initialization', 'attention_arm'):
            config.pop(key)
        configs.append(config)
    if configs[0] != configs[1]:
        raise ValueError('Arms differ in another training setting')


def opponent_conversion_record(config, version, proof, digest):
    external = config['fork']['external_opponents'][str(version)]
    checkpoint = Path(external['path']) / 'policy.keras'
    if sha(checkpoint) != external['hashes']['policy.keras']:
        raise ValueError('Original frozen identity opponent changed')
    return dict(checkpoint=str(checkpoint), checkpoint_sha256=external['hashes']['policy.keras'],
        attention={key: config[key] for key in ('attention_width', 'attention_heads', 'attention_seed')},
        transfer=proof, derived_weights_sha256=digest)


def audit_opponent_conversions(root, config):
    """Recompute the zero-output conversion of each immutable identity opponent."""
    from patchwork_automaton.neural.devices import device_scope
    from patchwork_automaton.neural.standard_policy import StandardPolicy
    from patchwork_automaton.neural.inference_processes import weights_digest
    from patchwork_automaton.rl.hartford_attention import compatible_opponent
    expected_versions = {'1025', '1050', '1075'}
    directory = Path(root) / 'attention-opponents'
    paths = {path.stem: path for path in directory.glob('*.json')}
    if set(paths) != expected_versions or set(config['fork']['external_opponents']) != expected_versions:
        raise ValueError('Incomplete or unexpected attention opponent conversion records')
    records, files = {}, {}
    for version in sorted(expected_versions):
        external = config['fork']['external_opponents'][version]
        with device_scope('cpu'):
            source = StandardPolicy.load(Path(external['path']) / 'policy.keras').model
            proof = {}
            converted = compatible_opponent(source, config, evidence=proof)
            expected = opponent_conversion_record(config, version, proof, weights_digest(converted.get_weights()))
        if read(paths[version]) != expected:
            raise ValueError('Attention opponent conversion differs: ' + version)
        files[str(paths[version])] = sha(paths[version])
        records[version] = expected
    return dict(files=files, records=records, original_identity_functions_preserved=True)


def audit_arm(launch, name):
    from examples.train_hartford_ppo import planned_training, checkpoint_hashes, source_manifest
    from patchwork_automaton.rl.standard_ppo import validate_collection
    root = Path(launch['arms'][name]['output'])
    report = read(root / 'report.json')
    config = report['config']
    validate_arm_config(config, name)
    if (report['status'] != 'complete' or report['completed_games'] != 50000
            or len(report['rounds']) != 50 or report['evaluations'] or report.get('evaluation_games') != 0):
        raise ValueError('Incomplete training arm: ' + name)
    manifest = read(root / 'manifest.json')
    if config != launch['arms'][name]['config'] or manifest['config'] != config:
        raise ValueError('Arm manifest configuration differs')
    if (manifest['pins']['source'] != source_manifest(arm_source_project(launch, name))
            or manifest['pins']['readiness']['engine'] != launch['engine']):
        raise ValueError('Arm source or engine admission changed')
    if ([r['round'] for r in report['rounds']] != list(range(1,51))
            or read(root/'checkpoints/latest.json') != {'checkpoint':'round-0050'}):
        raise ValueError('Round order or latest checkpoint differs')
    if checkpoint_hashes(root/'checkpoints/round-0000') != launch['arms'][name]['initial_checkpoint_hashes']:
        raise ValueError('Initial branch checkpoint changed')
    if set(report['checkpoints']) != {str(n) for n in range(51)}:
        raise ValueError('Missing committed checkpoint')
    parent_state = read(config['fork']['parent_checkpoint'] + '/state.json')
    initial = read(root / 'checkpoints/round-0000/state.json')
    if initial['lineage_checkpoint'] != 150 or report.get('lineage_checkpoint') != 200 or report.get('total_exposure_games') != 400000:
        raise ValueError('Wrong training lineage or exposure')
    for key in ('optimizer_steps', 'critic_optimizer_steps', 'trainer_rng_state'):
        if initial[key] != parent_state[key]:
            raise ValueError('Fork reset training state: ' + key)
    from patchwork_automaton.rl.hartford_attention import audit_transfer
    transfer = audit_transfer(root / 'checkpoints/round-0000', config)
    if transfer != launch['arms'][name]['initial_transfer_audit']:
        raise ValueError('Initial transfer differs from its admission evidence')
    if name == 'attention':
        opponent_conversions = audit_opponent_conversions(root, config)
    else:
        if list((root / 'attention-opponents').glob('*.json')):
            raise ValueError('Control must not convert its identity opponents')
        opponent_conversions = {'files': {}, 'records': {}}
    seeds, partitions, outcomes = set(), Counter(), Counter()
    for number in range(51):
        folder = root / 'checkpoints' / f'round-{number:04d}'
        if checkpoint_hashes(folder) != report['checkpoints'][str(number)]:
            raise ValueError('Changed checkpoint: ' + str(folder))
        state = read(folder / 'state.json')
        if state['round'] != number or state['config'] != config:
            raise ValueError('Checkpoint metadata differs')
        finite_checkpoint(folder, config['architecture'])
        if not number:
            continue
        result = report['rounds'][number - 1]
        update=result['update']
        if (update.get('advantage_estimator')!=config['advantage_estimator']
                or update.get('advantage_gamma')!=1. or update.get('critic_target')!='terminal_outcome'
                or update.get('gae_lambda') is not None):
            raise ValueError('Round used a different credit-assignment recipe')
        if result != state['round_result'] or sha(result['games_file']) != result['games_sha256']:
            raise ValueError('Round summary changed')
        rows = read(result['games_file'])
        planned = planned_training(config, number)
        for game in planned:
            if game['opponent_kind'] == 'frozen_neural':
                version = game['opponent_version']
                external = config['fork']['external_opponents'].get(str(version))
                game['opponent_checkpoint_sha256'] = (external['hashes']['policy.keras'] if external
                    else report['checkpoints'][str(version)]['policy.keras'])
        validate_collection(rows, planned, number - 1)
        if len(rows) != 1000 or Counter(r['partition'] for r in rows) != {'training': 800, 'validation': 200}:
            raise ValueError('Wrong round size or partition')
        for row in rows:
            if row['seed'] in seeds:
                raise ValueError('Replayed collection seed')
            seeds.add(row['seed']); partitions[row['partition']] += 1
            outcomes['draw' if row['draw'] else 'win' if row['learner_won'] else 'loss'] += 1
    if len(seeds) != 50000 or list((root / 'evaluation').rglob('game-*.json')):
        raise ValueError('Wrong collection/evaluation count')
    failures = list((root / 'rollouts').glob('round-*/failures/*.json'))
    if failures:
        raise ValueError('Unresolved failure artifacts: ' + str(failures))
    return dict(passed=True, output=str(root), source_project=str(arm_source_project(launch, name)),
                games=len(seeds), partitions=dict(partitions), outcomes=dict(outcomes),
                checkpoints=51, final_policy_sha256=report['checkpoints']['50']['policy.keras'],
                seed_min=min(seeds), seed_max=max(seeds), evaluation_games=0,
                initial_optimizer_steps=initial['optimizer_steps'],
                initial_critic_optimizer_steps=initial['critic_optimizer_steps'],
                initial_transfer=transfer, opponent_conversions=opponent_conversions)


def main():
    parser = argparse.ArgumentParser(); parser.add_argument('--launch', type=Path, required=True)
    parser.add_argument('--arm', choices=('control', 'attention')); args = parser.parse_args()
    launch = read(args.launch)
    checked = verify_static(launch)
    arms = {name: audit_arm(launch, name) for name in ([args.arm] if args.arm else ['control', 'attention'])}
    if len(arms) == 2:
        validate_matched_configs(launch)
        for key in ('seed_min', 'seed_max', 'initial_optimizer_steps', 'initial_critic_optimizer_steps'):
            if arms['control'][key] != arms['attention'][key]:
                raise ValueError('Unmatched arm initialization or schedule: ' + key)
    verify_static(launch)
    result = dict(passed=True, observed_at=datetime.now(timezone.utc).isoformat(),
                  preserved_files_checked=checked, arms=arms, games=sum(a['games'] for a in arms.values()))
    redo = verify_attention_redo(launch)
    if redo is not None:
        result['attention_redo'] = redo
    print(json.dumps(result, indent=2))


if __name__ == '__main__':
    main()
