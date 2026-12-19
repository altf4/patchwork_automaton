"""Pin the authorized panel replacement to the original experiment and artifacts."""
from datetime import datetime
import json
from pathlib import Path

from audit_training import read, sha


KIND = 'inference-ipc-panel-replacement-v1'
COMPLETED = 'head-to-head'
REPLACED = 'control-vs-parent'
PENDING = 'attention-vs-parent'
PATCH_COMMIT = 'd5fe52faf096ce659cfe4701a87f4613dcad939a'
MERGE_COMMIT = 'd9277a1371b945bc3faa5abe1380ac75cf1f5fd0'
CHANGED_LAUNCH_KEYS = {
    'status', 'project', 'remote', 'environment', 'guard', 'control',
    'evaluations', 'evaluation', 'remote_launch', 'session', 'launcher',
    'supervisor_argv', 'command_argv', 'orchestration_script', 'suite_progress',
    'source_hashes', 'source_overlay_sha256', 'source_amendments',
    'preserved_files', 'inference_recovery',
}


def pinned(launch, path, digest):
    if launch['preserved_files'].get(str(path)) != digest or sha(path) != digest:
        raise ValueError('Recovery evidence changed: ' + str(path))


def context(launch):
    """Validate the new launch against the byte-pinned original configuration."""
    spec = launch.get('inference_recovery')
    if spec is None:
        return None
    pinned(launch, spec['record'], spec['sha256'])
    record = read(spec['record'])
    if (record.get('kind') != KIND or record.get('schema') != 1
            or record.get('user_authorized_panel_replacement') is not True
            or record.get('patch_commit') != PATCH_COMMIT
            or record.get('merge_commit') != MERGE_COMMIT):
        raise ValueError('Missing authorized, validated inference recovery')
    pinned(launch, record['previous_launch'], record['previous_launch_sha256'])
    old = read(record['previous_launch'])
    if (old.get('inference_recovery') is not None
            or old['remote_launch'] != record['previous_launch']
            or {k: v for k, v in old.items() if k not in CHANGED_LAUNCH_KEYS}
            != {k: v for k, v in launch.items() if k not in CHANGED_LAUNCH_KEYS}):
        raise ValueError('Inference recovery changed the experiment protocol')
    if (launch['project'] != record['project'] or launch['guard'] != record['guard']
            or launch['control'] != record['control']
            or launch['remote_launch'] == old['remote_launch']
            or any(launch[k] == old[k] for k in ('project', 'guard', 'control'))):
        raise ValueError('Recovery needs separate source, launch and guard paths')
    control = Path(launch['control'])
    expected_guard = list(old['supervisor_argv'])
    for flag, value in (('--root', launch['guard']), ('--command', control / 'command.json'),
                        ('--cwd', launch['project'])):
        expected_guard[expected_guard.index(flag) + 1] = str(value)
    expected_runner = str(Path(launch['project']) / 'scripts/hartford-attention/ipc_recovery_suite.py')
    if (launch['supervisor_argv'] != expected_guard or launch['orchestration_script'] != expected_runner
            or launch['command_argv'] != [old['remote']['venv_python'], '-u', expected_runner,
                                          '--launch', launch['remote_launch']]):
        raise ValueError('Recovery changed the guard or evaluation-only command')
    if (set(launch['evaluations']) != {COMPLETED, REPLACED, PENDING}
            or launch['evaluation'] != launch['evaluations'][COMPLETED]):
        raise ValueError('Recovery must account for exactly the original three panels')
    old_outputs = {v['output'] for v in old['evaluations'].values()}
    for name, panel in launch['evaluations'].items():
        prior = old['evaluations'][name]
        mutable = {'output', 'script', 'guard'}
        if ({k: v for k, v in panel.items() if k not in mutable}
                != {k: v for k, v in prior.items() if k not in mutable}):
            raise ValueError('Recovery changed an endpoint schedule: ' + name)
        if ((name == COMPLETED and panel['output'] != prior['output'])
                or (name != COMPLETED and panel['output'] in old_outputs)
                or panel['guard'] != launch['guard']
                or panel['script'] != str(Path(launch['project']) / 'scripts/hartford-attention/evaluate.py')):
            raise ValueError('Recovery must retain completed work and isolate new panels: ' + name)
    if len({v['output'] for v in launch['evaluations'].values()}) != 3:
        raise ValueError('Evaluation output paths overlap')
    before, after = old['source_hashes'], launch['source_hashes']
    delta = {name: digest for name, digest in after.items() if before.get(name) != digest}
    if (not before.keys() <= after.keys() or delta != record['source_delta']
            or any(launch['preserved_files'].get(k) != h for k, h in old['preserved_files'].items())
            or any(launch['preserved_files'].get(str(Path(old['project']) / k)) != h
                   for k, h in before.items())):
        raise ValueError('Recovery lost a prior source or preservation pin')
    expected_env = dict(old['environment'], PYTHONPATH=old['environment']['PYTHONPATH'].replace(
        old['project'], launch['project']))
    if (launch['environment'] != expected_env
            or launch['remote'] != dict(old['remote'], working_directory=launch['project'],
                                        environment_overrides=expected_env)):
        raise ValueError('Recovery changed the execution environment')
    return record, old


def verify_artifacts(launch):
    """Read-only preservation check of the incident, archive, and re-audit."""
    recovery = context(launch)
    if recovery is None:
        return None
    record, old = recovery
    for path, digest in record['evidence_files'].items():
        pinned(launch, path, digest)
    incident = read(record['preservation'])
    files = incident['original_files']
    for path, digest in files.items():
        if sha(path) != digest:
            raise ValueError('Original interrupted experiment artifact changed: ' + path)
    if files.get(old['remote_launch']) != record['previous_launch_sha256']:
        raise ValueError('Original launch lost its investigation pin')
    archive = Path(record['preservation']).parent
    archive_count = 0
    for name, output in (('original-control-vs-parent', old['evaluations'][REPLACED]['output']),
                         ('original-guard', old['guard'])):
        original = Path(output)
        expected = {str(Path(p).relative_to(original)): h for p, h in files.items()
                    if Path(p).is_relative_to(original)}
        root = archive / name
        copies = {str(p.relative_to(root)): p for p in root.rglob('*') if p.is_file()}
        if not expected or copies.keys() != expected.keys():
            raise ValueError('Incident archive inventory changed: ' + str(root))
        for relative, path in copies.items():
            if sha(path) != expected[relative]:
                raise ValueError('Incident archive copy changed: ' + str(path))
        archive_count += len(copies)
    disposition = read(record['disposition'])
    guard = read(Path(old['guard']) / 'guard-status.json')
    summary = read(Path(old['evaluations'][COMPLETED]['output']) / 'summary.json')
    samples = [json.loads(line) for line in
               (Path(old['guard']) / 'host-memory-samples.jsonl').read_text().splitlines()]
    if (disposition.get('stop_is_intentional') is not True
            or guard.get('status') != 'stopped' or guard.get('guard_exit_code') != 143
            or guard['limits']['min_available_mib'] != 1536
            or guard['limits']['memory_grace_seconds'] != 5
            or not samples or max(s['low_memory_seconds'] for s in samples) >= 5
            or summary.get('status') != 'complete' or summary.get('games') != 10000
            or datetime.fromisoformat(summary['completed_at']) >= datetime.fromisoformat(guard['finished_at'])):
        raise ValueError('Original completed head-to-head or intentional guard stop did not verify')
    original_audit = read(launch['training_audit'])
    reaudit = read(record['training_reaudit'])
    if (reaudit.get('passed') is not True or reaudit.get('games') != 100000
            or any(reaudit.get(k) != original_audit.get(k) for k in ('passed', 'games', 'arms', 'attention_redo'))):
        raise ValueError('Read-only training re-audit differs from the original completed arms')
    validation = read(record['validation'])
    if (validation.get('passed') is not True or validation.get('test_count') != 41
            or validation.get('new_games') != 0 or validation.get('production_updates') != 0
            or validation['source_delta'] != record['source_delta']):
        raise ValueError('Focused regression did not validate this frozen source')
    return dict(original_files_checked=len(files), archive_copies_checked=archive_count,
                previous_guard_exit_code=143, completed_head_to_head_games=10000)
