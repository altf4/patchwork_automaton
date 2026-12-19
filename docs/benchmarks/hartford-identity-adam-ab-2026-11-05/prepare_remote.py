"""Prepare the frozen Raytracer suite and exact-state fork from a JSON payload."""
import base64
import fcntl
import hashlib
import json
import os
from pathlib import Path
import shlex
import shutil
import subprocess
import sys


def read(path):
    return json.loads(Path(path).read_text())


def sha(path):
    with Path(path).open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def write(path, data):
    with Path(path).open('x') as stream:
        json.dump(data, stream, indent=2, sort_keys=True, allow_nan=False)
        stream.write('\n')


def verify(files):
    for path, digest in files.items():
        if sha(path) != digest:
            raise ValueError(f'Preserved artifact changed: {path}')


def preserve_previous(previous, destination):
    """Pin every committed prior arm and endpoint file under shared run locks."""
    from contextlib import ExitStack
    files = dict(previous['preserved_files'])
    files.update(previous['engine_files'])
    files.update({str(Path(previous['project']) / name): digest
                  for name, digest in previous['source_hashes'].items()})
    roots = [Path(arm['output']) for arm in previous['arms'].values()]
    roots += [Path(panel['output']) for panel in previous['evaluations'].values()]
    with ExitStack() as stack:
        for root in roots:
            lock = stack.enter_context((root / 'run.lock').open('r'))
            fcntl.flock(lock, fcntl.LOCK_SH | fcntl.LOCK_NB)
        verify(files)
        for path in Path(previous['output']).rglob('*'):
            if path.is_file() and not path.name.endswith('.lock'):
                files[str(path)] = sha(path)
        for key in ('remote_launch', 'training_audit'):
            files[previous[key]] = sha(previous[key])
        for path in Path(previous['guard']).rglob('*'):
            if path.is_file():
                files[str(path)] = sha(path)
    write(destination, dict(files=files, previous_output=previous['output'], count=len(files)))
    destination.chmod(0o444)
    return dict(path=str(destination), sha256=sha(destination), files=len(files))


def preflight_evidence(directory):
    root = Path(directory)
    paths = [root / 'guard-status.json', root / 'worker/result.json', root / 'worker/input-hashes.json',
             root.parent / 'probe.py', root.parent / 'guard-v2.py', root / 'resources.jsonl']
    guard, result, inputs = (read(path) for path in paths[:3])
    update = result['update']
    if (guard['status'] != 'exited' or guard['exit_code'] != 0 or guard['swap_growth'] != 0
            or result['status'] != 'passed' or result['collection_equivalent_games'] != 5000
            or result['new_games'] or result['production_updates'] or result['production_artifact_writes']
            or not result['full_update_completed'] or not result['inputs_unchanged']
            or len(update['guard_proposals']) != 2 or not all(step['accepted'] for step in update['guard_proposals'])
            or update['critic_steps'] != 785 or update['value_max_steps'] != 785
            or update['pipeline']['input_bytes'] > 1024**3):
        raise ValueError('Full guarded 5K update preflight did not pass')
    verify(inputs)
    return dict(passed=True, files={str(path): sha(path) for path in paths}, update=update,
                elapsed_seconds=guard['elapsed_seconds'], peak_rss_bytes=guard['max_probe_rss'],
                min_available_bytes=guard['min_available'], peak_gpu_mib=guard['max_gpu_used_mib'],
                preserved_inputs_verified=len(inputs))


def main():
    spec = json.load(sys.stdin)
    previous = spec['previous']
    base = Path(spec['base'])
    project = base / 'project-v1'
    if base.exists():
        raise FileExistsError(f'Inspect the existing preparation at {base}')
    if shutil.disk_usage(base.parent).free < 32 * 1024**3:
        raise RuntimeError('Disk admission requires 32 GiB free')
    for path in Path('/proc').glob('[0-9]*/cmdline'):
        try:
            args = path.read_bytes().decode(errors='replace').split(chr(0))
        except OSError:
            continue
        if any(arg == 'examples.train_hartford_ppo' or arg.endswith(('/evaluate.py', '/extension.py',
               '/run_suite.py', '/redo_suite.py', '/ipc_recovery_suite.py', '/probe.py', '/acceptance.py'))
               for arg in args[1:]):
            raise RuntimeError(f'Experiment or probe already active: {path.parent.name}')
    guard = read(Path(previous['guard']) / 'guard-status.json')
    if guard['guard_exit_code'] != 0 or guard['child_exit_code'] != 0:
        raise ValueError('Previous experiment did not complete normally')
    preflight = preflight_evidence(spec['preflight'])
    preserved = dict(preflight['files'])
    preserved[str(Path(previous['guard']) / 'guard-status.json')] = sha(Path(previous['guard']) / 'guard-status.json')
    prior_audit = read(previous['training_audit'])
    original = Path(previous['control_output'])
    final = original / 'checkpoints/round-0050'
    report = read(original / 'report.json')
    if (sha(original / 'report.json') != spec['parent_report_sha256']
            or not prior_audit['passed'] or not prior_audit['arms']['control']['passed']
            or prior_audit['arms']['control']['final_policy_sha256'] != spec['parent_policy_sha256']
            or report['status'] != 'complete' or report['completed_games'] != 50000
            or report['total_exposure_games'] != 400000 or report['lineage_checkpoint'] != 200):
        raise ValueError('The selected original compact control is not the audited 400K-exposure checkpoint')
    preserved[previous['training_audit']] = sha(previous['training_audit'])
    for number, hashes in report['checkpoints'].items():
        for name, digest in hashes.items():
            preserved[str(original / 'checkpoints' / f'round-{int(number):04d}' / name)] = digest
    for row in report['rounds']:
        preserved[row['games_file']] = row['games_sha256']
    for name in ('report.json', 'manifest.json', 'progress.json', 'checkpoints/latest.json', 'fork-provenance.json'):
        path = original / name
        preserved[str(path)] = sha(path)
    source_project = Path(previous['control_project'])
    for name, digest in read(original / 'manifest.json')['pins']['source'].items():
        preserved[str(source_project / name)] = digest
    for opponent in report['config']['fork']['external_opponents'].values():
        for name, digest in opponent['hashes'].items():
            preserved[str(Path(opponent['path']) / name)] = digest
    verify({**preserved, **previous['engine_files']})

    base.mkdir()
    previous_preservation = preserve_previous(spec['prior_rollout'], base / 'previous-experiment-preservation.json')
    preserved[previous_preservation['path']] = previous_preservation['sha256']
    source = Path(previous['project'])
    for name, digest in previous['source_hashes'].items():
        relative = Path(name)
        if relative.is_absolute() or '..' in relative.parts or sha(source / relative) != digest:
            raise ValueError(f'Original frozen source changed: {relative}')
        destination = project / relative
        destination.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(source / relative, destination)
    for name, data in spec['overlays'].items():
        relative = Path(name)
        if relative.is_absolute() or '..' in relative.parts:
            raise ValueError('Invalid source overlay path')
        destination = project / relative
        destination.parent.mkdir(parents=True, exist_ok=True)
        destination.write_bytes(base64.b64decode(data, validate=True))
    (project / '.local').mkdir(exist_ok=True)
    (project / '.local/direct-standard').symlink_to(source / '.local/direct-standard', target_is_directory=True)
    source_hashes = {str(path.relative_to(project)): sha(path) for path in project.rglob('*')
                     if path.is_file() and '.local' not in path.relative_to(project).parts}
    for name in source_hashes:
        (project / name).chmod(0o444)

    parent_root = base / 'inputs/parent'
    parent = parent_root / 'checkpoints/round-0050'
    parent.mkdir(parents=True)
    hashes = report['checkpoints']['50']
    for name, digest in hashes.items():
        path = parent / name
        shutil.copyfile(final / name, path)
        preserved[str(path)] = digest
        path.chmod(0o444)
    parent_report = parent_root / 'report.json'
    shutil.copyfile(original / 'report.json', parent_report)
    preserved[str(parent_report)] = spec['parent_report_sha256']
    parent_report.chmod(0o444)
    bundle = hashlib.sha256(json.dumps(hashes, sort_keys=True, separators=(',', ':')).encode()).hexdigest()
    env = dict(previous['environment'], PYTHONPATH=f'{project}/src:{project}/tests:{project}', PYTHONDONTWRITEBYTECODE='1')
    python = previous['remote']['venv_python']
    runenv = dict(os.environ, **env)
    ops = project / 'scripts/hartford-adam-ab'
    arms = {}
    for name, size in (('inherited', 5000), ('fresh', 5000)):
        output = base / name
        command = [python, '-u', '-m', 'examples.train_hartford_ppo', '--architecture', 'compact-identity',
                   '--fork-from', str(parent), '--fork-from-sha256', bundle, '--continuation-profile', 'adam-ab-v1',
                   '--adam-state', name,
                   '--opponent-recipe', 'diverse', '--advantage-estimator', 'monte-carlo', '--rounds', str(50000 // size),
                   '--games-per-round', str(size), '--output', str(output), '--seed', '672611050000',
                   '--eval-seed', '982611050000', '--skip-evaluations', '--workers', '48', '--runners', '2',
                   '--inference-processes', '2', '--opponent-inference-processes', '2', '--compact-input-mib', '1024',
                   '--game-timeout', '20', '--update-timeout', '1800']
        prepared = subprocess.run(command + ['--prepare-fork-only'], env=runenv, cwd=project, capture_output=True, text=True)
        (base / f'{name}-prepare-stdout.log').write_text(prepared.stdout)
        (base / f'{name}-prepare-stderr.log').write_text(prepared.stderr)
        if prepared.returncode:
            raise RuntimeError(prepared.stderr)
        manifest = read(output / 'manifest.json')
        if manifest['pins']['readiness']['engine'] != previous['engine']:
            raise ValueError('Preparation selected a different engine')
        arms[name] = dict(output=str(output), command=command + ['--resume'], config=manifest['config'],
                          initial_checkpoint_hashes=read(output / 'report.json')['checkpoints']['0'])
        for filename in ('manifest.json', 'adam-state-transfer.json', 'fork-provenance.json'):
            preserved[str(output / filename)] = sha(output / filename)

    guard_path = base / 'run-guard-v1'
    control = base / 'run-launch-v1'
    control.mkdir()
    remote_launch = base / 'launch.json'
    command = [python, '-u', str(ops / 'run_suite.py'), '--launch', str(remote_launch)]
    write(control / 'command.json', command)
    supervised = [python, '-u', str(project / 'scripts/guard-hartford-run.py'), '--root', str(guard_path),
                  '--command', str(control / 'command.json'), '--cwd', str(project), '--min-available-mib', '1536',
                  '--memory-grace-seconds', '5', '--keep-windows-awake', '--powershell',
                  '/mnt/c/Windows/System32/WindowsPowerShell/v1.0/powershell.exe']
    shell = ['#!/bin/bash', 'set -euo pipefail', 'source ' + shlex.quote(previous['remote']['environment_source'])]
    shell += ['export ' + key + '=' + shlex.quote(value) for key, value in env.items()]
    shell += ['cd ' + shlex.quote(str(project)), 'exec ' + shlex.join(supervised)]
    launcher = control / 'launch.sh'
    launcher.write_text('\n'.join(shell) + '\n')
    subprocess.run(['/bin/bash', '-n', str(launcher)], check=True)
    preserved[str(launcher)] = sha(launcher)
    preserved[str(control / 'command.json')] = sha(control / 'command.json')
    evaluations = {name: dict(settings, **spec['endpoint_limits'], output=str(base / name), guard=str(guard_path),
                              script=str(ops / 'evaluate.py')) for name, settings in spec['comparisons'].items()}
    launch = dict(status='prepared', remote=dict(previous['remote'], working_directory=str(project), environment_overrides=env),
                  output=str(base), project=str(project), remote_launch=str(remote_launch), environment=env,
                  engine=previous['engine'], engine_files=previous['engine_files'], source_hashes=source_hashes,
                  source_origin=previous['project'], preserved_files=preserved, preflight=preflight, arms=arms,
                  parent_policy_sha256=spec['parent_policy_sha256'], parent_bundle_sha256=bundle,
                  guard=str(guard_path), control=str(control), training_audit=str(base / 'training-audit.json'),
                  session='hartford-identity-adam-ab', launcher=str(launcher), supervisor_argv=supervised,
                  command_argv=command, collection_games=100000, training_games=80000, holdout_games=20000,
                  final_evaluation_games=50000, evaluations=evaluations)
    launch['prior_experiment_preservation'] = previous_preservation
    launch['prior_rollout_output'] = spec['prior_rollout']['output']
    validate = '''import json, sys
from audit_training import audit_schedules, static_files, validate_initial, verify_files
from evaluate import COMPARISONS, protocol, schedule
from patchwork_automaton.baselines.standard_decks import HARTFORD_DECKS
launch = json.load(sys.stdin)
verify_files(static_files(launch))
proof = audit_schedules(launch)
for name in launch['arms']:
    validate_initial(launch, name)
seen_ids, seen_seeds = set(), set(range(proof['seed_min'], proof['seed_max'] + 1))
for name in COMPARISONS:
    rows = schedule(protocol(launch, name), HARTFORD_DECKS, launch['parent_policy_sha256'])
    ids, seeds = {row['index'] for row in rows}, {row['seed'] for row in rows}
    if seen_ids & ids or seen_seeds & seeds or len(ids) != len(rows) or len(seeds) != len(rows):
        raise ValueError('Endpoint identities or seeds overlap')
    seen_ids.update(ids)
    seen_seeds.update(seeds)
if seen_ids != set(range(50000)):
    raise ValueError('Wrong endpoint count')
print(json.dumps(proof))
'''
    validated = subprocess.run([python, '-c', validate], input=json.dumps(launch), text=True, cwd=ops,
                               env=runenv, capture_output=True)
    if validated.returncode:
        raise RuntimeError(validated.stderr)
    launch['schedule_audit'] = json.loads(validated.stdout)

    acceptance_input = base / 'pre-acceptance-launch.json'
    write(acceptance_input, launch)
    acceptance_input.chmod(0o444)
    acceptance_root = base / 'acceptance-v1'
    acceptance_guard = base / 'acceptance-guard-v1'
    acceptance_control = base / 'acceptance-launch-v1'
    acceptance_control.mkdir()
    acceptance_command = [python, '-u', str(ops / 'acceptance.py'), '--launch', str(acceptance_input),
                          '--output', str(acceptance_root)]
    write(acceptance_control / 'command.json', acceptance_command)
    acceptance_supervisor = [python, '-u', str(project / 'scripts/guard-hartford-run.py'),
                            '--root', str(acceptance_guard), '--command', str(acceptance_control / 'command.json'),
                            '--cwd', str(project), '--min-available-mib', '1536', '--memory-grace-seconds', '5',
                            '--keep-windows-awake', '--powershell',
                            '/mnt/c/Windows/System32/WindowsPowerShell/v1.0/powershell.exe']
    with (acceptance_control / 'supervisor.log').open('x') as stream:
        accepted = subprocess.Popen(acceptance_supervisor, cwd=project, env=runenv, stdout=stream,
                                    stderr=subprocess.STDOUT)
        try:
            accepted.wait(timeout=600)
        except subprocess.TimeoutExpired:
            # SIGTERM allows the supervisor to clean up its separately owned
            # child group and Windows wakefulness helper. Never SIGKILL it.
            accepted.terminate()
            try:
                accepted.wait(timeout=55)
            except subprocess.TimeoutExpired as error:
                raise RuntimeError(f'Acceptance supervisor cleanup requires inspection: {acceptance_guard}') from error
            raise RuntimeError(f'Acceptance exceeded 600 seconds; guard cleanup preserved at {acceptance_guard}')
    guard_result = read(acceptance_guard / 'guard-status.json')
    if (accepted.returncode or guard_result['guard_exit_code'] != 0 or guard_result['child_exit_code'] != 0
            or not read(acceptance_root / 'result.json')['passed']):
        raise RuntimeError(f'Adam acceptance failed. Preserve and inspect {acceptance_guard} before proceeding')
    acceptance_files = {str(path): sha(path) for root in (acceptance_root, acceptance_guard, acceptance_control)
                        for path in root.rglob('*') if path.is_file()}
    acceptance_files[str(acceptance_input)] = sha(acceptance_input)
    launch['acceptance'] = dict(passed=True, result=str(acceptance_root / 'result.json'),
                               guard_status=str(acceptance_guard / 'guard-status.json'), files=acceptance_files,
                               new_games=0, production_updates=0)
    launch['preserved_files'].update(acceptance_files)
    verify(launch['preserved_files'])
    write(remote_launch, launch)
    remote_launch.chmod(0o444)
    print(json.dumps(launch), flush=True)


if __name__ == '__main__':
    main()
