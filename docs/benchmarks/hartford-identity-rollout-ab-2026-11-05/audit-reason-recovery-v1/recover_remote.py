"""Preserve the audit failure and resume from the audited control checkpoint."""
from contextlib import ExitStack, contextmanager
from datetime import datetime, timezone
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


def publish(path, value):
    with Path(path).open('x') as stream:
        json.dump(value, stream, sort_keys=True, indent=2, allow_nan=False)
        stream.write('\n')


def pins_under(root):
    return {str(path): sha(path) for path in sorted(root.rglob('*')) if path.is_file()}


def verify(pins):
    for path, digest in pins.items():
        if sha(path) != digest:
            raise ValueError(f'Preserved artifact changed: {path}')


def require_stopped(launch, old_guard):
    if old_guard['guard_exit_code'] != 1 or old_guard['child_exit_code'] != 1 or old_guard['status'] != 'exited':
        raise ValueError('Original guard did not stop on the verified audit failure')
    try:
        os.killpg(old_guard['process_group'], 0)
    except ProcessLookupError:
        pass
    else:
        raise RuntimeError('The original process group is still present')
    for path in Path('/proc').glob('[0-9]*/cmdline'):
        try:
            args = path.read_bytes().decode(errors='replace').split(chr(0))[1:]
        except OSError:
            continue
        if any(arg == 'examples.train_hartford_ppo' or arg.endswith(('/evaluate.py', '/extension.py',
               '/run_suite.py', '/redo_suite.py', '/ipc_recovery_suite.py', '/probe.py')) for arg in args):
            raise RuntimeError(f'Experiment or probe still active: {path.parent.name}')
    if shutil.disk_usage(launch['output']).free < 32 * 1024**3:
        raise RuntimeError('Disk admission requires 32 GiB free')
    available = next(int(line.split()[1]) for line in Path('/proc/meminfo').read_text().splitlines()
                     if line.startswith('MemAvailable:'))
    if available < 3 * 1024**2:
        raise RuntimeError('Insufficient physical memory at startup')


@contextmanager
def arm_and_suite_locks(launch):
    with ExitStack() as stack:
        paths = [Path(launch['output']) / 'orchestrator.lock']
        paths.extend(Path(arm['output']) / 'run.lock' for arm in launch['arms'].values())
        for path in paths:
            lock = stack.enter_context(path.open('r'))
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        yield


def prepare(spec):
    old = spec['launch']
    base = Path(old['output'])
    old_launch = Path(old['remote_launch'])
    old_guard_path = Path(old['guard']) / 'guard-status.json'
    guard = read(old_guard_path)
    if read(old_launch) != old:
        raise ValueError('Local and remote original launch records differ')
    require_stopped(old, guard)
    evidence = base / 'audit-reason-recovery-v1'
    project = base / 'project-audit-v2'
    ops = project / 'scripts/hartford-rollout-ab'
    new_control = base / 'run-audit-recovery-v1-launch'
    new_guard = base / 'run-audit-recovery-v1-guard'
    with arm_and_suite_locks(old):
        old_project = Path(old['project'])
        original_audit = old_project / 'scripts/hartford-rollout-ab/audit_training.py'
        progress = read(base / 'suite-progress.json')
        control_report = read(Path(old['arms']['control']['output']) / 'report.json')
        large_report = read(Path(old['arms']['large']['output']) / 'report.json')
        if (progress['phase'] != 'control-audit' or control_report['status'] != 'complete'
                or control_report['completed_games'] != 50000 or large_report['status'] != 'prepared'
                or large_report['completed_games'] != 0 or Path(old['training_audit']).exists()
                or any(Path(panel['output']).exists() for panel in old['evaluations'].values())
                or "KeyError: 'adjudication_reason'" not in (old_guard_path.parent / 'runner.log').read_text()[-3500:]):
            raise ValueError('The failed suite does not match the observed audit-only stop')
        evidence.mkdir(exist_ok=False)
        shutil.copyfile(old_launch, evidence / 'launch-before.json')
        shutil.copyfile(base / 'suite-progress.json', evidence / 'suite-progress-before.json')
        shutil.copyfile(original_audit, evidence / 'audit-training-before.py')
        shutil.copytree(old_guard_path.parent, evidence / 'failed-guard')
        shutil.copytree(old['control'], evidence / 'failed-launch')
        control_pins = pins_under(Path(old['arms']['control']['output']))
        large_pins = pins_under(Path(old['arms']['large']['output']))
        publish(evidence / 'control-preservation.json', control_pins)
        publish(evidence / 'large-before.json', large_pins)
        archived = pins_under(evidence)
        archived[str(old_launch)] = sha(old_launch)
        archived.update(pins_under(old_guard_path.parent))

        relative_audit = 'scripts/hartford-rollout-ab/audit_training.py'
        baseline = original_audit.read_text()
        expected = baseline.replace("adjudications[row['adjudication_reason']] += 1", "adjudications[row['reason']] += 1")
        if expected == baseline or spec['audit_source'] != expected:
            raise ValueError('Recovery source must be the single adjudication field correction')
        project.mkdir(exist_ok=False)
        hashes = dict(old['source_hashes'])
        for name, digest in hashes.items():
            source = old_project / name
            if sha(source) != digest:
                raise ValueError(f'Original frozen source changed: {source}')
            target = project / name
            target.parent.mkdir(parents=True, exist_ok=True)
            if name == relative_audit:
                target.write_text(spec['audit_source'])
            else:
                shutil.copyfile(source, target)
            target.chmod(0o444)
        hashes[relative_audit] = sha(project / relative_audit)
        verify({str(project / name): digest for name, digest in hashes.items()})
        (project / '.local').mkdir()
        (project / '.local/direct-standard').symlink_to(old_project / '.local/direct-standard', target_is_directory=True)

        new_control.mkdir(exist_ok=False)
        launcher = new_control / 'launch.sh'
        command_path = new_control / 'command.json'
        new_launch_path = new_control / 'launch.json'
        command = [old['remote']['venv_python'], '-u', str(ops / 'run_suite.py'), '--launch', str(new_launch_path)]
        supervised = list(old['supervisor_argv'])
        supervised[2] = str(project / 'scripts/guard-hartford-run.py')
        for flag, path in (('--root', new_guard), ('--command', command_path), ('--cwd', project)):
            supervised[supervised.index(flag) + 1] = str(path)
        env = dict(old['environment'], PYTHONPATH=f'{project}/src:{project}/tests:{project}')
        shell = ['#!/bin/bash', 'set -euo pipefail', 'source ' + shlex.quote(old['remote']['environment_source'])]
        shell += ['export ' + key + '=' + shlex.quote(value) for key, value in env.items()]
        shell += ['cd ' + shlex.quote(str(project)), 'exec ' + shlex.join(supervised)]
        launcher.write_text('\n'.join(shell) + '\n')
        publish(command_path, command)
        subprocess.run(['/bin/bash', '-n', str(launcher)], check=True)
        preserved = dict(old['preserved_files'], **archived)
        preserved.update({str(path): sha(path) for path in (launcher, command_path)})
        preserved.update({path: digest for path, digest in control_pins.items()
                          if '/checkpoints/' in path or '/rounds/' in path or '/rollouts/' not in path})
        panels = {name: dict(panel, script=str(ops / 'evaluate.py'), guard=str(new_guard))
                  for name, panel in old['evaluations'].items()}
        launch = dict(old, project=str(project), source_origin=str(old_project), source_hashes=hashes,
                      remote_launch=str(new_launch_path), control=str(new_control), guard=str(new_guard),
                      launcher=str(launcher), command_argv=command, supervisor_argv=supervised, environment=env,
                      evaluations=panels, preserved_files=preserved, session='hartford-rollout-audit-recovery-v1',
                      training_audit=str(new_control / 'training-audit.json'),
                      remote=dict(old['remote'], working_directory=str(project), environment_overrides=env))

    check = '''import json,sys
from audit_training import audit_arm, audit_schedules, static_files, validate_initial, verify_files
from evaluate import COMPARISONS, protocol
launch=json.load(sys.stdin)
verify_files(static_files(launch))
assert audit_schedules(launch) == launch['schedule_audit']
validate_initial(launch, 'large')
for name in COMPARISONS: protocol(launch, name)
print(json.dumps(audit_arm(launch, 'control')))
'''
    result = subprocess.run([old['remote']['venv_python'], '-c', check], cwd=ops, env=dict(os.environ, **env),
                            input=json.dumps(launch), capture_output=True, text=True)
    (evidence / 're-audit-stdout.log').write_text(result.stdout)
    (evidence / 're-audit-stderr.log').write_text(result.stderr)
    if result.returncode:
        raise RuntimeError(result.stderr)
    control = json.loads(result.stdout)
    if control['games'] != 50000 or control['adjudications'] != spec['expected_adjudications']:
        raise ValueError('Re-audit disagrees with the independent outcome inspection')
    verify({**control_pins, **large_pins, **archived})
    proof_path = evidence / 're-audit.json'
    publish(proof_path, control)
    record = dict(passed=True, prior_launch=str(old_launch), prior_guard=old['guard'],
                  failure="KeyError: 'adjudication_reason' in the read-only control audit",
                  stopped_at=guard['finished_at'], repaired_at=datetime.now(timezone.utc).isoformat(),
                  changed_source=relative_audit, old_sha256=old['source_hashes'][relative_audit],
                  new_sha256=hashes[relative_audit], original_control_files=len(control_pins),
                  original_large_files=len(large_pins), audit=str(proof_path), audit_sha256=sha(proof_path),
                  control_games_preserved=50000, control_checkpoints_preserved=51, games_replayed=0)
    record_path = evidence / 'amendment.json'
    publish(record_path, record)
    launch['audit_recovery'] = dict(record=str(record_path), sha256=sha(record_path), prior_guard=old['guard'],
                                   control_preservation=str(evidence / 'control-preservation.json'))
    launch['preserved_files'].update(pins_under(evidence))
    verify(launch['preserved_files'])
    publish(new_launch_path, launch)
    new_launch_path.chmod(0o444)
    print(json.dumps(dict(launch=launch, amendment=record, audit=control)))


def start(spec):
    launch = spec['launch']
    base = Path(launch['output'])
    recovery = launch['audit_recovery']
    if read(launch['remote_launch']) != launch or sha(recovery['record']) != recovery['sha256']:
        raise ValueError('Validated recovery record changed')
    require_stopped(launch, read(Path(recovery['prior_guard']) / 'guard-status.json'))
    receipt_path = Path(launch['control']) / 'start-receipt.json'
    if Path(launch['guard']).exists() or receipt_path.exists():
        raise ValueError('Recovery already attempted launch')
    with arm_and_suite_locks(launch):
        verify(launch['preserved_files'])
        verify(read(recovery['control_preservation']))
        verify(read(Path(recovery['record']).parent / 'large-before.json'))
        verify({str(Path(launch['project']) / name): digest for name, digest in launch['source_hashes'].items()})
    subprocess.run(['tmux', 'new-session', '-d', '-s', launch['session'],
                    shlex.join(['/bin/bash', launch['launcher']])], check=True)
    receipt = dict(status='started', session=launch['session'], guard=launch['guard'],
                   started_at=datetime.now(timezone.utc).isoformat())
    publish(receipt_path, receipt)
    print(json.dumps(receipt))


if __name__ == '__main__':
    specification = json.load(sys.stdin)
    with (Path(specification['launch']['output']) / 'launch-admission.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        if specification['action'] == 'prepare':
            prepare(specification)
        elif specification['action'] == 'start':
            start(specification)
        else:
            raise ValueError('Unknown recovery action')
