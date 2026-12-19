"""Stage or start the authorized inference recovery on the recorded host."""
import base64
import copy
from contextlib import ExitStack
from datetime import datetime, timezone
import fcntl
import hashlib
import json
import os
from pathlib import Path
import re
import shlex
import shutil
import subprocess
import sys


def read(path):
    return json.loads(Path(path).read_bytes())


def sha(path):
    with Path(path).open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def publish(path, value):
    with Path(path).open('x') as stream:
        json.dump(value, stream, indent=2, allow_nan=False)
        stream.write('\n')
        stream.flush()
        os.fsync(stream.fileno())


def pins(files):
    for path, digest in files.items():
        if sha(path) != digest:
            raise ValueError('Preserved artifact changed: ' + str(path))


def no_owned(old, launch):
    guard = read(Path(old['guard']) / 'guard-status.json')
    if guard.get('status') != 'stopped' or guard.get('guard_exit_code') != 143:
        raise ValueError('Original guard no longer matches the intentional stop')
    owned = {s.encode() for s in (old['remote_launch'], old['orchestration_script'],
                                  launch['remote_launch'], launch['orchestration_script'])}
    for proc in Path('/proc').glob('[0-9]*'):
        try:
            stat = (proc / 'stat').read_text().rsplit(')', 1)[1].split()
            args = set((proc / 'cmdline').read_bytes().split(b'\0'))
        except (FileNotFoundError, ProcessLookupError, PermissionError):
            continue
        if stat[0] != 'Z' and (int(stat[2]) == guard['process_group'] or owned & args
                               or (b'examples.train_hartford_ppo' in args
                                   and any(str(a['output']).encode() in args for a in old['arms'].values()))):
            raise RuntimeError('An owned process remains active: ' + proc.name)


def resources(base):
    available = int(next(line.split()[1] for line in Path('/proc/meminfo').read_text().splitlines()
                         if line.startswith('MemAvailable:'))) * 1024
    free = shutil.disk_usage(base).free
    if available < 1536 * 2**20 or free < 32 * 2**30:
        raise RuntimeError('Recovery failed physical memory or disk admission')
    return dict(memavailable_bytes=available, disk_free_bytes=free)


def environment(launch, **changes):
    return dict(os.environ, **(launch['environment'] | changes))


def checked(command, *, launch, output, timeout=240, **env):
    result = subprocess.run(command, cwd=launch['project'], env=environment(launch, **env),
                            capture_output=True, timeout=timeout)
    output.with_suffix('.stdout').write_bytes(result.stdout)
    output.with_suffix('.stderr').write_bytes(result.stderr)
    if result.returncode:
        raise RuntimeError(f'{output.name} failed:\n' + result.stderr[-6000:].decode(errors='replace'))
    return result


def stage(old, launch, request, archive):
    base = Path(old['output'])
    project = Path(launch['project'])
    control = Path(launch['control'])
    investigation = base / 'inference-ipc-investigation-v1'
    preservation = investigation / 'preservation.json'
    disposition = investigation / 'disposition.json'
    evidence = {str(preservation): request['preservation_sha256'],
                str(disposition): request['disposition_sha256']}
    evidence.update({str(investigation / name): digest
                     for name, digest in request['diagnostic_files'].items()})
    pins(evidence)
    incident = read(preservation)
    if (incident['published_valid_outcomes'] != 9995 or incident['valid_handoffs'] != 9998
            or [x['index'] for x in incident['failed_handoffs']] != [13082, 15045]):
        raise ValueError('Unexpected incident evidence')
    pins(incident['original_files'])
    for destination in (archive, project, control, Path(launch['guard']),
                        *(Path(launch['evaluations'][k]['output'])
                          for k in ('control-vs-parent', 'attention-vs-parent'))):
        if destination.exists():
            raise FileExistsError('Inspect existing recovery artifacts: ' + str(destination))
    archive.mkdir()
    control.mkdir()
    project.mkdir()
    old_project = Path(old['project'])
    for name, digest in old['source_hashes'].items():
        source = old_project / name
        pins({source: digest})
        destination = project / name
        destination.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(source, destination)
    (project / '.local').mkdir()
    for path in (old_project / '.local').iterdir():
        if not path.is_symlink():
            raise ValueError('Expected a shared native library symlink')
        (project / '.local' / path.name).symlink_to(os.readlink(path), target_is_directory=path.is_dir())
    patch = archive / 'merged-runtime.patch'
    patch.write_bytes(base64.b64decode(request['patch'], validate=True))
    pins({patch: request['patch_sha256']})
    subprocess.run(['git', 'apply', '--check', str(patch)], cwd=project, check=True)
    subprocess.run(['git', 'apply', str(patch)], cwd=project, check=True)
    ops = project / 'scripts/hartford-attention'
    expected_ops = {'audit_training.py', 'evaluate.py', 'ipc_recovery.py', 'ipc_recovery_suite.py'}
    if set(request['ops']) != expected_ops:
        raise ValueError('Unexpected recovery operations overlay')
    for name, data in request['ops'].items():
        (ops / name).write_bytes(base64.b64decode(data, validate=True))
    source_hashes = {str(path.relative_to(project)): sha(path) for path in project.rglob('*')
                     if path.is_file() and '.local' not in path.relative_to(project).parts}
    delta = {k: h for k, h in source_hashes.items() if old['source_hashes'].get(k) != h}
    expected_delta = set(request['patch_files']) | {'scripts/hartford-attention/' + p for p in expected_ops}
    if not old['source_hashes'].keys() <= source_hashes.keys() or set(delta) != expected_delta:
        raise ValueError('Unexpected frozen source delta')
    for name in source_hashes:
        (project / name).chmod(0o444)
    launch['source_hashes'] = source_hashes
    launch['source_overlay_sha256'].update(delta)
    launch['preserved_files'].update({str(old_project / k): h for k, h in old['source_hashes'].items()})

    tests = [old['remote']['venv_python'], '-m', 'unittest', 'inference_timeout_cases',
             'test_inference_rpc', 'test_selfplay_cleanup', 'test_standard_ppo',
             'test_evaluation_result_handoff',
             'test_standard_imitation.StandardImitationTests.test_hard_wall_clock_kills_blocked_game_and_logs_draw', '-v']
    result = checked(tests, launch=launch, output=archive / 'regression', CUDA_VISIBLE_DEVICES='-1',
                     PATCHWORK_STANDARD_PLAYBACK='python')
    match = re.search(rb'^Ran (\d+) tests in ', result.stderr, re.MULTILINE)
    if match is None or int(match[1]) != 41 or b'\nOK\n' not in result.stderr:
        raise ValueError('Focused test suite did not pass all 41 cases')
    validation = archive / 'validation.json'
    publish(validation, dict(passed=True, test_count=41, tests=tests, source_delta=delta,
                             new_games=0, production_updates=0, patch_sha256=sha(patch)))

    original_audit = Path(old['training_audit'])
    audit = checked([old['remote']['venv_python'], str(old_project / 'scripts/hartford-attention/audit_training.py'),
                     '--launch', old['remote_launch']], launch=old, output=archive / 'training-reaudit',
                    timeout=300, CUDA_VISIBLE_DEVICES='-1')
    current, original = json.loads(audit.stdout), read(original_audit)
    if (current.get('passed') is not True or current.get('games') != 100000
            or any(current.get(k) != original.get(k) for k in ('passed', 'games', 'arms', 'attention_redo'))):
        raise ValueError('Training re-audit differs from the original passing audit')
    reaudit = archive / 'training-reaudit.json'
    reaudit.write_bytes(audit.stdout)

    command_path = control / 'command.json'
    publish(command_path, launch['command_argv'])
    launcher = Path(launch['launcher'])
    shell = ['#!/bin/bash', 'set -euo pipefail', 'source ' + shlex.quote(old['remote']['environment_source'])]
    shell += ['export ' + k + '=' + shlex.quote(v) for k, v in launch['environment'].items()]
    shell += ['cd ' + shlex.quote(str(project)), 'exec ' + shlex.join(launch['supervisor_argv'])]
    launcher.write_text('\n'.join(shell) + '\n')
    subprocess.run(['/bin/bash', '-n', str(launcher)], check=True)
    for path in (Path(old['remote_launch']), original_audit, patch, validation, reaudit,
                 archive / 'regression.stdout', archive / 'regression.stderr',
                 command_path, launcher):
        evidence[str(path)] = sha(path)
    launch['preserved_files'].update(evidence)
    record = archive / 'amendment.json'
    publish(record, dict(schema=1, kind='inference-ipc-panel-replacement-v1',
        user_authorized_panel_replacement=True, authorization=request['authorization'],
        created_at=datetime.now(timezone.utc).isoformat(), patch_commit=request['patch_commit'],
        merge_commit=request['merge_commit'], pull_request=request['pull_request'],
        previous_launch=old['remote_launch'], previous_launch_sha256=sha(old['remote_launch']),
        project=str(project), guard=launch['guard'], control=str(control),
        source_delta=delta, preservation=str(preservation), disposition=str(disposition),
        validation=str(validation), training_reaudit=str(reaudit), evidence_files=evidence,
        superseded_panel=old['evaluations']['control-vs-parent']['output'],
        replacement_panel=launch['evaluations']['control-vs-parent']['output'],
        retained_head_to_head_games=10000, replacement_games=10000, scheduled_new_games=10000,
        reused_superseded_panel_outcomes=0, training_updates=0))
    launch['inference_recovery'] = dict(record=str(record), sha256=sha(record))
    launch['source_amendments'].append(dict(kind='inference-ipc-panel-replacement-v1',
                                           **launch['inference_recovery']))
    launch['preserved_files'][str(record)] = sha(record)
    launch_path = Path(launch['remote_launch'])
    publish(launch_path, launch)
    validate = r'''
import json,sys
from pathlib import Path
l=json.loads(Path(sys.argv[1]).read_bytes())
sys.path.insert(0, str(Path(l['project'])/'scripts/hartford-attention'))
from audit_training import read,verify_static,validate_matched_configs
from evaluate import validate_completed_panel
from ipc_recovery import context
count=verify_static(l); validate_matched_configs(l)
_,old=context(l); manifest,rows,result=validate_completed_panel(l,'head-to-head')
from evaluate import protocol,schedule
from patchwork_automaton.baselines.standard_decks import HARTFORD_DECKS
planned=schedule(protocol(l,'control-vs-parent'),HARTFORD_DECKS,manifest['models']['parent']['sha256'])
if planned!=read(Path(old['evaluations']['control-vs-parent']['output'])/'schedule.json'):
    raise ValueError('Authorized replacement schedule differs')
print(json.dumps(dict(passed=True,static_files_checked=count,retained_head_to_head_games=len(rows),
                      replacement_schedule_unchanged=True)))
'''
    result = checked([old['remote']['venv_python'], '-c', validate, str(launch_path)],
                     launch=launch, output=archive / 'admission', timeout=300, CUDA_VISIBLE_DEVICES='-1')
    admission = json.loads(result.stdout)
    if not admission['passed'] or admission['retained_head_to_head_games'] != 10000:
        raise ValueError('Read-only endpoint admission failed')
    publish(archive / 'stage-receipt.json', dict(**admission, launch=str(launch_path),
            launch_sha256=sha(launch_path), **launch['inference_recovery']))
    print(json.dumps(read(archive / 'stage-receipt.json')))


def main():
    request = json.load(sys.stdin)
    old = request['old']
    base = Path(old['output'])
    archive = base / 'inference-ipc-recovery-v1'
    project, control, guard = (base / p for p in ('project-ipc-v4', 'run-ipc-recovery-v1-launch',
                                                'run-ipc-recovery-v1-guard'))
    launch = copy.deepcopy(old)
    launch.update(project=str(project), control=str(control), guard=str(guard),
                  remote_launch=str(control / 'launch.json'), launcher=str(control / 'launch.sh'),
                  suite_progress=str(control / 'suite-progress.json'), session='hartford-attention-ipc-recovery-v1',
                  orchestration_script=str(project / 'scripts/hartford-attention/ipc_recovery_suite.py'))
    launch['environment']['PYTHONPATH'] = old['environment']['PYTHONPATH'].replace(old['project'], str(project))
    launch['remote'] = dict(old['remote'], working_directory=str(project),
                            environment_overrides=launch['environment'])
    for name, panel in launch['evaluations'].items():
        panel.update(script=str(project / 'scripts/hartford-attention/evaluate.py'), guard=str(guard))
        if name != 'head-to-head':
            panel['output'] = str(base / (name + '-ipc-recovery-v1'))
    launch['evaluation'] = launch['evaluations']['head-to-head']
    launch['command_argv'] = [old['remote']['venv_python'], '-u', launch['orchestration_script'],
                              '--launch', launch['remote_launch']]
    for flag, value in (('--root', guard), ('--command', control / 'command.json'), ('--cwd', project)):
        argv = launch['supervisor_argv']
        argv[argv.index(flag) + 1] = str(value)
    with (base / 'launch-admission.lock').open('a') as admission:
        fcntl.flock(admission, fcntl.LOCK_EX | fcntl.LOCK_NB)
        with ExitStack() as locks:
            for path, mode in [(base / 'orchestrator.lock', fcntl.LOCK_EX),
                               *((Path(a['output']) / 'run.lock', fcntl.LOCK_EX) for a in old['arms'].values()),
                               (Path(old['evaluations']['control-vs-parent']['output']) / 'run.lock', fcntl.LOCK_EX),
                               (Path(old['evaluations']['head-to-head']['output']) / 'run.lock', fcntl.LOCK_SH)]:
                lock = locks.enter_context(path.open('r'))
                fcntl.flock(lock, mode | fcntl.LOCK_NB)
            no_owned(old, launch)
            resources(base)
            if read(old['remote_launch']) != old:
                raise ValueError('Authoritative stopped launch changed')
            if request['action'] == 'stage':
                stage(old, launch, request, archive)
                return
            if request['action'] != 'start':
                raise ValueError('Expected stage or start')
            ready = read(archive / 'stage-receipt.json')
            launch = read(launch['remote_launch'])
            if (ready.get('passed') is not True or ready['launch'] != launch['remote_launch']
                    or ready['launch_sha256'] != request['launch_sha256']
                    or sha(launch['remote_launch']) != ready['launch_sha256']
                    or guard.exists() or (control / 'start-intent.json').exists()
                    or subprocess.run(['tmux', 'has-session', '-t', launch['session']],
                                      capture_output=True).returncode == 0):
                raise ValueError('Recovery launch already attempted or changed')
            pins({str(project / name): digest for name, digest in launch['source_hashes'].items()})
            pins(launch['engine_files'])
            pins({str(p): launch['preserved_files'][str(p)]
                  for p in (control / 'command.json', Path(launch['launcher']),
                            Path(launch['inference_recovery']['record']))})
            publish(control / 'start-intent.json', dict(at=datetime.now(timezone.utc).isoformat(),
                    launch_sha256=ready['launch_sha256'], **resources(base)))
        # The guard child acquires the orchestrator and arm locks before any games.
        subprocess.run(['tmux', 'new-session', '-d', '-s', launch['session'],
                        '/bin/bash ' + shlex.quote(launch['launcher'])], check=True)
        receipt = dict(status='started', started_at=datetime.now(timezone.utc).isoformat(),
                       launch_sha256=ready['launch_sha256'], guard=str(guard), session=launch['session'])
        publish(control / 'start-receipt.json', receipt)
        print(json.dumps(receipt))


if __name__ == '__main__':
    main()
