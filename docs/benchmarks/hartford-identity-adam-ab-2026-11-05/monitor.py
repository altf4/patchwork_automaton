"""Archive an hourly snapshot of the guarded inherited versus fresh Adam experiment."""
from datetime import datetime, timezone
import json
from pathlib import Path
import shlex
import shutil
import subprocess

from audit_training import read


HERE = Path(__file__).resolve().parent


def fetch(launch, command, timeout=180):
    remote = launch['remote']
    script = 'source ' + shlex.quote(remote['environment_source']) + '\nexec '
    script += shlex.join(['env', *(f'{key}={value}' for key, value in launch['environment'].items()), *command])
    result = subprocess.run(remote['ssh_argv_prefix'] + [shlex.join(['/bin/bash', '-c', script])],
                            capture_output=True, timeout=timeout)
    if result.returncode:
        raise RuntimeError(result.stderr.decode(errors='replace'))
    return json.loads(result.stdout)


def store(path, content):
    temporary = path.with_suffix('.tmp')
    temporary.write_text(json.dumps(content, indent=2, allow_nan=False) + '\n')
    temporary.replace(path)


def monitor():
    launch = read(HERE / 'launch.json')
    snapshot = fetch(launch, [launch['remote']['venv_python'],
                              str(Path(launch['project']) / 'scripts/hartford-adam-ab/inspect_run.py'),
                              '--launch', launch['remote_launch']])
    previous_path = HERE / 'monitor-state.json'
    previous = read(previous_path) if previous_path.exists() else {}
    observed = datetime.fromisoformat(snapshot['observed_at'])
    phase = snapshot['suite'].get('phase', 'admission')
    progress = dict(phase=phase, log_bytes=snapshot['log_bytes'],
                    arms={key: [value['checkpoint'], value['active_round_durable_games'], value['progress']]
                          for key, value in snapshot['arms'].items()},
                    panels={key: [value['games'], value['handoffs']] for key, value in snapshot['evaluations'].items()})
    last_progress = (datetime.fromisoformat(previous['last_progress'])
                     if previous.get('progress') == progress else observed)
    idle_seconds = (observed - last_progress).total_seconds()
    guard = snapshot['guard']
    failures = [failure for value in [*snapshot['arms'].values(), *snapshot['evaluations'].values()]
                for failure in value['failures']]
    status = 'healthy'
    if failures or guard.get('status') in ('failed', 'stopped') or guard.get('guard_exit_code') not in (None, 0):
        status = 'failure'
    elif guard.get('status') == 'exited':
        expected = all(snapshot['evaluations'][key]['games'] == value['games']
                       for key, value in launch['evaluations'].items())
        status = 'complete' if phase == 'complete' and expected and guard['child_exit_code'] == 0 else 'failure'
    elif guard.get('status') == 'running' and not snapshot['owned_child_alive']:
        status = 'check_child'
    elif guard.get('status') == 'running' and phase in snapshot['arms']:
        arm = snapshot['arms'][phase]
        if arm['progress'].get('phase') == 'gpu_update' and idle_seconds > launch['arms'][phase]['config']['update_timeout']:
            status = 'sustained_stall'

    history = HERE / 'monitor-history'
    history.mkdir(exist_ok=True)
    stamp = datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S%fZ')
    for name in ('latest-monitor-snapshot.json', 'monitor-state.json'):
        path = HERE / name
        if path.exists():
            shutil.copyfile(path, history / (stamp + '-' + name))
    state = dict(status=status, phase=phase, progress=progress, last_progress=last_progress.isoformat(),
                 idle_seconds=idle_seconds, failures=failures, previous_status=previous.get('status'))
    store(HERE / 'latest-monitor-snapshot.json', snapshot)
    store(previous_path, state)
    return dict(status=status, phase=phase, guard_status=guard.get('status'),
                owned_child_alive=snapshot['owned_child_alive'],
                arms={key: dict(committed=value['completed_games'], in_current_batch=value['active_round_durable_games'],
                                checkpoint=value['checkpoint'], status=value['status'])
                      for key, value in snapshot['arms'].items()},
                evaluations={key: value['games'] for key, value in snapshot['evaluations'].items()},
                memavailable_gib=snapshot['memavailable_bytes'] / 1024**3,
                disk_free_gib=snapshot['disk_free_bytes'] / 1024**3, idle_seconds=idle_seconds, failures=failures)


if __name__ == '__main__':
    print(json.dumps(monitor(), indent=2, allow_nan=False))
