"""Run the prepared training arms, audit them, then play the fixed panels."""
import argparse
from datetime import datetime, timezone
import fcntl
import os
from pathlib import Path
import subprocess

from audit_training import audit_arm, audit_schedules, read, static_files, validate_initial, verify_files
from evaluate import COMPARISONS, protocol
from examples.train_hartford_ppo import atomic_json, pin_json


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--launch', type=Path, required=True)
    launch_path = parser.parse_args().launch.resolve()
    launch = read(launch_path)
    base = Path(launch['output'])
    if launch_path != Path(launch['remote_launch']):
        raise ValueError('Use the pinned remote launch record')

    def progress(phase, status='running'):
        atomic_json(base / 'suite-progress.json', dict(phase=phase, status=status, at=datetime.now(timezone.utc).isoformat()))

    env = dict(os.environ, **launch['environment'])
    with (base / 'orchestrator.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        files = static_files(launch)
        verify_files(files)
        schedule = audit_schedules(launch)
        if schedule != launch['schedule_audit']:
            raise ValueError('The prepared matched schedule changed')
        for name in COMPARISONS:
            protocol(launch, name)
        for name in ('inherited', 'fresh'):
            validate_initial(launch, name)
        arms = {}
        for name in ('inherited', 'fresh'):
            progress(name)
            arm = launch['arms'][name]
            status = read(Path(arm['output']) / 'report.json')['status']
            if status != 'complete':
                subprocess.run(arm['command'], env=env, cwd=launch['project'], check=True)
            progress(name + '-audit')
            arms[name] = audit_arm(launch, name)
        verify_files(files)
        pin_json(launch['training_audit'], dict(passed=True, games=100000, arms=arms,
                 schedule_audit=schedule, preserved_files_checked=len(files)))
        for name in COMPARISONS:
            progress(name)
            panel = launch['evaluations'][name]
            subprocess.run([launch['remote']['venv_python'], '-u', panel['script'],
                            '--launch', str(launch_path), '--comparison', name],
                           env=env, cwd=launch['project'], check=True)
            result = read(Path(panel['output']) / 'summary.json')
            if result['status'] != 'complete' or result['games'] != panel['games']:
                raise ValueError(f'Incomplete evaluation: {name}')
        verify_files(files)
        progress('complete', 'complete')


if __name__ == '__main__':
    main()
