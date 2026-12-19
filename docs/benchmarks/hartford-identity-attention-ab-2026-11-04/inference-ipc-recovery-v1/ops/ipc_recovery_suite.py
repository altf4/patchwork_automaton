"""Run the two authorized parent panels under a new guard."""
import argparse
from contextlib import ExitStack
from datetime import datetime, timezone
import fcntl
import json
from pathlib import Path
import shutil
import subprocess
import sys

from audit_training import read, verify_static
from evaluate import validate_completed_panel
from ipc_recovery import COMPLETED, PENDING, REPLACED, context


def progress(launch, **value):
    path = Path(launch['suite_progress'])
    temporary = path.with_suffix('.tmp')
    temporary.write_text(json.dumps(dict(value, at=datetime.now(timezone.utc).isoformat()),
                                    indent=2, allow_nan=False) + '\n')
    temporary.replace(path)


def run(launch_path):
    launch = read(launch_path)
    if context(launch) is None or launch_path.resolve() != Path(launch['remote_launch']).resolve():
        raise ValueError('Evaluation-only recovery requires its pinned launch')
    with ExitStack() as locks:
        for path, mode in [(Path(launch['output']) / 'orchestrator.lock', fcntl.LOCK_EX),
                           *((Path(arm['output']) / 'run.lock', fcntl.LOCK_SH)
                             for arm in launch['arms'].values())]:
            lock = locks.enter_context(path.open('r'))
            fcntl.flock(lock, mode | fcntl.LOCK_NB)
        progress(launch, phase='recovery-admission', status='checking')
        verify_static(launch)
        validate_completed_panel(launch, COMPLETED)
        for name in (REPLACED, PENDING):
            panel = launch['evaluations'][name]
            if shutil.disk_usage(launch['output']).free < 32 * 2**30:
                raise RuntimeError('32 GiB endpoint disk admission failed')
            progress(launch, phase=name, status='running', evaluation_only_recovery=True)
            subprocess.run([sys.executable, '-u', panel['script'], '--launch', str(launch_path),
                            '--comparison', name], cwd=launch['project'], check=True)
            validate_completed_panel(launch, name)
        verify_static(launch)
        progress(launch, phase='complete', status='complete', collection_games=100000,
                 training_games=80000, holdout_games=20000, evaluation_games=30000,
                 retained_head_to_head_games=10000, replacement_games=10000,
                 new_attention_parent_games=10000, evaluation_only_recovery=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--launch', type=Path, required=True)
    run(parser.parse_args().launch)
