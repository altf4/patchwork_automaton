"""Prepare and launch the fixed comparison through the pinned Raytracer SSH route."""
import argparse
import base64
import json
from pathlib import Path
import shlex
import subprocess

from audit_training import read
from evaluate import COMPARISONS, ENDPOINT_LIMITS


HERE = Path(__file__).resolve().parent
REPO = HERE.parents[2]
PARENT_EXPERIMENT = HERE.parent / 'hartford-identity-attention-ab-2026-11-04'
PREVIOUS_EXPERIMENT = HERE.parent / 'hartford-identity-rollout-ab-2026-11-05'
REMOTE_BASE = '/home/altf4/benchmarks/hartford-identity-adam-ab-20261105'
PREFLIGHT = '/home/altf4/benchmarks/hartford-capacity-probe-20261105-v1/5000-full-block-isolated'


START = r'''
from datetime import datetime, timezone
import fcntl, hashlib, json, shlex, shutil, subprocess, sys
from pathlib import Path
launch = json.load(sys.stdin)
base = Path(launch['output'])
with (base/'launch-admission.lock').open('a') as lock:
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    if json.loads(Path(launch['remote_launch']).read_text()) != launch:
        raise ValueError('Local and remote launch records differ')
    if Path(launch['guard']).exists() or (base/'start-receipt.json').exists():
        raise ValueError('The suite already attempted launch')
    acceptance = launch['acceptance']
    accepted = json.loads(Path(acceptance['result']).read_text())
    accepted_guard = json.loads(Path(acceptance['guard_status']).read_text())
    if (not accepted['passed'] or accepted_guard['status'] != 'exited'
            or accepted_guard['guard_exit_code'] != 0 or accepted_guard['child_exit_code'] != 0):
        raise ValueError('The guarded Adam transfer and update acceptance did not pass')
    for filename, digest in acceptance['files'].items():
        with Path(filename).open('rb') as stream:
            if hashlib.file_digest(stream, 'sha256').hexdigest() != digest:
                raise ValueError('Acceptance evidence changed')
    if shutil.disk_usage(base).free < 32 * 1024**3:
        raise RuntimeError('Disk admission requires 32 GiB free')
    available = next(int(line.split()[1]) for line in Path('/proc/meminfo').read_text().splitlines()
                     if line.startswith('MemAvailable:'))
    if available < 3 * 1024**2:
        raise RuntimeError('Insufficient physical memory at startup')
    for path in Path('/proc').glob('[0-9]*/cmdline'):
        try:
            args = path.read_bytes().decode(errors='replace').split(chr(0))
        except OSError:
            continue
        if any(arg == 'examples.train_hartford_ppo' or arg.endswith(('/evaluate.py', '/extension.py',
               '/run_suite.py', '/redo_suite.py', '/ipc_recovery_suite.py', '/probe.py')) for arg in args[1:]):
            raise RuntimeError(f'Experiment or probe already active: {path.parent.name}')
    for arm in launch['arms'].values():
        root = Path(arm['output'])
        if json.loads((root/'report.json').read_text())['status'] != 'prepared':
            raise ValueError('Expected both arms at prepared checkpoint zero')
        for filename, digest in arm['initial_checkpoint_hashes'].items():
            with (root/'checkpoints/round-0000'/filename).open('rb') as stream:
                if hashlib.file_digest(stream, 'sha256').hexdigest() != digest:
                    raise ValueError('Prepared model or trainer state changed')
    subprocess.run(['tmux', 'new-session', '-d', '-s', launch['session'],
                    shlex.join(['/bin/bash', launch['launcher']])], check=True)
    receipt = dict(status='started', session=launch['session'], guard=launch['guard'],
                   started_at=datetime.now(timezone.utc).isoformat())
    with (base/'start-receipt.json').open('x') as stream:
        json.dump(receipt, stream, indent=2)
    print(json.dumps(receipt))
'''


def remote_python(remote, code, payload, timeout):
    source = 'source ' + shlex.quote(remote['environment_source']) + '\nexec '
    shell = source + shlex.join(['python3', '-c', code])
    command = remote['ssh_argv_prefix'] + [shlex.join(['/bin/bash', '-c', shell])]
    return subprocess.run(command, input=json.dumps(payload), capture_output=True, text=True, timeout=timeout)


def prepare():
    parent = read(PARENT_EXPERIMENT / 'launch.json')
    old = read(PREVIOUS_EXPERIMENT / 'launch.json')
    audit = read(PARENT_EXPERIMENT / 'inference-ipc-recovery-v1/training-reaudit.json')
    diagnostics = read(PARENT_EXPERIMENT / 'postmortem-learning-diagnostics.json')
    if read(PARENT_EXPERIMENT / 'completion.json')['status'] != 'complete':
        raise ValueError('Selected parent experiment has no completion record')
    if read(PREVIOUS_EXPERIMENT / 'completion.json')['status'] != 'complete':
        raise ValueError('Prior rollout experiment has no completion record')
    previous = {name: old[name] for name in ('remote', 'guard', 'engine', 'engine_files', 'environment',
                                            'project', 'source_hashes', 'training_audit')}
    previous['training_audit'] = parent['training_audit']
    previous['control_output'] = parent['arms']['control']['output']
    previous['control_project'] = parent['arms']['control']['source_project']
    overlays = {'examples/train_hartford_ppo.py': REPO / 'examples/train_hartford_ppo.py',
                'src/patchwork_automaton/rl/hartford_rollout_ab.py': REPO / 'src/patchwork_automaton/rl/hartford_rollout_ab.py',
                'src/patchwork_automaton/rl/hartford_adam_ab.py': REPO / 'src/patchwork_automaton/rl/hartford_adam_ab.py'}
    for filename in ('audit_training.py', 'evaluate.py', 'inspect_run.py', 'run_suite.py', 'acceptance.py'):
        overlays['scripts/hartford-adam-ab/' + filename] = HERE / filename
    for path in sorted((REPO / 'tests').glob('test_hartford_adam*.py')):
        overlays['tests/' + path.name] = path
    payload = dict(previous=previous, prior_rollout=old, base=REMOTE_BASE, preflight=PREFLIGHT, comparisons=COMPARISONS,
                   endpoint_limits=ENDPOINT_LIMITS, parent_policy_sha256=audit['arms']['control']['final_policy_sha256'],
                   parent_report_sha256=diagnostics['control']['report_sha256'],
                   overlays={name: base64.b64encode(path.read_bytes()).decode() for name, path in overlays.items()})
    response = remote_python(previous['remote'], (HERE / 'prepare_remote.py').read_text(), payload, 1800)
    (HERE / 'prepare-stdout.log').write_text(response.stdout)
    (HERE / 'prepare-stderr.log').write_text(response.stderr)
    if response.returncode:
        raise RuntimeError(response.stderr)
    launch = json.loads(response.stdout)
    with (HERE / 'launch.json').open('x') as stream:
        json.dump(launch, stream, indent=2, sort_keys=True, allow_nan=False)
        stream.write('\n')
    return {key: launch[key] for key in ('status', 'output', 'collection_games', 'final_evaluation_games', 'schedule_audit')}


def start():
    launch = read(HERE / 'launch.json')
    response = remote_python(launch['remote'], START, launch, 90)
    (HERE / 'start-stderr.log').write_text(response.stderr)
    if response.returncode:
        raise RuntimeError(response.stderr)
    receipt = json.loads(response.stdout)
    with (HERE / 'start-receipt.json').open('x') as stream:
        json.dump(receipt, stream, indent=2)
        stream.write('\n')
    return receipt


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action', choices=('prepare', 'start'))
    print(json.dumps(prepare() if parser.parse_args().action == 'prepare' else start(), indent=2))
