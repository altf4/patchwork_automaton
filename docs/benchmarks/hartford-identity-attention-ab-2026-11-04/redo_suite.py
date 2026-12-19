"""Run the explicitly authorized full attention redo; preserve completed control.

This is a fresh attention attempt from the exact original checkpoint zero. No
rollout or optimizer update from the superseded attention attempt is consumed.
"""
import argparse
from contextlib import ExitStack
from datetime import datetime, timezone
import fcntl
import json
from pathlib import Path
import subprocess
import sys

from audit_training import (
    arm_source_project, finite_checkpoint, read, sha, validate_matched_configs,
    verify_attention_redo, verify_static,
)
from evaluate import COMPARISONS, protocol


def publish(path, value):
    with Path(path).open('x') as stream:
        stream.write(json.dumps(value, indent=2, allow_nan=False) + '\n')


def progress(launch, **value):
    path = Path(launch.get('suite_progress', str(Path(launch['control']) / 'suite-progress.json')))
    temporary = path.with_suffix('.tmp')
    temporary.write_text(json.dumps(dict(value, at=datetime.now(timezone.utc).isoformat()),
                                    indent=2, allow_nan=False) + '\n')
    temporary.replace(path)


def verify_panels(launch, previous):
    for name in COMPARISONS:
        protocol(launch, name)
        panel, old = launch['evaluations'][name], previous['evaluations'][name]
        mutable = {'script', 'guard', 'output'}
        if ({k: v for k, v in panel.items() if k not in mutable}
                != {k: v for k, v in old.items() if k not in mutable}):
            raise ValueError('Redo changed endpoint protocol: ' + name)
        if panel['output'] == old['output']:
            raise ValueError('Redo endpoints require fresh output paths: ' + name)
        for output in (Path(panel['output']), Path(old['output'])):
            if output.exists() and any(output.iterdir()):
                raise ValueError('Endpoint artifacts exist; inspect before launch: ' + str(output))


def verify_redo_admission(launch):
    verify_static(launch)
    validate_matched_configs(launch)
    redo = verify_attention_redo(launch)
    if redo is None:
        raise ValueError('Fresh attention runner requires its explicit redo amendment')
    previous = read(redo['previous_launch'])
    verify_panels(launch, previous)
    if launch['arms']['control']['command'] != previous['arms']['control']['command']:
        raise ValueError('Completed control command changed')
    expected_command = list(previous['arms']['attention']['command'])
    expected_command[expected_command.index('--output') + 1] = launch['arms']['attention']['output']
    command = launch['arms']['attention']['command']
    if (command != expected_command or command.count('--resume') != 1
            or '--skip-evaluations' not in command):
        raise ValueError('Redo requires the same training-only command with a fresh output')
    from examples.train_hartford_ppo import checkpoint_hashes, source_manifest
    from patchwork_automaton.rl.hartford_attention import audit_transfer
    with ExitStack() as stack:
        for name, arm in launch['arms'].items():
            root = Path(arm['output'])
            lock = stack.enter_context((root / 'run.lock').open('a'))
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            report = read(root / 'report.json')
            manifest = read(root / 'manifest.json')
            if (report['config'] != arm['config'] or manifest['config'] != arm['config']
                    or manifest['pins']['source'] != source_manifest(arm_source_project(launch, name))
                    or manifest['pins']['readiness']['engine'] != launch['engine']):
                raise ValueError('Arm source, engine or configuration changed: ' + name)
            initial = root / 'checkpoints/round-0000'
            if checkpoint_hashes(initial) != arm['initial_checkpoint_hashes']:
                raise ValueError('Initial checkpoint changed: ' + name)
            finite_checkpoint(initial, arm['config']['architecture'])
            if audit_transfer(initial, arm['config']) != arm['initial_transfer_audit']:
                raise ValueError('Original model/optimizer/RNG transfer changed: ' + name)
            if name == 'control':
                if (report['status'] != 'complete' or report['completed_games'] != 50000
                        or len(report['rounds']) != 50 or report['evaluations']
                        or report.get('evaluation_games') != 0):
                    raise ValueError('Completed control is missing or changed')
                continue
            if (report['status'] != 'prepared' or report['completed_games'] != 0
                    or report['rounds'] or report['evaluations']
                    or report['checkpoints'] != {'0': arm['initial_checkpoint_hashes']}
                    or read(root / 'checkpoints/latest.json') != {'checkpoint': 'round-0000'}
                    or {p.name for p in (root / 'checkpoints').iterdir()}
                        != {'round-0000', 'latest.json'}):
                raise ValueError('Attention redo is not at the original clean checkpoint zero')
            if any(p.is_file() for directory in ('rollouts', 'evaluation')
                   for p in (root / directory).rglob('*')):
                raise ValueError('Fresh attention redo contains prior games')
    return redo


def run_suite(launch, launch_path):
    redo = verify_redo_admission(launch)
    ops = Path(__file__).resolve().parent

    def audit(name=None):
        command = [sys.executable, str(ops / 'audit_training.py'), '--launch', str(launch_path)]
        if name:
            command += ['--arm', name]
        result = subprocess.run(command, cwd=launch['project'], capture_output=True,
                                text=True, check=True)
        value = json.loads(result.stdout)
        if value.get('passed') is not True or value.get('attention_redo') != redo:
            raise ValueError('Training audit omitted the validated redo provenance')
        return value

    control = Path(launch['control'])
    # All prior audits remain immutable, including the completed control audit.
    publish(control / 'control-audit-recheck.json', audit('control'))
    progress(launch, phase='attention', status='running', full_attention_redo=True,
             initial_checkpoint=0, previous_attention_output=redo['original_output'])
    subprocess.run(launch['arms']['attention']['command'], cwd=launch['project'], check=True)
    verify_static(launch)
    publish(control / 'attention-audit.json', audit('attention'))
    publish(Path(launch['training_audit']), audit())
    for name in COMPARISONS:
        spec = launch['evaluations'][name]
        progress(launch, phase=name, status='running', full_attention_redo=True)
        subprocess.run([sys.executable, spec['script'], '--launch', str(launch_path),
                        '--comparison', name], cwd=launch['project'], check=True)
    verify_static(launch)
    progress(launch, phase='complete', status='complete', collection_games=100000,
             training_games=80000, holdout_games=20000, evaluation_games=30000,
             full_attention_redo=True, superseded_attention_games_excluded=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--launch', type=Path, required=True)
    args = parser.parse_args()
    launch = read(args.launch)
    with (Path(launch['output']) / 'orchestrator.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        run_suite(launch, args.launch)


if __name__ == '__main__':
    main()
