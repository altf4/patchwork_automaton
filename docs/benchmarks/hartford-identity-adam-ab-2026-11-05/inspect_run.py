"""Read a consistent observation of the prepared or running Raytracer suite."""
import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
import shutil

from audit_training import check_finite_metrics, finite_checkpoint, read, sha, static_files, verify_files


def optional_json(path, default):
    return read(path) if path.is_file() else default


def arm_status(arm):
    from examples.train_hartford_ppo import checkpoint_hashes

    root = Path(arm['output'])
    report = read(root / 'report.json')
    config = arm['config']
    if report['config'] != config or read(root / 'manifest.json')['config'] != config:
        raise ValueError(f'Arm configuration changed: {root}')
    number = len(report['rounds'])
    checkpoint = root / 'checkpoints' / f'round-{number:04d}'
    if (checkpoint_hashes(checkpoint) != report['checkpoints'][str(number)]
            or checkpoint_hashes(root / 'checkpoints/round-0000') != arm['initial_checkpoint_hashes']):
        raise ValueError(f'Checkpoint hash mismatch: {checkpoint}')
    datasets = finite_checkpoint(checkpoint)
    summary = {}
    if number:
        row = report['rounds'][-1]
        if sha(row['games_file']) != row['games_sha256']:
            raise ValueError('Latest committed game summaries changed')
        for name in ('update', 'validation'):
            check_finite_metrics(row[name])
        summary = {key: row['update'].get(key) for key in ('exact_kl', 'max_state_kl', 'critic_steps', 'rejected_epochs')}
    directory = root / 'rollouts' / f'round-{number + 1:04d}' / 'results'
    results = list(directory.glob('game-*.json'))
    failures = sorted(str(path) for path in root.glob('rollouts/round-*/failures/*.json'))
    if report.get('error'):
        failures.append(report['error'])
    progress = optional_json(root / 'progress.json', {})
    return dict(status=report['status'], completed_games=number * config['games_per_round'],
                batch_games=config['games_per_round'], checkpoint=number, planned_rounds=config['rounds'],
                active_round_durable_games=len(results), progress=progress, latest_update=summary,
                finite_model_datasets=datasets, failures=failures)


def observe(launch_path):
    launch = read(launch_path)
    base = Path(launch['output'])
    guard_dir = Path(launch['guard'])
    verify_files(static_files(launch))
    guard = optional_json(guard_dir / 'guard-status.json', {})
    suite = optional_json(base / 'suite-progress.json', {})
    panels = {}
    for name, panel in launch['evaluations'].items():
        root = Path(panel['output'])
        panels[name] = dict(games=len(list((root / 'games').glob('game-*.json'))),
                            handoffs=len(list((root / 'handoffs').glob('game-*.json'))),
                            progress=optional_json(root / 'progress.json', {}),
                            failures=sorted(str(path) for path in (root / 'failures').glob('*.json')))
    arms = {name: arm_status(arm) for name, arm in launch['arms'].items()}
    available = next(int(line.split()[1]) * 1024 for line in Path('/proc/meminfo').read_text().splitlines()
                     if line.startswith('MemAvailable:'))
    resources = dict(samples=0, minimum_available_bytes=None, maximum_low_memory_seconds=0)
    history = guard_dir / 'host-memory-samples.jsonl'
    if history.is_file():
        with history.open() as stream:
            for line in stream:
                if not line.endswith('\n'):
                    break
                item = json.loads(line)
                memory = item['available_memory_bytes']
                prior = resources['minimum_available_bytes']
                resources['samples'] += 1
                resources['minimum_available_bytes'] = memory if prior is None else min(memory, prior)
                resources['maximum_low_memory_seconds'] = max(resources['maximum_low_memory_seconds'], item['low_memory_seconds'])
    log = guard_dir / 'runner.log'
    log_size = log.stat().st_size if log.is_file() else 0
    tail = ''
    if log_size:
        with log.open('rb') as stream:
            stream.seek(max(0, log_size - 10000))
            tail = stream.read(10000).decode(errors='replace')
    pid = guard.get('child_pid')
    alive = False
    if pid:
        try:
            args = Path(f'/proc/{pid}/cmdline').read_bytes().decode().split(chr(0))
            alive = launch['command_argv'][2:] == args[2:2 + len(launch['command_argv'][2:])]
        except (OSError, UnicodeError):
            pass
    return dict(observed_at=datetime.now(timezone.utc).isoformat(), guard=guard, suite=suite,
                arms=arms, evaluations=panels, log_bytes=log_size, log_tail=tail,
                memavailable_bytes=available, disk_free_bytes=shutil.disk_usage(base).free,
                resource_history=resources, owned_child_alive=alive,
                static_artifacts_verified=len(static_files(launch)))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--launch', type=Path, required=True)
    print(json.dumps(observe(parser.parse_args().launch), allow_nan=False))
