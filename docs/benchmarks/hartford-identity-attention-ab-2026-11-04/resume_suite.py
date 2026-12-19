"""Resume the explicit attention checkpoint-4 pause, reusing round 5 in full."""
import argparse
from contextlib import ExitStack
from datetime import datetime, timezone
import fcntl
import json
from pathlib import Path
import subprocess
import sys

from audit_training import (
    finite_checkpoint, read, sha, validate_matched_configs, verify_static,
)


PANELS = {
    'head-to-head': ('attention', 'control', 0, 562611040000),
    'control-vs-parent': ('control', 'parent', 10000, 572611040000),
    'attention-vs-parent': ('attention', 'parent', 20000, 582611040000),
}


def write(path, value):
    path = Path(path)
    temporary = path.with_suffix('.tmp')
    temporary.write_text(json.dumps(value, indent=2) + '\n')
    temporary.replace(path)


def publish_audit(path, value):
    """Fresh controls must not replace any previously published audit."""
    path = Path(path)
    with path.open('x') as stream:
        stream.write(json.dumps(value, indent=2) + '\n')


def verify_panels(launch, previous):
    if set(launch['evaluations']) != set(PANELS):
        raise ValueError('Exactly the original three endpoint panels are required')
    for name, (focal, opponent, first, seed) in PANELS.items():
        panel = launch['evaluations'][name]
        expected = dict(focal=focal, opponent=opponent, game_index_base=first,
                        seed=seed, games=10000, workers=48, runners=2,
                        inference_processes=2, opponent_inference_processes=2,
                        game_timeout=20, max_turns=50, max_decisions=6000)
        if any(panel.get(key) != value for key, value in expected.items()):
            raise ValueError('Changed endpoint quota or limits: ' + name)
        old = previous['evaluations'][name]
        if ({k: v for k, v in panel.items() if k not in ('script', 'guard')}
                != {k: v for k, v in old.items() if k not in ('script', 'guard')}):
            raise ValueError('Changed endpoint protocol: ' + name)
        if panel['guard'] != launch['guard']:
            raise ValueError('Endpoint uses the old guard: ' + name)
        output = Path(panel['output'])
        if output.exists() and any(output.iterdir()):
            raise ValueError('Endpoint already has artifacts; inspect before relaunch: ' + name)


def verify_resume(launch):
    """Check exact paused state before releasing locks for the ordinary trainer."""
    verify_static(launch)
    validate_matched_configs(launch)
    resume = read(launch['resume_record'])
    required = dict(user_authorized_resume=True, paused_attention_round=4,
                    control_games_preserved=50000, attention_games_preserved=4000,
                    uncommitted_round=5, uncommitted_collected_games=1000,
                    ordinary_resume=True, protocol_unchanged=True,
                    training_source_unchanged=True)
    if any(resume.get(key) != value for key, value in required.items()):
        raise ValueError('Missing explicit checkpoint-4 pause/resume authorization')
    if launch['preserved_files'].get(launch['resume_record']) != sha(launch['resume_record']):
        raise ValueError('Resume record is not pinned')
    pause_path = Path(launch['user_pause']['record'])
    if sha(pause_path) != launch['user_pause']['sha256']:
        raise ValueError('Pause record changed')
    pause = read(pause_path)
    if (pause['status'] != 'paused' or not pause['user_authorized_pause']
            or pause['interrupted_phase'] != 'round5_gpu_update'
            or not pause['uncommitted_update_must_be_recomputed']):
        raise ValueError('Wrong paused experiment state')
    for path, digest in pause['archive_hashes'].items():
        if sha(path) != digest:
            raise ValueError('Pause archive changed: ' + path)
    previous = read(launch['pause_resume_history']['previous_launch'])
    if launch['project'] != previous['project']:
        raise ValueError('Training source changed during pause')
    verify_panels(launch, previous)
    archive = pause_path.parent
    with ExitStack() as locks:
        for name, arm in launch['arms'].items():
            root = Path(arm['output'])
            lock = locks.enter_context((root / 'run.lock').open('a'))
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            if arm['command'] != previous['arms'][name]['command']:
                raise ValueError('Training command changed: ' + name)
            report = read(root / 'report.json')
            expected_round = 50 if name == 'control' else 4
            if (report['status'] != ('complete' if name == 'control' else 'running')
                    or report['completed_games'] != expected_round * 1000
                    or len(report['rounds']) != expected_round
                    or report['config'] != arm['config']):
                raise ValueError('Unexpected paused arm state; inspect before resume: ' + name)
            if sha(root / 'report.json') != sha(archive / name / 'report.json'):
                raise ValueError('Paused report changed: ' + name)
            pins = pause['arms'][name]['checkpoint_hashes']
            if report['checkpoints'] != pins or set(pins) != {str(n) for n in range(expected_round + 1)}:
                raise ValueError('Paused checkpoint publication changed: ' + name)
            if name == 'attention' and pins != resume['paused_attention_checkpoints']:
                raise ValueError('Resume checkpoint pins differ')
            for number, files in pins.items():
                folder = root / 'checkpoints' / ('round-' + number.zfill(4))
                for filename, digest in files.items():
                    if sha(folder / filename) != digest:
                        raise ValueError('Committed checkpoint changed: ' + str(folder / filename))
            current = root / 'checkpoints' / f'round-{expected_round:04d}'
            finite_checkpoint(current, arm['config']['architecture'])
            state = read(current / 'state.json')
            import numpy as np
            rng_state = state['trainer_rng_state']
            rng = getattr(np.random, rng_state['bit_generator'])()
            rng.state = rng_state
            if rng.state != rng_state:
                raise ValueError('Saved trainer RNG cannot be restored')
            if read(root / 'checkpoints/latest.json') != {'checkpoint': current.name}:
                raise ValueError('Latest checkpoint pointer changed')
            for row in report['rounds']:
                if sha(row['games_file']) != row['games_sha256']:
                    raise ValueError('Committed game summaries changed')
            for path, digest in read(archive / name / 'retained-rollout-hashes.json').items():
                if sha(path) != digest:
                    raise ValueError('Retained game or trajectory changed: ' + path)
            if list((root / 'rollouts').glob('round-*/failures/*.json')):
                raise ValueError('Unresolved gameplay failure: ' + name)
        root = Path(launch['arms']['attention']['output'])
        retained = archive / 'attention/uncommitted-round'
        live = root / 'rollouts/round-0005'
        retained_files = {str(p.relative_to(retained)): sha(p) for p in retained.rglob('*') if p.is_file()}
        live_files = {str(p.relative_to(live)): sha(p) for p in live.rglob('*') if p.is_file()}
        if retained_files != live_files:
            raise ValueError('Round-5 artifacts differ from the complete pause archive')
        originals = [read(path) for path in sorted((retained / 'results').glob('game-*.json'))]
        if len(originals) != 1000 or {r['index'] for r in originals} != set(range(4000, 5000)):
            raise ValueError('Exactly the original 1000 round-5 results are required')
        from examples.train_hartford_ppo import planned_training, read_collection
        config = launch['arms']['attention']['config']
        planned = planned_training(config, 5)
        for game in planned:
            if game['opponent_kind'] == 'frozen_neural':
                version = game['opponent_version']
                external = config['fork']['external_opponents'].get(str(version))
                game['opponent_checkpoint_sha256'] = (external['hashes']['policy.keras'] if external
                    else resume['paused_attention_checkpoints'][str(version)]['policy.keras'])
        loaded = read_collection(live, planned, 4)
        if sorted(loaded.values(), key=lambda row: row['index']) != originals:
            raise ValueError('Round-5 collection cannot be reused exactly')
    return originals


def verify_round5_reuse(launch, originals):
    root = Path(launch['arms']['attention']['output'])
    report = read(root / 'report.json')
    row = next(r for r in report['rounds'] if r['round'] == 5)
    if sha(row['games_file']) != row['games_sha256'] or read(row['games_file']) != originals:
        raise ValueError('Committed round-5 results differ from preserved original games')
    return dict(passed=True, round=5, reused_games=1000, new_games=0, replayed_games=0,
                games_file=row['games_file'], games_sha256=row['games_sha256'],
                pause_record=launch['user_pause']['record'],
                pause_record_sha256=launch['user_pause']['sha256'],
                resume_record=launch['resume_record'], resume_record_sha256=sha(launch['resume_record']))


def run_suite(launch, launch_path):
    base = Path(launch['output'])
    originals = verify_resume(launch)
    ops = Path(__file__).resolve().parent

    def audit(name=None):
        command = [sys.executable, str(ops / 'audit_training.py'), '--launch', str(launch_path)]
        if name:
            command += ['--arm', name]
        result = subprocess.run(command, cwd=launch['project'], capture_output=True, text=True, check=True)
        value = json.loads(result.stdout)
        if value.get('passed') is not True:
            raise ValueError('Training audit failed')
        return value

    # The original control audit and all control artifacts remain untouched.
    publish_audit(Path(launch['control']) / 'control-audit-recheck.json', audit('control'))
    write(base / 'progress.json', dict(phase='attention', status='running',
        resumed_at=datetime.now(timezone.utc).isoformat(), resumed_from_checkpoint=4,
        retained_round=5, retained_games=1000))
    command = launch['arms']['attention']['command']
    if command.count('--resume') != 1 or '--skip-evaluations' not in command:
        raise ValueError('Ordinary training-only --resume is required')
    subprocess.run(command, cwd=launch['project'], check=True)
    verify_static(launch)
    reuse = verify_round5_reuse(launch, originals)
    reuse_path = Path(launch['control']) / 'round5-reuse-audit.json'
    publish_audit(reuse_path, reuse)
    publish_audit(base / 'attention-audit.json', audit('attention'))
    combined = audit()
    combined['pause_resume'] = dict(record=launch['resume_record'],
        record_sha256=sha(launch['resume_record']), reuse_audit=str(reuse_path),
        reuse_audit_sha256=sha(reuse_path), evidence=reuse)
    publish_audit(Path(launch['training_audit']), combined)
    for panel in PANELS:
        spec = launch['evaluations'][panel]
        write(base / 'progress.json', dict(phase=panel, status='running', at=datetime.now(timezone.utc).isoformat()))
        subprocess.run([sys.executable, spec['script'], '--launch', str(launch_path),
                        '--comparison', panel], cwd=launch['project'], check=True)
    verify_static(launch)
    write(base / 'progress.json', dict(phase='complete', status='complete',
        collection_games=100000, training_games=80000, holdout_games=20000,
        evaluation_games=30000, at=datetime.now(timezone.utc).isoformat()))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--launch', type=Path, required=True)
    args = parser.parse_args()
    launch = read(args.launch)
    with (Path(launch['output']) / 'orchestrator.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        run_suite(launch, args.launch)


if __name__ == '__main__':
    main()
