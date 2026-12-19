"""Collect and audit one fixed additional attention versus control sample."""
import argparse
import asyncio
import base64
from collections import Counter
from contextlib import ExitStack
from datetime import datetime, timezone
import fcntl
import gzip
import hashlib
import importlib.util
import json
from pathlib import Path
import shutil
import sys


GAMES = 20_000
INDEX = 30_000
SEED = 562611050000
KIND = 'hartford-attention-h2h-extension-20k-v1'
NOTE = ('The additional sample was fixed after viewing the original 10,000 games. '
        'The combined interval is a nominal fixed-sample bound. The original batch '
        'predates the transport fix; the new batch uses the patched transport.')


def read(path):
    return json.loads(Path(path).read_bytes())


def sha(path):
    with Path(path).open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def module(path, name):
    spec = importlib.util.spec_from_file_location(name, path)
    result = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(result)
    return result


def context(launch):
    spec = launch['extension']
    if spec['kind'] != KIND or sha(spec['original_launch']) != spec['original_launch_sha256']:
        raise ValueError('Original completed launch changed')
    old = read(spec['original_launch'])
    if launch['project'] != old['project'] or launch['remote'] != old['remote']:
        raise ValueError('Extension changed frozen runtime')
    original_script = Path(old['evaluations']['head-to-head']['script'])
    expected_env = dict(old['environment'], PYTHONPATH=old['environment']['PYTHONPATH'] + ':' + str(original_script.parent))
    if launch['environment'] != expected_env:
        raise ValueError('Extension changed evaluation environment')
    root = Path(launch['output'])
    expected = dict(old['evaluations']['head-to-head'], games=GAMES, seed=SEED, game_index_base=INDEX,
                    output=str(root / 'games-20k'), guard=str(root / 'guard-v1'),
                    script=str(root / 'ops/evaluate.py'))
    if (launch['evaluation'] != expected or launch['evaluations'] != {'head-to-head': expected}
            or launch['guard'] != expected['guard'] or launch['remote_launch'] != str(root / 'launch.json')):
        raise ValueError('Unexpected extension schedule or output')
    for path, digest in launch['pins'].items():
        if sha(path) != digest:
            raise ValueError('Extension admission artifact changed: ' + path)
    evaluator = module(original_script, 'original_attention_evaluator')
    return old, evaluator


def input_manifest(launch, comparison='head-to-head'):
    if comparison != 'head-to-head':
        raise ValueError('Only the new attention head-to-head is authorized')
    old, original = context(launch)
    # Build input pins for the current, patched gameplay tree. The original
    # 10K panel keeps its own older manifest and is audited separately.
    manifest = original._input_manifest(old, comparison, evaluator_path=old['evaluation']['script'])
    manifest['config'].update(games=GAMES, seed=SEED, game_index_base=INDEX,
                              games_per_ordered_matchup=200)
    preserved = read(launch['extension']['preservation'])
    original.verify_files(preserved)
    manifest['files'].update(preserved)
    manifest['files'].update(launch['pins'])
    manifest['extension'] = launch['extension']
    return manifest


def schedule(launch, manifest, evaluator):
    from patchwork_automaton.baselines.standard_decks import HARTFORD_DECKS
    rows = evaluator.schedule(manifest['config'], HARTFORD_DECKS, manifest['models']['control']['sha256'])
    if ({r['index'] for r in rows} != set(range(INDEX, INDEX + GAMES))
            or {r['seed'] for r in rows} != set(range(SEED, SEED + GAMES))):
        raise ValueError('Extension game IDs or seeds differ')
    counts = Counter((r['learner_deck'], r['opponent_deck'], r['learner_seat'], r['starting_player'])
                     for r in rows)
    if len(counts) != 400 or set(counts.values()) != {50}:
        raise ValueError('Extension seat/start schedule is unbalanced')
    old, _ = context(launch)
    for panel in old['evaluations'].values():
        for key, first in (('seed', SEED), ('game_index_base', INDEX)):
            if first < panel[key] + panel['games'] and panel[key] < first + GAMES:
                raise ValueError('Extension overlaps a previous endpoint ' + key)
    return rows


def guard_state(launch):
    p = Path(launch['guard']) / 'guard-status.json'
    return read(p) if p.exists() else None


def status(launch):
    root = Path(launch['evaluation']['output'])
    guard = guard_state(launch)
    log = Path(launch['guard']) / 'runner.log'
    errors, rows, handoffs = [], {}, {}
    try:
        old, original = context(launch)
        from audit_training import finite_checkpoint, verify_static
        verify_static(old)
        for arm in old['arms'].values():
            finite_checkpoint(Path(arm['output']) / 'checkpoints/round-0050', arm['config']['architecture'])
        expected = input_manifest(launch)
        if (root / 'manifest.json').exists():
            planned = schedule(launch, expected, original)
            expected['schedule_sha256'] = original.value_sha(planned)
            if read(root / 'manifest.json') != expected or read(root / 'schedule.json') != planned:
                raise ValueError('Extension manifest or schedule changed')
            rows = original.load_results(root, planned)
            handoffs = original.load_handoffs(root, planned)
            for index, row in rows.items():
                original.validate_handoff_publication(row, handoffs[index])
    except Exception as error:
        errors.append(repr(error))
    if guard and guard.get('guard_exit_code') not in (None, 0):
        errors.append('Guard failed: ' + str(guard.get('reason')))
    progress = root / 'progress.json'
    summary = root / 'summary.json'
    samples = Path(launch['guard']) / 'host-memory-samples.jsonl'
    history = [json.loads(line) for line in samples.read_text().splitlines()] if samples.exists() else []
    return dict(observed_at=datetime.now(timezone.utc).isoformat(), guard=guard,
                durable_games=len(rows), handoffs=len(handoffs), errors=errors,
                failures=sorted(str(p) for p in (root / 'failures').glob('*.json')),
                progress=read(progress) if progress.exists() else None,
                completed=summary.exists(), log_bytes=log.stat().st_size if log.exists() else 0,
                log_tail=log.read_text().splitlines()[-8:] if log.exists() else [],
                min_available_bytes=min((r['available_memory_bytes'] for r in history), default=None),
                max_low_memory_seconds=max((r['low_memory_seconds'] for r in history), default=0),
                memavailable_bytes=int(next(r.split()[1] for r in Path('/proc/meminfo').read_text().splitlines()
                                            if r.startswith('MemAvailable:')))*1024,
                disk_free_bytes=shutil.disk_usage(root.parent).free)


def run(launch, evaluator):
    old, _ = context(launch)
    if shutil.disk_usage(launch['output']).free < 32 * 2**30:
        raise RuntimeError('32 GiB disk admission failed')
    with ExitStack() as stack:
        for path, mode in [(Path(launch['output']) / 'run.lock', fcntl.LOCK_EX),
                           (Path(old['output']) / 'orchestrator.lock', fcntl.LOCK_SH),
                           *((Path(a['output']) / 'run.lock', fcntl.LOCK_SH) for a in old['arms'].values())]:
            lock = stack.enter_context(path.open('r'))
            fcntl.flock(lock, mode | fcntl.LOCK_NB)
        asyncio.run(evaluator.run(launch))


def audit(launch, evaluator):
    old, original = context(launch)
    initial = original.audit(old, 'head-to-head')
    fresh = evaluator.audit(launch, 'head-to-head')
    if (initial['audit']['games_gzip_sha256'] != launch['extension']['original_games_gzip_sha256']
            or initial['manifest']['models'] != fresh['manifest']['models']
            or initial['manifest']['engine'] != fresh['manifest']['engine']):
        raise ValueError('Original evidence, model or engine changed')
    batches = [initial, fresh]
    groups = [json.loads(gzip.decompress(base64.b64decode(b['games_gzip_b64'], validate=True))) for b in batches]
    rows = sorted(groups[0] + groups[1], key=lambda row: row['index'])
    if ([len(group) for group in groups] != [10000, GAMES]
            or len({r['index'] for r in rows}) != 30000 or len({r['seed'] for r in rows}) != 30000):
        raise ValueError('Combined outcomes repeat or omit games')
    counts = Counter((r['learner_deck'], r['opponent_deck'], r['learner_seat'], r['starting_player']) for r in rows)
    if len(counts) != 400 or set(counts.values()) != {75}:
        raise ValueError('Combined seat/start schedule is unbalanced')
    from patchwork_automaton.baselines.standard_decks import HARTFORD_DECKS
    from patchwork_automaton.rl.hartford_evaluation import summarize
    payload = gzip.compress(original.canonical(rows), mtime=0)
    evidence = dict(passed=True, games=30000, original_games=10000, additional_games=GAMES,
        unique_ids_and_seeds=True, all_400_strata_have_75_games=True,
        same_checkpoints_and_engine=True, original_artifacts_preserved=True, guard_exit_code=0,
        games_gzip_sha256=hashlib.sha256(payload).hexdigest(), batches=[b['audit'] for b in batches],
        interval_note=NOTE, completed_at=fresh['result']['completed_at'])
    result = dict(status='complete', training=False, focal='attention', opponent='control',
                  games=30000, summary=summarize(rows, HARTFORD_DECKS),
                  batches=[dict(games=b['result']['games'], summary=b['result']['summary'])
                           for b in batches])
    return dict(audit=evidence, result=result, manifests=[b['manifest'] for b in batches],
                games_gzip_b64=base64.b64encode(payload).decode())


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action', choices=('run', 'status', 'audit'))
    parser.add_argument('--launch', type=Path, required=True)
    args = parser.parse_args()
    launch = read(args.launch)
    if args.launch.resolve() != Path(launch['remote_launch']).resolve():
        raise ValueError('Expected the authoritative extension launch')
    if args.action == 'status':
        print(json.dumps(status(launch), allow_nan=False))
    else:
        evaluator = module(launch['evaluation']['script'], 'extension_evaluation')
        if args.action == 'run':
            run(launch, evaluator)
        else:
            print(json.dumps(audit(launch, evaluator), allow_nan=False))
