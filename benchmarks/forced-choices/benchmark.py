"""Paired raytracer-only Hartford PPO collection, with frozen neural policies."""
import argparse
import asyncio
from collections import Counter
from dataclasses import fields, is_dataclass
import hashlib
import itertools
import json
import os
from pathlib import Path
import socket
import time

for key, value in dict(KERAS_BACKEND='tensorflow', CUDA_VISIBLE_DEVICES='-1',
    TF_CPP_MIN_LOG_LEVEL='3', TF_NUM_INTRAOP_THREADS='1', TF_NUM_INTEROP_THREADS='1',
    TF_ENABLE_ONEDNN_OPTS='0', OPENBLAS_NUM_THREADS='1', OMP_NUM_THREADS='1',
    PATCHWORK_STANDARD_PLAYBACK='direct', PATCHWORK_OBSERVATION_PIPELINE='python',
    PATCHWORK_ROLLOUT_STORAGE='pickle', PATCHWORK_SKIP_FORCED_CHOICES='0').items():
    os.environ[key] = value


def sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as source:
        for chunk in iter(lambda: source.read(1024 * 1024), b''):
            h.update(chunk)
    return h.hexdigest()


def save(path, value):
    temporary = path.with_suffix('.tmp')
    temporary.write_text(json.dumps(value, indent=2, sort_keys=True) + '\n')
    temporary.replace(path)


def initialize(connections, counter, metadata):
    from patchwork_automaton.rl.standard_selfplay_processes import _initialize_worker
    from patchwork_automaton.neural.direct_standard import library
    _initialize_worker(connections, counter, metadata)
    library()


def feature_digest(value):
    """Canonical digest including all compact dataclass fields and ndarray bits."""
    import numpy as np
    h = hashlib.sha256()
    def visit(item):
        if isinstance(item, np.ndarray):
            h.update(repr((item.dtype.str, item.shape)).encode())
            h.update(item.tobytes(order='C'))
        elif is_dataclass(item):
            for field in fields(item):
                h.update(field.name.encode()); visit(getattr(item, field.name))
        elif isinstance(item, dict):
            for key in sorted(item):
                h.update(key.encode()); visit(item[key])
        elif isinstance(item, (tuple, list)):
            for element in item: visit(element)
        else:
            h.update(repr(item).encode())
        h.update(b'\0')
    visit(value)
    return h.hexdigest()


def compare(left, right):
    import numpy as np
    from patchwork_automaton.neural.rollout_records import read_trajectory
    left = {r['index']: r for r in left}; right = {r['index']: r for r in right}
    assert set(left) == set(right)
    records = 0; max_logp = max_value = 0.
    for index, a in left.items():
        b = right[index]
        for key in ('status', 'reason', 'adjudicated', 'winner_seat', 'turn', 'final_life', 'decisions', 'actions',
                    'worker_inference_requests', 'opponent_inference_requests'):
            if a.get(key) != b.get(key):
                raise AssertionError(f'Game {index} differs in {key}: {a.get(key)!r} / {b.get(key)!r}')
        assert len(a['trajectories']) == len(b['trajectories'])
        for x, y in zip(a['trajectories'], b['trajectories']):
            assert x['samples'] == y['samples']
            assert x.get('reward') == y.get('reward')
            for sample, pair in enumerate(itertools.zip_longest(read_trajectory(x['path']), read_trajectory(y['path']))):
                u, v = pair
                assert u is not None and v is not None
                assert (u.action, u.advance) == (v.action, v.advance), (index, sample, 'action')
                assert feature_digest(u.arrays) == feature_digest(v.arrays), (index, sample, 'features')
                np.testing.assert_array_equal(u.memory, v.memory)
                assert u.log_probs.shape == v.log_probs.shape
                max_logp = max(max_logp, float(np.max(np.abs(u.log_probs - v.log_probs))))
                max_value = max(max_value, abs(u.value - v.value))
                np.testing.assert_allclose(u.log_probs, v.log_probs, atol=1e-4, rtol=1e-5)
                np.testing.assert_allclose(u.value, v.value, atol=1e-4, rtol=1e-5)
                records += 1
    return dict(games=len(left), identical_feature_action_records=records,
                max_abs_log_probability_difference=max_logp, max_abs_value_difference=max_value)


async def run(args):
    from patchwork_automaton.baselines.standard_decks import HARTFORD_DECKS
    from patchwork_automaton.neural.devices import configure_runtime, device_scope
    from patchwork_automaton.neural.standard_policy import StandardPolicy
    from patchwork_automaton.rl.hartford_schedule import training_schedule
    from patchwork_automaton.rl.standard_selfplay_processes import StandardSelfplayCollector
    from patchwork_automaton.runtime_engine import RUNTIME_REVISION
    root = args.output.resolve(); root.mkdir(parents=True, exist_ok=False)
    checkpoint = args.checkpoint.resolve(strict=True)
    checkpoint_sha = sha(checkpoint)
    library = Path(os.environ['DIRECT_STANDARD_LIBRARY'])
    project = Path(__file__).resolve().parents[2]
    source_paths = [*sorted((project / 'src').rglob('*.py')),
                    *sorted((project / 'native/direct-standard').rglob('*.rs')), Path(__file__)]
    hashes = {str(p.relative_to(project)): sha(p) for p in source_paths}
    manifest = dict(status='running', host=socket.gethostname(), affinity=sorted(os.sched_getaffinity(0)),
        started_utc=time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime()),
        cpu_model=next(line.split(':', 1)[1].strip() for line in Path('/proc/cpuinfo').read_text().splitlines()
                       if line.startswith('model name')),
        checkpoint=str(checkpoint), checkpoint_sha256=checkpoint_sha,
        runtime_revision=RUNTIME_REVISION, library=str(library), library_sha256=sha(library),
        source_sha256=hashes, seed=args.seed, workers=args.workers, runners=args.runners,
        learner_inference_replicas=args.runners, opponent_inference_replicas=args.runners, pairs=args.pairs,
        games_per_arm=args.games, deck_ids=list(HARTFORD_DECKS), fixed_panel=args.fixed_panel,
        protocol='Same binary, frozen checkpoint 100 on both seats, identical seeded schedules. '
                 'Alternating off/on arms; warmed persistent collector. Full native views, identity '
                 'features, neural inference, IPC, game guards and PPO trajectory writing are timed. '
                 'No training. Deliberate same-policy performance control, not a learning experiment.',
        phases=[], comparisons=[])
    save(root / 'manifest.json', manifest)
    configure_runtime('cpu', hide_gpu=True)
    with device_scope('cpu'):
        model = StandardPolicy.load(checkpoint).model
    assert model.input_format == 'sparse-identity-standard-v2'
    collectors = [StandardSelfplayCollector(model, model, workers=args.workers // args.runners,
        inference_processes=1, opponent_inference_processes=1) for _ in range(args.runners)]
    for collector in collectors:
        collector.pool._initializer = initialize
    def schedule(seed, count):
        jobs = training_schedule(tuple(HARTFORD_DECKS), seed=seed, round_id=1)
        if count >= 100:
            jobs = [g for g in jobs if g['index'] % 10 < count // 100]
        else:
            # Small single-CPU panel: every learner deck meets the same number
            # of opposing decks; choose a repeat that rotates seat/start.
            jobs = [g for g in jobs if g['index'] % 10 == (g['index'] // 100) % 10
                    and (g['index'] // 10 % 10 - g['index'] // 100) % 10 < count // 10]
        for game in jobs:
            game.update(opponent_version=100, behavior_version=100,
                        opponent_checkpoint_sha256=checkpoint_sha)
        return jobs
    def fixed_jobs(count):
        panel = schedule(args.seed, 20)
        return [dict(game, index=game['index'] + repeat * 1000)
                for repeat in range((count + 19) // 20) for game in panel][:count]
    async def batch(jobs, output, enabled, progress=None):
        output.mkdir(parents=True)
        results = await asyncio.gather(*(collector.run_schedule(
            [dict(seed=g['seed'], index=g['index'], game=g) for g in jobs[i::len(collectors)]],
            progress=progress, game_runner='standard_ppo', output=output / 'trajectories',
            diagnostics=output / 'diagnostics', game_timeout=120, max_turns=50,
            max_decisions=6000, opponent_version=100, opponent_sha256=checkpoint_sha,
            greedy=False, skip_forced_choices=enabled) for i, collector in enumerate(collectors)))
        return [row for result in results for row in result]
    try:
        await asyncio.gather(*(collector.start(version=100, opponent_version=100) for collector in collectors))
        warm_rows = {}
        for enabled in (False, True):
            warm_jobs = (fixed_jobs(max(2, args.workers)) if args.fixed_panel else
                         schedule(args.seed + 1000000, 100)[:max(2, args.workers)])
            warm = await batch(warm_jobs,
                               root / f'warm-{int(enabled)}', enabled)
            save(root / f'warm-{int(enabled)}.json', warm)
            warm_rows[enabled] = warm
            if any(r['status'] not in ('win', 'loss', 'draw') or r.get('reason') == 'wall_clock_timeout' for r in warm):
                raise RuntimeError('Warmup failed; inspect saved warmup rows before timing')
        manifest['warmup_comparison'] = compare(warm_rows[False], warm_rows[True])
        save(root / 'manifest.json', manifest)
        for pair in range(args.pairs):
            jobs = fixed_jobs(args.games) if args.fixed_panel else schedule(args.seed + 10000 * pair, args.games)
            save(root / f'schedule-{pair}.json', jobs)
            arms = {}
            for enabled in ((False, True) if pair % 2 == 0 else (True, False)):
                label = f'pair-{pair}-{"on" if enabled else "off"}'
                output = root / label
                rows = []
                started = time.perf_counter()
                def progress(row):
                    if row['status'] not in ('win', 'loss', 'draw') or row.get('reason') == 'wall_clock_timeout':
                        save(root / 'failed-game.json', row)
                        raise RuntimeError(f'Unusable benchmark game {row["index"]}: {row.get("error", row.get("reason"))}')
                    rows.append(row)
                    if len(rows) % 20 == 0:
                        save(root / 'progress.json', dict(phase=label, games=len(rows), total=len(jobs),
                            elapsed_seconds=time.perf_counter() - started))
                await batch(jobs, output, enabled, progress)
                elapsed = time.perf_counter() - started
                save(output / 'games.json', rows)
                summary = dict(phase=label, enabled=enabled, games=len(rows), seconds=elapsed,
                    games_per_second=len(rows) / elapsed,
                    decisions=sum(r['decisions'] for r in rows),
                    forced_choices_skipped=sum(r['forced_choices_skipped'] for r in rows),
                    learner_inference_requests=sum(r['worker_inference_requests'] for r in rows),
                    opponent_inference_requests=sum(r['opponent_inference_requests'] for r in rows),
                    outcomes=dict(Counter(r['status'] for r in rows)),
                    adjudications=dict(Counter(r['reason'] for r in rows if r.get('adjudicated'))))
                save(output / 'summary.json', summary)
                arms[enabled] = rows
                manifest['phases'].append(summary)
                save(root / 'manifest.json', manifest)
                print(json.dumps(summary), flush=True)
            manifest['comparisons'].append(compare(arms[False], arms[True]))
            save(root / 'manifest.json', manifest)
        aggregates = {}
        for enabled in (False, True):
            phases = [p for p in manifest['phases'] if p['enabled'] == enabled]
            seconds = sum(p['seconds'] for p in phases)
            games = sum(p['games'] for p in phases)
            aggregates['on' if enabled else 'off'] = dict(games=games, seconds=seconds,
                games_per_second=games/seconds,
                forced_choices_skipped=sum(p['forced_choices_skipped'] for p in phases),
                decisions=sum(p['decisions'] for p in phases))
        aggregates['speedup'] = aggregates['on']['games_per_second'] / aggregates['off']['games_per_second']
        assert sha(checkpoint) == checkpoint_sha and sha(library) == manifest['library_sha256']
        assert hashes == {str(p.relative_to(project)): sha(p) for p in source_paths}
        manifest.update(status='complete', aggregate=aggregates)
        save(root / 'manifest.json', manifest)
        print(json.dumps(aggregates), flush=True)
    except BaseException as error:
        manifest.update(status='failed', error=f'{type(error).__name__}: {error}')
        save(root / 'manifest.json', manifest)
        raise
    finally:
        await asyncio.gather(*(collector.close() for collector in collectors))


if __name__ == '__main__':
    if socket.gethostname().split('.')[0] != 'raytracer':
        raise SystemExit('This benchmark must run on raytracer, never on the local workstation.')
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--checkpoint', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--workers', type=int, default=1)
    parser.add_argument('--runners', type=int, default=1)
    parser.add_argument('--cpu', type=int)
    parser.add_argument('--games', type=int, default=100)
    parser.add_argument('--pairs', type=int, default=3)
    parser.add_argument('--fixed-panel', action='store_true',
                        help='Repeat the original 20-game panel, retaining seeds and allocating distinct game IDs')
    parser.add_argument('--seed', type=int, default=926110900000)
    args = parser.parse_args()
    if not ((10 <= args.games < 100 and args.games % 10 == 0) or
            (100 <= args.games <= 1000 and args.games % 100 == 0)) or args.workers < 1 or args.pairs < 1 \
            or args.runners < 1 or args.workers % args.runners:
        parser.error('Use 10–90 games in tens or 100–1000 in hundreds, and positive workers/pairs')
    if args.cpu is not None:
        os.sched_setaffinity(0, {args.cpu})
    asyncio.run(run(args))
