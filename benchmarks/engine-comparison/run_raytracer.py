"""Run serialized, CPU-pinned engine trials and verify every completed outcome."""
import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import platform
import resource
import statistics
import subprocess
import time

from verify import verify

HERE = Path(__file__).resolve().parent

def sha256(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()

def child_setup():
    soft, hard = resource.getrlimit(resource.RLIMIT_STACK)
    desired = 32 * 1024 * 1024
    resource.setrlimit(resource.RLIMIT_STACK, (min(desired, hard) if hard != resource.RLIM_INFINITY else desired, hard))

def trial(engine, games, start_seed, trace, label, cpu, destination, warmup):
    prefix = destination / (label + '-' + engine)
    stdout = prefix.with_suffix('.json')
    stderr = prefix.with_suffix('.stderr.log')
    binary = HERE / ('bench-' + engine)
    env = dict(os.environ, BENCH_WARMUP=str(warmup), PHASE_BENCH_CARDS=str(HERE / 'phase-cards.json'),
               OMP_NUM_THREADS='1', MKL_NUM_THREADS='1', OPENBLAS_NUM_THREADS='1', RAYON_NUM_THREADS='1')
    args = ['taskset', '-c', str(cpu), str(binary), str(games), str(start_seed)]
    if trace:
        args.append('--trace')
    before = resource.getrusage(resource.RUSAGE_CHILDREN)
    start = time.perf_counter()
    max_threads = max_rss_kib = 0
    affinities = set()
    with stdout.open('w') as output, stderr.open('w') as errors:
        process = subprocess.Popen(args, stdout=output, stderr=errors, env=env, preexec_fn=child_setup)
        while process.poll() is None:
            try:
                status = dict(line.split(':', 1) for line in Path(f'/proc/{process.pid}/status').read_text().splitlines() if ':' in line)
                max_threads = max(max_threads, int(status.get('Threads', '0')))
                max_rss_kib = max(max_rss_kib, int(status.get('VmRSS', '0 kB').split()[0]))
                # Read after taskset has exec'd the actual benchmark.
                if status.get('Name', '').strip().startswith('bench-'):
                    affinities.add(status['Cpus_allowed_list'].strip())
            except (FileNotFoundError, ProcessLookupError):
                pass
            time.sleep(0.005)
    elapsed = time.perf_counter() - start
    after = resource.getrusage(resource.RUSAGE_CHILDREN)
    assert process.returncode == 0, (engine, label, process.returncode, stderr.read_text()[-4000:])
    data = json.loads(stdout.read_text())
    validation = verify(data)
    assert max_threads == 1, (engine, label, max_threads)
    assert affinities == {str(cpu)}, (engine, label, affinities)
    signature = [{k: row[k] for k in ['seed', 'winner', 'turn', 'life', 'opening_hands']} for row in data['records']]
    summary = {
        'engine': engine, 'label': label, 'games': games, 'seed': start_seed,
        'seconds': data['seconds'], 'games_per_second': data['games_per_second'],
        'mean_turns': statistics.mean(row['turn'] for row in data['records']),
        'decisions': data['decisions'], 'max_observed_threads': max_threads,
        'observed_cpu_affinities': sorted(affinities), 'sampled_peak_rss_kib': max_rss_kib,
        'process_wall_seconds_including_startup_and_warmup': elapsed,
        'process_cpu_seconds_including_startup_and_warmup': (after.ru_utime + after.ru_stime) - (before.ru_utime + before.ru_stime),
        'validation': validation, 'outcome_sha256': hashlib.sha256(json.dumps(signature, sort_keys=True).encode()).hexdigest(),
        'raw_output': stdout.name,
    }
    prefix.with_suffix('.metrics.json').write_text(json.dumps(summary, indent=2) + '\n')
    print(json.dumps(summary), flush=True)
    return summary

def main():
    assert platform.node().lower().startswith('raytracer'), 'Benchmarks must run on raytracer'
    parser = argparse.ArgumentParser()
    parser.add_argument('--cpu', type=int, default=2)
    parser.add_argument('--games', type=int, default=0, help='0 chooses a matched count from the pilot')
    parser.add_argument('--repeats', type=int, default=5)
    parser.add_argument('--warmup', type=int, default=20)
    parser.add_argument('--min-timed-seconds', type=float, default=0,
                        help='Repeat the identical seed batch until each engine also reaches this total measured duration')
    parser.add_argument('--reuse-validation', type=Path,
                        help='Reuse full trace pilots only when their saved binary hashes match')
    parser.add_argument('--engines', nargs='+', choices=['rustmage', 'phase', 'arcana','cantrip','mtg-zero','ironsmith','mtg-kernel','forge-rules-rs','kiln','ichor','scutemob','deckmasters','manabrew'], default=['rustmage', 'phase'])
    parser.add_argument('--output', type=Path, default=HERE / 'results')
    args = parser.parse_args()
    engines = args.engines
    assert len(engines) == len(set(engines)), 'Do not repeat an engine'
    args.output.mkdir(parents=True, exist_ok=True)
    assert args.cpu in os.sched_getaffinity(0)
    # Keep the small supervisor's polling on another virtual core.
    supervisor_cpu = next(cpu for cpu in sorted(os.sched_getaffinity(0)) if cpu // 2 != args.cpu // 2)
    os.sched_setaffinity(0, {supervisor_cpu})
    metadata = {
        'host': platform.node(), 'kernel': platform.release(), 'cpu': args.cpu,
        'supervisor_cpu': supervisor_cpu, 'lscpu': subprocess.check_output(['lscpu'], text=True),
        'started_utc': time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime()),
        'load_before': os.getloadavg(), 'meminfo_before': Path('/proc/meminfo').read_text(),
        'binary_sha256': {engine: sha256(HERE / ('bench-' + engine)) for engine in engines},
        'phase_fixture_sha256': sha256(HERE / 'phase-cards.json'),
        'protocol': {
            'deck_per_seat': {'Mountain': 24, 'Lightning Bolt': 20, 'Goblin Piker': 12, 'Hill Giant': 4},
            'format': 'Freeform synthetic mirror, deliberately exceeds constructed four-copy limits',
            'policy': 'Keep seven; play land first; cast Bolt at opponent, then Piker, then Giant in own main phase with empty stack; attack all; never block; fixed cleanup discard order.',
            'draws': 'Identical full library draw order per seat and seed, initial player alternates by seed.',
            'timed': 'Fresh game setup, native legal actions, private observation per decision, fixed policy, apply, natural terminal outcome, teardown and result record collection.',
            'excluded': 'Compilation, process startup, database load, warmup, result JSON serialization, network, neural inference, search, rendering.',
            'correctness': 'Trace-validation pilot and independent expected winner, turn, life and opening hands for every measured game. Any discrepancy aborts the run.',
            'stack_limit_mib': 32, 'warmup_games_per_process': args.warmup,
            'sampling': {'minimum_trials_per_engine':args.repeats,'minimum_total_timed_seconds_per_engine':args.min_timed_seconds,
                         'same_seed_batch_repeated':True,'requested_games_per_trial':args.games},
        },
    }
    (args.output / 'machine-and-protocol.json').write_text(json.dumps(metadata, indent=2) + '\n')
    if args.reuse_validation:
        validated_hashes = json.loads((args.reuse_validation / 'binary-sha256.json').read_text())
        pilot = []
        for engine in engines:
            assert validated_hashes[engine] == metadata['binary_sha256'][engine], engine
            source = args.reuse_validation / (engine + '.json')
            data = json.loads(source.read_text())
            assert data['games'] == 50 and data['start_seed'] == 0 and data['trace_enabled']
            validation = verify(data)
            signature = [{k: row[k] for k in ['seed', 'winner', 'turn', 'life', 'opening_hands']} for row in data['records']]
            pilot.append({'engine':engine, 'validation':validation, 'games_per_second':data['games_per_second'],
                          'outcome_sha256':hashlib.sha256(json.dumps(signature,sort_keys=True).encode()).hexdigest()})
            (args.output / ('validation-' + engine + '.json')).write_bytes(source.read_bytes())
        (args.output / 'reused-validation.json').write_text(json.dumps({'binary_sha256':validated_hashes,'pilots':pilot},indent=2)+'\n')
    else:
        pilot = [trial(engine, 50, 0, True, 'validation', args.cpu, args.output, 5) for engine in engines]
    assert len({p['outcome_sha256'] for p in pilot}) == 1
    games = args.games or max(500, min(2000, math.ceil(min(p['games_per_second'] for p in pilot) * 15 / 50) * 50))
    trials = []
    repeat = 0
    counts = dict.fromkeys(engines, 0)
    timed_seconds = dict.fromkeys(engines, 0.0)
    while True:
        pending = [e for e in engines if counts[e] < args.repeats or timed_seconds[e] < args.min_timed_seconds]
        if not pending:
            break
        pair = []
        order = pending if repeat % 2 == 0 else list(reversed(pending))
        for engine in order:
            result = trial(engine, games, 100, False, f'trial-{repeat + 1:02d}', args.cpu, args.output, args.warmup)
            pair.append(result)
            trials.append(result)
            counts[engine] += 1
            timed_seconds[engine] += result['seconds']
        assert len({result['outcome_sha256'] for result in pair}) == 1
        repeat += 1
    assert len({result['outcome_sha256'] for result in trials}) == 1
    summary = {'games_per_trial': games, 'repeats': args.repeats, 'cpu': args.cpu, 'engines': {}}
    for engine in engines:
        rows = [r for r in trials if r['engine'] == engine]
        rates = [r['games_per_second'] for r in rows]
        summary['engines'][engine] = {
            'games': sum(r['games'] for r in rows),
            'trials': len(rows),
            'total_timed_seconds': sum(r['seconds'] for r in rows),
            'aggregate_games_per_second': sum(r['games'] for r in rows) / sum(r['seconds'] for r in rows),
            'median_games_per_second': statistics.median(rates), 'min_games_per_second': min(rates), 'max_games_per_second': max(rates),
            'mean_turns': rows[0]['mean_turns'], 'mean_decisions': rows[0]['decisions'] / games,
            'max_observed_threads': max(r['max_observed_threads'] for r in rows),
            'outcomes_identical_across_repeats': len({r['outcome_sha256'] for r in rows}) == 1,
        }
    if 'rustmage' in engines:
        for engine in engines:
            if engine != 'rustmage':
                summary['rustmage_speedup_over_' + engine] = summary['engines']['rustmage']['aggregate_games_per_second'] / summary['engines'][engine]['aggregate_games_per_second']
    summary['load_after'] = os.getloadavg()
    summary['finished_utc'] = time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime())
    (args.output / 'summary.json').write_text(json.dumps(summary, indent=2) + '\n')
    (args.output / 'trials.json').write_text(json.dumps(trials, indent=2) + '\n')
    print(json.dumps({'completed': summary}), flush=True)

if __name__ == '__main__':
    main()
