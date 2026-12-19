"""Supervise only a disposable memory probe; never operates production runs."""
import argparse, atexit, fcntl, json, os, signal, subprocess, sys, time
from pathlib import Path


def memory():
    d = dict(line.split(':', 1) for line in Path('/proc/meminfo').read_text().splitlines())
    return {k: int(d[k].split()[0]) * 1024 for k in ('MemTotal', 'MemAvailable', 'SwapTotal', 'SwapFree')}


def write(path, value):
    tmp = path.with_suffix(path.suffix + '.tmp')
    tmp.write_text(json.dumps(value, indent=2) + '\n')
    tmp.replace(path)


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--root', type=Path, required=True)
    p.add_argument('--games', type=int, required=True)
    p.add_argument('--mode', choices=('fast', 'full'), default='fast')
    p.add_argument('--interning', choices=('repeated', 'block-isolated'), default='block-isolated')
    a = p.parse_args()
    launch = json.loads((a.root / 'launch.json').read_text())
    case = a.root / f'{a.games}-{a.mode}-{a.interning}'
    case.mkdir(exist_ok=False)
    with (a.root / 'probe.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        before = memory()
        if before['MemAvailable'] < 3 * 1024**3:
            raise RuntimeError('Insufficient idle memory for disposable probe admission')
        env = dict(os.environ, **launch['environment'])
        env['PYTHONDONTWRITEBYTECODE'] = '1'
        command = [launch['remote']['venv_python'], '-u', str(a.root / 'probe.py'),
                   '--launch', str(a.root / 'launch.json'), '--output', str(case / 'worker'),
                   '--games', str(a.games), '--mode', a.mode, '--interning', a.interning]
        started = time.monotonic()
        state = dict(command=command, status='running', games=a.games, mode=a.mode,
                     interning=a.interning, initial_memory=before, min_available=before['MemAvailable'],
                     max_probe_rss=0, swap_growth=0, max_gpu_used_mib=0)
        with (case / 'stdout.log').open('w') as stdout, (case / 'stderr.log').open('w') as stderr:
            child = subprocess.Popen(command, stdout=stdout, stderr=stderr, env=env,
                                     cwd=launch['project'], start_new_session=True)
            state['pid'] = child.pid
            def cleanup():
                if child.poll() is None:
                    os.killpg(child.pid, signal.SIGTERM)
                    try: child.wait(timeout=5)
                    except subprocess.TimeoutExpired:
                        os.killpg(child.pid, signal.SIGKILL); child.wait(timeout=10)
            atexit.register(cleanup)
            def interrupted(signum, frame):
                if child.poll() is None:
                    os.killpg(child.pid, signal.SIGTERM)
                    try: child.wait(timeout=5)
                    except subprocess.TimeoutExpired:
                        os.killpg(child.pid, signal.SIGKILL); child.wait(timeout=10)
                state.update(status='stopped', stop_reason='supervisor_signal',
                             signal=signum, exit_code=child.returncode)
                write(case / 'guard-status.json', state)
                raise SystemExit(128 + signum)
            for signum in (signal.SIGINT, signal.SIGTERM, signal.SIGHUP):
                signal.signal(signum, interrupted)
            last_gpu = last_status = 0
            with (case / 'resources.jsonl').open('w') as history:
                while child.poll() is None:
                    elapsed = time.monotonic() - started
                    mem = memory()
                    sample = dict(elapsed_seconds=elapsed, memory=mem)
                    try:
                        d = dict(line.split(':', 1) for line in Path(f'/proc/{child.pid}/status').read_text().splitlines() if ':' in line)
                        sample['rss_bytes'] = int(d.get('VmRSS', '0').split()[0]) * 1024
                        sample['peak_rss_bytes'] = int(d.get('VmHWM', '0').split()[0]) * 1024
                    except (FileNotFoundError, ProcessLookupError):
                        pass
                    if elapsed - last_gpu >= 2:
                        try:
                            r = subprocess.run(['nvidia-smi', '--query-gpu=memory.used', '--format=csv,noheader,nounits'], capture_output=True, text=True, timeout=2)
                            if r.returncode == 0:
                                sample['gpu_used_mib'] = int(r.stdout.strip().splitlines()[0])
                                state['max_gpu_used_mib'] = max(state['max_gpu_used_mib'], sample['gpu_used_mib'])
                        except (subprocess.TimeoutExpired, OSError, ValueError) as error:
                            sample['gpu_query_error'] = str(error)
                        last_gpu = elapsed
                    state['min_available'] = min(state['min_available'], mem['MemAvailable'])
                    state['max_probe_rss'] = max(state['max_probe_rss'], sample.get('peak_rss_bytes', 0))
                    state['swap_growth'] = max(state['swap_growth'], before['SwapFree'] - mem['SwapFree'])
                    state['elapsed_seconds'] = elapsed
                    history.write(json.dumps(sample) + '\n')
                    if elapsed - last_status >= 2:
                        history.flush(); write(case / 'guard-status.json', state); last_status = elapsed
                    reason = ('physical_memory_headroom' if mem['MemAvailable'] < 1536 * 1024**2 else
                              'new_swap_pressure' if state['swap_growth'] > 256 * 1024**2 else
                              'probe_timeout' if elapsed > 1800 else None)
                    if reason:
                        state['stop_reason'] = reason
                        os.killpg(child.pid, signal.SIGTERM)
                        try: child.wait(timeout=5)
                        except subprocess.TimeoutExpired:
                            os.killpg(child.pid, signal.SIGKILL); child.wait(timeout=10)
                        break
                    time.sleep(.2)
            state.update(status='stopped' if state.get('stop_reason') else 'exited',
                         exit_code=child.wait(), elapsed_seconds=time.monotonic() - started,
                         final_memory=memory())
            write(case / 'guard-status.json', state)
            print(json.dumps(state), flush=True)


if __name__ == '__main__':
    main()
