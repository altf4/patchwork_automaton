"""Reduce compiler worker parallelism, while retaining the mandatory outer guard.

Abort before the cgroup's hard limit if serial compilation is still too large.
This changes build scheduling, not code-generation options or game behavior.
"""
import os
from pathlib import Path
import signal
import subprocess
import sys
import time

os.sched_setaffinity(0, {min(os.sched_getaffinity(0))})
relative = next(line.split(':', 2)[2] for line in Path('/proc/self/cgroup').read_text().splitlines() if line.startswith('0::'))
group = Path('/sys/fs/cgroup') / relative.lstrip('/')
assert int((group / 'memory.max').read_text()) <= 6 * 1024 ** 3, 'Must run under resource_guard.py'
process = subprocess.Popen(sys.argv[1:], start_new_session=True)
while process.poll() is None:
    if int((group / 'memory.current').read_text()) > int(5.35 * 1024 ** 3):
        print('Stopping compilation before the hard memory limit.', file=sys.stderr, flush=True)
        os.killpg(process.pid, signal.SIGTERM)
        try:
            process.wait(timeout=3)
        except subprocess.TimeoutExpired:
            os.killpg(process.pid, signal.SIGKILL)
            process.wait()
        sys.exit(75)
    time.sleep(0.1)
sys.exit(process.returncode)
