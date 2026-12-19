#!/usr/bin/env python3
"""Run the frozen two-seat search benchmark in an unpacked Verda bundle."""
import argparse
import gzip
import hashlib
import json
import os
import platform
import resource
import shutil
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import report

ROOT = Path(__file__).resolve().parent
CONTROL = ROOT / "control"
BINARY = ROOT / "bin" / "belief-search"


def dump(path, value):
    path.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n", encoding="utf8")


def config(workers, deals):
    # Always derive the candidate from the immutable opponent's full profile.
    cfg = json.loads((CONTROL / "control.json").read_bytes())
    cfg.update(control_opponent="control", workers=workers, deals=deals, schedule_seed=report.SEED)
    return cfg


def preflight():
    if platform.system() != "Linux" or platform.machine() != "x86_64":
        raise ValueError("expected x86-64 Linux")
    if "avx2" not in Path("/proc/cpuinfo").read_text().split():
        raise ValueError("this build needs an x86-64-v3 CPU with AVX2")
    subprocess.run(["sha256sum", "--check", "--quiet", "SHA256SUMS"], check=True)
    for workers in (48, 96):
        if json.loads(Path(f"configs/{workers}.json").read_bytes()) != config(workers, report.DEALS):
            raise ValueError("configuration differs from the benchmark")
    subprocess.run([BINARY, "verify-engine"], check=True)
    subprocess.run([BINARY, "verify-control", "control"], check=True)
    subprocess.run([BINARY, "cases", "control/assets", "control/outcome-v1"], check=True)


def sample_pss(pid):
    """Total proportional memory for the supervisor and live game children."""
    try:
        children = Path(f"/proc/{pid}/task/{pid}/children").read_text().split()
    except OSError:
        return 0
    total = 0
    for p in [pid, *children]:
        try:
            with open(f"/proc/{p}/smaps_rollup") as data:
                for line in data:
                    if line.startswith("Pss:"):
                        total += int(line.split()[1])
                        break
        except OSError:
            pass  # A child can finish before we read its counters.
    return total


def cpu_time():
    r = resource.getrusage(resource.RUSAGE_CHILDREN)
    return r.ru_utime + r.ru_stime


def measure(panel, cfg_file, workers):
    command = [BINARY, "run", "control/assets", "control/family-decks.json",
               "control/outcome-v1", cfg_file, panel]
    started = datetime.now(timezone.utc).isoformat()
    t0, cpu0 = time.monotonic(), cpu_time()
    peak = 0
    with subprocess.Popen(command) as process:
        try:
            while process.poll() is None:
                peak = max(peak, sample_pss(process.pid))
                try:
                    process.wait(timeout=5)
                except subprocess.TimeoutExpired:
                    continue
            if process.returncode:
                raise subprocess.CalledProcessError(process.returncode, command)
        except BaseException:
            process.terminate()
            raise
    elapsed, cpu = time.monotonic() - t0, cpu_time() - cpu0
    model = next((x.split(":", 1)[1].strip() for x in Path("/proc/cpuinfo").read_text().splitlines()
                  if x.startswith("model name")), "unknown")
    dump(panel / "telemetry.json", dict(
        started_utc=started, wall_seconds=elapsed, cpu_seconds=cpu,
        cpu_percent=100 * cpu / elapsed, peak_pss_kib=peak or None,
        peak_rss_kib=json.loads((panel / "result.json").read_bytes())["peak_kib_max_child"],
        logical_cpus=len(os.sched_getaffinity(0)), cpu_model=model, workers=workers,
        kernel=platform.release(), libc=platform.libc_ver(), build=Path("build.txt").read_text().splitlines(),
    ))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--plan", action="store_true", help="write the two configs without playing")
    mode.add_argument("--check", action="store_true", help="verify the bundle and run engine cases")
    mode.add_argument("--smoke", action="store_true", help="four games only, with up to four workers")
    mode.add_argument("--workers", nargs="+", type=int, choices=(24, 48, 96),
                      help="play 2,500 games per named worker count, e.g. --workers 96")
    parser.add_argument("output", type=Path, nargs="?", help="fresh output directory")
    args = parser.parse_args()
    if args.check != (args.output is None):
        parser.error("give a fresh output directory unless using --check")
    if args.workers and len(set(args.workers)) != len(args.workers):
        parser.error("--workers needs unique worker counts")
    cpus = len(os.sched_getaffinity(0))
    out = args.output.resolve() if args.output else None
    os.chdir(ROOT)
    os.environ["LD_LIBRARY_PATH"] = str(BINARY.parent)
    if args.plan:
        out.mkdir(parents=True)
        for workers in (48, 96):
            dump(out / f"{workers}.json", config(workers, report.DEALS))
        return
    workers_list = [min(4, cpus)] if args.smoke else (args.workers or [])
    if 96 in workers_list and cpus < 96:
        parser.error(f"only {cpus} logical CPUs visible, use a 96-vCPU host for this comparison")
    start = time.monotonic()
    preflight()
    if args.check:
        return
    out.mkdir(parents=True)
    panels = []
    deals = 1 if args.smoke else report.DEALS
    for workers in workers_list:
        cfg = out / f"{workers}.json"
        dump(cfg, config(workers, deals))
        panel = out / f"w{workers}"
        print(f"Starting {4 * deals} games with {workers} workers", flush=True)
        measure(panel, cfg, workers)
        panels.append(panel)
        reports = report.compare(panels, deals)
        stats = reports[-1]
        if stats["binary"] != hashlib.sha256(BINARY.read_bytes()).hexdigest():
            raise ValueError("unexpected executable hash")
        report.display(stats)
        dump(out / "report.json", reports)
        # Keep the raw log for native parity checks. Only the compressed copy travels back.
        with (panel / "games.jsonl").open("rb") as src, gzip.open(panel / "games.jsonl.gz", "wb", compresslevel=1) as dst:
            shutil.copyfileobj(src, dst)
        (panel / "complete").touch()
        print(f"Verified {panel.name}, ready for download", flush=True)
    dump(out / "finished.json", dict(wall_seconds=time.monotonic()-start, deals=deals, workers=workers_list))
    print("Benchmark complete", flush=True)


if __name__ == "__main__":
    try:
        main()
    except (ValueError, OSError, subprocess.CalledProcessError) as e:
        sys.exit(f"Benchmark failed: {e}")
