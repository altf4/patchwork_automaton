"""Guarded one-shot wrapper for the offline actor signal diagnostic."""
import argparse
from datetime import datetime, timezone
import fcntl
import hashlib
import json
import os
from pathlib import Path
import subprocess


def read(path):
    return json.loads(Path(path).read_text())


def sha(path):
    with Path(path).open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def verify(pins):
    for name, expected in pins.items():
        if sha(name) != expected:
            raise ValueError('Preserved artifact changed: ' + name)
    return len(pins)


def write(path, value):
    with Path(path).open('x') as stream:
        json.dump(value, stream, indent=2, sort_keys=True, allow_nan=False)
        stream.write('\n')
        stream.flush()
        os.fsync(stream.fileno())


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--launch', type=Path, required=True)
    args = parser.parse_args()
    launch = read(args.launch)
    root = Path(launch['output'])
    locks = []
    pins = {}
    with (root / 'run.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        try:
            for name in launch['read_locks']:
                stream = open(name, 'r')
                fcntl.flock(stream, fcntl.LOCK_SH | fcntl.LOCK_NB)
                locks.append(stream)
            if sha(launch['preservation_manifest']) != launch['preservation_sha256']:
                raise ValueError('Preservation manifest changed')
            pins.update(read(launch['preservation_manifest']))
            pins[launch['preservation_manifest']] = launch['preservation_sha256']
            pins.update(launch['operation_hashes'])
            before = verify(pins)
            print(json.dumps(dict(phase='preservation_verified', files=before)), flush=True)
            for number, phase in enumerate(launch['phases']):
                receipt = root / 'launch-v1' / f"phase-{number:02d}-{phase['name']}.json"
                if receipt.exists():
                    raise ValueError('Completed phase must not be repeated: ' + phase['name'])
                start = datetime.now(timezone.utc).isoformat()
                print(json.dumps(dict(phase=phase['name'], status='starting')), flush=True)
                subprocess.run(phase['command'], check=True, timeout=phase['timeout_seconds'])
                write(receipt, dict(name=phase['name'], status='complete', started_at=start,
                                   finished_at=datetime.now(timezone.utc).isoformat()))
            result = read(root / 'results-v1/result.json')
            if not result['passed'] or result['new_games'] != 0 or result['production_updates'] != 0:
                raise ValueError('Invalid final diagnostic declaration')
            after = verify(pins)
            audit = dict(status='passed', before_files=before, after_files=after,
                         original_experiment_unchanged=True,
                         result_sha256=sha(root / 'results-v1/result.json'),
                         completed_at=datetime.now(timezone.utc).isoformat())
            write(root / 'preservation-audit.json', audit)
            print(json.dumps(audit), flush=True)
        except BaseException as error:
            try:
                preservation = dict(unchanged=True, verified_files=verify(pins))
            except BaseException as audit_error:
                preservation = dict(unchanged=False, error=repr(audit_error))
            write(root / 'failure.json', dict(error=repr(error), preservation=preservation,
                                            timestamp=datetime.now(timezone.utc).isoformat()))
            raise
        finally:
            for stream in locks:
                stream.close()


if __name__ == '__main__':
    main()
