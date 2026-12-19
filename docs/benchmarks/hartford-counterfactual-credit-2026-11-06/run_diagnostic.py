"""One-shot guarded coordinator; preserve original experiments around all phases."""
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
    for path, digest in pins.items():
        if sha(path) != digest:
            raise ValueError('Protected artifact changed: ' + path)
    return len(pins)


def write(path, value):
    with Path(path).open('x') as stream:
        json.dump(value, stream, indent=2, sort_keys=True, allow_nan=False)
        stream.write('\n'); stream.flush(); os.fsync(stream.fileno())


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--launch', type=Path, required=True)
    args = parser.parse_args()
    launch = read(args.launch); root = Path(launch['output'])
    control = Path(launch.get('control', root / 'launch-v1'))
    failure_path = Path(launch.get('failure_path', root / 'failure.json'))
    locks = []; pins = {}; active = None
    with (root / 'run.lock').open('a') as owned:
        fcntl.flock(owned, fcntl.LOCK_EX | fcntl.LOCK_NB)
        try:
            for name in launch['read_locks']:
                stream = open(name, 'r')
                fcntl.flock(stream, fcntl.LOCK_SH | fcntl.LOCK_NB)
                locks.append(stream)
            if sha(launch['preservation_manifest']) != launch['preservation_sha256']:
                raise ValueError('Preservation inventory changed')
            pins.update(read(launch['preservation_manifest']))
            pins[launch['preservation_manifest']] = launch['preservation_sha256']
            pins.update(launch['operation_hashes'])
            before = verify(pins)
            print(json.dumps(dict(phase='preservation_verified', files=before)), flush=True)
            for index, phase in enumerate(launch['phases']):
                active = phase['name']
                receipt = control / f'phase-{index:02d}-{active}.json'
                if receipt.exists():
                    raise ValueError('Completed phase cannot be repeated: ' + active)
                verify(launch['operation_hashes'])
                started = datetime.now(timezone.utc).isoformat()
                print(json.dumps(dict(phase=active, status='starting')), flush=True)
                subprocess.run(phase['command'], check=True, timeout=phase['timeout_seconds'])
                write(receipt, dict(name=active, status='complete', started_at=started,
                                   finished_at=datetime.now(timezone.utc).isoformat()))
            from audit import audit_result
            scientific = audit_result(launch, require_guard_exit=False)
            if scientific['status'] != 'passed':
                raise ValueError('Final result audit failed')
            write(root / 'result-audit.json', scientific)
            after = verify(pins)
            preserved = dict(status='passed', before_files=before, after_files=after,
                original_experiment_unchanged=True, result_sha256=sha(launch['result_path']),
                result_audit_sha256=sha(root / 'result-audit.json'),
                completed_at=datetime.now(timezone.utc).isoformat())
            write(root / 'preservation-audit.json', preserved)
            print(json.dumps(preserved), flush=True)
        except BaseException as error:
            try:
                preservation = dict(unchanged=True, verified_files=verify(pins))
            except BaseException as nested:
                preservation = dict(unchanged=False, error=repr(nested))
            write(failure_path, dict(error=repr(error), phase=active,
                preservation=preservation, timestamp=datetime.now(timezone.utc).isoformat()))
            raise
        finally:
            for stream in locks:
                stream.close()


if __name__ == '__main__':
    main()
