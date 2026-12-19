"""One explicit guarded recovery; preserve the stopped run and completed games."""
import argparse
from datetime import datetime, timezone
import fcntl
import hashlib
import json
from pathlib import Path
import subprocess


def sha(path):
    with Path(path).open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def verify(pins):
    for name, digest in pins.items():
        if sha(name) != digest:
            raise ValueError('Preserved file changed: ' + name)
    return len(pins)


def write(path, value):
    with Path(path).open('x') as stream:
        json.dump(value, stream, indent=2, allow_nan=False)
        stream.write('\n')
        stream.flush()
        __import__('os').fsync(stream.fileno())


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--launch', type=Path, required=True)
    args = parser.parse_args()
    launch = json.loads(args.launch.read_text())
    recovery = launch['recovery']
    root, control = Path(launch['output']), Path(recovery['control'])
    locks = []
    pins = {}
    with (root / 'run.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        try:
            for name in launch['read_locks']:
                stream = open(name, 'r')
                fcntl.flock(stream, fcntl.LOCK_SH | fcntl.LOCK_NB)
                locks.append(stream)
            for manifest, digest in ((launch['preservation_manifest'], launch['preservation_sha256']),
                    (recovery['preserved_manifest'], recovery['preserved_sha256'])):
                if sha(manifest) != digest:
                    raise ValueError('Recovery preservation manifest changed')
                pins.update(json.loads(Path(manifest).read_text()))
                pins[str(manifest)] = digest
            if sha(recovery['amendment']) != recovery['amendment_sha256']:
                raise ValueError('Recovery amendment changed')
            pins[recovery['amendment']] = recovery['amendment_sha256']
            pins.update(launch['operation_hashes'])
            before = verify(pins)
            print(json.dumps(dict(phase='recovery_preservation_verified', files=before)), flush=True)
            for number, phase in enumerate(launch['phases']):
                receipt = control / f"phase-{number:02d}-{phase['name']}.json"
                if receipt.exists():
                    raise ValueError('Recovery phase already executed; never blindly rerun')
                start = datetime.now(timezone.utc)
                print(json.dumps(dict(phase=phase['name'], status='starting')), flush=True)
                subprocess.run(phase['command'], check=True, timeout=phase['timeout_seconds'])
                write(receipt, dict(name=phase['name'], status='complete',
                    started_at=start.isoformat(), finished_at=datetime.now(timezone.utc).isoformat()))
            after = verify(pins)
            audit = dict(status='passed', before_files=before, after_files=after,
                original_experiment_unchanged=True, stopped_attempt_unchanged=True,
                selected_output=recovery['selected_output'],
                finished_at=datetime.now(timezone.utc).isoformat())
            write(control / 'preservation-audit.json', audit)
            print(json.dumps(audit), flush=True)
        except BaseException as error:
            try:
                preservation = dict(unchanged=True, verified_files=verify(pins))
            except BaseException as audit_error:
                preservation = dict(unchanged=False, error=repr(audit_error))
            write(control / 'failure.json', dict(error=repr(error), preservation=preservation,
                timestamp=datetime.now(timezone.utc).isoformat()))
            raise
        finally:
            for stream in locks:
                stream.close()


if __name__ == '__main__':
    main()
