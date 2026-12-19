"""Guard child: protect completed experiments and execute one disposable probe."""
import argparse
from datetime import datetime, timezone
import fcntl
import hashlib
import json
from pathlib import Path
import subprocess
import sys


def sha(path):
    with Path(path).open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def verify(manifest):
    rows = json.loads(Path(manifest).read_text())
    for name, digest in rows.items():
        if sha(name) != digest:
            raise ValueError('Preserved file changed: ' + name)
    return len(rows)


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--launch', required=True)
    a = p.parse_args()
    launch = json.loads(Path(a.launch).read_text())
    base = Path(launch['output'])
    locks = []
    with (base/'run.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        try:
            for filename in launch['read_locks']:
                stream = open(filename, 'r')
                fcntl.flock(stream, fcntl.LOCK_SH | fcntl.LOCK_NB)
                locks.append(stream)
            assert sha(launch['preservation_manifest']) == launch['preservation_sha256']
            before = verify(launch['preservation_manifest'])
            print(json.dumps({'phase':'preservation_verified','files':before}), flush=True)
            subprocess.run(launch['probe_command'], check=True, timeout=3*3600)
            after = verify(launch['preservation_manifest'])
            result = dict(status='passed', before_files=before, after_files=after,
                          original_experiment_unchanged=True,
                          finished_at=datetime.now(timezone.utc).isoformat())
            with (base/'preservation-audit.json').open('x') as stream:
                json.dump(result, stream, indent=2)
            print(json.dumps(result), flush=True)
        except BaseException as exc:
            try:
                count = verify(launch['preservation_manifest'])
                preservation = dict(unchanged=True, verified_files=count)
            except BaseException as audit_error:
                preservation = dict(unchanged=False, error=repr(audit_error))
            with (base/'failure.json').open('x') as stream:
                json.dump(dict(error=repr(exc), preservation=preservation,
                               timestamp=datetime.now(timezone.utc).isoformat()), stream, indent=2)
            raise
        finally:
            for stream in locks:
                stream.close()


if __name__ == '__main__':
    main()
