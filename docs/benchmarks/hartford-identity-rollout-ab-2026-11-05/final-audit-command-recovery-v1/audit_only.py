"""Audit finished panels using the guard's canonical command digest."""
from contextlib import ExitStack
import fcntl
import hashlib
import json
import os
from pathlib import Path
import sys


ORIGINAL = "    if (guard.get('command_sha256') != sha(Path(launch['control']) / 'command.json')\n"
CORRECTED = """    command_file = Path(launch['control']) / 'command.json'
    command = read(command_file)
    if (guard.get('command_file') != str(command_file.resolve())
            or guard.get('command') != command or command != launch['command_argv']
            or guard.get('command_sha256') != value_sha(command)
            or sha(command_file) != launch['preserved_files'][str(command_file)]
"""


def corrected_source(source):
    if source.count(ORIGINAL) != 1:
        raise ValueError('Expected one original command digest check')
    return source.replace(ORIGINAL, CORRECTED)


def main():
    launch_path, comparison = sys.argv[1:]
    launch = json.loads(Path(launch_path).read_text())
    project = Path(launch['project'])
    evaluator = Path(launch['evaluations'][comparison]['script'])
    source = evaluator.read_bytes()
    original_sha = hashlib.sha256(source).hexdigest()
    if original_sha != launch['source_hashes'][str(evaluator.relative_to(project))]:
        raise ValueError('Original frozen evaluator changed')
    guard = json.loads((Path(launch['guard']) / 'guard-status.json').read_text())
    try:
        os.killpg(guard['process_group'], 0)
    except ProcessLookupError:
        pass
    else:
        raise RuntimeError('The original suite process group is still present')

    updated = corrected_source(source.decode())
    sys.path.insert(0, str(evaluator.parent))
    namespace = {'__name__': 'hartford_endpoint_audit', '__file__': str(evaluator)}
    exec(compile(updated, str(evaluator), 'exec'), namespace)
    with ExitStack() as locks:
        paths = [Path(launch['output']) / 'orchestrator.lock']
        paths.extend(Path(arm['output']) / 'run.lock' for arm in launch['arms'].values())
        for path in paths:
            stream = locks.enter_context(path.open('r'))
            fcntl.flock(stream, fcntl.LOCK_SH | fcntl.LOCK_NB)
        result = namespace['audit'](launch, comparison)
    result['audit']['guard_command_verification'] = dict(
        command_sha256=guard['command_sha256'], frozen_evaluator_sha256=original_sha,
        read_only_evaluator_sha256=hashlib.sha256(updated.encode()).hexdigest())
    print(json.dumps(result, allow_nan=False))


if __name__ == '__main__':
    main()
