"""Stage the merged runtime patch and start the authorized guarded continuation."""
import argparse
import base64
import hashlib
import json
from pathlib import Path
import shlex
import subprocess


HERE = Path(__file__).resolve().parent
BENCH = HERE.parent
REPO = BENCH.parents[2]
BASE_COMMIT = 'eba324ee9ab8dd26ae34d9e788f54910c7288468'
PATCH_COMMIT = 'd5fe52faf096ce659cfe4701a87f4613dcad939a'
MERGE_COMMIT = 'd9277a1371b945bc3faa5abe1380ac75cf1f5fd0'
PR = 'https://github.com/altf4/patchwork_automaton/pull/1'


def read(path):
    return json.loads(path.read_bytes())


def put(path, data):
    with path.open('xb') as stream:
        stream.write(data)


def ssh(launch, argv, *, data=None, timeout=600):
    return subprocess.run(launch['remote']['ssh_argv_prefix'] + [shlex.join(argv)],
                          input=data, capture_output=True, timeout=timeout)


def remote_action(launch, action, **request):
    result = ssh(launch, [launch['remote']['venv_python'], '-c', (HERE / 'stage_remote.py').read_text()],
                 data=json.dumps(dict(old=launch, action=action, **request)).encode(), timeout=900)
    put(HERE / (action + '.stdout.json'), result.stdout)
    put(HERE / (action + '.stderr.log'), result.stderr)
    if result.returncode:
        raise RuntimeError(result.stderr[-9000:].decode(errors='replace'))
    return json.loads(result.stdout)


def fetch(launch, remote_path, local_path, expected=None):
    result = ssh(launch, ['cat', remote_path], timeout=120)
    result.check_returncode()
    if expected and hashlib.sha256(result.stdout).hexdigest() != expected:
        raise ValueError('Fetched recovery artifact changed: ' + remote_path)
    put(local_path, result.stdout)
    return result.stdout


def stage():
    original = BENCH / 'launch.json'
    old = read(original)
    if old.get('inference_recovery') is not None:
        raise ValueError('The authorized replacement is already staged or adopted')
    state = read(BENCH / 'monitor-state.json')
    incident = read(BENCH / 'inference-ipc-investigation-v1/preservation-receipt.json')
    disposition = state['last_alert']['disposition']
    parents = subprocess.check_output(['git', 'show', '-s', '--format=%P', MERGE_COMMIT],
                                      cwd=REPO, text=True).split()
    if parents != [BASE_COMMIT, PATCH_COMMIT]:
        raise ValueError('The merged PR does not contain the validated patch')
    git = ['git', 'diff', '--no-ext-diff']
    patch = subprocess.check_output([*git, '--binary', BASE_COMMIT, MERGE_COMMIT], cwd=REPO)
    paths = subprocess.check_output([*git, '--name-only', BASE_COMMIT, MERGE_COMMIT],
                                    cwd=REPO, text=True).splitlines()
    if not patch or not paths or any(not path.startswith(('src/patchwork_automaton/', 'tests/'))
                                    for path in paths):
        raise ValueError('Unexpected merged runtime patch scope')
    put(HERE / 'launch-before.json', original.read_bytes())
    put(HERE / 'merged-runtime.patch', patch)
    staged = remote_action(old, 'stage', preservation_sha256=incident['preservation_sha256'],
        disposition_sha256=disposition['sha256'], diagnostic_files=disposition['diagnostic_files'],
        patch=base64.b64encode(patch).decode(), patch_sha256=hashlib.sha256(patch).hexdigest(),
        patch_files=paths, patch_commit=PATCH_COMMIT, merge_commit=MERGE_COMMIT, pull_request=PR,
        authorization='User approved restarting the run after the 10,000-game replacement was proposed.',
        ops={p.name: base64.b64encode(p.read_bytes()).decode() for p in (HERE / 'ops').glob('*.py')})
    if staged.get('passed') is not True or staged['retained_head_to_head_games'] != 10000:
        raise ValueError('Guarded recovery admission did not pass')
    fetch(old, staged['launch'], HERE / 'staged-launch.json', staged['launch_sha256'])
    record = json.loads(fetch(old, staged['record'], HERE / 'amendment.json', staged['sha256']))
    for path in (record['validation'], record['training_reaudit']):
        fetch(old, path, HERE / Path(path).name, record['evidence_files'][path])
    print(json.dumps(staged, indent=2))


def start():
    old = read(HERE / 'launch-before.json')
    original = BENCH / 'launch.json'
    if read(original) != old:
        raise ValueError('Local authoritative launch changed after staging')
    staged = read(HERE / 'stage.stdout.json')
    candidate = (HERE / 'staged-launch.json').read_bytes()
    if hashlib.sha256(candidate).hexdigest() != staged['launch_sha256']:
        raise ValueError('Staged launch bytes changed')
    receipt = remote_action(old, 'start', launch_sha256=staged['launch_sha256'])
    if receipt.get('status') != 'started' or receipt['launch_sha256'] != staged['launch_sha256']:
        raise ValueError('Guard launch receipt differs from the approved candidate')
    temporary = original.with_name('launch.json.ipc-recovery')
    put(temporary, candidate)
    temporary.replace(original)
    print(json.dumps(receipt, indent=2))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action', choices=('stage', 'start'))
    {'stage': stage, 'start': start}[parser.parse_args().action]()
