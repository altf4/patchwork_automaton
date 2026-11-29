import hashlib
import json
from pathlib import Path
import shutil
import sys
import tarfile

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))
import repair_experiment_f_encoding as repair


def digest(data):
    return hashlib.sha256(data).hexdigest()


@pytest.fixture
def stopped_run(tmp_path, monkeypatch):
    # Use the archived Control release: the private trainer differs from the development tree.
    repo = Path(__file__).resolve().parents[1]
    base = next((p for p in repo.parents if (p / 'outputs/hartford-experiment-e-20261127/release/training.tar.gz').is_file()), None)
    if base is None:
        pytest.skip('Requires original universal training release')
    original = tmp_path / 'bench/original/project'
    control = tmp_path / 'bench/base-models/experiment-e-round-0050'
    control.mkdir(parents=True)
    patch = control / 'universal-parent.patch'
    shutil.copyfile(base / 'replays/numpy/base-models/experiment-e-round-0050/universal-parent.patch', patch)
    root = tmp_path / 'F'
    work = root / 'universal-ppo'
    run = work / 'rl'
    project = work / 'project'
    sources = {}
    with tarfile.open(base / 'outputs/hartford-experiment-e-20261127/release/training.tar.gz') as src:
        for name in repair.NATIVE_FILES:
            contents = src.extractfile(name).read()
            for folder in (original, project):
                path = folder / name
                path.parent.mkdir(parents=True, exist_ok=True)
                path.write_bytes(contents)
            sources[name] = digest(contents)
    import subprocess
    subprocess.run(['patch', '-s', '-p1', '-i', str(patch)], cwd=project, check=True)
    sources[repair.ADMISSION] = repair.sha(project / repair.ADMISSION)
    sources[repair.PROJECTOR] = digest(b'previous projector')
    (project / repair.PROJECTOR).write_bytes(b'previous projector')
    def anchor(key, path, contents):
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(contents)
        monkeypatch.setattr(repair, key, digest(contents))
    anchor('MANIFEST_SHA', run / 'manifest.json', json.dumps({'source': sources}).encode())
    anchor('PROTOCOL_SHA', work / 'rl-protocol.json', b'{}')
    anchor('CHECKPOINT_SHA', run / 'checkpoints/round-0004/policy.keras', b'saved-checkpoint')
    repair.pin(run / 'report.json', {'checkpoints': {str(i): {'policy.keras': repair.CHECKPOINT_SHA} for i in range(5)}})
    rollout = run / 'rollouts/round-0005'
    anchor('ROUND_SCHEDULE_SHA', rollout / 'schedule.json', b'[{"index":4704}]')
    anchor('FAILED_RESULT_SHA', rollout / 'results/game-004704.json', b'original failure')
    anchor('FAILED_HANDOFF_SHA', rollout / 'handoffs/game-4704.json', b'original handoff')
    index = {'4704': [repair.FAILED_RESULT_SHA, repair.FAILED_HANDOFF_SHA]}
    monkeypatch.setattr(repair, 'ROLLOUT_INDEX_SHA', digest((json.dumps(index, indent=2, sort_keys=True) + '\n').encode()))
    return root, original


def test_installs_once_and_remains_verifiable_after_trajectory_cleanup(stopped_run):
    root, original = stopped_run
    work = root / 'universal-ppo'
    run = work / 'rl'
    changed = repair.install(root, original)
    assert set(changed) == set(repair.NATIVE_FILES) | {repair.PROJECTOR}
    assert (run / 'rollouts/round-0005/results/game-004704.json').read_bytes() == b'original failure'
    assert repair.sha(run / 'manifest.json') == repair.MANIFEST_SHA
    assert repair.sha(work / 'rl-protocol.json') == repair.PROTOCOL_SHA
    for name in repair.NATIVE_FILES:
        compile((work / 'project' / name).read_bytes(), name, 'exec')
    shutil.rmtree(run / 'rollouts')
    assert repair.install(root, original) == changed
    (work / 'project' / repair.PROJECTOR).write_bytes(b'unapproved source')
    with pytest.raises(ValueError, match='input changed'):
        repair.verify_installed(work, original)


def test_different_partial_round_is_rejected_before_install(stopped_run):
    root, original = stopped_run
    work = root / 'universal-ppo'
    (work / 'rl/rollouts/round-0005/results/game-004704.json').write_bytes(b'new bytes')
    with pytest.raises(ValueError, match='rollouts differ'):
        repair.install(root, original)
    assert not (work / 'rl' / repair.RECEIPT).exists()
    assert not (work / repair.RECEIPT_DIR).exists()
    assert (work / 'project' / repair.PROJECTOR).read_bytes() == b'previous projector'


def test_native_verifier_rejects_source_and_round_provenance_drift(stopped_run):
    import ast
    root, original = stopped_run
    work = root / 'universal-ppo'
    changes = repair.install(root, original)
    run = work / 'rl'
    # Exercise the actual patched verifier on the miniature receipt and checkpoint.
    tree = ast.parse((work / 'project' / repair.TRAINER).read_text())
    tree.body = [node for node in tree.body if isinstance(node, ast.FunctionDef)
                 and node.name in ('verify_recovery_receipts', 'verify_round_recoveries')]
    receipt = repair.read(run / repair.RECEIPT)
    receipt['manifest_sha256'] = 'd71c9097e0d6a032be7ce45cd7ed663913fca73030c9f1bf36090fb9b691a246'
    receipt['checkpoint_sha256'] = '752036328e13ee54a0088b980b592ecb514bd473f5778489104218d8f70b0686'
    (run / repair.RECEIPT).write_text(json.dumps(receipt))
    def fixture_digest(path):
        if path == run / 'manifest.json':
            return receipt['manifest_sha256']
        if path == run / 'checkpoints/round-0004/policy.keras':
            return receipt['checkpoint_sha256']
        return repair.sha(path)
    env = dict(read=repair.read, sha256=fixture_digest, ENCODER_KEY='encoder_recovery_sha256',
               ENCODER_RECEIPT=repair.RECEIPT, CPU_ADMISSION_RECEIPT='cpu', TRANSPORT_RECEIPT='transport',
               RECOVERY_RECEIPTS={'encoder_recovery_sha256': repair.RECEIPT})
    exec(compile(tree, str(work / 'project' / repair.TRAINER), 'exec'), env)
    manifest = repair.read(run / 'manifest.json')
    sources = dict(manifest['source'], **changes)
    report = repair.read(run / 'report.json')
    report['checkpoints']['4']['policy.keras'] = receipt['checkpoint_sha256']
    report['rounds'] = [{'round': 4}, {'round': 5, 'encoder_recovery_sha256': repair.sha(run / repair.RECEIPT)}]
    (run / 'report.json').write_text(json.dumps(report))
    verify = env['verify_recovery_receipts']
    assert verify(run, manifest, sources) == {'encoder_recovery_sha256': repair.sha(run / repair.RECEIPT)}
    with pytest.raises(ValueError, match='verified checkpoint or source change'):
        verify(run, manifest, dict(sources, **{repair.TRAINER:'unregistered'}))
    report['rounds'][1].pop('encoder_recovery_sha256')
    (run / 'report.json').write_text(json.dumps(report))
    with pytest.raises(ValueError, match='encoder provenance'):
        verify(run, manifest, sources)
