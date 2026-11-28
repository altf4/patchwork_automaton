"""Install and verify Experiment F's round-four action encoding and per-game skip recovery."""
import argparse
from contextlib import ExitStack
import fcntl
import hashlib
import json
from pathlib import Path
import subprocess
import tempfile

from curriculum_d_coverage import atomic, pin, read, seal, sha

HERE = Path(__file__).resolve().parent
TRAINER = 'examples/train_native_ppo.py'
EVALUATOR = 'examples/evaluate_intermediate_rewards.py'
PROJECTOR = 'src/patchwork_automaton/replay/runtime_227.py'
ADMISSION = 'src/patchwork_automaton/replay/experiment_e_training.py'
PARENT_PATCH_SHA = '838e179c42f559f09d8cfdb6c14f8a28395652adfa123aea768c4da163da144b'
NATIVE_FILES = {
    ADMISSION: 'd2d082562c46e6ef29e7022dda3ac936342df977a14a885915526a7d05fa280e',
    TRAINER: '01ca3657917cbdc5d35440e4e7d1e73e3181398f1172578cacfea67c0e4579e0',
    EVALUATOR: '33489a612c85f52c65971eba6670f518bc2b90c3d8219f032a0ed3020fd20bd9',
}
PATCHES = ('experiment_f_encoder_recovery.patch', 'experiment_f_game_skip.patch')
RECEIPT = 'encoder-recovery.json'
RECEIPT_DIR = 'round-0005-recovery'
MANIFEST_SHA = 'd71c9097e0d6a032be7ce45cd7ed663913fca73030c9f1bf36090fb9b691a246'
PROTOCOL_SHA = '0150332553db32d515f511abd07950bf77eaae9031e4c449aa409493a0737aeb'
CHECKPOINT_SHA = '752036328e13ee54a0088b980b592ecb514bd473f5778489104218d8f70b0686'
PROJECTOR_SHA = 'dee5a9e3b774cf80b7ee26f92a453e97d711f8ca8b8eeba7096d844460a551a4'
ROUND_SCHEDULE_SHA = '06518032b5866a28a59991e751b52939f5e5855c8d655b0854d5a15c92c988e4'
ROLLOUT_INDEX_SHA = '690d2f602c6c4e2ef48961c7acdda28cea529c94f1989b569f0dbe704bccf03a'
FAILED_RESULT_SHA = 'd9d8262ef8f399a74f7a345e50e564c012ac18c4ea58548a23a3a24ac2bdaf1b'
FAILED_HANDOFF_SHA = '3f268507a34c11cb6c7d545501e5499ab51e5d8bf1dfc194008193282500a661'


def verified(path, expected):
    if sha(path) != expected:
        raise ValueError(f'Experiment F repair input changed: {path}')
    return path


def resilient_sources(original, *, parent_patch=None):
    """Build the private trainer, evaluator and projector for a new run or verified continuation."""
    original = Path(original)
    with tempfile.TemporaryDirectory() as tmp:
        staging = Path(tmp)
        for name in NATIVE_FILES:
            target = staging / name
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_bytes(verified(original / name, NATIVE_FILES[name]).read_bytes())
        if parent_patch is None:
            parent_patch = original.parents[1] / 'base-models/experiment-e-round-0050/universal-parent.patch'
        patches = [verified(parent_patch, PARENT_PATCH_SHA), *(HERE / name for name in PATCHES)]
        for patch in patches:
            subprocess.run(['patch', '--silent', '--batch', '--forward', '--fuzz=0', '-p1',
                            '-i', str(patch.resolve())], cwd=staging, check=True)
        updated = {name: (staging / name).read_bytes() for name in NATIVE_FILES}
    updated[PROJECTOR] = verified(HERE.parent / PROJECTOR, PROJECTOR_SHA).read_bytes()
    return updated


def replacements(work, original):
    """Rebuild the approved replacement bytes from the original release plus both reviewed patches."""
    run = work / 'rl'
    manifest = read(verified(run / 'manifest.json', MANIFEST_SHA))
    verified(work / 'rl-protocol.json', PROTOCOL_SHA)
    verified(run / 'checkpoints/round-0004/policy.keras', CHECKPOINT_SHA)
    if read(run / 'report.json')['checkpoints']['4']['policy.keras'] != CHECKPOINT_SHA:
        raise ValueError('Experiment F checkpoint history differs')
    if ((work / 'project').resolve() == original or (work / 'project').is_symlink()
            or run.is_symlink() or work.is_symlink()):
        raise ValueError('Encoder recovery requires the private Experiment F project')
    updated = resilient_sources(original)
    changes = {name: {'before': manifest['source'][name], 'after': hashlib.sha256(value).hexdigest()}
               for name, value in updated.items()}
    if any(change['before'] == change['after'] for change in changes.values()):
        raise ValueError('A registered Experiment F source repair has no effect')
    return updated, changes


def evidence(work, changes):
    directory = work / RECEIPT_DIR
    verified(directory / 'original-rollouts.json', ROLLOUT_INDEX_SHA)
    verified(directory / 'failed-result.json', FAILED_RESULT_SHA)
    verified(directory / 'failed-handoff.json', FAILED_HANDOFF_SHA)
    return dict(format='experiment-f-encoder-recovery-v1', after_round=4, experiment='Experiment F',
                manifest_sha256=MANIFEST_SHA, original_protocol_sha256=PROTOCOL_SHA,
                checkpoint_sha256=CHECKPOINT_SHA, schedule_sha256=ROUND_SCHEDULE_SHA,
                skipped_game=dict(round=5, index=4704, seed=832627004704, result_sha256=FAILED_RESULT_SHA,
                                  handoff_sha256=FAILED_HANDOFF_SHA),
                original_rollouts_sha256=ROLLOUT_INDEX_SHA, previously_completed_games=999,
                patches={name: sha(HERE / name) for name in PATCHES}, changes=changes)


def verify_installed(work, original):
    """Verify the durable recovery without relying on retained intermediate trajectories."""
    work, original = Path(work), Path(original)
    _, changes = replacements(work, original)
    if read(work / 'rl' / RECEIPT) != evidence(work, changes):
        raise ValueError('Experiment F recovery receipt differs')
    for name, change in changes.items():
        verified(work / 'project' / name, change['after'])
    return {name: change['after'] for name, change in changes.items()}


def preserve_rollouts(work):
    directory = work / 'rl/rollouts/round-0005'
    schedule = read(verified(directory / 'schedule.json', ROUND_SCHEDULE_SHA))
    index = {}
    for game in schedule:
        i = game['index']
        result = directory / 'results' / f'game-{i:06}.json'
        handoff = directory / 'handoffs' / f'game-{i}.json'
        index[str(i)] = [sha(result), sha(handoff)]
    archive = work / RECEIPT_DIR
    data = (json.dumps(index, indent=2, sort_keys=True) + '\n').encode()
    if hashlib.sha256(data).hexdigest() != ROLLOUT_INDEX_SHA:
        raise ValueError('Original round-five rollouts differ from the audited receipts')
    seal(archive / 'original-rollouts.json', data)
    for name, source, digest in (
            ('failed-result.json', 'results/game-004704.json', FAILED_RESULT_SHA),
            ('failed-handoff.json', 'handoffs/game-4704.json', FAILED_HANDOFF_SHA)):
        seal(archive / name, verified(directory / source, digest).read_bytes())


def install(root, original):
    work = root / 'universal-ppo'
    project = work / 'project'
    run = work / 'rl'
    with ExitStack() as held:
        for path in (root / 'pipeline.lock', work / 'rl.lock', run / 'run.lock'):
            f = held.enter_context(path.open('a'))
            fcntl.flock(f, fcntl.LOCK_EX | fcntl.LOCK_NB)
        if (run / RECEIPT).exists():
            return verify_installed(work, original)
        updated, changes = replacements(work, original)
        if set(read(run / 'report.json')['checkpoints']) != {str(i) for i in range(5)}:
            raise ValueError('Repair must first be installed at the round-four checkpoint')
        # Accept only original or repaired bytes so an interrupted install is safe to retry.
        for name, change in changes.items():
            if (project / name).resolve() != project.resolve() / name or sha(project / name) not in change.values():
                raise ValueError(f'Unrecognized private source before Experiment F recovery: {name}')
        preserve_rollouts(work)
        receipt = evidence(work, changes)
        for name, value in updated.items():
            atomic(project / name, value)
        pin(run / RECEIPT, receipt)
        return verify_installed(work, original)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run-root', required=True, type=Path)
    parser.add_argument('--e-project', required=True, type=Path)
    args = parser.parse_args()
    for path, digest in install(args.run_root.resolve(strict=True), args.e_project.resolve(strict=True)).items():
        print(digest, path)
