"""Stage a verified copy of the frozen G engine with passive gameplay diagnostics."""
from contextlib import contextmanager
import hashlib
import json
from pathlib import Path
import shutil
import subprocess
import tempfile

from curriculum_d_coverage import sha
from run_curriculum_e_ppo import SUPERVISORS, check_files


PROJECT = Path(__file__).resolve().parents[1]
PATCH = 'scripts/gameplay_blunders.patch'
ASSETS = (
    'src/patchwork_automaton/replay/game_blunders.py',
    'src/patchwork_automaton/replay/blunder_metrics.py',
    'src/patchwork_automaton/replay/blunder_observer.py',
    'src/patchwork_automaton/replay/blunder_rules.py',
    'src/patchwork_automaton/replay/blunder_answers.py',
    'src/patchwork_automaton/replay/blunder_windows.py',
    'src/patchwork_automaton/replay/blunder_self_loss.py',
    'src/patchwork_automaton/replay/blunder_choices.py',
    'src/patchwork_automaton/replay/blunder_combat.py',
    'src/patchwork_automaton/replay/blunder_damage.py',
    'src/patchwork_automaton/replay/blunder_effects.py',
    'src/patchwork_automaton/replay/blunder_stack.py',
    'src/patchwork_automaton/replay/tactical_standard_pool.py',
    'src/patchwork_automaton/data/tactical-standard-cards.json.gz',
    'src/patchwork_automaton/data/blunder-spell-effects.json.gz',
)
PATCHED = {
    'examples/train_native_ppo.py': '7bd147a5b81235993a8865b9b1d9977a0ccf1a2b7bfcfbad177690ffc97872c3',
    'examples/evaluate_intermediate_rewards.py': '9333cc6d30f9adb1a49e13510d99938ee4062e675b7b9f32bba3476157596f49',
    'src/patchwork_automaton/rl/standard_imitation.py': '4c25943e1679ed9a6890f21635eb18b82f7f33d9585678420bd6bb43780c4b40',
}


def metric_identity():
    files = {name: sha(PROJECT / name) for name in (PATCH, *ASSETS)}
    encoded = json.dumps(files, sort_keys=True, separators=(',', ':')).encode()
    return dict(version='gameplay-blunders-v4', source_sha256=hashlib.sha256(encoded).hexdigest())


def _stage(original, source, directory):
    expected = {**source, **PATCHED, **{name: sha(PROJECT / name) for name in ASSETS}}
    if directory.resolve() == original.resolve():
        raise ValueError('The observed engine requires a separate directory')
    check_files(original, {**source, **SUPERVISORS})
    if not directory.exists():
        directory.parent.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(dir=directory.parent) as temporary:
            copy = Path(temporary) / 'project'
            for name in ('src', 'examples', 'scripts'):
                shutil.copytree(original / name, copy / name, ignore=shutil.ignore_patterns('__pycache__', '*.pyc'))
            subprocess.run(['patch', '--quiet', '--batch', '--forward', '--fuzz=0', '-p1', '-i', str(PROJECT / PATCH)],
                           cwd=copy, check=True)
            for name in ASSETS:
                shutil.copyfile(PROJECT / name, copy / name)
            check_files(copy, {**expected, **SUPERVISORS})
            copy.rename(directory)
    check_files(directory, {**expected, **SUPERVISORS})
    return directory, expected


@contextmanager
def observation_engine(original, source, directory=None):
    """Materialize a passive observation build; check-only callers use a temporary copy."""
    if directory is None:
        with tempfile.TemporaryDirectory(prefix='blunder-engine-') as temporary:
            yield _stage(original, source, Path(temporary) / 'project')
    else:
        yield _stage(original, source, directory)
