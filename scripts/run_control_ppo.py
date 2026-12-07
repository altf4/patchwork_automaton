"""Start or resume a universal-reward PPO experiment with the standard Control pre-training stage."""
import argparse
from contextlib import nullcontext
import fcntl
import json
import os
from pathlib import Path
import subprocess
import sys

from blunder_engine import metric_identity, observation_engine
from curriculum_d_coverage import MANIFEST, atomic, pin, read, sha
from curriculum_e_coverage import verified_gate
from evaluate_control_curriculum import ENGINE_CHANGES, resolve_control, verify_model
from run_curriculum_e_ppo import SUPERVISORS, TRAINING_MANIFEST, check_files, check_recipe, committed

PROJECT = Path(__file__).resolve().parents[1]
NATIVE_PROJECT = 'hartford-curriculum-38-50k-20261127/universal-ppo/project'
LATEST_METRICS_RUN = 'training-tools/control-curriculum/latest-run.json'
PROMOTED_STAGE = 'base-models/experiment-g-curriculum-10x/policy.pretraining.json'
PROMOTED_STAGE_SHA256 = 'a1e854097585ae8c96a52364719998debe61d0103a29b81ae2539bc6365e78ed'
SUPPLEMENT = read(PROJECT / 'src/patchwork_automaton/data/etb-removal-pretraining.json')


def starting_points(root, bench, parent, expected):
    path = root / 'launch.json'
    saved = read(path) if path.is_file() else {}
    opponent = Path(saved['opponent_release']) if saved else bench / 'base-models/control'
    frozen, opponent_sha, recipe = resolve_control(opponent, root / 'head-to-head', saved.get('opponent_sha256'))
    if saved and parent is None:
        parent = Path(saved['parent'])
    parent = (parent or frozen).resolve(strict=True)
    parent_sha = sha(parent)
    verify_model(parent, parent_sha)
    if expected is not None and parent_sha != expected:
        raise ValueError('Starting checkpoint differs from --parent-sha256')
    identity = dict(parent=str(parent), parent_sha256=parent_sha, opponent_release=str(frozen.parent),
                    opponent_sha256=opponent_sha, native_recipe_sha256=TRAINING_MANIFEST)
    if not saved or 'supplement' in saved:
        identity['supplement'] = SUPPLEMENT
    if not saved or 'blunder_metric' in saved:
        identity['blunder_metric'] = metric_identity()
    if saved and saved != identity:
        raise ValueError('Starting checkpoint or frozen opponent differs from the saved launch')
    return parent, recipe, identity


def selected_checkpoint(stage, parent_sha, standard, supplement=None):
    selection = read(stage / 'selection.json')
    model = stage / 'selected/policy.keras'
    winner = selection['winner']
    if (selection.get('status') != 'selected' or selection.get('checkpoint') != 'selected/policy.keras'
            or selection.get('pretraining_status') not in ('trained', 'already_pretrained')
            or selection.get('parent_sha256') != parent_sha or winner['manifest_sha256'] != MANIFEST):
        raise ValueError('Selected pre-training checkpoint differs from the launch')
    verify_model(model, winner['model_sha256'])
    receipt = read(model.with_suffix('.pretraining.json'))
    trained = selection['pretraining_status'] == 'trained'
    expected = dict(standard, policy_sha256=winner['model_sha256'], parent_sha256=receipt.get('parent_sha256'))
    updates = standard['updates']
    if supplement is not None:
        extra = selection.get('supplement', {})
        expected_extra = {key: supplement[key] for key in ('dataset_sha256', 'source_manifest_sha256', 'updates')}
        expected_extra['parent_sha256'] = extra.get('parent_sha256')
        if not expected_extra['parent_sha256'] or extra != expected_extra:
            raise ValueError('Selected model differs from the registered ETB curriculum or training dose')
        if trained:
            # A fresh start trains the base then the supplement. A base-complete
            # parent goes straight into the supplement with its original hash.
            base = stage / 'base'
            if (base / 'selection.json').exists():
                _, expected_parent = selected_checkpoint(base, parent_sha, standard)
            else:
                expected_parent = parent_sha
            if extra['parent_sha256'] != expected_parent:
                raise ValueError('ETB supplement trained from a different base checkpoint')
        expected['supplement'] = extra
        updates = supplement['updates']
    elif trained and receipt.get('parent_sha256') != parent_sha:
        raise ValueError('Selected model differs from the registered curriculum or training dose')
    if (receipt != expected or not receipt.get('parent_sha256') or (not trained and winner['model_sha256'] != parent_sha)
            or winner['update'] != (updates if trained else 0)):
        raise ValueError('Selected model differs from the registered curriculum or training dose')
    return model, winner['model_sha256']


def native_arguments(e, bench, root, gate, model, model_sha):
    argv = e.training_arguments(bench, root / 'rl', gate, False)
    for name, value in (('--parent', model), ('--parent-sha256', model_sha)):
        argv[argv.index(name) + 1] = str(value)
    return argv


def run(args):
    root, bench = args.run_root.resolve(), args.bench.resolve(strict=True)
    engine = (args.engine_project or bench / NATIVE_PROJECT).resolve(strict=True)
    launch = root / 'launch.json'
    if (root.exists() and not launch.exists() and any(p.name != 'launch.lock' for p in root.iterdir())):
        raise ValueError('Choose an empty run directory or a previous Control PPO launch')
    if engine == root or engine in root.parents or bench / 'base-models' in (root, *root.parents):
        raise ValueError('Choose a run directory outside the native engine and base-model releases')
    training = root / 'rl'
    if (training / 'manifest.json').exists() and not (root / 'ppo-parent.json').is_file():
        raise ValueError('Existing PPO run lacks its selected-parent receipt')
    if not args.check_only:
        root.mkdir(parents=True, exist_ok=True)
        with (root / 'launch.lock').open('a') as lock:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            return stages(args, root, bench, engine, lock.fileno())
    return stages(args, root, bench, engine, None)


def stages(args, root, bench, engine, lock_fd):
    parent, recipe, identity = starting_points(root, bench, args.parent, args.parent_sha256)
    sources = {**recipe['source'], **ENGINE_CHANGES}
    check_files(engine, SUPERVISORS)
    observer = nullcontext((engine, sources))
    if 'blunder_metric' in identity:
        installed = root / 'observed-engine'
        if not args.check_only:
            pin(root / 'launch.json', identity)
        observer = observation_engine(engine, sources, directory=installed if installed.exists() or not args.check_only else None)
    with observer as (native, expected_sources):
        return run_stages(args, root, bench, native, lock_fd, parent, recipe, identity, engine, expected_sources)


def run_stages(args, root, bench, engine, lock_fd, parent, recipe, identity, original_engine, expected_sources):
    check_files(bench, {PROMOTED_STAGE: PROMOTED_STAGE_SHA256})
    standard = read(bench / PROMOTED_STAGE)
    stage = root / 'supervised'
    env = dict(os.environ, PYTHONDONTWRITEBYTECODE='1', PYTHONPATH=os.pathsep.join(map(str, (PROJECT / 'src', PROJECT))))
    supplement = identity.get('supplement')
    stage_command = [sys.executable, '-u', '-m', 'examples.train_tactical_stage',
                     '--protocol', 'standard' if supplement is not None else 'control',
                     '--parent', str(parent), '--parent-sha256', identity['parent_sha256'], '--output', str(stage)]
    for name in ('curriculum', 'curriculum_cache', 'replay', 'supplement'):
        if (path := getattr(args, name, None)) is not None:
            stage_command.extend(['--' + name.replace('_', '-'), str(path.resolve())])

    check_files(engine, SUPERVISORS)
    sys.path[:0] = [str(engine / 'src'), str(engine)]
    from scripts import run_hartford_experiment_e as e
    from examples import train_native_ppo as trainer
    from patchwork_automaton.replay.native_ppo_experiment import configuration

    if (e.PROJECT != engine or trainer.PROJECT != engine
            or trainer.source_pins(outcome_only=True) != expected_sources):
        raise ValueError('Native trainer differs from the verified universal-reward engine')
    runtime = bench / e.B_FINAL / 'direct-runtime-stackfix/runtime'
    gate = verified_gate(bench, engine, runtime=runtime)
    if not args.check_only:
        pin(root / 'launch.json', identity)
        atomic(bench / LATEST_METRICS_RUN, (json.dumps({'run_root': str(root)}) + '\n').encode())
        if not (stage / 'selection.json').exists():
            subprocess.run(stage_command, cwd=PROJECT, env=env, pass_fds=(lock_fd,), check=True)
    ready = (stage / 'selection.json').exists()
    model, model_sha = selected_checkpoint(stage, identity['parent_sha256'], standard, supplement) if ready else (parent, identity['parent_sha256'])
    argv = native_arguments(e, bench, root, gate, model, model_sha)
    opts = trainer.parser().parse_args(argv)
    trainer.staged_environment(opts)
    config = json.loads(json.dumps(configuration(opts, {})))
    check_recipe(config, recipe['config'], e.audit(config), trainer.runtime_receipt(config), recipe['runtime'], model_sha)
    training = root / 'rl'
    manifest = training / 'manifest.json'
    if manifest.exists() and read(manifest)['config'] != config:
        raise ValueError('Existing PPO run has a different configuration')
    if ready:
        provenance = dict(parent=str(model), parent_sha256=model_sha,
            selection_sha256=sha(stage / 'selection.json'), pretraining_sha256=sha(model.with_suffix('.pretraining.json')),
            gate_sha256=sha(gate), native_project=str(engine), args=argv)
        receipt = root / 'ppo-parent.json'
        if receipt.is_file() and read(receipt) != provenance:
            raise ValueError('PPO parent or its selection receipt changed after launch')
    if args.check_only:
        preview = {}
        if supplement is not None and not ready:
            inspected = subprocess.run([*stage_command, '--check-only'], cwd=PROJECT, env=env,
                                       stdout=subprocess.PIPE, text=True, check=True)
            preview['pretraining_plan'] = json.loads(inspected.stdout)
        print(json.dumps(dict(**identity, **preview, reward='universal', rounds=config['rounds'],
            gate_sha256=sha(gate), pretraining_command=stage_command, selected_sha256=model_sha if ready else None,
            pretraining_selection='verified' if ready else 'pending', endpoint_weighted_games=1000), sort_keys=True))
        return
    if not ready:
        raise ValueError('Standard pre-training did not publish a selection')
    pin(receipt, provenance)
    engine_env = dict(e.environment(), PYTHONPATH=os.pathsep.join(map(str, (engine / 'src', engine))))
    if not committed(training, 50, model_sha):
        subprocess.run([sys.executable, '-u', '-m', 'examples.train_native_ppo', *argv,
                        *(['--resume'] if manifest.exists() else [])], cwd=engine, env=engine_env,
                       pass_fds=(lock_fd,), check=True)
    if not committed(training, 50, model_sha):
        raise RuntimeError('Native PPO did not commit its round-50 endpoint')
    final = training / 'checkpoints/round-0050/policy.keras'
    endpoint_sha = read(training / 'completion.json')['endpoint']['policy.keras']
    subprocess.run([sys.executable, '-u', str(PROJECT / 'scripts/evaluate_control_curriculum.py'),
        '--checkpoint', str(final), '--checkpoint-sha256', endpoint_sha, '--engine-project', str(original_engine),
        '--runtime', str(runtime), '--output', str(root / 'head-to-head'), '--games', '1000',
        '--control-dir', identity['opponent_release'], '--control-sha256', identity['opponent_sha256'],
        *([] if 'blunder_metric' in identity else ['--historical-protocol'])],
        cwd=engine, env=engine_env, pass_fds=(lock_fd,), check=True)


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--run-root', type=Path, required=True)
    p.add_argument('--bench', type=Path, default=Path.home() / 'benchmarks')
    p.add_argument('--engine-project', type=Path, help='Defaults to the admitted universal PPO engine on Raytracer')
    p.add_argument('--parent', type=Path, help='Starting policy.keras; defaults to the promoted Control')
    p.add_argument('--parent-sha256')
    p.add_argument('--curriculum', type=Path)
    p.add_argument('--curriculum-cache', type=Path)
    p.add_argument('--replay', type=Path)
    p.add_argument('--supplement', type=Path, help='Relocated packed/dataset.json for the ETB removal curriculum')
    p.add_argument('--check-only', action='store_true', help='Verify inputs and universal PPO configuration without training')
    run(p.parse_args())
