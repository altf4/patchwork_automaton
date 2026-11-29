#!/usr/bin/env python3
"""Train the selected curriculum checkpoint with universal rewards and evaluate against Control."""
import argparse
from collections import Counter, defaultdict
import fcntl
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import time

from curriculum_d_coverage import MANIFEST, atomic, pin, read, seal, sha

CONTROL = 'eaca3a61820373b32fa03c23dd661b01d38fe33e828bf87399777477c625de02'
CONTROL_DIR = 'base-models/experiment-e-round-0050'
TRAINING_MANIFEST = 'e35052c0d7dc8609d2ab207b25cf2fe90ca72f28713d4b2463bbc4d048c6e8b8'
SCHEDULE = 'e64d040f4de73c0ac5e98c9c2442fede8a78b38ff38bcd13505eed3aa956f7eb'
INITIAL_LAUNCHER = '88ee39302377a2bb4f967cea1b2f64cbac9230187aaa3452d1e558ff92a2f50f'
EVALUATOR_PATH = 'examples/evaluate_intermediate_rewards.py'
EVALUATOR = '33489a612c85f52c65971eba6670f518bc2b90c3d8219f032a0ed3020fd20bd9'
PARENT_PATCH = '838e179c42f559f09d8cfdb6c14f8a28395652adfa123aea768c4da163da144b'
ADMISSION_FILE = 'src/patchwork_automaton/replay/experiment_e_training.py'
PATCHED_ADMISSION = 'cdd58fc69b8be923d4399f812f4c605986c79e7160d2da54f81112a3e47ec61b'
SUPERVISORS = {'scripts/run_hartford_experiment_e.py': '5fd9438d5e500b06e4e5fb190fa2368d0db3acbc81ce62165455d1bbea450e6b',
               'scripts/run_hartford_experiment_d.py': '9dbf867598ee1f92db16b9885cdf50be112e6bdf5a6faedb72ae224b52793aa1'}
PROTOCOL = 'arena-staged-v6-universal-rewards-selfplay-ppo-v1'


def check_files(root, expected):
    for name, expected_sha in expected.items():
        if sha(root / name) != expected_sha:
            raise ValueError(f'Frozen file checksum differs: {root / name}')


def stage_engine(original, engine, patch, source, expected, fresh_files):
    """Apply the official parent-admission patch in an isolated, atomic copy."""
    if sha(patch) != PARENT_PATCH:
        raise ValueError('Unexpected universal-parent release patch')
    if not engine.exists():
        check_files(original, {**source, **SUPERVISORS})
        with tempfile.TemporaryDirectory(dir=engine.parent) as tmp:
            dest = Path(tmp) / 'project'
            for directory in ('src', 'examples', 'scripts'):
                shutil.copytree(original / directory, dest / directory,
                                ignore=shutil.ignore_patterns('__pycache__', '*.pyc'))
            subprocess.run(['patch', '--batch', '--fuzz=0', '-p1', '-i', str(patch.resolve())], cwd=dest, check=True)
            check_files(dest, {ADMISSION_FILE: PATCHED_ADMISSION})
            for name, content in fresh_files.items():
                (dest / name).write_bytes(content)
            dest.rename(engine)
    check_files(engine, {**source, **SUPERVISORS, ADMISSION_FILE: PATCHED_ADMISSION, **expected})


def fixed_evaluator(project, target, opponent, selected_sha, *, source_sha=EVALUATOR):
    """Preserve the exact released evaluation and bind the opponent independently."""
    src = project / EVALUATOR_PATH
    if sha(src) != source_sha:
        raise ValueError('Unexpected frozen evaluator source')
    code = src.read_text()
    for token, expected, count in (("config['parent_sha256']", CONTROL, 5),
                                   ("config['parent_manifest_sha256']", MANIFEST, 1)):
        if code.count(token) != count:
            raise ValueError('Frozen opponent binding differs')
        code = code.replace(token, repr(expected))
    old = "    parent = args.run / 'control' / 'policy.keras'"
    new = (f"    parent = Path({str(opponent)!r})\n"
           "    initializer = args.run / 'control' / 'policy.keras'\n"
           f"    if config['parent_sha256'] != {selected_sha!r} or sha256(initializer) != config['parent_sha256']"
           f" or sha256(initializer.with_suffix('.manifest.json')) != {MANIFEST!r}:\n"
           "        raise ValueError('Training initializer differs from the selected curriculum checkpoint')")
    if code.count(old) != 1:
        raise ValueError('Frozen evaluator layout differs')
    code = code.replace(old, new)
    compile(code, str(target), 'exec')
    seal(target, code.encode())


def check_recipe(config, original, schedule, runtime, original_runtime, selected_sha):
    changed = {key for key in config.keys() | original.keys() if config.get(key) != original.get(key)}
    if (changed - {'parent', 'parent_sha256'} or config['parent_sha256'] != selected_sha
            or config['protocol'] != PROTOCOL or config['intermediate_rewards'] != 'universal'
            or schedule['schedule_sha256'] != SCHEDULE or runtime != original_runtime):
        raise ValueError(f'Universal training configuration, runtime or deal schedule differs: {sorted(changed)}')


def weighted_schedule_receipt(audit, weighted_deals):
    """Describe this run's games after the original Control schedule has been verified."""
    games = audit['frozen_evaluation_games']['weighted']
    if len(weighted_deals) != games or games != audit['final_holdout_games']:
        raise ValueError('Weighted evaluation size differs from the reserved holdout')
    encoded = json.dumps(weighted_deals, sort_keys=True, separators=(',', ':'), allow_nan=False).encode()
    counts = {key: audit[key] for key in ('training_games', 'mirror_holdout_games', 'final_holdout_games',
                                          'training_schedule_games', 'monitoring_replays', 'frozen_measurements')}
    return dict(**counts, frozen_evaluation_games={'weighted': games},
                historical_schedule_sha256=audit['schedule_sha256'],
                weighted_deals_sha256=hashlib.sha256(encoded).hexdigest())


def committed(run, number, parent_sha):
    if not (run / 'report.json').is_file():
        return False
    expected = read(run / 'report.json')['checkpoints'].get(str(number))
    if not expected:
        return False
    names = {'policy.keras','policy.manifest.json','optimizer.npz','critic-optimizer.npz','state.json'}
    if set(expected) != names or expected['policy.manifest.json'] != MANIFEST:
        raise ValueError('Incomplete committed checkpoint identity')
    check_files(run / 'checkpoints' / f'round-{number:04}', expected)
    if number != 50:
        return True
    if not (run / 'completion.json').exists():
        return False
    receipt = read(run / 'completion.json')
    if (not receipt['success'] or not receipt['reload_exact'] or receipt['parent_sha256'] != parent_sha
            or receipt['endpoint'] != expected or receipt['protocol'] != PROTOCOL or receipt['intermediate_rewards'] != 'universal'
            or (receipt['completed_rounds'], receipt['completed_games'], receipt['reserved_endpoint_games']) != (50,49000,1000)):
        raise ValueError('Universal training completion receipt differs')
    return True


def direct_score(rows, pool):
    """Score natural finishes, preserving original seed blocks in the uncertainty estimate."""
    import numpy as np
    reasons = Counter()
    wins = losses = draws = adjudicated = skipped = 0
    strata = defaultdict(lambda: defaultdict(lambda: [0,0]))
    for row in rows:
        stratum = tuple(row['decks']) if pool == 'hartford' else ()
        block = strata[stratum][row['block_id']]
        if row['status'] == 'skipped':
            skipped += 1
            reasons[row['skip_reason']] += 1
            continue
        if row.get('adjudicated') or row.get('reason') or row['status'] not in ('win','loss','draw'):
            adjudicated += int(bool(row.get('adjudicated')))
            reasons[row.get('reason') or row['status']] += 1
            continue
        wins += row['learner_won']
        draws += row['draw']
        losses += not row['learner_won'] and not row['draw']
        block[0] += 2 * int(row['learner_won']) + int(row['draw'])
        block[1] += 1
    natural = wins + losses + draws
    interval = None
    if natural and sum(len(b) for b in strata.values()) > 1:
        rng = np.random.default_rng(20261127)
        totals = np.zeros((10000,2), dtype=np.int64)
        for blocks in strata.values():
            values, freq = np.unique(list(blocks.values()), axis=0, return_counts=True)
            totals += rng.multinomial(len(blocks), freq/freq.sum(), size=len(totals)) @ values
        valid = totals[:,1] > 0
        interval = np.quantile(totals[valid,0]/(2*totals[valid,1]),[.025,.975]).tolist()
    return dict(scheduled=len(rows), skipped=skipped, natural=natural, wins=wins, losses=losses, draws=draws,
                adjudicated=adjudicated, incomplete=len(rows)-natural, incomplete_reasons=dict(reasons),
                natural_score=(wins+.5*draws)/natural if natural else None,
                natural_win_rate=wins/natural if natural else None, natural_score_ci95=interval)


def endpoint(run, number, pool, deals, *, game_admission=None):
    from examples.evaluate_arena_imitation import evaluation_row
    from patchwork_automaton.rl.hartford_evaluation import validate_row
    location = run / ('frozen-opponent' if pool == 'weighted' else 'hartford-opponent') / f'round-{number:04}'
    expected = read(run / 'report.json')['checkpoints'][str(number)]['policy.keras']
    schedule = [dict(r, partition='evaluation', behavior_version=number, opponent_version=0,
                     learner_checkpoint_sha256=expected, opponent_checkpoint_sha256=CONTROL) for r in deals]
    summary = read(location / 'summary.json')
    if (read(location / 'schedule.json') != schedule or summary['policy_sha256'] != expected
            or summary['opponent_checkpoint_sha256'] != CONTROL or summary['opponent_name'] != 'Control'
            or summary['arm'] != 'universal' or summary['evaluation_pool'] != pool or summary['round'] != number
            or len(schedule) != {'weighted':1000,'hartford':2000}[pool]
            or summary.get('scheduled', len(schedule)) != len(schedule)):
        raise ValueError('Evaluation differs from the registered Control matchup')
    games = []
    for row in schedule:
        stored = read(location / 'results' / f"game-{row['index']:06d}.json")
        if game_admission:
            admitted = game_admission(stored, row, number)
            if admitted['status'] == 'skipped':
                games.append(admitted)
                continue
        game = validate_row(evaluation_row(stored), row, checkpoint_round=number)
        if game.get('playback_pipeline') != 'direct':
            raise ValueError('Expected Direct playback for every evaluation game')
        games.append(game)
    scored = [r for r in games if r['status'] != 'skipped']
    skipped = len(schedule) - len(scored)
    if summary['overall']['games'] != len(scored) or summary.get('skipped', 0) != skipped:
        raise ValueError('Control evaluation skipped-game totals differ from the game receipts')
    score = sum(.5 if r['draw'] else float(r['learner_won']) for r in scored) / len(scored) if scored else None
    saved_score = summary['overall']['score']
    if (saved_score is None) != (score is None) or (score is not None and abs(saved_score - score) > 1e-10):
        raise ValueError('Control evaluation score differs from the game receipts')
    return dict(experiment='Experiment F', opponent_name='Control', opponent_sha256=CONTROL, policy_sha256=expected, round=number, pool=pool,
                overall=direct_score(games,pool), combo_learner=direct_score(
                    [r for r in games if r['learner_deck'].startswith('Combo /')], pool),
                scheduled_protocol_score_including_adjudicated_draws=score,
                uncertainty=('95% percentile interval from 10,000 bootstrap samples of paired seed blocks'
                             if pool == 'weighted' else
                             '95% percentile interval from 10,000 seed-block bootstrap samples stratified by ordered deck pair'))


def run(args):
    from curriculum_e_coverage import verified_gate
    bench, original, root = (p.resolve(strict=True) for p in (args.bench, args.e_project, args.run_root))
    work = root / 'universal-ppo'
    control = bench / CONTROL_DIR
    selected = root / 'supervised/selected/policy.keras'
    frozen = control / 'policy.keras'
    if (work.is_symlink() or root == original or original in root.parents or control in root.parents
            or (bench / 'hartford-experiment-e-20261127') in [root,*root.parents]):
        raise ValueError('Universal curriculum output must be isolated from frozen inputs')
    check_files(control, {'policy.keras':CONTROL,'policy.manifest.json':MANIFEST,'training-manifest.json':TRAINING_MANIFEST})
    if (sha(selected) != args.parent_sha256 or sha(selected.with_suffix('.manifest.json')) != MANIFEST
            or args.parent_sha256 in (CONTROL, '8eb60c734b9a9a743862d93b18e57053573f2402562ec301bb7238afae3f7971')):
        raise ValueError('Curriculum initializer differs from the selected policy')
    selection = read(root / 'supervised/selection.json')
    if selection.get('status') != 'selected' or selection['winner']['model_sha256'] != args.parent_sha256:
        raise ValueError('Selection receipt does not identify this curriculum checkpoint')
    orig = read(control / 'training-manifest.json')
    work.mkdir(exist_ok=True)
    engine, training = work / 'project', work / 'rl'
    if any(p.is_symlink() for p in (engine,training)):
        raise ValueError('Private project or run directory is a symlink')
    def status(phase, **fields):
        atomic(work / 'rl-progress.json', (json.dumps(dict(experiment='Experiment F', phase=phase,updated_unix=time.time(),**fields))+'\n').encode())

    with (work / 'rl.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        phase = 'preflight'
        try:
            status(phase)
            from repair_experiment_f_encoding import RECEIPT, resilient_sources, verify_installed
            recovery_path = training / RECEIPT
            protocol_path = work / 'rl-protocol.json'
            recovery = verify_installed(work, original) if recovery_path.is_file() else {}
            if not protocol_path.exists() and (training / 'manifest.json').exists():
                raise ValueError('Existing native training state has no launcher provenance')
            fresh_recipe = not recovery and (not protocol_path.exists()
                           or read(protocol_path).get('game_skip_policy') == 'per-game-v1')
            fresh_files = resilient_sources(original, parent_patch=control/'universal-parent.patch') if fresh_recipe else {}
            expected = recovery or {name: hashlib.sha256(data).hexdigest() for name, data in fresh_files.items()}
            stage_engine(original, engine, control/'universal-parent.patch', orig['source'], expected, fresh_files)
            sys.path[:0] = [str(engine/'src'), str(engine)]
            from scripts import run_hartford_experiment_e as e
            from examples import train_native_ppo as trainer
            from patchwork_automaton.replay.native_ppo_experiment import configuration
            if (e.PROJECT != engine or trainer.PROJECT != engine or
                    trainer.source_pins(outcome_only=True) != {**orig['source'], ADMISSION_FILE: PATCHED_ADMISSION, **expected}):
                raise ValueError('Imported native trainer source differs from the pinned private project')
            env = e.environment()
            env.update(PYTHONPATH=os.pathsep.join([str(engine/'src'),str(engine)]), PYTHONDONTWRITEBYTECODE='1')
            def execute(command, *, gpu):
                subprocess.run(command, check=True, cwd=engine,
                               env=dict(env,CUDA_VISIBLE_DEVICES=os.environ.get('CUDA_VISIBLE_DEVICES','0') if gpu else '-1'),
                               pass_fds=(lock.fileno(),))

            runtime = bench / e.B_FINAL / 'direct-runtime-stackfix/runtime'
            gate = verified_gate(bench, engine, runtime=runtime)
            argv = e.training_arguments(bench, training, gate, False)
            for name,value in (('--parent',selected),('--parent-sha256',args.parent_sha256)):
                argv[argv.index(name)+1] = str(value)
            opts = trainer.parser().parse_args(argv)
            trainer.staged_environment(opts)
            cfg = json.loads(json.dumps(configuration(opts, {}), allow_nan=False))
            deals, runtime_receipt = e.audit(cfg), trainer.runtime_receipt(cfg)
            check_recipe(cfg,orig['config'],deals,runtime_receipt,orig['runtime'],args.parent_sha256)
            weighted_deals = e.paired_deals(cfg, 'weighted')
            schedule = weighted_schedule_receipt(deals, weighted_deals)
            evaluator = work / 'evaluate_control.py'
            fixed_evaluator(engine if fresh_recipe else original, evaluator, frozen, args.parent_sha256,
                            source_sha=expected[EVALUATOR_PATH] if fresh_recipe else EVALUATOR)
            recipe_metadata = dict(game_skip_policy='per-game-v1', changed_source=expected) if fresh_recipe else {}
            provenance = dict(experiment='Experiment F', parent=str(selected),parent_sha256=args.parent_sha256,opponent_name='Control',
                              frozen_opponent=str(frozen),frozen_opponent_sha256=CONTROL,policy_manifest_sha256=MANIFEST)
            pin(work/'rl-protocol.json',dict(**provenance,**schedule,config=cfg,runtime=runtime_receipt,
                gate=str(gate),gate_sha256=sha(gate),historical_manifest_sha256=TRAINING_MANIFEST,
                original_evaluator_sha256=EVALUATOR,evaluator_sha256=sha(evaluator),source_project=str(original),
                patched_source_sha256=PATCHED_ADMISSION,parent_patch_sha256=PARENT_PATCH,
                launcher_sha256=sha(__file__) if fresh_recipe else INITIAL_LAUNCHER, **recipe_metadata))
            if recovery:
                evaluator = work / 'evaluate_control_resilient.py'
                fixed_evaluator(engine, evaluator, frozen, args.parent_sha256, source_sha=recovery[EVALUATOR_PATH])
                pin(work / 'rl-protocol-recovery.json', dict(experiment='Experiment F', after_round=4,
                    original_protocol_sha256=sha(work / 'rl-protocol.json'), recovery_sha256=sha(recovery_path),
                    launcher_sha256=sha(__file__), evaluator_sha256=sha(evaluator), changed_source=recovery))
            if (training/'manifest.json').exists() and read(training/'manifest.json')['config'] != cfg:
                raise ValueError('Existing universal PPO output has a different configuration')
            if args.check_only:
                status('training_preflight')
                return
            for number in range(1,51):
                phase = 'training'
                status(phase,round=number)
                if not committed(training,number,args.parent_sha256):
                    cmd = [sys.executable,'-u','-m','examples.train_native_ppo',*argv,'--stop-after-round',str(number)]
                    if (training/'manifest.json').exists():
                        cmd.append('--resume')
                    execute(cmd,gpu=True)
                    if not committed(training,number,args.parent_sha256):
                        raise RuntimeError(f'PPO did not publish checkpoint {number}')
                if number in schedule['frozen_measurements']:
                    phase = 'frozen_evaluation'
                    status(phase, round=number, pool='weighted')
                    execute([sys.executable, '-u', evaluator, '--run', training, '--round', str(number),
                             '--rustmage-root', runtime, '--workers', str(cfg['workers']), '--pool', 'weighted'], gpu=False)
                    result = endpoint(training, number, 'weighted', weighted_deals,
                                      game_admission=trainer.admit_game_row if expected else None)
                    pin(training/'versus-control/weighted'/f'round-{number:04}.json', result)
            pin(work/'rl-completion.json',dict(**provenance,success=True,completed_rounds=50,
                scheduled_unique_games=50000,scheduled_training_games=40000,mirror_holdouts=9000,
                reserved_games=1000,monitoring_replays=2000,
                endpoint=read(training/'completion.json')['endpoint'],versus_control={
                    'weighted':read(training/'versus-control/weighted/round-0050.json')}))
            status('complete')
        except Exception as exc:
            status('failed',stage=phase,error=str(exc))
            raise


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run-root',required=True,type=Path)
    parser.add_argument('--e-project',required=True,type=Path)
    parser.add_argument('--bench',type=Path,default=Path('/home/altf4/benchmarks'))
    parser.add_argument('--parent-sha256',required=True)
    parser.add_argument('--check-only',action='store_true',help='Check and pin the entire recipe without starting games')
    run(parser.parse_args())
