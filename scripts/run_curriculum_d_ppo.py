#!/usr/bin/env python3
"""Run a 50,000-game D replication after pretraining, on its original matched deals.

The frozen D project supplies the native trainer, game workers and evaluator.
This launcher owns only the new output tree and the evaluation opponent binding.
"""
import argparse
import fcntl
import json
import os
from pathlib import Path
import re
import subprocess
import sys
import time

from curriculum_d_coverage import IMITATION, MANIFEST, atomic, collect_coverage, pin, read, seal, sha, stage_diagnostics


DEALS_SHA = '3db9b5648a113924e2800213903386aca0d92c11ded0b92c94a1f0a99aa34942'
EVALUATOR_SHA = '90f5b2d20ba412fbfcc73a2b7292b5a3b67f481dcbc92de6dca05aa79c65c79e'
D_ENDPOINT = '3ef096dc78e0d876ca87d2bd858b130f8ff61734b90c573e25d40d8180b5f883'
D_RUN = 'hartford-experiment-d-50k-20261126/run'
D_BASE = 'base-models/experiment-d-round-0050'
IMITATION_PATH = 'base-models/hartford-imitation-pr688-2026-11-23/policy.keras'


def fixed_evaluator(project, dest, opponent, selected_sha, source_sha=EVALUATOR_SHA):
    """Bind the original evaluation's opponent separately from its training initializer."""
    source = project / 'examples/evaluate_intermediate_rewards.py'
    if sha(source) != source_sha:
        raise ValueError('Expected the archived D evaluator from the frozen D training project')
    text = source.read_text()
    text, bindings = re.subn(r"""(?m)^    parent = args\.run / ['"]control['"] / ['"]policy\.keras['"]$""",
                             '    parent = Path(' + repr(str(opponent)) + ')', text)
    if bindings != 1:
        raise ValueError('Unable to identify the D frozen opponent binding')
    # In the historical evaluator these checks/fields describe the frozen opponent.
    # Pin the physical opponent files and every planned/result checkpoint ID to the
    # same immutable imitation policy. Keep training and selected-parent files intact.
    for field, expected in (('parent_sha256', IMITATION), ('parent_manifest_sha256', MANIFEST)):
        text, n = re.subn(r"""config\[['"]""" + field + r"""['"]\]""", repr(expected), text)
        if not n:
            raise ValueError(f'Unknown archived D evaluator parent field {field}')
    check = ("    if config['parent_sha256'] != " + repr(selected_sha) +
             " or sha256(args.run / 'control' / 'policy.keras') != config['parent_sha256']:\n"
             "        raise ValueError('Training initializer differs from the selected curriculum checkpoint')\n")
    text = text.replace('    parent = Path(', check + '    parent = Path(', 1)
    compile(text, str(dest), 'exec')
    seal(dest, text.encode())


def panel(pairs, rng):
    """Count all scheduled games, then compare outcomes on their common natural finishes."""
    from collections import Counter, defaultdict
    import numpy as np

    stats = []
    for side in (0, 1):
        rows = [p[side] for p in pairs]
        reasons = Counter(r.get('reason') or r['status'] for r in rows if not natural(r))
        stats.append(dict(scheduled=len(rows), natural=len(rows) - sum(reasons.values()),
                          adjudicated=sum(bool(r.get('adjudicated')) for r in rows),
                          incomplete=sum(reasons.values()), reasons=dict(sorted(reasons.items()))))

    def matched(selected):
        if not selected:
            return dict(pairs=0, estimate=None, paired_95_interval=None)
        scores = np.array([[0.5 if r['draw'] else float(r['learner_won']) for r in pair] for pair in selected])
        differences = scores[:, 1] - scores[:, 0]
        strata = defaultdict(list)
        for i, (old, _) in enumerate(selected):
            strata[(old['learner_seat'], old['starting_player'])].append(i)
        # D's archived weighted panel has one game per unique seed. Each resample
        # therefore retains both arms of the seed as one block; seat/start quotas
        # stay fixed within the selected panel.
        boot = np.zeros(10000)
        for indices in strata.values():
            subset = differences[indices]
            for start in range(0, len(boot), 200):
                boot[start:start+200] += rng.choice(subset, (200, len(indices))).sum(axis=1)
        interval = np.quantile(boot / len(selected), [.025, .975]).tolist() if len(selected) > 1 else None
        return dict(pairs=len(selected), historical_score=float(scores[:,0].mean()),
                    curriculum_score=float(scores[:,1].mean()), estimate=float(differences.mean()),
                    paired_95_interval=interval,
                    outcomes=[dict(wins=sum(r[j]['learner_won'] for r in selected),
                                   losses=sum(not r[j]['learner_won'] and not r[j]['draw'] for r in selected),
                                   draws=sum(r[j]['draw'] for r in selected)) for j in (0,1)])

    both = [pair for pair in pairs if all(natural(r) for r in pair)]
    return dict(scheduled_pairs=len(pairs), historical=stats[0], curriculum=stats[1],
                both_finished_naturally=matched(both), either_incomplete=len(pairs)-len(both),
                historical_protocol_including_adjudicated_draws=matched(pairs))


def natural(row):
    return not row.get('adjudicated') and row['status'] in ('win','loss','draw') and not row.get('reason')


def paired_results(run, historical, number):
    """Pair D's reserved deals exactly and disclose each arm's unfinished games."""
    from examples.evaluate_arena_imitation import evaluation_row
    from patchwork_automaton.rl.hartford_evaluation import validate_row
    import numpy as np

    pools = []
    for root in (historical, run):
        d = root / 'frozen-opponent' / f'round-{number:04d}'
        plan = read(d / 'schedule.json')
        summary = read(d / 'summary.json')
        expected = read(root / 'report.json')['checkpoints'][str(number)]['policy.keras']
        if (len(plan) != 1000 or summary['overall']['games'] != 1000
                or summary['opponent_checkpoint_sha256'] != IMITATION or summary['policy_sha256'] != expected):
            raise ValueError(f'Unverified milestone summary in {d}')
        by_deal = {}
        for row in plan:
            if row['opponent_checkpoint_sha256'] != IMITATION or row['learner_checkpoint_sha256'] != expected:
                raise ValueError('A reserved deal uses a different checkpoint')
            stored = read(d / 'results' / f"game-{row['index']:06d}.json")
            game = validate_row(evaluation_row(stored), row, checkpoint_round=number)
            key = (row['index'], row['seed'], tuple(row['decks']), tuple(row['deck_variants']),
                   row['learner_seat'], row['starting_player'], row['deck_manifest_sha256'])
            if key in by_deal:
                raise ValueError('Duplicate reserved evaluation identity')
            if (row['learner_deck'] != row['decks'][row['learner_seat']]
                    or row['opponent_deck'] != row['decks'][1-row['learner_seat']]):
                raise ValueError('Contradictory native deck seat identity')
            by_deal[key] = game
        if abs(sum(.5 if g['draw'] else float(g['learner_won']) for g in by_deal.values())/1000
               - summary['overall']['score']) > 1e-10:
            raise ValueError('Per-game outcomes differ from the stored native score')
        pools.append(by_deal)
    if pools[0].keys() != pools[1].keys() or len({key[1] for key in pools[0]}) != 1000:
        raise ValueError('The historical and new reserved deals differ')
    pairs = [(pools[0][key], pools[1][key]) for key in sorted(pools[0])]
    combo = [pair for pair in pairs if pair[0]['learner_deck'].startswith('Combo /')]
    if len(combo) != 172:
        raise ValueError('D’s 1,000-game reserved schedule has 172 Combo learner deals')
    rng = np.random.default_rng(38 + number)
    return dict(round=number, opponent_sha256=IMITATION, primary_panel='combo_learner',
                primary_statistic='both_finished_naturally.estimate', combo_learner=panel(combo, rng),
                overall=panel(pairs, rng), score='win + half a natural draw',
                bootstrap='10,000 paired deal-seed block resamples, stratified by learner seat and starting seat')


def run(args):
    bench, project, root = (p.resolve(strict=True) for p in (args.bench, args.d_project, args.run_root))
    assets = args.diagnostic_assets.resolve(strict=True)
    selected = root / 'supervised/selected/policy.keras'
    frozen = (bench / IMITATION_PATH).resolve(strict=True)
    historical = (bench / D_RUN).resolve(strict=True)
    run_dir = root / 'rl'
    if (root == historical or historical in root.parents or root == project or project in root.parents
            or run_dir == historical or run_dir.is_symlink()):
        raise ValueError('The experiment needs its own output outside the original D run and source')
    if (sha(selected) != args.parent_sha256 or args.parent_sha256 in (IMITATION, D_ENDPOINT)
            or sha(selected.with_suffix('.manifest.json')) != MANIFEST or sha(frozen) != IMITATION
            or sha(frozen.with_suffix('.manifest.json')) != MANIFEST):
        raise ValueError('Selected checkpoint or frozen November imitation model failed its identity check')

    # Import from the production checkout explicitly, including its historical
    # schedule planner. Never inject curriculum source into native workers.
    sys.path[:0] = [str(project / 'src'), str(project)]
    from scripts import run_hartford_experiment_d as d
    from examples import train_native_ppo as trainer
    from patchwork_automaton.replay.native_ppo_experiment import configuration
    if Path(trainer.__file__).resolve() != project / 'examples/train_native_ppo.py' or d.PROJECT != project:
        raise ValueError('Imported a PPO implementation outside the pinned D checkout')
    orig = read(historical / 'manifest.json')
    end = read(historical / 'completion.json')
    if (not end['success'] or end['endpoint']['policy.keras'] != D_ENDPOINT or orig['config']['parent_sha256'] != IMITATION):
        raise ValueError('The historical reference is not the completed D run')
    sources = trainer.source_pins(outcome_only=True)
    if sources != orig['source']:
        # A D run can include a signed and attributable transport/CPU admission recovery.
        # Use the same whole-project successor verification as its frozen evaluator.
        trainer.verify_recovery_receipts(historical, orig, sources)

    env = d.environment()
    env.update(PYTHONPATH=os.pathsep.join([str(project / 'src'), str(project)]), PYTHONDONTWRITEBYTECODE='1',
               HARTFORD_CA_EVALUATOR=str(bench / 'hartford-ca-30k-20261126'))
    gpu_device = os.environ.get('CUDA_VISIBLE_DEVICES', '0')
    def execute(command, *, gpu):
        subprocess.run(command, check=True, cwd=project,
                       env=dict(env, CUDA_VISIBLE_DEVICES=gpu_device if gpu else '-1'),
                       pass_fds=(lock.fileno(),))
    def status(phase, **fields):
        atomic(root / 'rl-progress.json', (json.dumps(dict(phase=phase, updated_unix=time.time(), **fields)) + '\n').encode())

    with (root / 'rl.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        stage = 'preflight'
        try:
            parents = dict(parent=str(selected), parent_sha256=args.parent_sha256, policy_manifest_sha256=MANIFEST,
                           frozen_opponent=str(frozen), frozen_opponent_sha256=IMITATION)
            code = stage_diagnostics(root, assets, project, args.parent_sha256)
            eval_script = root / 'diagnostic-code/evaluate_frozen_imitation.py'
            evaluator_sha = sources['examples/evaluate_intermediate_rewards.py']
            fixed_evaluator(project, eval_script, frozen, args.parent_sha256, evaluator_sha)
            pin(root / 'rl-inputs.json', dict(**parents, d_project=str(project), historical_d=str(historical),
                historical_manifest_sha256=sha(historical / 'manifest.json'), runtime=orig['runtime'],
                native_trainer_sources_sha256=digest(sources), evaluator_sha256=sha(eval_script),
                original_evaluator_sha256=evaluator_sha, orchestrator_sha256=sha(__file__),
                coverage_orchestrator_sha256=sha(Path(__file__).with_name('curriculum_d_coverage.py')),
                expected_schedule_sha256=DEALS_SHA))
            if args.check_only:
                return
            stage = 'coverage'
            coverage = collect_coverage(root / 'rl-diagnostics', code, selected, args.parent_sha256,
                                        bench / d.B_CATALOG, execute, status)
            stage = 'training_preflight'
            argv = d.training_arguments(bench, run_dir)
            for key, value in (('--parent', selected), ('--parent-sha256', args.parent_sha256), ('--family-reward-coverage', coverage)):
                argv[argv.index(key) + 1] = str(value)
            opts = trainer.parser().parse_args(argv)
            trainer.staged_environment(opts)
            cfg = json.loads(json.dumps(configuration(opts, {}), allow_nan=False))
            different = {key for key in cfg.keys() | orig['config'].keys() if cfg.get(key) != orig['config'].get(key)}
            if different - {'parent', 'parent_sha256', 'family_reward_coverage', 'family_reward_coverage_sha256'}:
                raise ValueError(f'D training recipe changed outside the declared intervention: {sorted(different)}')
            schedule = d.schedule_audit(cfg, bench)
            if schedule['schedule_sha256'] != DEALS_SHA or trainer.runtime_receipt(cfg) != orig['runtime']:
                raise ValueError('Native deal schedule or runtime differs from D')
            pin(root / 'rl-protocol.json', dict(**parents, **schedule, config=cfg, runtime=orig['runtime'],
                                                gate=str(coverage), gate_sha256=sha(coverage)))
            if (run_dir / 'manifest.json').is_file() and read(run_dir / 'manifest.json')['config'] != cfg:
                raise ValueError('Existing PPO output belongs to a different curriculum run')
            for number in range(1, 51):
                stage = 'training'
                status(stage, round=number)
                if not committed(run_dir, number, args.parent_sha256):
                    command = [sys.executable, '-u', '-m', 'examples.train_native_ppo', *argv, '--stop-after-round', str(number)]
                    if (run_dir / 'manifest.json').exists():
                        command.append('--resume')
                    execute(command, gpu=True)
                    if not committed(run_dir, number, args.parent_sha256):
                        raise RuntimeError(f'Training exited before committing round {number}')
                if number in d.MILESTONES:
                    stage = 'frozen_evaluation'
                    status(stage, round=number)
                    execute([sys.executable, '-u', eval_script, '--run', run_dir, '--round', str(number),
                             '--rustmage-root', opts.rustmage_root, '--workers', str(cfg['workers'])], gpu=False)
                    pin(run_dir / 'paired-with-d' / f'round-{number:04}.json', paired_results(run_dir, historical, number))
            end = read(run_dir / 'completion.json')
            pin(root / 'rl-completion.json', dict(**parents, success=True, completed_rounds=50,
                scheduled_unique_games=50000, scheduled_training_games=40000, mirror_holdouts=9000,
                reserved_games=1000, monitoring_replays=2000, endpoint=end['endpoint'],
                paired_with_d=read(run_dir / 'paired-with-d/round-0050.json')))
            status('complete')
        except Exception as exc:
            status('failed', stage=stage, error=str(exc))
            raise


def digest(value):
    import hashlib
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(',', ':')).encode()).hexdigest()


def committed(run, number, parent_sha):
    report = run / 'report.json'
    if not report.exists():
        return False
    expected = read(report)['checkpoints'].get(str(number))
    if not expected:
        return False
    checkpoint = run / 'checkpoints' / f'round-{number:04}'
    if any(sha(checkpoint / name) != checksum for name, checksum in expected.items()):
        raise ValueError(f'PPO checkpoint {number} no longer matches its committed files')
    if number != 50:
        return True
    completion = run / 'completion.json'
    if not completion.exists():
        return False
    result = read(completion)
    if (not result['success'] or not result['reload_exact'] or result['parent_sha256'] != parent_sha
            or result['endpoint'] != expected or result['intermediate_rewards'] != 'family'
            or (result['completed_rounds'], result['completed_games'], result['reserved_endpoint_games']) != (50,49000,1000)):
        raise ValueError('Final checkpoint does not meet the 50,000-game protocol')
    return True


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run-root', required=True, type=Path)
    parser.add_argument('--d-project', required=True, type=Path)
    parser.add_argument('--diagnostic-assets', required=True, type=Path)
    parser.add_argument('--bench', type=Path, default=Path('/home/altf4/benchmarks'))
    parser.add_argument('--parent-sha256', required=True)
    parser.add_argument('--check-only', action='store_true', help='Verify and pin inputs without launching games')
    run(parser.parse_args())
