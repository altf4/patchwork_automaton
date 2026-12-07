"""Train the promoted Control on ten times Experiment F's curriculum and measure head-to-head play."""
import argparse
from contextlib import contextmanager
import fcntl
import json
import os
from pathlib import Path
import subprocess
import sys
import time

from curriculum_d_coverage import atomic, pin, read, seal, sha
from run_curriculum_38 import REPLAY
from run_curriculum_e_ppo import CONTROL
from evaluate_control_curriculum import (DEALS_SHA256, PREVIOUS_DEALS_SHA256, WEIGHTED_10K_DEALS_SHA256,
                                         digest_object, pin_amendment, pin_completion)


PROJECT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT / 'src'))
from patchwork_automaton.replay.tactical_cutoff import cutoff_training_counts

PER_ROUTINE = 10_000
PRESENTATIONS = 1_106_690


def pin_recipe(path, recipe):
    if recipe['weighted_panel_games'] == 10_000:
        if recipe['deals_sha256'] != {'weighted': WEIGHTED_10K_DEALS_SHA256}:
            raise ValueError('The expanded evaluation needs the registered 10,000-game schedule')
        if path.is_file() and read(path) != recipe:
            prior = dict(recipe, weighted_panel_games=1000, deals_sha256=DEALS_SHA256)
            # Validate the entire prior recipe before changing the game count. Its
            # original two-panel receipt lives in its own historical directory.
            pin_recipe(path, prior)
            seal(path.parent / 'before-10000-games' / path.name, path.read_bytes())
            atomic(path, (json.dumps(recipe, sort_keys=True, indent=2, allow_nan=False) + '\n').encode())
        else:
            pin(path, recipe)
        return
    previous = dict(recipe, ten_deck_panel_games=2000, deals_sha256=PREVIOUS_DEALS_SHA256)
    pin_amendment(path, recipe, lambda old: old == previous)


def admit_source(root, recipe, finalize_at_cutoff):
    full = root / 'data/full'
    path = full / 'manifest.json'
    manifest = read(path)
    families = manifest['challenge']['families']
    if (len(families) != recipe['families'] or len(set(families)) != len(families)
            or manifest['seed'] != recipe['seed'] or manifest['card_identity_holdout']['seed'] != recipe['holdout_card_seed']
            or manifest['challenge']['quotas'] != {p: recipe[p + '_per_routine'] for p in ('training','validation','test')}):
        raise ValueError('Procedural corpus differs from the registered seed, families or target quotas')
    if finalize_at_cutoff:
        source_sha = sha(path)
        parents, cutoff_sha = cutoff_training_counts(path, families, recipe['training_per_routine'],
                                                    source_sha256=source_sha)
        amendment = dict(format='experiment-g-generation-cutoff-v1', protocol_sha256=sha(root / 'protocol.json'),
                         source_manifest_sha256=source_sha, cutoff_sha256=cutoff_sha,
                         registered_parents_by_family=parents, training_parents=sum(parents.values()),
                         original_training_target=recipe['families'] * recipe['training_per_routine'])
        cutoff_record = root / 'generation-cutoff.json'
        old_recipe = root / 'before-10000-games/protocol.json'
        if (cutoff_record.exists() and old_recipe.exists() and read(cutoff_record)['protocol_sha256'] == sha(old_recipe)
                and read(old_recipe) == dict(recipe, weighted_panel_games=1000, deals_sha256=DEALS_SHA256)):
            # A completed generation cutoff remains bound to the recipe at its
            # approval time when only the subsequent evaluation size changes.
            amendment['protocol_sha256'] = sha(old_recipe)
        pin(cutoff_record, amendment)
        return parents, cutoff_sha
    if ((root / 'data/cutoff.json').exists() or 'cutoff_sha256' in manifest['production']
            or (root / 'generation-cutoff.json').exists()):
        raise ValueError('A sealed corpus requires --finalize-at-cutoff')
    counts = read(full / 'coverage.json')['independent_parents_by_family_partition']
    required = {f'{f}/{p}': recipe[p + '_per_routine'] for f in families for p in ('training','validation','test')}
    if counts != required or sha(full / 'coverage.json') != manifest['coverage_sha256']:
        raise ValueError('Independent position counts or corpus coverage differ from the protocol')
    return dict.fromkeys(families, recipe['training_per_routine']), None


def wait_for_publication(unit, artifact):
    if not unit:
        return
    while not artifact.is_file():
        state = subprocess.run(['systemctl','--user','show','--property=ActiveState','--value', unit],
                               check=True, capture_output=True, text=True).stdout.strip()
        if state not in ('activating','active','reloading','deactivating'):
            return
        time.sleep(15)


def verify_weighted_schedule(evaluation, recipe, candidate_sha):
    protocol = read(evaluation / 'protocol.json')
    schedule = read(evaluation / 'weighted/schedule.json')
    size = recipe['weighted_panel_games']
    blocks = {}
    for game in schedule:
        if game['learner_checkpoint_sha256'] != candidate_sha or game['opponent_checkpoint_sha256'] != CONTROL:
            raise ValueError('Weighted schedule contains a different frozen checkpoint')
        blocks.setdefault(game['block_id'], []).append(game)
    crossings = {(s,p) for s in (0,1) for p in ('P0','P1')}
    if (protocol['deal_sha256'] != recipe['deals_sha256']
            or protocol['schedules'] != {'weighted': digest_object(schedule)}
            or len(schedule) != size or len({g['index'] for g in schedule}) != size
            or len(blocks) != size//4 or len({g['seed'] for g in schedule}) != len(blocks)
            or any(len(rows) != 4 or len({r['seed'] for r in rows}) != 1
                   or len({tuple(r['decks']) for r in rows}) != 1
                   or {(r['learner_seat'],r['starting_player']) for r in rows} != crossings
                   for rows in blocks.values())):
        raise ValueError('Weighted evaluation differs from the registered paired deal schedule')
    return len(blocks)


@contextmanager
def stage(root, name):
    path = root / 'pipeline-status.json'
    data = dict(experiment='Experiment G', stage=name, status='running', started_unix=time.time(), pid=os.getpid())
    def publish(fields):
        atomic(path, (json.dumps(fields, indent=2) + '\n').encode())
    publish(data)
    try:
        yield
    except Exception as error:
        publish(dict(data, status='blocked', error=str(error), updated_unix=time.time()))
        raise


def run(args):
    root = args.run_root.resolve()
    root.mkdir(parents=True, exist_ok=True)
    runtime = args.runtime.resolve(strict=True)
    control_dir = args.control_dir.resolve(strict=True)
    control = control_dir / 'policy.keras'
    replay = args.replay.resolve(strict=True)
    engine = args.engine_project.resolve(strict=True)
    if sha(control) != CONTROL or sha(replay) != REPLAY:
        raise ValueError('The promoted Control checkpoint or the archived replay dataset differs')
    full = root / 'data/full'
    packed = root / 'packed'
    supervised = root / 'supervised'
    evaluation = root / 'head-to-head'
    recipe = dict(experiment='Experiment G', starting_checkpoint='Control', control_sha256=CONTROL,
                  replay_manifest_sha256=REPLAY, runtime_pin_sha256=sha(runtime / 'runtime-pin.json'),
                  families=38, seed=43, holdout_card_seed=3, training_per_routine=PER_ROUTINE,
                  validation_per_routine=100, test_per_routine=100, tactical_min_presentations=PRESENTATIONS,
                  replay_loss_fraction=.8, tactical_loss_fraction=.2, endpoint='fixed final supervised update',
                  weighted_panel_games=args.evaluation_games, deals_sha256=(
                      {'weighted': WEIGHTED_10K_DEALS_SHA256} if args.evaluation_games == 10_000 else DEALS_SHA256))
    env = dict(os.environ, PYTHONDONTWRITEBYTECODE='1', PYTHONHASHSEED='0', OPENBLAS_NUM_THREADS='1',
               OMP_NUM_THREADS='1', TF_NUM_INTRAOP_THREADS='2', TF_NUM_INTEROP_THREADS='2',
               KERAS_BACKEND='tensorflow', TF_ENABLE_ONEDNN_OPTS='0',
               PYTHONPATH=os.pathsep.join([str(PROJECT/'src'), str(PROJECT)]),
               PATCHWORK_NATIVE_ENCODER_LIBRARY=str(runtime/'libpatchwork_replay_converter.so'))

    with (root / 'pipeline.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        def execute(*argv, gpu=False):
            subprocess.run([sys.executable, '-u', *map(str,argv)], cwd=PROJECT, check=True,
                           env=env if gpu else dict(env,CUDA_VISIBLE_DEVICES='-1'), pass_fds=(lock.fileno(),))

        pin_recipe(root / 'protocol.json', recipe)
        with stage(root, 'generating'):
            # The generator may already be filling the same ledger in a separate service.
            # After an interruption, the generator itself adopts its committed batches.
            wait_for_publication(args.packing_unit if args.finalize_at_cutoff else args.generation_unit,
                                 full / 'manifest.json')
            if not (full / 'manifest.json').exists():
                if not args.finalize_at_cutoff and (root/'data/cutoff.json').exists():
                    raise ValueError('A sealed corpus requires --finalize-at-cutoff')
                execute('-m','examples.produce_tactical_curriculum',root/'data','--runtime',runtime,
                        '--control-families','--stage','full','--seed',43,'--holdout-card-seed',3,'--pilot-training',100,
                        '--full-training',PER_ROUTINE,'--validation',100,'--test',100,
                        '--workers',args.workers,'--max-proposals',3_000_000,
                        *(['--finalize-at-cutoff'] if args.finalize_at_cutoff else []))
            expected_parents, cutoff_sha = admit_source(root, recipe, args.finalize_at_cutoff)
        with stage(root, 'packing'):
            wait_for_publication(args.packing_unit, packed / 'dataset.json')
            if not (packed / 'dataset.json').is_file():
                execute('-m','examples.prepare_tactical_learning',full,control,packed,'--runtime',runtime,
                        '--policy-sha256',CONTROL,'--workers',args.pack_workers,'--score-partitions')
            receipt = read(packed / 'dataset.json')
            if (receipt['checkpoint_sha256'] != CONTROL or set(receipt['families']) != set(expected_parents)
                    or receipt['source_manifest_sha256'] != sha(full/'manifest.json')):
                raise ValueError('Packed data differs from the verified source or Control')
        with stage(root, 'training'):
            if not (supervised/'selection.json').is_file():
                execute('-m','examples.train_tactical_stage','--protocol','fixed-dose',
                        '--min-tactical-presentations',PRESENTATIONS,'--parents-per-routine',PER_ROUTINE,
                        *(['--cutoff-source',full/'manifest.json'] if args.finalize_at_cutoff else []),
                        '--parent',control,'--parent-sha256',CONTROL,'--replay',replay,
                        '--tactical',packed/'dataset.json','--output',supervised,'--device','gpu',gpu=True)
            training = read(supervised/'protocol.json')
            selection = read(supervised/'selection.json')
            candidate = supervised/'selected/policy.keras'
            candidate_sha = sha(candidate)
            if (training['parent_sha256'] != CONTROL or training['replay_sha256'] != REPLAY
                    or training['tactical_sha256'] != sha(packed/'dataset.json')
                    or training['tactical_presentations'] < PRESENTATIONS
                    or training['distinct_training_parents'] != sum(expected_parents.values())
                    or {f:v['distinct_parents'] for f,v in training['actual_training_by_family'].items()} != expected_parents
                    or training.get('cutoff_sha256') != cutoff_sha
                    or training['tactical_loss_fraction'] != .2 or selection['status'] != 'selected'
                    or selection['parent_sha256'] != CONTROL or selection['winner']['update'] != training['updates']
                    or selection['winner']['model_sha256'] != candidate_sha or candidate_sha == CONTROL
                    or selection['winner']['manifest_sha256'] != sha(candidate.with_suffix('.manifest.json'))):
                raise ValueError('The final mixed checkpoint differs from the predeclared dose or parent')
        with stage(root,'evaluating'):
            execute(PROJECT/'scripts/evaluate_control_curriculum.py','--checkpoint',candidate,
                    '--checkpoint-sha256',candidate_sha,'--output',evaluation,'--control-dir',control_dir,'--control-sha256',CONTROL,
                    '--engine-project',engine,'--runtime',runtime,'--workers',args.eval_workers,
                    '--games',args.evaluation_games,'--historical-protocol')
            outcome = read(evaluation/'completion.json')
            weighted = outcome['panels']['weighted']
            block_count = verify_weighted_schedule(evaluation, recipe, candidate_sha)
            if (not outcome['success'] or set(outcome['panels']) != {'weighted'}
                    or outcome['protocol_sha256'] != sha(evaluation/'protocol.json')
                    or weighted['learner_checkpoint_sha256'] != candidate_sha or weighted['opponent_checkpoint_sha256'] != CONTROL
                    or weighted['overall']['scheduled'] != recipe['weighted_panel_games']
                    or sha(control) != CONTROL or sha(candidate) != candidate_sha):
                raise ValueError('Incomplete head-to-head result or checkpoint identity changed')
        result = dict(experiment='Experiment G',success=True,control_sha256=CONTROL,candidate_sha256=candidate_sha,
                      training_parents=training['distinct_training_parents'],tactical_presentations=training['tactical_presentations'],
                      tactical_baseline=selection['baseline']['tactical']['family_macro'],
                      tactical_final=selection['winner']['tactical']['family_macro'],panels={'weighted': weighted})
        if args.finalize_at_cutoff:
            result['generation_cutoff_sha256'] = sha(root/'generation-cutoff.json')
        if args.evaluation_games == 10_000:
            result.update(weighted_panel_games=args.evaluation_games, independent_weighted_blocks=block_count,
                          weighted_deals_sha256=recipe['deals_sha256']['weighted'])
        pin_completion(root/'completion.json',result)
        atomic(root/'pipeline-status.json',(json.dumps(dict(experiment='Experiment G',stage='complete',
               status='complete',updated_unix=time.time()))+'\n').encode())


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ('run-root','runtime','control-dir','replay','engine-project'):
        parser.add_argument('--'+key,required=True,type=Path)
    parser.add_argument('--generation-unit')
    parser.add_argument('--packing-unit', help='Adopt cutoff publication and the packed dataset from this independent service')
    parser.add_argument('--finalize-at-cutoff', action='store_true',
                        help='Seal committed positions and finish the experiment using the achieved training counts')
    parser.add_argument('--workers', type=int, default=20)
    parser.add_argument('--pack-workers', type=int, default=14)
    parser.add_argument('--eval-workers', type=int, default=32)
    parser.add_argument('--evaluation-games', type=int, choices=(1000, 10_000), default=1000)
    run(parser.parse_args())
