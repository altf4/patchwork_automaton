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

from curriculum_d_coverage import atomic, read, sha
from run_curriculum_38 import REPLAY
from run_curriculum_e_ppo import CONTROL
from evaluate_control_curriculum import DEALS_SHA256, PREVIOUS_DEALS_SHA256, pin_amendment, pin_completion


PROJECT = Path(__file__).resolve().parents[1]
PER_ROUTINE = 10_000
PRESENTATIONS = 1_106_690


def pin_recipe(path, recipe):
    previous = dict(recipe, ten_deck_panel_games=2000, deals_sha256=PREVIOUS_DEALS_SHA256)
    pin_amendment(path, recipe, lambda old: old == previous)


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
                  weighted_panel_games=1000, deals_sha256=DEALS_SHA256)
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
            if args.generation_unit:
                while not (full / 'manifest.json').exists():
                    state = subprocess.run(['systemctl','--user','show','--property=ActiveState','--value',
                                            args.generation_unit], check=True, capture_output=True, text=True).stdout.strip()
                    if state not in ('activating','active','reloading','deactivating'):
                        break
                    time.sleep(15)
            if not (full / 'manifest.json').exists():
                execute('-m','examples.produce_tactical_curriculum',root/'data','--runtime',runtime,
                        '--stage','full','--seed',43,'--holdout-card-seed',3,'--pilot-training',100,
                        '--full-training',PER_ROUTINE,'--validation',100,'--test',100,
                        '--workers',args.workers,'--max-proposals',3_000_000)
            manifest = read(full / 'manifest.json')
            families = manifest['challenge']['families']
            counts = read(full / 'coverage.json')['independent_parents_by_family_partition']
            required = {f'{f}/{k}': n for f in families for k,n in
                        [('training',PER_ROUTINE),('validation',100),('test',100)]}
            if len(set(families)) != 38 or counts != required or sha(full / 'coverage.json') != manifest['coverage_sha256']:
                raise ValueError('Independent position counts or corpus coverage differ from the protocol')
        with stage(root, 'packing'):
            if not (packed / 'dataset.json').is_file():
                execute('-m','examples.prepare_tactical_learning',full,control,packed,'--runtime',runtime,
                        '--policy-sha256',CONTROL,'--workers',args.pack_workers,'--score-partitions')
            receipt = read(packed / 'dataset.json')
            if (receipt['checkpoint_sha256'] != CONTROL or set(receipt['families']) != set(families)
                    or receipt['source_manifest_sha256'] != sha(full/'manifest.json')):
                raise ValueError('Packed data differs from the verified source or Control')
        with stage(root, 'training'):
            if not (supervised/'selection.json').is_file():
                execute('-m','examples.train_tactical_stage','--protocol','fixed-dose',
                        '--min-tactical-presentations',PRESENTATIONS,'--parents-per-routine',PER_ROUTINE,
                        '--parent',control,'--parent-sha256',CONTROL,'--replay',replay,
                        '--tactical',packed/'dataset.json','--output',supervised,'--device','gpu',gpu=True)
            training = read(supervised/'protocol.json')
            selection = read(supervised/'selection.json')
            candidate = supervised/'selected/policy.keras'
            candidate_sha = sha(candidate)
            if (training['parent_sha256'] != CONTROL or training['replay_sha256'] != REPLAY
                    or training['tactical_sha256'] != sha(packed/'dataset.json')
                    or training['tactical_presentations'] < PRESENTATIONS
                    or training['distinct_training_parents'] != 38*PER_ROUTINE
                    or any(training['actual_training_by_family'][f]['distinct_parents'] != PER_ROUTINE for f in families)
                    or training['tactical_loss_fraction'] != .2 or selection['status'] != 'selected'
                    or selection['parent_sha256'] != CONTROL or selection['winner']['update'] != training['updates']
                    or selection['winner']['model_sha256'] != candidate_sha or candidate_sha == CONTROL
                    or selection['winner']['manifest_sha256'] != sha(candidate.with_suffix('.manifest.json'))):
                raise ValueError('The final mixed checkpoint differs from the predeclared dose or parent')
        with stage(root,'evaluating'):
            execute(PROJECT/'scripts/evaluate_control_curriculum.py','--checkpoint',candidate,
                    '--checkpoint-sha256',candidate_sha,'--output',evaluation,'--control-dir',control_dir,
                    '--engine-project',engine,'--runtime',runtime,'--workers',args.eval_workers)
            outcome = read(evaluation/'completion.json')
            weighted = outcome['panels']['weighted']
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
        pin_completion(root/'completion.json',result)
        atomic(root/'pipeline-status.json',(json.dumps(dict(experiment='Experiment G',stage='complete',
               status='complete',updated_unix=time.time()))+'\n').encode())


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ('run-root','runtime','control-dir','replay','engine-project'):
        parser.add_argument('--'+key,required=True,type=Path)
    parser.add_argument('--generation-unit')
    parser.add_argument('--workers', type=int, default=20)
    parser.add_argument('--pack-workers', type=int, default=14)
    parser.add_argument('--eval-workers', type=int, default=32)
    run(parser.parse_args())
