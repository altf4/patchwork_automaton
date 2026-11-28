"""Resume the isolated human-imitation, procedural curriculum and matched D run."""
import argparse
from contextlib import contextmanager
import fcntl
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import time


PROJECT = Path(__file__).resolve().parents[1]
IMITATION = '8eb60c734b9a9a743862d93b18e57053573f2402562ec301bb7238afae3f7971'
REPLAY = 'eb224ec1a6a3cd8a2ebe48c9998017bd963a33da474ba5712ddd1f325c7536b5'


def sha(path):
    with path.open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def read(path):
    return json.loads(path.read_bytes())


def publish(path, value):
    tmp = path.with_suffix('.partial')
    tmp.write_text(json.dumps(value, indent=2, sort_keys=True) + '\n')
    tmp.replace(path)


@contextmanager
def stage(root, name):
    status = dict(stage=name, started_unix=time.time(), status='running', pid=os.getpid())
    path = root / 'pipeline-status.json'
    publish(path, status)
    try:
        yield
    except Exception as error:
        publish(path, dict(status, status='blocked', error=str(error), updated_unix=time.time()))
        raise


def run(args):
    root = args.run_root.resolve()
    root.mkdir(parents=True, exist_ok=True)
    bench = args.bench.resolve()
    runtime = args.runtime.resolve(strict=True)
    parent = bench / 'base-models/hartford-imitation-pr688-2026-11-23/policy.keras'
    replay = args.replay.resolve(strict=True)
    env = dict(os.environ, PYTHONPATH=os.pathsep.join((str(PROJECT / 'src'), str(PROJECT))),
               PYTHONHASHSEED='0', PYTHONDONTWRITEBYTECODE='1', KERAS_BACKEND='tensorflow',
               OPENBLAS_NUM_THREADS='1', OMP_NUM_THREADS='1', TF_NUM_INTRAOP_THREADS='2',
               TF_NUM_INTEROP_THREADS='2', TF_ENABLE_ONEDNN_OPTS='0',
               PATCHWORK_NATIVE_ENCODER_LIBRARY=str(runtime / 'libpatchwork_replay_converter.so'))

    def execute(*argv, gpu=False):
        child_env = env if gpu else dict(env, CUDA_VISIBLE_DEVICES='-1')
        # An interrupted supervisor must not admit another coordinator while its
        # generation, packing, supervised, or PPO child still owns this stage.
        subprocess.run([sys.executable, '-u', *map(str, argv)], cwd=PROJECT, env=child_env,
                       check=True, pass_fds=(lock.fileno(),))

    with (root / 'pipeline.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        with stage(root, 'imitation_and_replay'):
            if sha(parent) != IMITATION or sha(replay) != REPLAY:
                raise ValueError('Archived imitation checkpoint or admitted replay manifest differs')
            protocol = dict(parent_sha256=IMITATION, replay_sha256=REPLAY,
                            runtime_sha256=sha(runtime / 'runtime-pin.json'),
                            holdout_card_seed=3, seed=42, families=38, pilot_training_per_family=100,
                            full_training_per_family=1000, validation_per_family=100, test_per_family=100,
                            tactical_loss_weight=.2, tactical_batch_size=128, max_updates=1000,
                            rl_training_games=40000, rl_mirror_games=9000, rl_endpoint_games=1000)
            pin = root / 'pipeline-protocol.json'
            if pin.exists() and read(pin) != protocol:
                raise ValueError('Cannot resume with a different experiment protocol')
            publish(pin, protocol)
        data = root / 'data'
        for label, count in [('pilot', 100), ('full', 1000)]:
            with stage(root, label + '_curriculum'):
                execute('-m', 'examples.produce_tactical_curriculum', data, '--runtime', runtime,
                        '--workers', args.workers, '--stage', label, '--seed', 42, '--holdout-card-seed', 3)
                manifest = read(data / label / 'manifest.json')
                if (len(manifest['challenge']['families']) != 38 or
                        manifest['independent_parents'] != 38 * (count + 200)):
                    raise ValueError(f'Incomplete {label} curriculum')
                coverage = read(data / label / 'coverage.json')['diversity']['combo']['training']
                if len(coverage['mechanisms']) != 5:
                    raise ValueError(f'{label} training did not cover all five combo mechanisms')
        packed = root / 'packed'
        with stage(root, 'native_replay_and_packing'):
            if not (packed / 'dataset.json').is_file():
                execute('-m', 'examples.prepare_tactical_learning', data / 'full', parent, packed,
                        '--runtime', runtime, '--policy-sha256', IMITATION, '--verify-encoder',
                        '--workers', args.pack_workers)
            receipt = read(packed / 'dataset.json')
            if (receipt['source_manifest_sha256'] != sha(data / 'full/manifest.json') or
                    receipt['checkpoint_sha256'] != IMITATION or len(receipt['families']) != 38):
                raise ValueError('Packed labels do not match the full curriculum or the imitation model')
        supervised = root / 'supervised'
        with stage(root, 'supervised_pretraining'):
            execute('-m', 'examples.train_tactical_stage', '--replay', replay, '--tactical', packed / 'dataset.json',
                    '--parent', parent, '--parent-sha256', IMITATION, '--output', supervised,
                    '--tactical-batch-size', 128, '--updates', 1000, '--device', 'gpu', gpu=True)
            selection = read(supervised / 'selection.json')
            model = supervised / 'selected/policy.keras'
            if selection['status'] != 'selected' or sha(model) != selection['winner']['model_sha256']:
                raise ValueError('A verified mixed checkpoint is required for PPO')
        with stage(root, 'reward_coverage_and_50k_ppo'):
            execute(PROJECT / 'scripts/run_curriculum_d_ppo.py', '--run-root', root, '--bench', bench,
                    '--d-project', args.d_project.resolve(strict=True),
                    '--diagnostic-assets', args.diagnostic_assets.resolve(strict=True),
                    '--parent-sha256', sha(model), gpu=True)
            if not read(root / 'rl-completion.json')['success']:
                raise ValueError('Missing 50-round completion receipt')
        publish(root / 'pipeline-status.json', dict(status='complete', updated_unix=time.time()))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run-root', type=Path, required=True)
    parser.add_argument('--bench', type=Path, default=Path('/home/altf4/benchmarks'))
    parser.add_argument('--runtime', type=Path, required=True)
    parser.add_argument('--replay', type=Path, required=True)
    parser.add_argument('--d-project', type=Path, required=True)
    parser.add_argument('--diagnostic-assets', type=Path, required=True)
    parser.add_argument('--workers', type=int, default=16)
    parser.add_argument('--pack-workers', type=int, default=4)
    run(parser.parse_args())
