"""Disposable capacity benchmark over retained Hartford trajectories; no games/publication.

Run each size in a fresh process under an external physical-memory watchdog.
Repeated games are workload simulation, not new data or training results.
block-isolated retains each old interning dictionary and starts a new lookup
every retained 800-game block. This deliberately disallows cross-block reuse.
"""
import argparse
from concurrent.futures import ThreadPoolExecutor
import gc
import hashlib
import json
import math
import os
from pathlib import Path
import resource
import threading
import time
import traceback


def sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for b in iter(lambda: f.read(1024 * 1024), b''):
            h.update(b)
    return h.hexdigest()


def read(path):
    return json.loads(Path(path).read_text())


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--launch', type=Path, required=True)
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--games', type=int, required=True)
    p.add_argument('--mode', choices=('fast', 'full'), default='fast')
    p.add_argument('--interning', choices=('repeated', 'block-isolated'), default='block-isolated')
    p.add_argument('--steps', type=int, default=32)
    args = p.parse_args()
    if args.games < 1000 or args.games % 1000 or args.steps < 1:
        raise ValueError('Use positive multiples of1000 collection-equivalent games')
    args.output.mkdir(parents=True, exist_ok=False)
    started = time.monotonic()
    lock = threading.Lock()
    stopped = threading.Event()
    phase = ['initializing']
    peak = dict(rss_bytes=0, minimum_memavailable_bytes=2**63, swap_bytes=0)
    tf = None

    def sample():
        status = dict(line.split(':', 1) for line in Path('/proc/self/status').read_text().splitlines() if ':' in line)
        mem = dict(line.split(':', 1) for line in Path('/proc/meminfo').read_text().splitlines())
        rss = int(status['VmRSS'].split()[0]) * 1024
        available = int(mem['MemAvailable'].split()[0]) * 1024
        swap = int(status.get('VmSwap', '0').split()[0]) * 1024
        peak['rss_bytes'] = max(peak['rss_bytes'], rss)
        peak['minimum_memavailable_bytes'] = min(peak['minimum_memavailable_bytes'], available)
        peak['swap_bytes'] = max(peak['swap_bytes'], swap)
        return dict(elapsed_seconds=time.monotonic()-started, phase=phase[0], rss_bytes=rss,
                    memavailable_bytes=available, process_swap_bytes=swap,
                    maxrss_bytes=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*1024)

    def emit(event, **extra):
        record = dict(event=event, **sample(), **extra)
        if tf is not None:
            try:
                record['gpu_memory'] = tf.config.experimental.get_memory_info('GPU:0')
            except Exception:
                pass
        with lock:
            with (args.output/'events.jsonl').open('a') as f:
                f.write(json.dumps(record, allow_nan=False)+'\n')
                f.flush()
            (args.output/'latest.json').write_text(json.dumps(record, indent=2)+'\n')
        return record

    def monitor():
        while not stopped.wait(.2):
            try:
                emit('memory_sample')
            except Exception:
                pass

    thread = threading.Thread(target=monitor, daemon=True)
    thread.start()
    pins = {str(args.launch): sha(args.launch), str(Path(__file__)): sha(__file__)}
    result = dict(mode=args.mode, interning=args.interning, collection_equivalent_games=args.games,
                  training_game_copies=args.games*4//5, heldout_game_equivalents=args.games//5,
                  new_games=0, production_updates=0, production_artifact_writes=0,
                  note='Repeated retained games are synthetic memory load, never a strength/learning result.')
    try:
        import numpy as np
        from patchwork_automaton.neural.devices import configure_runtime, device_scope, assert_model_device
        configure_runtime('gpu')
        import tensorflow as tensorflow
        tf = tensorflow
        import keras
        from patchwork_automaton.neural.standard_policy import StandardPolicy
        from patchwork_automaton.neural.experiment import make_trainer
        from patchwork_automaton.neural.batching import model_example_batch
        from patchwork_automaton.neural.compact_dispatch import codec, neural
        from patchwork_automaton.neural.compact_standard_model import CompactActorCritic
        from examples.train_hartford_ppo import training_state

        l = read(args.launch)
        arm = Path(l['arms']['control']['output'])
        checkpoint = arm/'checkpoints/round-0049'
        state = read(checkpoint/'state.json')
        if state['round'] != 49 or state['config']['architecture'] != 'compact-identity-standard-v2':
            raise ValueError('Expected original compact control checkpoint49')
        for path in checkpoint.iterdir():
            if path.is_file():
                pins[str(path)] = sha(path)
        report_path = arm/'report.json'
        pins[str(report_path)] = sha(report_path)
        report = read(report_path)
        r = next(x for x in report['rounds'] if x['round'] == 50)
        games_path = Path(r['games_file'])
        pins[str(games_path)] = sha(games_path)
        if pins[str(games_path)] != r['games_sha256']:
            raise ValueError('Committed games hash mismatch')
        games = [g for g in read(games_path) if g['partition'] == 'training']
        if len(games) != 800:
            raise ValueError('Expected800 retained training games')
        original = [t for g in games for t in g['trajectories']]
        for t in original:
            path = str(t['path'])
            pins[path] = sha(path)
            if pins[path] != t['sha256']:
                raise ValueError('Retained trajectory hash mismatch: '+path)
        trajectories = original * (args.games//1000)
        block_samples = sum(t['samples'] for t in original)
        result.update(unique_training_games=800, unique_training_samples=block_samples,
                      samples=block_samples*(args.games//1000), input_hashes=pins.copy())
        (args.output/'input-hashes.json').write_text(json.dumps(pins, indent=2)+'\n')
        phase[0] = 'loading_model'
        emit('phase')
        config = dict(state['config'])
        config['compact_input_mib'] = 65536
        config['value_max_steps'] = 157*(args.games//1000)
        result['disposable_settings'] = dict(input_budget_bytes=65536*1024**2,
            critic_step_cap=config['value_max_steps'], minibatch=config['train_batch'], epochs=config['ppo_epochs'])
        with device_scope('gpu'):
            model = StandardPolicy.load(checkpoint/'policy.keras').model
            assert_model_device(model, 'gpu')
            trainer = make_trainer(model, config)
            trainer.compile()
            for filename, opt, key in [('optimizer.npz', trainer.optimizer, 'optimizer_steps'),
                                      ('critic-optimizer.npz', trainer.critic_optimizer, 'critic_optimizer_steps')]:
                with np.load(checkpoint/filename, allow_pickle=False) as z:
                    if set(z.files) != {f'v{i}' for i in range(len(opt.variables))}:
                        raise ValueError('Optimizer schema mismatch')
                    for i, v in enumerate(opt.variables):
                        v.assign(z[f'v{i}'])
                if int(opt.iterations) != state[key]:
                    raise ValueError('Optimizer iteration mismatch')
            trainer.rng.bit_generator.state = state['trainer_rng_state']
        result['initial_state'] = training_state(model, trainer)
        # Keep the production driver two CPU replicas resident during updates.
        with device_scope('cpu'):
            replicas = []
            for _ in range(2):
                replica = keras.saving.deserialize_keras_object(keras.saving.serialize_keras_object(model))
                replica(model_example_batch(replica), training=False)
                replica.set_weights(model.get_weights())
                replicas.append(replica)

        codec_module = codec(model)
        original_builder = codec_module.PackedBuilder
        class ProbeBuilder(original_builder):
            def append(self, record, *, action=None):
                if (args.interning == 'block-isolated' and self.count and self.count % block_samples == 0):
                    if not hasattr(self, '_retired_lookups'):
                        self._retired_lookups = []
                    for table in self.tables.values():
                        self._retired_lookups.append(table['lookup'])
                        table['lookup'] = {}
                    emit('interning_block_boundary', samples=self.count)
                return super().append(record, action=action)
            def finish(self):
                phase[0] = 'concatenating_arrays'
                emit('phase', samples=self.count)
                return super().finish()
        codec_module.PackedBuilder = ProbeBuilder
        result['code_hashes'] = {str(Path(codec_module.__file__)): sha(codec_module.__file__)}
        import patchwork_automaton.neural.compact_ppo as compact_ppo
        result['code_hashes'][str(Path(compact_ppo.__file__))] = sha(compact_ppo.__file__)
        pins.update(result['code_hashes'])
        (args.output/'input-hashes.json').write_text(json.dumps(pins, indent=2)+'\n')

        def progress(event):
            phase[0] = event.get('phase', phase[0])
            emit('trainer_progress', progress=event)
        trainer.progress_callback = progress
        trainer.update_timeout_seconds = 3600
        tf.config.experimental.reset_memory_stats('GPU:0')
        phase[0] = 'packing'
        emit('phase')
        begin = time.monotonic()
        if args.mode == 'full':
            with device_scope('gpu'):
                result['update'] = trainer.update_files(trajectories)
        else:
            neural_module = neural(model)
            original_store = neural_module.TensorStore
            captured = {}
            class Captured(Exception):
                pass
            class ProbeStore(original_store):
                def __init__(self, arrays):
                    phase[0] = 'gpu_store_transfer'
                    emit('phase', input_bytes=sum(a.nbytes for a in arrays.values()))
                    # Preserve production host scratch, excluding dead builder.
                    captured['host_arrays'] = [arrays[k] for k in ('returns','adv','advancing')]
                    captured['host_arrays'] += [np.zeros(len(arrays['returns']), np.float32),
                                               np.diff(arrays['action_splits']) > 1]
                    super().__init__(arrays)
                    captured['store'] = self
                    emit('store_resident', input_bytes=self.bytes)
                    raise Captured()
            neural_module.TensorStore = ProbeStore
            try:
                with device_scope('gpu'):
                    trainer.update_files(trajectories)
            except Captured:
                pass
            finally:
                neural_module.TensorStore = original_store
            gc.collect()
            store = captured['store']
            count = result['samples']
            orders = [trainer.rng.permutation(count) for _ in range(trainer.epochs+1)]
            result['input_bytes'] = store.bytes
            result['packing_and_transfer_seconds'] = time.monotonic()-begin
            @tf.function(input_signature=[tf.TensorSpec([None],tf.int32)], autograph=False)
            def prepare(ids):
                with tf.device(trainer.device):
                    b = store.batch(ids)
                    b['advance_memory'] = tf.gather(store.data['advancing'], ids)[:,None]
                    full = CompactActorCritic.dense_logits(tf.gather(store.data['behavior_log_probs'], b['action_indices']), b)
                    actions = tf.gather(store.data['action'], ids)
                    chosen = tf.gather(full, actions, axis=1, batch_dims=1)
                    return b, actions, tf.gather(store.data['returns'],ids), chosen, tf.gather(store.data['adv'],ids), full
            phase[0] = 'representative_concurrent_steps'
            emit('phase', input_bytes=store.bytes)
            limit = min(args.steps, math.ceil(count/trainer.batch_size))
            # Include the same per-state gather/forward/drift and gradient kernels.
            # Select positions spanning the full globally shuffled sample array.
            offsets = np.linspace(0, max(0,count-trainer.batch_size), limit, dtype=int)
            def critic():
                with device_scope('gpu'):
                    norms = []
                    for offset in offsets:
                        b, _, r, _, _, _ = prepare(orders[0][offset:offset+trainer.batch_size].astype(np.int32))
                        norms.append(float(trainer.critic_step(b, r)))
                    return norms
            with ThreadPoolExecutor(max_workers=1) as pool:
                future = pool.submit(critic)
                actor_norms = []
                with device_scope('gpu'):
                    for i, offset in enumerate(offsets):
                        b,a,r,old,adv,full = prepare(orders[-1][offset:offset+trainer.batch_size].astype(np.int32))
                        metrics, drift = map(np.asarray, trainer.measure_with_drift(b,a,r,old,adv,full))
                        if not np.isfinite(metrics).all() or not np.isfinite(drift).all():
                            raise ValueError('Nonfinite measurement')
                        actor_norms.append(float(trainer.step(b,a,r,old,adv)))
                        emit('representative_step', step=i+1, steps=limit)
                critic_norms = future.result()
            if not np.isfinite(actor_norms+critic_norms).all():
                raise ValueError('Nonfinite representative gradients')
            result['representative_actor_steps'] = limit
            result['representative_critic_steps'] = limit
            result['full_update_completed'] = False
        if args.mode == 'full':
            result['full_update_completed'] = True
        result['update_elapsed_seconds'] = time.monotonic()-begin
        result['gpu_memory'] = tf.config.experimental.get_memory_info('GPU:0')
        result['final_state'] = training_state(model, trainer)
        for owner in (model, trainer.optimizer, trainer.critic_optimizer):
            for v in owner.variables:
                if not np.isfinite(v.numpy()).all():
                    raise ValueError('Nonfinite disposable state')
        phase[0] = 'verifying_preservation'
        emit('phase')
        changed = [path for path, digest in pins.items() if sha(path) != digest]
        if changed:
            raise ValueError('Input files changed: '+repr(changed))
        result.update(status='passed', input_files_verified=len(pins), inputs_unchanged=True)
    except BaseException as error:
        result.update(status='failed', error_type=type(error).__name__, error=str(error), traceback=traceback.format_exc())
        raise
    finally:
        stopped.set()
        thread.join(timeout=2)
        result['elapsed_seconds'] = time.monotonic()-started
        result['peak'] = peak
        result['last_memory'] = sample()
        with (args.output/'result.json').open('x') as f:
            json.dump(result, f, indent=2, allow_nan=False)
            f.write('\n')
        print(json.dumps({k:result.get(k) for k in ('status','collection_equivalent_games','samples','input_bytes','gpu_memory','peak','elapsed_seconds')}), flush=True)


if __name__ == '__main__':
    main()
