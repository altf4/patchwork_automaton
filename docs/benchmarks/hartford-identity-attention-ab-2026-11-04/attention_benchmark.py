"""Read-only attention equivalence and isolated GPU performance acceptance.

Run with the candidate frozen project on PYTHONPATH. Original attention methods
are extracted from the pinned original source, without importing/re-registering
its model classes. Each implementation runs in a fresh process. Existing model,
optimizer, RNG and rollout files are read and hashed; updates are ephemeral.
No collectors, gameplay, evaluation or checkpoint publication are invoked.
"""
import argparse
import ast
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time
import types


def sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b''):
            h.update(chunk)
    return h.hexdigest()


def read(path):
    return json.loads(Path(path).read_text())


def retained_games(path, pins):
    if path.is_dir():
        files = sorted(path.glob('game-*.json'))
        rows = [read(p) for p in files]
        pins.update({str(p): sha(p) for p in files})
    else:
        rows = read(path)
        pins[str(path)] = sha(path)
    if not isinstance(rows, list) or len(rows) != 1000 or len({g['index'] for g in rows}) != 1000:
        raise ValueError('Expected exactly 1000 distinct retained round outcomes')
    return rows


def publish(path, value):
    path = Path(path)
    with path.open('x') as stream:
        json.dump(value, stream, indent=2, allow_nan=False)
        stream.write('\n')
        stream.flush()
        os.fsync(stream.fileno())


def original_methods(path, tf):
    tree = ast.parse(Path(path).read_text())
    cls = next(n for n in tree.body if isinstance(n, ast.ClassDef)
               and n.name == 'IdentityAttentionResidual')
    methods = [n for n in cls.body if isinstance(n, ast.FunctionDef)
               and n.name in ('_one_attention', 'attend')]
    if {n.name for n in methods} != {'_one_attention', 'attend'}:
        raise ValueError('Original attention methods not found')
    namespace = {'tf': tf}
    exec(compile(ast.Module(body=methods, type_ignores=[]), str(path), 'exec'), namespace)
    return {name: namespace[name] for name in ('_one_attention', 'attend')}


def bind_original(model, methods):
    for branch in ('actor', 'critic'):
        layer = getattr(model, branch).attention
        for name, function in methods.items():
            setattr(layer, name, types.MethodType(function, layer))


def close_enough(actual, expected, *, atol, rtol, label):
    import numpy as np
    actual, expected = np.asarray(actual), np.asarray(expected)
    if actual.shape != expected.shape or not np.isfinite(actual).all() or not np.isfinite(expected).all():
        raise ValueError('Nonfinite or mismatched arrays: ' + label)
    delta = np.abs(actual.astype(np.float64) - expected.astype(np.float64))
    threshold = atol + rtol * np.abs(expected.astype(np.float64))
    if np.any(delta > threshold):
        raise ValueError(f'{label}: max error {delta.max(initial=0):.8g}, '
                         f'{int(np.sum(delta > threshold))} values exceed atol={atol}, rtol={rtol}')
    return dict(max_absolute_error=float(delta.max(initial=0)), atol=atol, rtol=rtol,
                elements=int(actual.size))


def probability_equivalence(actual, expected):
    """Independent policy-space gate; padded logits have zero probability."""
    import numpy as np
    def probabilities(values):
        values=np.asarray(values,np.float64)
        exponential=np.exp(values-values.max(axis=-1,keepdims=True))
        return exponential/exponential.sum(axis=-1,keepdims=True)
    a,b=probabilities(actual),probabilities(expected)
    delta=float(np.max(np.abs(a-b)))
    with np.errstate(divide='ignore',invalid='ignore'):
        divergence=np.where(b>0,b*(np.log(b)-np.log(a)),0.).sum(axis=-1)
    if not np.isfinite(divergence).all() or delta>1e-5 or float(divergence.max())>1e-9:
        raise ValueError('Policy probability/KL equivalence gate failed')
    return dict(max_probability_absolute_error=delta,max_state_kl=max(0.,float(divergence.max())),
                probability_limit=1e-5,max_state_kl_limit=1e-9)


def authorize_comparison_reuse(original, diagnostic_path):
    """Require independent rounding evidence before replacing a verifier gate."""
    diagnostic=read(diagnostic_path)
    if diagnostic.get('passed') is not True or diagnostic.get('benchmark_v1_modified') is not False:
        raise ValueError('Numerical diagnostic has not passed')
    if Path(diagnostic['original_benchmark']).resolve()!=original.resolve():
        raise ValueError('Diagnostic refers to a different benchmark')
    original_self=diagnostic['repeated_unchanged_models']['reference']['preserved_benchmark_comparisons']
    if sum(x['logits']['tolerance_violations'] for x in original_self)<1:
        raise ValueError('Original-model repeat did not demonstrate the strict-verifier flaw')
    witnesses=diagnostic['real_qkv_float64_witnesses']
    if len(witnesses)!=8:
        raise ValueError('All eight real self/cross-attention witnesses are required')
    for witness in witnesses:
        if set(witness['checks'])!={'output','dq','dk','dv'}:
            raise ValueError('Incomplete float64 mathematical witness')
        for check in witness['checks'].values():
            if check['tolerance_violations'] or max(check['atol'],check['rtol'])>1e-10:
                raise ValueError('Float64 output/gradient mathematical witness failed')
    pins=diagnostic['original_artifact_pins']
    for path,digest in pins.items():
        if sha(path)!=digest:
            raise ValueError('Original numerical evidence changed: '+path)
    original_files={str(p):sha(p) for p in original.rglob('*') if p.is_file()}
    pinned_files={p:d for p,d in pins.items() if Path(p).is_relative_to(original)}
    if original_files!=pinned_files:
        raise ValueError('Original benchmark file manifest changed')
    diagnostic_guard=diagnostic_path.parent.with_name(diagnostic_path.parent.name+'-guard')/'guard-status.json'
    if read(diagnostic_guard).get('guard_exit_code')!=0:
        raise ValueError('Numerical diagnostic guard did not exit normally')
    prior_guard=original.parent/'benchmark-guard-v1/guard-status.json'
    if read(prior_guard).get('guard_exit_code')!=1:
        raise ValueError('Expected original failed benchmark guard evidence')
    return dict(kind='benchmark-numerical-verification-v2',diagnostic=str(diagnostic_path),
        diagnostic_sha256=sha(diagnostic_path),diagnostic_guard_sha256=sha(diagnostic_guard),
        original_benchmark=str(original),original_benchmark_artifact_hashes=original_files,
        original_failed_guard=str(prior_guard),original_failed_guard_sha256=sha(prior_guard),
        correction='Output-only float32 verifier tolerance after unchanged-model and float64 proof; callback API repaired',
        output_tolerances=dict(atol=1e-5,rtol=5e-6),gradient_and_adam_tolerances_unchanged=True,
        probability_limit=1e-5,max_state_kl_limit=1e-9,
        reused_comparison_workers=2,new_games=0,training_source_changed=False,
        production_guards_changed=False,production_artifacts_mutated=False)


def worker(args):
    import numpy as np
    from patchwork_automaton.neural.devices import configure_runtime, device_scope, assert_model_device
    configure_runtime('gpu')
    import tensorflow as tf
    import keras
    from patchwork_automaton.neural.standard_policy import StandardPolicy
    from patchwork_automaton.neural.experiment import make_trainer
    from patchwork_automaton.neural.batching import record_batch, input_signature
    from patchwork_automaton.neural.rollout_records import read_trajectory
    from patchwork_automaton.neural.ppo import normalized_advantages
    from patchwork_automaton.neural import compact_attention_model as attention
    from examples.train_hartford_ppo import training_state, validate_collection

    output = args.output / (args.worker + '-' + args.mode)
    output.mkdir(exist_ok=False)
    pins = {str(p): sha(p) for p in sorted(args.checkpoint.iterdir()) if p.is_file()}
    pins.update({str(args.original_source): sha(args.original_source),
                 str(Path(attention.__file__)): sha(attention.__file__), str(Path(__file__)): sha(__file__)})
    state = read(args.checkpoint / 'state.json')
    games = retained_games(args.games, pins)
    if {g['index'] for g in games} != set(range(state['round'] * 1000, (state['round'] + 1) * 1000)):
        raise ValueError('Retained games are not the next round for this checkpoint')
    if args.games.is_dir():
        schedule = args.games.parent / 'schedule.json'
        pins[str(schedule)] = sha(schedule)
        validate_collection(games, read(schedule), state['round'])
    games = [g for g in games if g['partition'] == 'training']
    if len(games) != 800:
        raise ValueError('Benchmark requires the unchanged 800-game training partition')
    trajectories = [t for g in games for t in g['trajectories']]
    for trajectory in trajectories:
        path = str(Path(trajectory['path']))
        actual = sha(path)
        if actual != trajectory['sha256']:
            raise ValueError('Retained trajectory hash changed: ' + path)
        pins[path] = actual
    methods = original_methods(args.original_source, tf)
    with device_scope('gpu'):
        model = StandardPolicy.load(args.checkpoint / 'policy.keras').model
        if getattr(model, 'architecture', None) != 'compact-attention-standard-v1':
            raise ValueError('Expected a learned attention checkpoint')
        if args.worker == 'reference':
            bind_original(model, methods)
        assert_model_device(model, 'gpu')
        for branch in ('actor', 'critic'):
            head = getattr(model, branch).attention.output_layer
            if not any(np.any(v.numpy() != 0) for v in head.trainable_variables):
                raise ValueError('Equivalence requires learned nonzero attention heads')
        trainer = make_trainer(model, state['config'])
        trainer.compile()
        for filename, optimizer, counter in (
                ('optimizer.npz', trainer.optimizer, 'optimizer_steps'),
                ('critic-optimizer.npz', trainer.critic_optimizer, 'critic_optimizer_steps')):
            with np.load(args.checkpoint / filename, allow_pickle=False) as archive:
                if len(archive.files) != len(optimizer.variables):
                    raise ValueError('Optimizer schema mismatch')
                for i, variable in enumerate(optimizer.variables):
                    variable.assign(archive[f'v{i}'])
            if int(optimizer.iterations) != state[counter]:
                raise ValueError('Optimizer iteration mismatch')
        trainer.rng.bit_generator.state = state['trainer_rng_state']
        before = training_state(model, trainer)
        result = dict(variant=args.worker, mode=args.mode, tensorflow=tf.__version__, keras=keras.__version__,
                      device=tf.config.list_physical_devices('GPU')[0].name,
                      checkpoint_round=state['round'], input_games=len(games),
                      input_samples=sum(t['samples'] for t in trajectories),
                      model_variables=len(model.trainable_variables), initial_state=before,
                      production_updates=0, new_games=0, production_artifact_writes=0)

        if args.mode == 'full':
            trainer.update_timeout_seconds = 1800
            trainer.progress_callback = lambda event: print(json.dumps(event), flush=True)
            tf.config.experimental.reset_memory_stats('GPU:0')
            begin = time.monotonic()
            result['update'] = trainer.update_files(trajectories)
            result['elapsed_seconds'] = time.monotonic() - begin
            result['gpu_memory'] = tf.config.experimental.get_memory_info('GPU:0')
            result['final_state'] = training_state(model, trainer)
            for owner in (model, trainer.optimizer, trainer.critic_optimizer):
                for var in owner.variables:
                    if not np.isfinite(var.numpy()).all():
                        raise ValueError('Nonfinite ephemeral updated state')
        else:
            count = result['input_samples']
            if args.batch_size != state['config']['train_batch']:
                raise ValueError('Use the production minibatch size')
            wanted = args.batch_size * args.batches
            if wanted > count:
                raise ValueError('Too few retained samples for disjoint benchmark batches')
            chosen = np.random.default_rng(592611040).choice(count, wanted, replace=False)
            needed = set(map(int, chosen)); retained = {}
            returns = []; values = []; choices = []
            cursor = 0
            for trajectory in trajectories:
                seen = 0
                for record in read_trajectory(trajectory['path']):
                    if cursor in needed:
                        retained[cursor] = record
                    returns.append(trajectory['reward']); values.append(record.value)
                    choices.append(len(record.log_probs) > 1)
                    cursor += 1; seen += 1
                if seen != trajectory['samples']:
                    raise ValueError('Retained trajectory sample count mismatch')
            if cursor != count or len(retained) != wanted:
                raise ValueError('Missing selected samples')
            returns = np.asarray(returns, np.float32)
            advantages = normalized_advantages(returns, np.asarray(values, np.float32),
                np.asarray(choices, bool), trainer.advantage_scale_floor)
            result['selected_flat_indices'] = chosen.tolist()
            result['batches'] = []
            first = None
            compiled = None
            for batch_index in range(args.batches):
                ids = chosen[batch_index * args.batch_size:(batch_index + 1) * args.batch_size]
                records = [retained[int(i)] for i in ids]
                batch = record_batch(model, records)
                if first is None:
                    first = (batch, np.asarray([r.action for r in records], np.int32), returns[ids],
                             np.asarray([r.log_probs[r.action] for r in records], np.float32), advantages[ids])
                if compiled is None:
                    @tf.function(input_signature=[input_signature(batch)], autograph=False)
                    def forward(b):
                        out = model(b, training=False)
                        return out['logits'], out['value']

                    @tf.function(input_signature=[input_signature(batch)], autograph=False)
                    def gradients(b):
                        with tf.GradientTape() as tape:
                            out = model(b, training=True)
                            logits = tf.where(b['candidate_mask'], out['logits'], tf.zeros_like(out['logits']))
                            weights = tf.sin(tf.cast(tf.range(tf.size(logits)), tf.float32) + .2)
                            actor = tf.math.divide_no_nan(tf.reduce_sum(tf.reshape(logits, [-1]) * weights),
                                tf.reduce_sum(tf.cast(b['candidate_mask'], tf.float32)))
                            target = tf.sin(tf.cast(tf.range(b['n_examples']), tf.float32) + .7)[:, None]
                            loss = actor + tf.reduce_mean(tf.square(out['value'] - target))
                        grads = tape.gradient(loss, model.trainable_variables)
                        if any(g is None for g in grads):
                            raise ValueError('Disconnected model gradient')
                        grads = [tf.convert_to_tensor(g) for g in grads]
                        return [loss] + grads

                    @tf.function(input_signature=[input_signature(batch)], autograph=False)
                    def backward_timing(b):
                        outputs = gradients(b)
                        return outputs[0], tf.linalg.global_norm(outputs[1:])
                    compiled = (forward, gradients, backward_timing)
                # First calls compile outside timed repetitions; materializing
                # every output ensures GPU work has completed before timing.
                for function in (forward, backward_timing):
                    for tensor in function(batch):
                        tensor.numpy()
                outputs = forward(batch); grads = gradients(batch)
                np.savez(output / f'batch-{batch_index}.npz',
                    logits=outputs[0].numpy(), value=outputs[1].numpy(),
                    **{f'g{i}': v.numpy() for i, v in enumerate(grads)})
                timings = {}
                for label, function in (('forward', forward), ('forward_backward', backward_timing)):
                    tf.config.experimental.reset_memory_stats('GPU:0')
                    baseline = tf.config.experimental.get_memory_info('GPU:0')['current']
                    elapsed = []
                    for _ in range(args.repeats):
                        begin = time.monotonic()
                        for tensor in function(batch):
                            tensor.numpy()
                        elapsed.append(time.monotonic() - begin)
                    memory = tf.config.experimental.get_memory_info('GPU:0')
                    timings[label] = dict(seconds=elapsed, median_seconds=float(np.median(elapsed)),
                        gpu_baseline_bytes=baseline, gpu_memory=memory,
                        gpu_peak_above_baseline_bytes=memory['peak'] - baseline)
                key_lengths = tf.math.unsorted_segment_sum(tf.cast(batch['identity_board'], tf.int32),
                    batch['identity_owner'], batch['n_examples']).numpy()
                query_lengths = tf.math.unsorted_segment_sum(tf.ones_like(batch['action_owner']),
                    batch['action_owner'], batch['n_examples']).numpy()
                result['batches'].append(dict(index=batch_index, states=len(records),
                    board_size_quantiles=np.quantile(key_lengths, [0,.5,.9,.99,1]).tolist(),
                    action_size_quantiles=np.quantile(query_lengths, [0,.5,.9,.99,1]).tolist(), timings=timings))
            if training_state(model, trainer) != before:
                raise ValueError('Read-only gradients/timing changed model, Adam or RNG')
            # One real actor and critic Adam step from identical saved states.
            # The frozen advantages use the original full-round normalization.
            trainer.step(*first).numpy()
            trainer.critic_step(first[0], first[2])
            arrays = {}
            for label, variables in (('model', model.variables), ('actor_adam', trainer.optimizer.variables),
                                     ('critic_adam', trainer.critic_optimizer.variables)):
                arrays.update({f'{label}_{i}': v.numpy() for i, v in enumerate(variables)})
            np.savez(output / 'one-step.npz', **arrays)
            result['one_step_saved'] = True
            result['synthetic_attention'] = synthetic(attention, methods, args.worker, output, tf)

    for path, digest in pins.items():
        if sha(path) != digest:
            raise ValueError('Benchmark mutated an input artifact: ' + path)
    result['artifact_hashes_before_and_after'] = pins
    result['passed'] = True
    publish(output / 'result.json', result)


def synthetic(attention, methods, variant, output, tf):
    import numpy as np
    layer = attention.IdentityAttentionResidual()
    if variant == 'reference':
        for name, function in methods.items():
            setattr(layer, name, types.MethodType(function, layer))
    cases = [([], []), ([0, 0], [0, 0]), ([1, 7, 513], [0, 0, 0]),
             ([0, 1, 257, 3, 0, 513], [5, 0, 9, 513, 0, 17]),
             ([1, 3, 17, 257] * 129, [0, 2, 11, 65] * 129)]
    evidence = []
    for index, (ql, kl) in enumerate(cases):
        rng = np.random.default_rng(592611100 + index)
        arrays = [tf.constant(rng.normal(size=(n, 32)).astype(np.float32))
                  for n in (sum(ql), sum(kl), sum(kl))]
        ql_tensor = tf.constant(ql, tf.int32); kl_tensor = tf.constant(kl, tf.int32)
        @tf.function(autograph=False)
        def evaluate(q, k, v):
            with tf.GradientTape() as tape:
                tape.watch((q, k, v))
                out = layer.attend(q, k, v, ql_tensor, kl_tensor)
                weight = tf.sin(tf.cast(tf.range(tf.size(out)), tf.float32) + .3)
                loss = tf.reduce_sum(tf.reshape(out, [-1]) * weight)
            grads = tape.gradient(loss, (q, k, v), unconnected_gradients=tf.UnconnectedGradients.ZERO)
            return [out] + list(grads)
        actual = evaluate(*arrays)
        for item in actual:
            if not np.isfinite(item.numpy()).all():
                raise ValueError('Synthetic attention produced nonfinite output/gradient')
        np.savez(output / f'synthetic-{index}.npz', **{f'x{i}': x.numpy() for i, x in enumerate(actual)})
        evidence.append(dict(case=index, query_lengths=ql, key_lengths=kl))
    return evidence


def cpu_worker(args):
    import numpy as np
    from patchwork_automaton.neural.devices import configure_runtime, device_scope, assert_model_device
    configure_runtime('cpu', hide_gpu=True)
    import tensorflow as tf
    from patchwork_automaton.neural.standard_policy import StandardPolicy
    from patchwork_automaton.neural.rollout_records import read_trajectory
    from patchwork_automaton.neural.batching import record_batch, input_signature
    from patchwork_automaton.neural import compact_attention_model as attention
    output = args.output / (args.worker + '-cpu')
    output.mkdir(exist_ok=False)
    pins = {str(p): sha(p) for p in sorted(args.checkpoint.iterdir()) if p.is_file()}
    pins.update({str(args.original_source): sha(args.original_source),
                 str(Path(attention.__file__)): sha(attention.__file__), str(Path(__file__)): sha(__file__)})
    games = [g for g in retained_games(args.games, pins) if g['partition'] == 'training']
    rng = np.random.default_rng(592611041)
    records = []; selected = []
    for index in rng.choice(len(games), 16, replace=False):
        game = games[int(index)]
        trajectory = game['trajectories'][0]
        if sha(trajectory['path']) != trajectory['sha256']:
            raise ValueError('CPU benchmark trajectory changed')
        pins[trajectory['path']] = trajectory['sha256']
        samples = list(read_trajectory(trajectory['path']))
        if len(samples) != trajectory['samples']:
            raise ValueError('CPU benchmark trajectory truncated')
        offset = int(rng.integers(len(samples)))
        records.append(samples[offset]); selected.append([game['index'], offset])
    with device_scope('cpu'):
        model = StandardPolicy.load(args.checkpoint / 'policy.keras').model
        if args.worker == 'reference':
            bind_original(model, original_methods(args.original_source, tf))
        assert_model_device(model, 'cpu')
        weights = [v.numpy().copy() for v in model.variables]
        batch = record_batch(model, records)
        @tf.function(input_signature=[input_signature(batch)], autograph=False)
        def forward(b):
            outputs = model(b, training=False)
            return outputs['logits'], outputs['value']
        timings = {}
        for size in (1, 4, 16):
            batch = record_batch(model, records[:size])
            for value in forward(batch):
                value.numpy()
            elapsed = []
            for _ in range(max(10, args.repeats)):
                started = time.monotonic()
                outputs = forward(batch)
                for value in outputs:
                    value.numpy()
                elapsed.append(time.monotonic() - started)
            np.savez(output / f'batch-{size}.npz', logits=outputs[0].numpy(), value=outputs[1].numpy())
            timings[str(size)] = dict(seconds=elapsed, median_seconds=float(np.median(elapsed)))
        for previous, variable in zip(weights, model.variables):
            np.testing.assert_array_equal(previous, variable.numpy())
    for path, digest in pins.items():
        if sha(path) != digest:
            raise ValueError('CPU benchmark mutated an input artifact')
    publish(output / 'result.json', dict(passed=True, variant=args.worker, device='CPU:0',
        timings=timings, selected_game_sample_indices=selected,
        artifact_hashes_before_and_after=pins, new_games=0, production_updates=0))


def run(args):
    import numpy as np
    args.output.mkdir(exist_ok=False, parents=True)
    publish(args.output / 'request.json', dict(checkpoint=str(args.checkpoint), games=str(args.games),
        original_source=str(args.original_source), batch_size=args.batch_size, batches=args.batches,
        repeats=args.repeats, full_update=args.full_update, script_sha256=sha(__file__),
        reuse_comparisons=str(args.reuse_comparisons) if args.reuse_comparisons else None,
        numerical_diagnostic=str(args.numerical_diagnostic) if args.numerical_diagnostic else None,
        purpose='Execution equivalence and performance; no gameplay or policy strength estimate'))
    def launch(variant, mode):
        command = [sys.executable, str(Path(__file__).resolve()), '--checkpoint', str(args.checkpoint),
            '--games', str(args.games), '--original-source', str(args.original_source),
            '--output', str(args.output), '--worker', variant, '--mode', mode,
            '--batch-size', str(args.batch_size), '--batches', str(args.batches), '--repeats', str(args.repeats)]
        log = args.output / f'{variant}-{mode}.log'
        with log.open('x') as stream:
            subprocess.run(command, stdout=stream, stderr=subprocess.STDOUT, check=True)
        return read(args.output / f'{variant}-{mode}/result.json')
    resolution=None
    if args.reuse_comparisons:
        resolution=authorize_comparison_reuse(args.reuse_comparisons,args.numerical_diagnostic)
        previous=read(args.reuse_comparisons/'request.json')
        for key in ('checkpoint','games','original_source','batch_size','batches','repeats'):
            current=getattr(args,key)
            if key in ('checkpoint','games','original_source'):current=str(current)
            if previous[key]!=current:
                raise ValueError('Cannot reuse comparisons with changed inputs: '+key)
        publish(args.output/'verification-resolution.json',resolution)
        for variant in ('reference','candidate'):
            shutil.copytree(args.reuse_comparisons/(variant+'-compare'),args.output/(variant+'-compare'))
        reference=read(args.output/'reference-compare/result.json')
        candidate=read(args.output/'candidate-compare/result.json')
    else:
        reference = launch('reference', 'compare')
        candidate = launch('candidate', 'compare')
    if reference['initial_state'] != candidate['initial_state']:
        raise ValueError('Reference/candidate did not start from identical full state')
    if reference['selected_flat_indices'] != candidate['selected_flat_indices']:
        raise ValueError('Reference/candidate samples differ')
    comparisons = {}
    source = args.output / 'reference-compare'; destination = args.output / 'candidate-compare'
    for path in sorted(source.glob('*.npz')):
        values = {}
        with np.load(path, allow_pickle=False) as expected, np.load(destination / path.name, allow_pickle=False) as actual:
            if set(actual.files) != set(expected.files):
                raise ValueError('Comparison artifact schema changed')
            for key in expected.files:
                # Fixed in advance; never automatically loosen on a failure.
                atol, rtol = ((1e-5 if resolution else 2e-6, 5e-6)
                    if key in ('logits','value') else (2e-6, 2e-4))
                values[key] = close_enough(actual[key], expected[key], atol=atol, rtol=rtol,
                                           label=path.name + '/' + key)
            if 'logits' in actual.files:
                values['policy_probability']=probability_equivalence(actual['logits'],expected['logits'])
        comparisons[path.name] = values
    speedup = {}
    for metric in ('forward', 'forward_backward'):
        old = float(np.median([b['timings'][metric]['median_seconds'] for b in reference['batches']]))
        new = float(np.median([b['timings'][metric]['median_seconds'] for b in candidate['batches']]))
        speedup[metric] = dict(reference_seconds=old, candidate_seconds=new, ratio=old/new)
    publish(args.output / 'equivalence.json', dict(passed=True, comparisons=comparisons,
        initial_state_equal=True, minibatch_indices_equal=True, speedup=speedup))
    cpu = {variant: launch(variant, 'cpu') for variant in ('reference', 'candidate')}
    cpu_speedup = {}
    for size in (1, 4, 16):
        path = f'batch-{size}.npz'
        with np.load(args.output / 'reference-cpu' / path, allow_pickle=False) as expected, \
                np.load(args.output / 'candidate-cpu' / path, allow_pickle=False) as actual:
            for key in ('logits', 'value'):
                close_enough(actual[key], expected[key], atol=1e-5 if resolution else 2e-6,
                    rtol=5e-6, label='CPU/' + path + '/' + key)
            probability_equivalence(actual['logits'],expected['logits'])
        old = cpu['reference']['timings'][str(size)]['median_seconds']
        new = cpu['candidate']['timings'][str(size)]['median_seconds']
        cpu_speedup[str(size)] = dict(reference_seconds=old, candidate_seconds=new, ratio=old/new)
    publish(args.output / 'cpu-equivalence.json', dict(passed=True, speedup=cpu_speedup))
    full = {}
    variants = {'none': [], 'candidate': ['candidate'], 'both': ['reference','candidate']}[args.full_update]
    for variant in variants:
        full[variant] = launch(variant, 'full')
    if resolution:
        authorize_comparison_reuse(args.reuse_comparisons,args.numerical_diagnostic)
    result = dict(passed=True, numerical_equivalence_passed=True, speedup=speedup,
        verification_resolution=resolution,
        cpu_inference_speedup=cpu_speedup, cpu_implementations=cpu,
        full_update=full, implementations={'reference': reference, 'candidate': candidate},
        production_updates=0, new_games=0, policy_strength_evaluation=False,
        caveat='Floating-point equivalent execution; timings describe this device and retained round only.')
    publish(args.output / 'result.json', result)
    print(json.dumps(dict(passed=True, speedup=speedup,
        full_update_seconds={k:v['elapsed_seconds'] for k,v in full.items()})), flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--checkpoint', type=Path, required=True, help='Explicit learned round directory, never latest')
    parser.add_argument('--games', type=Path, required=True, help='Complete retained round games.json or results directory')
    parser.add_argument('--original-source', type=Path, required=True, help='Original project-v2 compact_attention_model.py')
    parser.add_argument('--output', type=Path, required=True, help='New evidence directory; existing directories rejected')
    parser.add_argument('--batch-size', type=int, default=512)
    parser.add_argument('--batches', type=int, default=3)
    parser.add_argument('--repeats', type=int, default=5)
    parser.add_argument('--full-update', choices=('none','candidate','both'), default='candidate')
    parser.add_argument('--reuse-comparisons',type=Path)
    parser.add_argument('--numerical-diagnostic',type=Path)
    parser.add_argument('--worker', choices=('reference','candidate'))
    parser.add_argument('--mode', choices=('compare','full','cpu'), default='compare')
    arguments = parser.parse_args()
    if arguments.batches < 1 or arguments.repeats < 1:
        parser.error('Positive batches/repeats required')
    if bool(arguments.reuse_comparisons)!=bool(arguments.numerical_diagnostic):
        parser.error('Comparison reuse requires its pinned numerical diagnostic')
    if arguments.worker and arguments.mode == 'cpu':
        cpu_worker(arguments)
    elif arguments.worker:
        worker(arguments)
    else:
        run(arguments)
