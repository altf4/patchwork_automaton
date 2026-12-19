"""Disposable learning from fixed-state comparative-action rollout labels.

Scientific input access is separated: prepare reads training discovery only,
fit reads prepared training arrays only, and analysis opens validation banks.
The restore/proof procedure is adapted from the completed learning-signal
probe.py; no dynamic import of that mutable operations file is used.
"""
import argparse
from copy import deepcopy
import hashlib
import json
import math
import os
from pathlib import Path
import pickle
import shutil
import tempfile
import time

import numpy as np

EPOCHS = 20
BATCH_SIZE = 32
CHECKPOINT_EPOCHS = (0, 1, 5, 10, 20)
BRANCHES = ('counterfactual', 'anchor')
REPLICATES = 16
MIN_ROOTS = 60
REASONS = ('terminal', 'turn_limit', 'decision_limit', 'wall_clock_timeout')


def sha(path):
    with Path(path).open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def read(path):
    return json.loads(Path(path).read_text())


def canonical(value):
    return json.dumps(value, sort_keys=True, separators=(',', ':'), allow_nan=False)


def write(path, value):
    # Complete strict serialization before creating anything. Do not coerce
    # unsupported values or nonfinite numbers into strings/nulls.
    payload = (json.dumps(value, indent=2, sort_keys=True, allow_nan=False)+'\n').encode()
    path = Path(path); path.parent.mkdir(parents=True, exist_ok=True)
    descriptor, temporary = tempfile.mkstemp(prefix='.'+path.name+'.pending-', dir=path.parent)
    try:
        with os.fdopen(descriptor, 'wb') as stream:
            stream.write(payload); stream.flush(); os.fsync(stream.fileno())
        # Hard-link publication is atomic and refuses an existing destination.
        os.link(temporary, path)
        directory = os.open(path.parent, os.O_RDONLY | os.O_DIRECTORY)
        try: os.fsync(directory)
        finally: os.close(directory)
    finally:
        os.unlink(temporary)


def emit(phase, **value):
    print(json.dumps(dict(phase=phase, **value), allow_nan=False), flush=True)


def verify(pins):
    for path, digest in pins.items():
        if sha(path) != digest:
            raise ValueError('Pinned input changed: ' + str(path))


def linear_target(pi0, q, eta=1.):
    """Conservative target linear in full-state action values, never argmax."""
    p, q = np.asarray(pi0, np.float64), np.asarray(q, np.float64)
    if p.ndim != 1 or p.shape != q.shape or not 2 <= len(p) <= 4:
        raise ValueError('Expected every legal action at a two-to-four-action root')
    if (not np.isfinite(p).all() or not np.isfinite(q).all() or np.any(p < 0)
            or not np.isclose(p.sum(), 1., rtol=0., atol=2e-6)
            or np.any(q < 0) or np.any(q > 1) or eta != 1.):
        raise ValueError('Invalid probability, score, or fixed coefficient')
    p = p / p.sum()  # canonicalize only floating-point normalization noise
    target = p * (1. + q - np.dot(p, q))
    if np.any(target < -1e-14) or not np.isclose(target.sum(), 1., atol=1e-12):
        raise ValueError('Linear target violated the simplex')
    return p, target


def paired_interval(values, seed, resamples=4000):
    values = np.asarray(values, np.float64)
    if values.ndim != 1 or not len(values) or not np.isfinite(values).all() or resamples != 4000:
        raise ValueError('Invalid whole-rootgame bootstrap input')
    rng = np.random.default_rng(seed)
    draws = rng.integers(len(values), size=(resamples, len(values)))
    samples = values[draws].mean(axis=1)
    return dict(mean=float(values.mean()), ci95=np.quantile(samples, [.025, .975]).tolist(),
                root_games=len(values), seed=seed, resamples=resamples,
                method='Whole-rootgame percentile bootstrap; equal root weights; nominal pointwise 95%')


def dataset_rows(path):
    dataset = read(path)
    roots = dataset['roots']
    if len(roots) != 200 or len({str(r['root_id']) for r in roots}) != 200:
        raise ValueError('Expected the fixed 200 distinct root attempts')
    if any(r['partition'] not in ('training', 'validation') for r in roots):
        raise ValueError('Unknown root partition')
    if any(sum(r['partition'] == split for r in roots) != 100 for split in ('training', 'validation')):
        raise ValueError('The fixed whole-game split changed')
    if any(sorted(r['pair_index'] for r in roots if r['partition'] == split) != list(range(100))
           for split in ('training', 'validation')):
        raise ValueError('Each partition must retain all 100 ordered matchup attempts')
    if any(r['status'] not in ('selected', 'no_root') for r in roots):
        raise ValueError('Root attempt failed or was silently omitted')
    selected = [r for r in roots if r['status'] == 'selected']
    for root in selected:
        actions, p = root['actions'], root['pi0']
        linear_target(p, np.zeros(len(actions)))
        if hashlib.sha256(canonical(actions).encode()).hexdigest() != root['action_sha256']:
            raise ValueError('Root action order changed')
    coverage = {split: dict(attempts=100,
        eligible=sum(r['partition'] == split for r in selected),
        focal_decks=sorted({r['learner_deck'] for r in selected if r['partition'] == split}))
        for split in ('training', 'validation')}
    sufficient = all(v['eligible'] >= MIN_ROOTS and len(v['focal_decks']) == 10 for v in coverage.values())
    return dataset, roots, selected, coverage, sufficient


def load_bank(root, bank, accessed):
    """Read a complete independently seeded bank, retaining every adjudication."""
    if bank not in ('discovery', 'validation'):
        raise ValueError('Unknown continuation bank')
    n = len(root['actions']); scores = np.full((n, REPLICATES), np.nan)
    seen = set(); seeds = {}; rows = []
    paths = root['outcomes'][bank]
    if len(paths) != n * REPLICATES:
        raise ValueError('Missing or extra continuation identities')
    for path in paths:
        digest = root['outcome_sha256'][path]
        if sha(path) != digest:
            raise ValueError('Continuation outcome changed')
        accessed[str(path)] = digest
        row = read(path); action, rep = row['action_index'], row['replicate']
        if (str(row['root_id']) != str(root['root_id']) or row['bank'] != bank
                or type(action) is not int or type(rep) is not int
                or not 0 <= action < n or not 0 <= rep < REPLICATES
                or (action, rep) in seen):
            raise ValueError('Continuation identity mismatch')
        if row['status'] not in ('win', 'loss', 'draw') or row['score'] != {'win':1., 'loss':0., 'draw':.5}[row['status']]:
            raise ValueError('Outcome score is not the declared focal score')
        # Independently reproduce the collector's collect-phase identity and
        # completion admission. This does not import an external operations file.
        expected_seeds = [822611060000 + 10000*root['index']
                          + 1000*('discovery', 'validation').index(bank) + 10*rep + seat
                          for seat in range(2)]
        if (row['policy_seeds'] != expected_seeds
                or row['root_json_sha256'] != root['root_json_sha256']
                or row['action_sha256'] != hashlib.sha256(canonical(root['actions'][action]).encode()).hexdigest()):
            raise ValueError('Continuation provenance or preregistered policy seed differs')
        if (row['reason'] not in REASONS or type(row['adjudicated']) is not bool
                or row['adjudicated'] != (row['reason'] != 'terminal')
                or (row['adjudicated'] and row['status'] != 'draw')):
            raise ValueError('Invalid continuation reason/adjudication')
        seed = canonical(row['policy_seeds'])
        if rep in seeds and seeds[rep] != seed:
            raise ValueError('Actions do not use matched continuation policy seeds')
        seeds[rep] = seed; seen.add((action, rep)); scores[action, rep] = row['score']; rows.append(row)
    if not np.isfinite(scores).all() or len(set(seeds.values())) != REPLICATES:
        raise ValueError('Incomplete bank or reused replicate stream')
    return scores, rows, set(seeds.values())


def audit_root(root, accessed):
    path = root['root_json_path']
    if sha(path) != root['root_json_sha256']:
        raise ValueError('Root metadata changed')
    saved = read(path)
    if any(root.get(key) != value for key, value in saved.items()):
        raise ValueError('Embedded root metadata differs from the durable root')
    accessed[path] = root['root_json_sha256']


def action_adjudications(actions, rows):
    """Retain the denominator and each completion reason for every legal action."""
    result = []
    for index, action in enumerate(actions):
        selected = [r for r in rows if r['action_index'] == index]
        result.append(dict(action_index=index, kind=action['kind'], outcomes=len(selected),
            adjudicated=sum(r['adjudicated'] for r in selected),
            reasons={reason:sum(r['reason'] == reason for r in selected) for reason in REASONS}))
    return result


def record(root, accessed):
    from patchwork_automaton.neural.compact_identity import IdentityDecision
    path = root['encoded_record_path']; digest = root['encoded_record_sha256']
    if sha(path) != digest:
        raise ValueError('Actor-visible encoded root changed')
    accessed[str(path)] = digest
    with Path(path).open('rb') as stream:
        value = pickle.load(stream)
        if stream.read(1): raise ValueError('Trailing data in encoded root')
    if not isinstance(value, IdentityDecision) or len(value.roles) != len(root['actions']):
        raise ValueError('Encoded candidates differ from the complete action set')
    return value


def prepare(spec, output):
    from patchwork_automaton.neural.compact_identity import PackedBuilder
    target = output/'prepared'
    if target.exists(): raise FileExistsError('Preparation already attempted')
    target.mkdir(parents=True)
    dataset, roots, selected, coverage, sufficient = dataset_rows(spec['dataset'])
    accessed = {spec['dataset']: sha(spec['dataset'])}
    rows = [r for r in selected if r['partition'] == 'training']
    result = dict(schema=1, status='prepared' if sufficient else 'insufficient_coverage',
        dataset=spec['dataset'], dataset_sha256=sha(spec['dataset']), coverage=coverage,
        sufficient_coverage=sufficient, root_ids=[r['root_id'] for r in rows],
        forbidden_inputs='Validation-bank outcomes and held-out root records/labels are not opened by prepare or fit.',
        model_input='Existing actor-visible IdentityDecision only; Q and targets are separate supervised arrays.',
        epochs=EPOCHS, batch_size=BATCH_SIZE, eta=1., input_hashes=accessed)
    if sufficient:
        builder = PackedBuilder(max_bytes=1024**3)
        p0, targets, qs = [], [], []
        for root in rows:
            audit_root(root, accessed)
            scores, _, _ = load_bank(root, 'discovery', accessed)
            q = scores.mean(axis=1); p, t = linear_target(root['pi0'], q)
            builder.append(record(root, accessed)); p0.extend(p); targets.extend(t); qs.extend(q)
        arrays = builder.finish()
        arrays.update(pi0=np.asarray(p0, np.float32), counterfactual_target=np.asarray(targets, np.float32),
                      discovery_q=np.asarray(qs, np.float32))
        packed = target/'training.npz'
        with packed.open('xb') as stream: np.savez(stream, **arrays)
        state_path = Path(spec['parent_checkpoint'])/'state.json'
        state = read(state_path); rng = np.random.default_rng(); rng.bit_generator.state = state['trainer_rng_state']
        orders = np.asarray([rng.permutation(len(rows)) for _ in range(EPOCHS)], np.int32)
        order_path = target/'orders.npy'
        with order_path.open('xb') as stream: np.save(stream, orders, allow_pickle=False)
        result.update(packed_path=str(packed), packed_sha256=sha(packed), packed_bytes=sum(v.nbytes for v in arrays.values()),
            orders_path=str(order_path), orders_sha256=sha(order_path), parent_state_sha256=sha(state_path),
            original_trainer_rng=state['trainer_rng_state'], selected_training_roots=len(rows),
            array_shapes={k:list(v.shape) for k,v in arrays.items()})
    write(output/'preparation.json', result)
    emit('prepared', status=result['status'], coverage=coverage)


def restore(spec, target):
    # Adapted verbatim in substance from the audited prior learning-signal probe;
    # this version changes no private checkpoint configuration at all.
    from examples.train_hartford_ppo import CHECKPOINT_FILES, checkpoint_hashes, training_state
    from patchwork_automaton.neural.experiment import load_checkpoint
    from patchwork_automaton.neural.standard_policy import StandardPolicy
    from patchwork_automaton.neural.compact_identity_model import CompactIdentityActorCritic
    from patchwork_automaton.neural.inference_processes import weights_digest
    parent = Path(spec['parent_checkpoint']); original = read(parent/'state.json')
    if sha(parent/'policy.keras') != spec['parent_policy_sha256']:
        raise ValueError('Original policy changed')
    checkpoint = target/'checkpoints'/parent.name; checkpoint.mkdir(parents=True)
    pins = checkpoint_hashes(parent)
    for name in CHECKPOINT_FILES: shutil.copyfile(parent/name, checkpoint/name)
    write(checkpoint.parent/'latest.json', dict(checkpoint=parent.name))
    model, trainer, state = load_checkpoint(checkpoint.parent, policy_type=StandardPolicy)
    if type(model) is not CompactIdentityActorCritic or model.use_rules or not model.use_identity:
        raise ValueError('Expected the unchanged compact identity-only parent')
    for name, optimizer in (('optimizer.npz', trainer.optimizer), ('critic-optimizer.npz', trainer.critic_optimizer)):
        with np.load(parent/name, allow_pickle=False) as values:
            if set(values.files) != {f'v{i}' for i in range(len(optimizer.variables))}:
                raise ValueError('Optimizer inventory changed')
            for i, variable in enumerate(optimizer.variables): np.testing.assert_array_equal(variable.numpy(), values[f'v{i}'])
    if trainer.rng.bit_generator.state != original['trainer_rng_state'] or checkpoint_hashes(checkpoint) != pins or checkpoint_hashes(parent) != pins:
        raise ValueError('Original checkpoint/RNG bytes changed')
    hashes = training_state(model, trainer)
    proof = dict(original_checkpoint=str(parent), original_checkpoint_hashes=pins,
        model_sha256=hashes[0], actor_adam_sha256=hashes[1], critic_adam_sha256=hashes[2], rng_state=hashes[3],
        actor_weights_sha256=weights_digest(model.actor.get_weights()), critic_weights_sha256=weights_digest(model.critic.get_weights()),
        actor_iterations=int(trainer.optimizer.iterations), critic_iterations=int(trainer.critic_optimizer.iterations),
        saved_actor_learning_rate=float(trainer.optimizer.learning_rate.numpy()),
        saved_critic_learning_rate=float(trainer.critic_optimizer.learning_rate.numpy()),
        all_original_arrays_exact=True, restored_before_custom_tracing=True)
    if not np.isclose(proof['saved_actor_learning_rate'], .0001, rtol=1e-6, atol=0.) or trainer.clip_norm != 1.:
        raise ValueError('Saved actor learning rate or global norm cap differs')
    return model, trainer, state, proof


def flat(values):
    return np.concatenate([np.asarray(v).ravel() for v in values]).astype(np.float64)


def geometry(a, b):
    a, b = flat(a), flat(b); delta = a-b
    if not np.isfinite(a).all() or not np.isfinite(b).all(): raise ValueError('Nonfinite gradient')
    norm = max(float(np.linalg.norm(a)), float(np.linalg.norm(b)), 1e-30)
    return dict(relative_delta=float(np.linalg.norm(delta))/norm, delta_norm=float(np.linalg.norm(delta)),
                max_abs=float(np.max(np.abs(delta), initial=0.)), norm=float(norm))


def gradient_parity(a, b):
    """Predeclared mixed-norm admission also covers a legitimate null signal."""
    comparison = geometry(a, b)
    relative_limit, absolute_floor = 5e-5, 2e-6
    bound = max(relative_limit*comparison['norm'], absolute_floor)
    return dict(**comparison, passed=bool(comparison['delta_norm'] <= bound and comparison['max_abs'] <= absolute_floor),
        relative_ceiling=relative_limit, absolute_l2_floor=absolute_floor, absolute_component_ceiling=absolute_floor,
        l2_bound=bound, regime='relative' if relative_limit*comparison['norm'] >= absolute_floor else 'absolute_floor')


def dense_sidecar(store, key, batch):
    import tensorflow as tf
    from patchwork_automaton.neural.compact_standard_model import CompactActorCritic
    value = CompactActorCritic.dense_logits(tf.gather(store.data[key], batch['action_indices']), batch)
    return tf.where(batch['candidate_mask'], value, tf.zeros_like(value))


def predict(model, store, count):
    import tensorflow as tf
    values = []
    for first in range(0, count, BATCH_SIZE):
        b = store.batch(np.arange(first, min(first+BATCH_SIZE, count), dtype=np.int32))
        p = tf.nn.softmax(model.actor_output(b, training=False)['logits'])
        values.extend(p.numpy()[i, :int(n)].astype(np.float64) for i,n in enumerate(tf.reduce_sum(tf.cast(b['candidate_mask'],tf.int32),axis=1).numpy()))
    return values


def fit(spec, output, name):
    if name not in BRANCHES: raise ValueError('Unknown disposable branch')
    root = output/'branches'/name
    if root.exists(): raise FileExistsError('Disposable fit already attempted; preserve evidence')
    root.mkdir(parents=True)
    prepared = read(output/'preparation.json')
    if not prepared['sufficient_coverage']:
        write(root/'fit.json', dict(status='skipped_insufficient_coverage', branch=name, production_updates=0))
        emit('fit_skipped', branch=name, reason='insufficient_coverage'); return
    for key in ('packed', 'orders'):
        if sha(prepared[key+'_path']) != prepared[key+'_sha256']:
            raise ValueError('Prepared training-only input changed')
    if sha(Path(spec['parent_checkpoint'])/'state.json') != prepared['parent_state_sha256']:
        raise ValueError('Parent state changed after minibatch scheduling')
    import tensorflow as tf
    from patchwork_automaton.neural.devices import configure_runtime, device_scope, assert_model_device
    from patchwork_automaton.neural.compact_identity_model import TensorStore
    from patchwork_automaton.neural.ppo import _assert_finite_gradients
    from patchwork_automaton.neural.standard_policy import StandardPolicy
    from patchwork_automaton.neural.inference_processes import weights_digest
    configure_runtime('gpu'); began = time.monotonic()
    with device_scope('gpu'):
        model, trainer, state, proof = restore(spec, root); assert_model_device(model, 'gpu')
        with np.load(prepared['packed_path'], allow_pickle=False) as data: arrays = {k:data[k] for k in data.files}
        store = TensorStore(arrays); count = len(arrays['action']); orders = np.load(prepared['orders_path'], allow_pickle=False)
        if orders.shape != (EPOCHS, count): raise ValueError('Matched minibatch order shape changed')
        initial_probs = predict(model, store, count)
        for i,p in enumerate(initial_probs):
            old = arrays['pi0'][arrays['action_splits'][i]:arrays['action_splits'][i+1]]
            np.testing.assert_allclose(p, old, rtol=5e-5, atol=5e-6)
        # Read-only common-forward gradient identity; no extra Adam step.
        ids = orders[0, :BATCH_SIZE]; b = store.batch(ids); q = dense_sidecar(store, 'discovery_q', b)
        with tf.GradientTape(persistent=True) as tape:
            logp = tf.nn.log_softmax(model.actor_output(b, training=True)['logits']); p = tf.exp(logp)
            ref = tf.stop_gradient(p); value = tf.reduce_sum(ref*q, axis=1, keepdims=True)
            target = tf.stop_gradient(ref*(1.+q-value))
            ce = -tf.reduce_mean(tf.reduce_sum(target*logp, axis=1))
            anchor = -tf.reduce_mean(tf.reduce_sum(ref*logp, axis=1))
            utility = -tf.reduce_mean(tf.reduce_sum(p*q, axis=1))
            centered = ce-anchor
        ga = [tf.convert_to_tensor(g) for g in tape.gradient(centered, trainer.actor_variables)]
        gb = [tf.convert_to_tensor(g) for g in tape.gradient(utility, trainer.actor_variables)]; del tape
        parity = gradient_parity(ga, gb)
        write(root/'gradient-parity.json', dict(**parity,
              actual_optimizer_steps=0, scope='Common-forward linear-target CE minus anchor gradient equals expected-Q gradient at initial policy'))
        if not parity['passed']:
            raise ValueError('Linear target gradient identity failed')
        target_key = 'counterfactual_target' if name == 'counterfactual' else 'pi0'
        @tf.function(input_signature=[tf.TensorSpec([None], tf.int32)], autograph=False)
        def step(ids):
            b = store.batch(ids); target = dense_sidecar(store, target_key, b)
            with tf.GradientTape() as tape:
                logp = tf.nn.log_softmax(model.actor_output(b, training=True)['logits'])
                loss = -tf.reduce_mean(tf.reduce_sum(target*logp, axis=1))
            gradients = [tf.convert_to_tensor(g) for g in tape.gradient(loss, trainer.actor_variables)]
            with tf.control_dependencies([_assert_finite_gradients(gradients, 'Nonfinite counterfactual supervised gradient')]):
                clipped, norm = tf.clip_by_global_norm(gradients, 1.)
                with tf.control_dependencies([tf.debugging.assert_all_finite(norm, 'Nonfinite supervised gradient norm')]):
                    trainer.optimizer.apply_gradients(zip(clipped, trainer.actor_variables))
            return loss, norm
        checkpoints = []; steps = 0; norms = []; losses = []
        def save(epoch):
            for variable in list(model.weights)+list(trainer.optimizer.variables)+list(trainer.critic_optimizer.variables):
                if not np.isfinite(variable.numpy()).all(): raise FloatingPointError('Nonfinite model or optimizer')
            if weights_digest(model.critic.get_weights()) != proof['critic_weights_sha256'] or weights_digest([v.numpy() for v in trainer.critic_optimizer.variables]) != proof['critic_adam_sha256']:
                raise ValueError('Actor-only fit changed critic or critic Adam')
            target = root/f'epoch-{epoch:02d}.keras'; StandardPolicy(model).save(target)
            predictions = root/f'epoch-{epoch:02d}-training-probabilities.json'
            write(predictions, dict(root_ids=prepared['root_ids'], probabilities=[p.tolist() for p in predict(model,store,count)]))
            checkpoints.append(dict(epoch=epoch, actor_steps=steps, path=str(target), sha256=sha(target),
                manifest_path=str(target.with_suffix('.manifest.json')), manifest_sha256=sha(target.with_suffix('.manifest.json')),
                training_probabilities_path=str(predictions), training_probabilities_sha256=sha(predictions)))
        save(0)
        for epoch in range(1, EPOCHS+1):
            order = trainer.rng.permutation(count).astype(np.int32)
            if not np.array_equal(order, orders[epoch-1]): raise ValueError('Actor minibatch order differs')
            for first in range(0, count, BATCH_SIZE):
                loss, norm = step(order[first:first+BATCH_SIZE]); losses.append(float(loss)); norms.append(float(norm)); steps += 1
            if epoch in CHECKPOINT_EPOCHS:
                save(epoch); emit('fit_checkpoint', branch=name, epoch=epoch, steps=steps)
        if int(trainer.optimizer.iterations) != proof['actor_iterations']+steps:
            raise ValueError('Actor Adam counter continuity failed')
        files = []
        for key, optimizer in (('actor-adam',trainer.optimizer), ('critic-adam',trainer.critic_optimizer)):
            path = root/(key+'.npz')
            with path.open('xb') as stream: np.savez(stream, **{f'v{i}':v.numpy() for i,v in enumerate(optimizer.variables)})
            files.append(path)
        write(root/'trainer-rng.json', trainer.rng.bit_generator.state); files.append(root/'trainer-rng.json')
        result = dict(status='complete', passed=True, branch=name, initial_proof=proof, checkpoints=checkpoints,
            actor_steps=steps, actor_iterations=int(trainer.optimizer.iterations), critic_iterations=int(trainer.critic_optimizer.iterations),
            critic_exact=True, epochs=EPOCHS, batch_size=BATCH_SIZE, learning_rate=proof['saved_actor_learning_rate'], clip_norm=1.,
            entropy_weight=0., ppo_kl_guards=False, checkpoint_selection='Fixed epoch20; no holdout selection',
            gradient_parity=parity, gradient_norm_mean=float(np.mean(norms)), global_clip_fraction=float(np.mean(np.asarray(norms)>1.)),
            training_loss_mean=float(np.mean(losses)), elapsed_seconds=time.monotonic()-began,
            training_input_hashes={prepared['packed_path']:prepared['packed_sha256'],prepared['orders_path']:prepared['orders_sha256']},
            opened_validation_outcomes=False, opened_heldout_root_records=False, production_updates=0,
            final_artifacts={str(p):sha(p) for p in files})
        write(root/'fit.json', result)
    emit('fit_complete', branch=name, steps=steps)


def distribution_metrics(p, pi0, target):
    p, pi0, target = map(lambda x: np.asarray(x,np.float64), (p,pi0,target))
    if p.shape != pi0.shape or p.shape != target.shape or not np.isfinite(p).all() or np.any(p < 0) or not np.isclose(p.sum(),1.,atol=2e-6):
        raise ValueError('Invalid learned action distribution')
    p = p/p.sum(); tiny = np.finfo(np.float64).tiny
    return dict(soft_cross_entropy=float(-np.dot(target,np.log(np.maximum(p,tiny)))),
        target_kl=float(np.sum(np.where(target>0,target*np.log(np.maximum(target,tiny)/np.maximum(p,tiny)),0.))),
        parent_kl=float(np.sum(np.where(pi0>0,pi0*np.log(np.maximum(pi0,tiny)/np.maximum(p,tiny)),0.))),
        entropy=float(-np.dot(p,np.log(np.maximum(p,tiny)))))


def analyze(spec, output, result_output=None):
    result_path = Path(result_output) if result_output is not None else output/'result.json'
    if result_path.exists(): raise FileExistsError('Analysis destination already exists; preserve and verify it')
    prepared = read(output/'preparation.json')
    if sha(spec['dataset']) != prepared['dataset_sha256']: raise ValueError('Dataset manifest changed')
    dataset, attempts, roots, coverage, sufficient = dataset_rows(spec['dataset'])
    accessed = {spec['dataset']:sha(spec['dataset'])}; labels = []
    for root in roots:
        audit_root(root, accessed)
        discovery, dr, ds = load_bank(root,'discovery',accessed)
        validation, vr, vs = load_bank(root,'validation',accessed)
        if ds & vs: raise ValueError('Discovery and validation streams overlap')
        qd, qv = discovery.mean(axis=1), validation.mean(axis=1)
        p, target = linear_target(root['pi0'],qd)
        gaps_d, gaps_v = [], []
        for i in range(len(p)):
            for j in range(i): gaps_d.append(qd[i]-qd[j]);gaps_v.append(qv[i]-qv[j])
        all_rows = dr+vr
        labels.append(dict(root_id=root['root_id'],partition=root['partition'],learner_deck=root['learner_deck'],
            opponent_deck=root['opponent_deck'],seed=root['seed'],actions=root['actions'],pi0=p.tolist(),target=target.tolist(),
            q_discovery=qd.tolist(),q_validation=qv.tolist(),discovery_scores=discovery.tolist(),validation_scores=validation.tolist(),
            parent_discovery_utility=float(np.dot(p,qd)),parent_validation_utility=float(np.dot(p,qv)),
            target_validation_gain=float(np.dot(target-p,qv)),target_discovery_gain=float(np.dot(target-p,qd)),
            action_gap_products=(np.asarray(gaps_d)*gaps_v).tolist(),action_gap_sign_matches=[float(a*b>0) for a,b in zip(gaps_d,gaps_v) if a!=0 and b!=0],
            action_gap_pairs=len(gaps_d), action_gap_non_tied_pairs=sum(1 for a,b in zip(gaps_d,gaps_v) if a!=0 and b!=0),
            action_gap_tied_pairs=sum(1 for a,b in zip(gaps_d,gaps_v) if a==0 or b==0),
            action_adjudications={bank:action_adjudications(root['actions'],rows) for bank,rows in (('discovery',dr),('validation',vr))},
            adjudicated=any(r.get('adjudicated',False) for r in all_rows),
            adjudication_counts={reason:sum(r.get('adjudicated',False) and r['reason']==reason for r in all_rows) for reason in sorted({r['reason'] for r in all_rows if r.get('adjudicated',False)})},
            outcome_count=len(all_rows),adjudicated_outcomes=sum(bool(r.get('adjudicated',False)) for r in all_rows)))
    fits = {name:read(output/'branches'/name/'fit.json') for name in BRANCHES}
    predictions = {}
    if sufficient:
        import tensorflow as tf
        from patchwork_automaton.neural.devices import configure_runtime,device_scope
        from patchwork_automaton.neural.compact_identity import PackedBuilder
        from patchwork_automaton.neural.compact_identity_model import TensorStore
        from patchwork_automaton.neural.standard_policy import StandardPolicy
        configure_runtime('cpu',hide_gpu=True)
        builder=PackedBuilder(max_bytes=1024**3)
        for root in roots:builder.append(record(root,accessed))
        with device_scope('cpu'):
            store=TensorStore(builder.finish())
            for name,fit_result in fits.items():
                if not fit_result.get('passed') or fit_result['opened_validation_outcomes'] or fit_result['opened_heldout_root_records']:
                    raise ValueError('Fit completion/data isolation failed')
                if fit_result['epochs']!=EPOCHS or fit_result['batch_size']!=BATCH_SIZE or not fit_result['critic_exact']:
                    raise ValueError('Fit protocol differs')
                verify(fit_result['final_artifacts'])
                predictions[name]={}
                for cp in fit_result['checkpoints']:
                    verify({cp['path']:cp['sha256'],cp['manifest_path']:cp['manifest_sha256'],cp['training_probabilities_path']:cp['training_probabilities_sha256']})
                    model=StandardPolicy.load(cp['path']).model
                    predictions[name][str(cp['epoch'])]=[p.tolist() for p in predict(model,store,len(roots))]
                    del model
        first=fits[BRANCHES[0]]['initial_proof']
        for fit_result in fits.values():
            for k in ('model_sha256','actor_adam_sha256','critic_adam_sha256','rng_state','actor_iterations','critic_iterations'):
                if fit_result['initial_proof'][k]!=first[k]:raise ValueError('Disposable fits did not share the initial state')
            expected_steps=EPOCHS*math.ceil(coverage['training']['eligible']/BATCH_SIZE)
            if fit_result['actor_steps']!=expected_steps or fit_result['actor_iterations']!=first['actor_iterations']+expected_steps or fit_result['critic_iterations']!=first['critic_iterations']:
                raise ValueError('Final optimizer counter continuity differs')
        for index,row in enumerate(labels):
            row['models']={}
            for name in BRANCHES:
                row['models'][name]={}
                for epoch, ps in predictions[name].items():
                    p=np.asarray(ps[index]); base=np.asarray(row['pi0']);qv=np.asarray(row['q_validation'])
                    if epoch=='0':np.testing.assert_allclose(p,base,rtol=5e-5,atol=5e-6)
                    row['models'][name][epoch]=dict(probabilities=p.tolist(),validation_gain=float(np.dot(p-base,qv)),
                        discovery_gain=float(np.dot(p-base,row['q_discovery'])),**distribution_metrics(p,base,row['target']))
            row['counterfactual_minus_anchor_validation_gain']=row['models']['counterfactual']['20']['validation_gain']-row['models']['anchor']['20']['validation_gain']
    summaries={};seed=int(spec['bootstrap_seed'])
    for si,split in enumerate(('training','validation')):
        group=[r for r in labels if r['partition']==split]
        if not group:continue
        contrasts={'target_vs_parent':[r['target_validation_gain'] for r in group]}
        if sufficient:
            contrasts.update(counterfactual_vs_parent=[r['models']['counterfactual']['20']['validation_gain'] for r in group],
                anchor_vs_parent=[r['models']['anchor']['20']['validation_gain'] for r in group],
                counterfactual_vs_anchor=[r['counterfactual_minus_anchor_validation_gain'] for r in group])
        summaries[split]=dict(roots=len(group),contrasts={name:paired_interval(v,seed+100*si+j,spec['bootstrap_resamples']) for j,(name,v) in enumerate(contrasts.items())},
            gap_product_mean=float(np.mean([np.mean(r['action_gap_products']) for r in group])),
            non_tied_gap_sign_agreement=float(np.mean([np.mean(r['action_gap_sign_matches']) for r in group if r['action_gap_sign_matches']])) if any(r['action_gap_sign_matches'] for r in group) else None,
            gap_sign_denominators=dict(roots_with_non_tied_pairs=sum(bool(r['action_gap_sign_matches']) for r in group),
                all_root_games=len(group), non_tied_pairs=sum(r['action_gap_non_tied_pairs'] for r in group),
                tied_pairs=sum(r['action_gap_tied_pairs'] for r in group), all_pairs=sum(r['action_gap_pairs'] for r in group)),
            parent_validation_score=float(np.mean([r['parent_validation_utility'] for r in group])),
            adjudicated_outcomes=sum(r['adjudicated_outcomes'] for r in group),outcomes=sum(r['outcome_count'] for r in group))
        for grouping,key in (('decks','learner_deck'),('adjudication_strata','adjudicated')):
            summaries[split][grouping]={str(value):dict(roots=len(g),target_gain=float(np.mean([r['target_validation_gain'] for r in g])),
                fitted_vs_anchor_gain=float(np.mean([r['counterfactual_minus_anchor_validation_gain'] for r in g])) if sufficient else None)
                for value in sorted({r[key] for r in group},key=str) if (g:=[r for r in group if r[key]==value])}
        kinds={a.get('kind','unknown') for r in group for a in r['actions']}
        summaries[split]['action_kinds']={kind:dict(candidate_count=sum(a.get('kind','unknown')==kind for r in group for a in r['actions']),
            banks={bank:dict(outcomes=sum(x['outcomes'] for r in group for x in r['action_adjudications'][bank] if x['kind']==kind),
                adjudicated=sum(x['adjudicated'] for r in group for x in r['action_adjudications'][bank] if x['kind']==kind),
                reasons={reason:sum(x['reasons'][reason] for r in group for x in r['action_adjudications'][bank] if x['kind']==kind) for reason in REASONS})
                for bank in ('discovery','validation')},
            target_validation_contribution=float(np.mean([sum((t-p)*q for a,t,p,q in zip(r['actions'],r['target'],r['pi0'],r['q_validation']) if a.get('kind','unknown')==kind) for r in group])),
            fitted_vs_anchor_contribution=float(np.mean([sum((p-a)*q for action,p,a,q in zip(r['actions'],r['models']['counterfactual']['20']['probabilities'],r['models']['anchor']['20']['probabilities'],r['q_validation']) if action.get('kind','unknown')==kind) for r in group])) if sufficient else None)
            for kind in sorted(kinds)}
    result=dict(schema=1,status='complete' if sufficient else 'insufficient_coverage',passed=True,production_updates=0,
        dataset_sha256=prepared['dataset_sha256'],coverage=coverage,eta=1.,replicates_per_bank=REPLICATES,
        continuation_estimand='One root action changed, then fixed parent continuation; hidden world/deck order fixed per root.',
        target_formula='pi0 * (1 + Q_discovery - pi0 dot Q_discovery)',roots=labels,fits=fits,summaries=summaries,
        input_hashes=accessed,preparation_sha256=sha(output/'preparation.json'),
        fit_hashes={name:sha(output/'branches'/name/'fit.json') for name in BRANCHES},
        limitations=['Not belief-averaged information-state action values.','Not full-game strength of deploying the fitted model at every decision.',
          'One parent, one root sample and one fit per target; nominal pointwise root-game intervals.',
          'Action-dependent deadline/turn/decision adjudications can distort labels; all are retained.',
          'Discovery/validation share the same hidden world; independence concerns continuation policy RNG only.'])
    verify(accessed);verify(spec.get('protected_files',{}));write(result_path,result)
    emit('analysis_complete',status=result['status'],coverage=coverage,summaries={k:v['contrasts'] for k,v in summaries.items()})


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--spec',type=Path,required=True);parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--phase',choices=('prepare','fit','analyze'),required=True);parser.add_argument('--branch',choices=BRANCHES)
    parser.add_argument('--result-output',type=Path,help='Separate analysis result destination; original learning inputs stay read-only')
    args=parser.parse_args()
    if args.result_output is not None and args.phase!='analyze':parser.error('--result-output is only valid with --phase analyze')
    spec=read(args.spec);output=args.output.resolve();output.mkdir(parents=True,exist_ok=True)
    if Path(spec['parent_checkpoint']).resolve() in output.parents:raise ValueError('Output overlaps original checkpoint')
    verify(spec.get('protected_files',{}))
    if args.phase=='prepare':prepare(spec,output)
    elif args.phase=='fit':fit(spec,output,args.branch)
    else:analyze(spec,output,args.result_output.resolve() if args.result_output is not None else None)


if __name__=='__main__':main()
