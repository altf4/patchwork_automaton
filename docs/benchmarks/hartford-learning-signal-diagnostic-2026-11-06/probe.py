"""Offline positive control for the frozen Hartford actor update machinery.

Teacher actions are supervised labels, not samples from the behavior policy.
The synthetic A=+1 is supplied directly to the actor loss. These branches are
not on-policy reinforcement-learning estimates and never use terminal rewards.
"""
import argparse
from collections import Counter
from copy import deepcopy
import gc
import hashlib
import json
import math
from pathlib import Path
import shutil
import sys
import time
import traceback

import numpy as np

sys.dont_write_bytecode = True
BRANCHES = ('ce', 'ratio_unclipped', 'ratio_clipped',
            'ratio_clipped_guarded', 'ratio_clipped_guarded_entropy')
BATCH_SIZE = 512
EPOCHS = 2
SCAN_STEPS = (20, 50, 100)
BOOTSTRAP_SEED = 792611060000
_SCAN_FUNCTIONS = {}


def read(path):
    return json.loads(Path(path).read_text())


def sha(path):
    with Path(path).open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def write(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open('x') as stream:
        json.dump(value, stream, indent=2, sort_keys=True, allow_nan=False)
        stream.write('\n')
        stream.flush()
        __import__('os').fsync(stream.fileno())


def emit(phase, **value):
    print(json.dumps(dict(phase=phase, **value), allow_nan=False), flush=True)


def array_hash(value):
    value = np.asarray(value)
    digest = hashlib.sha256(str((value.shape, value.dtype.str)).encode())
    digest.update(memoryview(np.ascontiguousarray(value).reshape(-1)).cast('B'))
    return digest.hexdigest()


def verify(pins):
    for path, digest in pins.items():
        if sha(path) != digest:
            raise ValueError('Protected input changed: ' + str(path))


def select_games(dataset):
    """First training repetition and original holdout, one of every 400 cells."""
    rows = dataset['games']
    if len(rows) != 2000 or [r['index'] for r in rows] != list(range(2000)):
        raise ValueError('Expected all original 2000 ordered teacher identities')
    result = dict(training=[], validation=[])
    for row in rows:
        if row['seed'] != 722611060000 + row['index']:
            raise ValueError('Original teacher seed changed')
        expected = 'validation' if row['index'] % 5 == 4 else 'training'
        if row['partition'] != expected or row['status'] not in ('win', 'loss', 'draw'):
            raise ValueError('Original whole-game partition or status changed')
        if row['index'] % 5 in (0, 4):
            result[expected].append(row)
    for split, games in result.items():
        cells = Counter((r['learner_deck'], r['opponent_deck'], r['learner_seat'], r['starting_player']) for r in games)
        if len(games) != 400 or len(cells) != 400 or set(cells.values()) != {1}:
            raise ValueError('Subset is not balanced over the original 400 cells')
        if len({r['learner_deck'] for r in games}) != 10 or len({r['opponent_deck'] for r in games}) != 10:
            raise ValueError('Subset does not cover all ten decks')
    if {r['seed'] for r in result['training']} & {r['seed'] for r in result['validation']}:
        raise ValueError('Whole-game partitions overlap')
    return result


def geometry(first, second):
    a, b = np.asarray(first, np.float64).ravel(), np.asarray(second, np.float64).ravel()
    if a.shape != b.shape or not np.isfinite(a).all() or not np.isfinite(b).all():
        raise ValueError('Invalid geometry inputs')
    na, nb = float(np.linalg.norm(a)), float(np.linalg.norm(b))
    difference = a-b
    return dict(norm_a=na, norm_b=nb, delta_norm=float(np.linalg.norm(difference)),
        relative_delta=float(np.linalg.norm(difference))/max(na, nb, 1e-30),
        max_abs=float(np.max(np.abs(difference), initial=0.)),
        cosine=float(np.clip(np.dot(a, b)/(na*nb), -1., 1.)) if na and nb else None)


def synthetic_terms(chosen, old, clip=.2):
    chosen, old = np.broadcast_arrays(np.asarray(chosen, np.float64), np.asarray(old, np.float64))
    if not np.isfinite(chosen).all() or not np.isfinite(old).all() or not 0 < clip < 1:
        raise ValueError('Invalid synthetic objective inputs')
    ratio = np.exp(chosen-old)
    return dict(cross_entropy=-chosen, ratio=ratio,
                unclipped_surrogate=ratio, clipped_surrogate=np.minimum(ratio, np.clip(ratio, 1-clip, 1+clip)),
                clip_fraction=(np.abs(ratio-1)>clip).astype(float),
                positive_advantage_flat=(ratio>1+clip).astype(float))


def summary_from_arrays(values, games, decks, kinds, game_seeds=None):
    """Choice-weighted means with whole-game sums retained for resampling."""
    games, decks, kinds = map(np.asarray, (games, decks, kinds))
    count = len(games)
    if not count or len(decks) != count or len(kinds) != count:
        raise ValueError('Misaligned metric identities')
    values = {k: np.asarray(v, np.float64) for k, v in values.items()}
    if any(v.shape != (count,) or not np.isfinite(v).all() for v in values.values()):
        raise ValueError('Nonfinite or misaligned metrics')
    def totals(mask):
        result = dict(samples=int(np.sum(mask)))
        result.update({k: float(np.mean(v[mask])) for k, v in values.items()})
        if 'kl' in result:
            result['mean_kl'] = result.pop('kl')
            result['max_state_kl'] = float(np.max(values['kl'][mask]))
        return result
    result = totals(np.ones(count, bool))
    result['games'] = []
    for game in sorted(set(games.tolist())):
        mask = games == game
        result['games'].append(dict(index=int(game), seed=int(game_seeds[game]) if game_seeds else int(game),
            samples=int(mask.sum()), **{key+'_sum': float(value[mask].sum()) for key, value in values.items()}))
    result['decks'] = {str(key): totals(decks == key) for key in sorted(set(decks.tolist()))}
    result['action_kinds'] = {str(key): totals(kinds == key) for key in sorted(set(kinds.tolist()))}
    return result


def paired_bootstrap(first_rows, second_rows, key='cross_entropy_sum', seed=BOOTSTRAP_SEED, resamples=4000):
    a, b = ({r['index']: r for r in rows} for rows in (first_rows, second_rows))
    if len(a) != len(first_rows) or len(b) != len(second_rows) or not a or a.keys() != b.keys():
        raise ValueError('Paired game identities differ')
    delta, count = [], []
    for game in sorted(a):
        if a[game]['seed'] != b[game]['seed'] or a[game]['samples'] != b[game]['samples']:
            raise ValueError('Paired whole-game denominators differ')
        delta.append(b[game][key]-a[game][key]); count.append(a[game]['samples'])
    delta, count = np.asarray(delta), np.asarray(count)
    if not np.isfinite(delta).all() or np.any(count <= 0):
        raise ValueError('Invalid paired metrics')
    rng = np.random.default_rng(seed)
    draws = rng.integers(len(delta), size=(resamples, len(delta)))
    samples = delta[draws].sum(axis=1)/count[draws].sum(axis=1)
    return dict(mean=float(delta.sum()/count.sum()), ci95=np.quantile(samples, [.025,.975]).tolist(),
                games=len(delta), resamples=resamples, seed=seed, direction='second_minus_first',
                method='paired whole-game percentile bootstrap of ratio-of-sums; nominal pointwise 95%')


def prepare(spec, output):
    from examples.verify_hartford_imitation import bounded_host_preparation, iter_teacher_records
    from patchwork_automaton.neural.compact_identity import PackedBuilder
    from patchwork_automaton.neural.host_memory import HostMemoryReclaimer
    data = output/'data'
    if data.exists():
        raise FileExistsError('Preparation already exists; never silently repeat')
    data.mkdir(parents=True)
    selected = select_games(read(spec['teacher_dataset']))
    state = read(Path(spec['parent_checkpoint'])/'state.json')
    pins = {spec['teacher_dataset']: sha(spec['teacher_dataset'])}
    result = dict(schema=1, teacher_dataset_sha256=pins[spec['teacher_dataset']], splits={},
                  new_games=0, production_updates=0, maximum_encoded_bytes=1024**3,
                  host_preparation_virtual_ceiling_bytes=8*1024**3)
    total = 0
    with bounded_host_preparation():
        for partition, rows in selected.items():
            builder = PackedBuilder(max_bytes=1024**3-total)
            games, kinds = [], []
            for ordinal, row in enumerate(rows):
                pins[row['records_path']] = row['records_sha256']
                for item in iter_teacher_records(row):
                    builder.append(item['record']); games.append(row['index']); kinds.append(item['record'].kind)
                if (ordinal+1)%100 == 0:
                    emit('packing', partition=partition, games=ordinal+1, choices=builder.count)
            arrays = builder.finish(); del builder
            arrays['game_id'] = np.asarray(games, np.int32)
            arrays['kind_id'] = np.asarray(kinds, np.int32)
            size = sum(v.nbytes for v in arrays.values()); total += size
            if total > 1024**3:
                raise ValueError('Combined selected packed inputs exceed one GiB')
            target = data/(partition+'.npz')
            with target.open('xb') as stream:
                np.savez(stream, **arrays)
            result['splits'][partition] = dict(games=400, choices=len(games), bytes=size,
                path=str(target), sha256=sha(target), array_hashes={k:array_hash(v) for k,v in arrays.items()},
                game_ids=[r['index'] for r in rows], game_seeds={str(r['index']):r['seed'] for r in rows})
            del arrays, games, kinds
            HostMemoryReclaimer().release('signal_'+partition+'_packed')
    count = result['splits']['training']['choices']
    rng = np.random.default_rng(); rng.bit_generator.state = state['trainer_rng_state']
    for _ in range(EPOCHS): rng.permutation(count)  # original reserved critic RNG consumption
    orders = np.asarray([rng.permutation(count) for _ in range(EPOCHS)], np.int32)
    with (data/'orders.npy').open('xb') as stream: np.save(stream, orders, allow_pickle=False)
    result.update(packed_bytes=total, orders_sha256=sha(data/'orders.npy'), original_trainer_rng=state['trainer_rng_state'],
                  parent_state_sha256=sha(Path(spec['parent_checkpoint'])/'state.json'))
    write(output/'input-hashes.json', pins)
    write(output/'preparation.json', result)
    emit('prepared', train_choices=count, holdout_choices=result['splits']['validation']['choices'], bytes=total)


def restore(spec, target, entropy):
    from examples.train_hartford_ppo import CHECKPOINT_FILES, checkpoint_hashes, training_state
    from patchwork_automaton.neural.experiment import load_checkpoint
    from patchwork_automaton.neural.standard_policy import StandardPolicy
    parent = Path(spec['parent_checkpoint']); original = read(parent/'state.json')
    if sha(parent/'policy.keras') != spec['parent_policy_sha256']:
        raise ValueError('Original policy changed')
    if original['config']['ppo_epochs'] != EPOCHS or original['config']['train_batch'] != BATCH_SIZE:
        raise ValueError('Original update budget differs from declared diagnostic')
    checkpoint = target/'checkpoints'/parent.name
    checkpoint.mkdir(parents=True)
    pins = checkpoint_hashes(parent)
    for name in CHECKPOINT_FILES: shutil.copyfile(parent/name, checkpoint/name)
    private = deepcopy(original); private['config']['entropy_weight'] = entropy
    (checkpoint/'state.json').write_text(json.dumps(private, indent=2, sort_keys=True)+'\n')
    write(checkpoint.parent/'latest.json', dict(checkpoint=parent.name))
    model, trainer, state = load_checkpoint(checkpoint.parent, policy_type=StandardPolicy)
    for name, optimizer in (('optimizer.npz', trainer.optimizer), ('critic-optimizer.npz', trainer.critic_optimizer)):
        with np.load(parent/name, allow_pickle=False) as values:
            if set(values.files) != {f'v{i}' for i in range(len(optimizer.variables))}:
                raise ValueError('Optimizer variable inventory changed')
            for i, variable in enumerate(optimizer.variables): np.testing.assert_array_equal(variable.numpy(), values[f'v{i}'])
    if trainer.rng.bit_generator.state != original['trainer_rng_state']:
        raise ValueError('Trainer RNG changed before diagnostic')
    actual = checkpoint_hashes(checkpoint)
    if any(actual[k] != v for k,v in pins.items() if k!='state.json') or checkpoint_hashes(parent) != pins:
        raise ValueError('Original checkpoint bytes changed')
    hashes = training_state(model,trainer)
    from patchwork_automaton.neural.inference_processes import weights_digest
    proof = dict(original_checkpoint=str(parent), original_checkpoint_hashes=pins, model_sha256=hashes[0],
        actor_adam_sha256=hashes[1], critic_adam_sha256=hashes[2], rng_state=hashes[3],
        actor_weights_sha256=weights_digest(model.actor.get_weights()), critic_weights_sha256=weights_digest(model.critic.get_weights()),
        actor_iterations=int(trainer.optimizer.iterations), critic_iterations=int(trainer.critic_optimizer.iterations),
        saved_actor_learning_rate=float(trainer.optimizer.learning_rate.numpy()),
        epoch_learning_rate=trainer.learning_rate, entropy_weight=entropy, all_original_arrays_exact=True,
        configuration_change={'entropy_weight':entropy}, restored_before_tracing=True)
    return model,trainer,state,proof


def load_stores(output):
    from patchwork_automaton.neural.compact_identity_model import TensorStore
    metadata=read(output/'preparation.json'); stores={}; ids={}
    for split,row in metadata['splits'].items():
        if sha(row['path']) != row['sha256']: raise ValueError('Prepared data changed')
        with np.load(row['path'],allow_pickle=False) as archive: arrays={k:archive[k] for k in archive.files}
        if {k:array_hash(v) for k,v in arrays.items()} != row['array_hashes']:raise ValueError('Packed array changed')
        ids[split]=dict(games=arrays['game_id'].copy(),decks=arrays['deck'].copy(),kinds=arrays['kind_id'].copy(),
                       seeds={int(k):v for k,v in row['game_seeds'].items()})
        old=output/'data'/('old-'+split+'.npy')
        if old.exists():arrays['old_log_probs']=np.load(old,allow_pickle=False)
        stores[split]=TensorStore(arrays)
        del arrays
    return stores,ids,metadata


def flat(values):
    return np.concatenate([np.asarray(v).ravel() for v in values]).astype(np.float64)


def make_functions(model, trainer, stores):
    import tensorflow as tf
    from patchwork_automaton.neural.compact_standard_model import CompactActorCritic,objective
    from patchwork_automaton.neural.ppo import _assert_finite_gradients
    @tf.function(input_signature=[tf.TensorSpec([None],tf.int32)],autograph=False)
    def ce_step(ids):
        b=stores['training'].batch(ids)
        with tf.GradientTape() as tape:
            losses,_,_=objective(model.actor(b,training=True),b)
            loss=tf.reduce_mean(losses)
        gradients=[tf.convert_to_tensor(g) for g in tape.gradient(loss,trainer.actor_variables)]
        with tf.control_dependencies([_assert_finite_gradients(gradients,'Nonfinite supervised gradient')]):
            clipped,norm=tf.clip_by_global_norm(gradients,trainer.clip_norm)
            with tf.control_dependencies([tf.debugging.assert_all_finite(norm,'Nonfinite supervised gradient norm')]):
                trainer.optimizer.apply_gradients(zip(clipped,trainer.actor_variables))
        return loss,norm
    @tf.function(input_signature=[tf.TensorSpec([None],tf.int32)],autograph=False)
    def unclip_step(ids):
        b=stores['training'].batch(ids)
        old=CompactActorCritic.dense_logits(tf.gather(stores['training'].data['old_log_probs'],b['action_indices']),b)
        a=tf.gather(stores['training'].data['action'],ids)
        chosen_old=tf.gather(old,a,axis=1,batch_dims=1)
        with tf.GradientTape() as tape:
            logp=tf.nn.log_softmax(model.actor_output(b,training=True)['logits'])
            chosen=tf.gather(logp,a,axis=1,batch_dims=1)
            loss=-tf.reduce_mean(tf.exp(chosen-chosen_old))
        gradients=[tf.convert_to_tensor(g) for g in tape.gradient(loss,trainer.actor_variables)]
        with tf.control_dependencies([_assert_finite_gradients(gradients,'Nonfinite unclipped ratio gradient')]):
            clipped,norm=tf.clip_by_global_norm(gradients,trainer.clip_norm)
            with tf.control_dependencies([tf.debugging.assert_all_finite(norm,'Nonfinite ratio gradient norm')]):
                trainer.optimizer.apply_gradients(zip(clipped,trainer.actor_variables))
        return loss,norm
    @tf.function(input_signature=[tf.TensorSpec([None],tf.int32)],autograph=False)
    def native_preflight(ids):
        store=stores['training'];b=store.batch(ids)
        old=CompactActorCritic.dense_logits(tf.gather(store.data['old_log_probs'],b['action_indices']),b)
        a=tf.gather(store.data['action'],ids);chosen=tf.gather(old,a,axis=1,batch_dims=1)
        with tf.GradientTape() as tape:
            output=model.actor_output(b,training=True)
            metrics=trainer._terms_from_output(output,tf.nn.log_softmax(output['logits']),b,a,
                tf.zeros(tf.size(ids),tf.float32),chosen,tf.ones(tf.size(ids),tf.float32))
            loss=metrics[1]-trainer.entropy_weight*metrics[3]
        gradients=[tf.convert_to_tensor(g) for g in tape.gradient(loss,trainer.actor_variables)]
        token=_assert_finite_gradients(gradients,'Nonfinite native PPO preflight gradient')
        with tf.control_dependencies([token]):norm=tf.linalg.global_norm(gradients)
        with tf.control_dependencies([tf.debugging.assert_all_finite(norm,'Nonfinite native PPO gradient norm')]):
            return tf.identity(norm)
    def native_step(ids):
        # The frozen production kernel checks components; this diagnostic also
        # checks norm overflow before calling that unchanged kernel.
        native_preflight(ids).numpy()
        store=stores['training'];b=store.batch(ids)
        old=CompactActorCritic.dense_logits(tf.gather(store.data['old_log_probs'],b['action_indices']),b)
        a=tf.gather(store.data['action'],ids);chosen=tf.gather(old,a,axis=1,batch_dims=1)
        n=len(ids)
        return trainer.step(b,a,tf.zeros(n,tf.float32),chosen,tf.ones(n,tf.float32))
    return ce_step,unclip_step,native_step


def freeze_old(model,stores,output):
    import tensorflow as tf
    hashes={};ranges={}
    for split,store in stores.items():
        values=[];count=len(store.data['action'])
        for first in range(0,count,BATCH_SIZE):
            b=store.batch(np.arange(first,min(first+BATCH_SIZE,count),dtype=np.int32))
            logp=tf.nn.log_softmax(model.actor_output(b,training=False)['logits'])
            values.append(tf.boolean_mask(logp,b['candidate_mask']).numpy())
        old=np.concatenate(values)
        if not np.isfinite(old).all():raise ValueError('Nonfinite frozen teacher probabilities')
        path=output/'data'/('old-'+split+'.npy')
        with path.open('xb') as stream:np.save(stream,old,allow_pickle=False)
        store.data['old_log_probs']=tf.constant(old)
        hashes[split]=sha(path)
        chosen_positions=store.data['action_splits'].numpy()[:-1]+store.data['action'].numpy()
        chosen=old[chosen_positions]
        ranges[split]=dict(min_teacher_log_probability=float(chosen.min()),max_teacher_log_probability=float(chosen.max()),
                           maximum_log_ratio_if_teacher_probability_one=float(-chosen.min()))
    write(output/'frozen-probabilities.json',hashes)
    write(output/'frozen-probability-ranges.json',ranges)


def scan(model,store,identities,clip=.2):
    import tensorflow as tf
    from patchwork_automaton.neural.compact_standard_model import CompactActorCritic
    arrays={k:[] for k in ('cross_entropy','accuracy','teacher_probability','kl','clip_fraction','positive_advantage_flat',
                           'entropy','ratio_mean','clipped_surrogate','unclipped_surrogate')}
    def batch_values(ids):
        b=store.batch(ids)
        logp=tf.nn.log_softmax(model.actor_output(b,training=False)['logits'])
        a=tf.gather(store.data['action'],ids);chosen=tf.gather(logp,a,axis=1,batch_dims=1)
        old=CompactActorCritic.dense_logits(tf.gather(store.data['old_log_probs'],b['action_indices']),b)
        chosen_old=tf.gather(old,a,axis=1,batch_dims=1);ratio=tf.exp(chosen-chosen_old)
        return (-chosen,tf.cast(tf.argmax(logp,axis=1,output_type=tf.int32)==a,tf.float32),tf.exp(chosen),
            tf.maximum(tf.reduce_sum(tf.exp(old)*(old-logp),axis=1),0.),tf.cast(tf.abs(ratio-1)>clip,tf.float32),
            tf.cast(ratio>1+clip,tf.float32),-tf.reduce_sum(tf.exp(logp)*logp,axis=1),ratio,
            tf.minimum(ratio,tf.clip_by_value(ratio,1-clip,1+clip)),ratio)
    cache_key=(id(model),id(store),float(clip))
    if cache_key not in _SCAN_FUNCTIONS:
        _SCAN_FUNCTIONS[cache_key]=tf.function(batch_values,input_signature=[tf.TensorSpec([None],tf.int32)],autograph=False)
    chunk=_SCAN_FUNCTIONS[cache_key]
    count=len(identities['games'])
    for first in range(0,count,BATCH_SIZE):
        values=chunk(np.arange(first,min(first+BATCH_SIZE,count),dtype=np.int32))
        for key,value in zip(arrays,values):arrays[key].append(value.numpy())
    arrays={k:np.concatenate(v) for k,v in arrays.items()}
    return summary_from_arrays(arrays,identities['games'],identities['decks'],identities['kinds'],identities['seeds'])


def scan_pair(model,stores,identities,clip):
    return {split:scan(model,store,identities[split],clip) for split,store in stores.items()}


def parity(spec,output):
    import tensorflow as tf
    from patchwork_automaton.neural.devices import configure_runtime,device_scope,assert_model_device
    from patchwork_automaton.neural.compact_standard_model import objective
    configure_runtime('gpu')
    target=output/'parity-state'
    if target.exists():raise FileExistsError('Parity already attempted; preserve and diagnose')
    with device_scope('gpu'):
        model,trainer,state,proof=restore(spec,target,0.)
        assert_model_device(model,'gpu');stores,identities,metadata=load_stores(output)
        freeze_old(model,stores,output)
        ids=np.load(output/'data/orders.npy',allow_pickle=False)[0,:BATCH_SIZE]
        b=stores['training'].batch(ids);a=tf.gather(stores['training'].data['action'],ids)
        with tf.GradientTape(persistent=True) as tape:
            logits=model.actor(b,training=True)
            losses,_,_=objective(logits,b);original_ce=tf.reduce_mean(losses)
            dense=model.dense_logits(logits,b);logp=tf.nn.log_softmax(dense)
            chosen=tf.gather(logp,a,axis=1,batch_dims=1)
            ce=-tf.reduce_mean(chosen)
            ratio=-tf.reduce_mean(tf.exp(chosen-tf.stop_gradient(chosen)))
        gradients={k:[tf.convert_to_tensor(g) for g in tape.gradient(loss,trainer.actor_variables)]
                   for k,loss in [('original_ce',original_ce),('dense_ce',ce),('ratio_at_one',ratio)]}
        del tape
        analytical=geometry(flat(gradients['dense_ce']),flat(gradients['ratio_at_one']))
        codec=geometry(flat(gradients['original_ce']),flat(gradients['dense_ce']))
        write(output/'parity-admission.json',dict(initial_proof=proof,analytical_gradient=analytical,codec_gradient=codec,
              analytical_relative_ceiling=1e-6,codec_relative_ceiling=5e-4))
        if analytical['relative_delta']>1e-6 or codec['relative_delta']>5e-4:
            raise ValueError('Initial supervised/PPO objective gradient identity failed')
        trainer.optimizer.learning_rate.assign(trainer.learning_rate)
        snapshot=trainer.snapshot();before_actor=flat(model.actor.get_weights())
        before_adam=flat([v.numpy() for v in trainer.optimizer.variables[2:]])
        before_iteration=int(trainer.optimizer.iterations)
        ce_step,_,native_step=make_functions(model,trainer,stores)
        trials={}
        for name,step in [('ce_first',ce_step),('ce_repeat',ce_step),('ppo_native',native_step)]:
            trainer.restore(snapshot)
            step(ids)
            if int(trainer.optimizer.iterations)!=before_iteration+1:
                raise ValueError('Parity step did not advance Adam exactly once')
            if float(trainer.optimizer.learning_rate.numpy())!=float(np.float32(trainer.learning_rate)):
                raise ValueError('Parity learning rate changed')
            trials[name]=dict(actor=flat(model.actor.get_weights())-before_actor,
                             adam=flat([v.numpy() for v in trainer.optimizer.variables[2:]])-before_adam)
        repeat={k:geometry(trials['ce_first'][k],trials['ce_repeat'][k]) for k in ('actor','adam')}
        actual={k:geometry(trials['ce_first'][k],trials['ppo_native'][k]) for k in ('actor','adam')}
        # A bounded absolute floor plus measured unchanged-model repeat noise;
        # report the observed differences rather than claiming bitwise GPU replay.
        repeat_ceiling=dict(relative=5e-3,absolute=1e-5)
        repeat_admitted=not any(v['relative_delta']>repeat_ceiling['relative'] or v['max_abs']>repeat_ceiling['absolute'] for v in repeat.values())
        tolerance={k:dict(relative=min(1e-2,max(5e-4,10*repeat[k]['relative_delta'])),
                          absolute=min(1e-5,max(2e-7,10*repeat[k]['max_abs']))) for k in actual}
        matched={k:actual[k]['relative_delta']<=tolerance[k]['relative'] and actual[k]['max_abs']<=tolerance[k]['absolute'] for k in actual}
        write(output/'step-parity-observation.json',dict(actual_step=actual,repeat_noise=repeat,
              repeat_noise_ceiling=repeat_ceiling,repeat_admitted=repeat_admitted,tolerance=tolerance,matched=matched,
              adam_geometry_scope='Moment increments only; iteration and learning rate independently exact'))
        with (output/'step-parity-deltas.npz').open('xb') as stream:
            np.savez(stream,**{name+'_'+kind:values[kind] for name,values in trials.items() for kind in ('actor','adam')})
        if not repeat_admitted:
            raise ValueError('Unchanged CE repeat noise exceeds the preregistered numerical ceiling')
        if not all(matched.values()):raise ValueError('Initial native PPO Adam step differs beyond bounded repeat noise')
        trainer.restore(snapshot)
        from examples.train_hartford_ppo import training_state
        from patchwork_automaton.neural.inference_processes import weights_digest
        if weights_digest(model.critic.get_weights())!=proof['critic_weights_sha256']:
            raise ValueError('Parity changed the critic')
        initial=scan_pair(model,stores,identities,trainer.clip_ratio)
        result=dict(passed=True,initial_proof=proof,preparation_sha256=sha(output/'preparation.json'),orders_sha256=sha(output/'data/orders.npy'),
                    analytical_gradient=analytical,codec_gradient=codec,
                    actual_step=actual,repeat_noise=repeat,tolerance=tolerance,step_matched=matched,
                    repeat_noise_ceiling=repeat_ceiling,allowed_tolerance_ceiling=dict(relative=1e-2,absolute=1e-5),
                    raw_gradient_norms={k:float(tf.linalg.global_norm(v)) for k,v in gradients.items()},
                    clipped_gradient_norms={k:float(tf.linalg.global_norm(tf.clip_by_global_norm(v,trainer.clip_norm)[0])) for k,v in gradients.items()},
                    initial=initial,disposable_parity_steps=3,adam_geometry_scope='Moment increments only; iteration and learning rate independently exact',
                    parity_iteration_increment=1,synthetic_advantage=1.,advantage_normalization='bypassed; supplied directly to actor loss',
                    synthetic_not_on_policy=True,frozen_probability_sha256=read(output/'frozen-probabilities.json'),
                    frozen_probability_ranges=read(output/'frozen-probability-ranges.json'),critic_exact=True)
        write(output/'parity.json',result)
        emit('parity_passed',analytical=analytical,actual_step=actual,repeat_noise=repeat)


def branch(spec,output,name):
    import tensorflow as tf
    from patchwork_automaton.neural.devices import configure_runtime,device_scope,assert_model_device
    from patchwork_automaton.neural.streaming_ppo import _guard_status
    from patchwork_automaton.neural.inference_processes import weights_digest
    from patchwork_automaton.neural.standard_policy import StandardPolicy
    if name not in BRANCHES:raise ValueError('Undeclared diagnostic branch')
    parity_result=read(output/'parity.json')
    if not parity_result['passed']:raise ValueError('Initial parity must pass first')
    if parity_result['preparation_sha256']!=sha(output/'preparation.json') or parity_result['orders_sha256']!=sha(output/'data/orders.npy'):
        raise ValueError('Prepared inputs changed after parity')
    frozen=read(output/'frozen-probabilities.json')
    if frozen!=parity_result['frozen_probability_sha256']:raise ValueError('Frozen probability map changed after parity')
    for split,digest in frozen.items():
        if sha(output/'data'/('old-'+split+'.npy'))!=digest:raise ValueError('Frozen reference changed')
    root=output/'branches'/name
    if root.exists():raise FileExistsError('Branch already attempted; never silently rerun')
    entropy=.01 if name.endswith('_entropy') else 0.
    guarded='guarded' in name
    configure_runtime('gpu');began=time.monotonic()
    def budget():
        if time.monotonic()-began>1800:raise TimeoutError('Disposable branch exceeded fixed 1800 second budget')
    with device_scope('gpu'):
        model,trainer,state,proof=restore(spec,root,entropy);assert_model_device(model,'gpu')
        stores,identities,metadata=load_stores(output)
        expected=read(output/'parity.json')['initial_proof']
        for key in ('model_sha256','actor_adam_sha256','critic_adam_sha256','rng_state','actor_iterations','critic_iterations'):
            if proof[key]!=expected[key]:raise ValueError('Branch initial state differs: '+key)
        initial=scan_pair(model,stores,identities,trainer.clip_ratio)
        initial_actor=flat(model.actor.get_weights())
        initial_moments=flat([v.numpy() for v in trainer.optimizer.variables[2:]])
        ce_step,unclip_step,native_step=make_functions(model,trainer,stores)
        step=ce_step if name=='ce' else unclip_step if name=='ratio_unclipped' else native_step
        count=metadata['splits']['training']['choices'];orders=np.load(output/'data/orders.npy',allow_pickle=False)
        for _ in range(EPOCHS):trainer.rng.permutation(count)
        result=dict(name=name,initial_proof=proof,initial=initial,checkpoints=[],proposals=[],
                    accepted_steps=0,rejected_epoch_attempts=0,attempted_steps=0,epochs_requested=EPOCHS,
                    synthetic_advantage=1.,advantage_normalization='bypassed at actor-loss input',entropy_weight=entropy,
                    guarded=guarded,clip_ratio=trainer.clip_ratio,target_kl=trainer.target_kl,max_state_kl_limit=trainer.max_state_kl,
                    learning_rate=trainer.learning_rate,batch_size=BATCH_SIZE,critic_updated=False)
        write(root/'started.json',dict(initial_proof=proof,preparation_sha256=sha(output/'preparation.json'),frozen_probability_sha256=read(output/'frozen-probabilities.json')))
        for epoch in range(EPOCHS):
            budget();order=trainer.rng.permutation(count).astype(np.int32)
            if not np.array_equal(order,orders[epoch]):raise ValueError('Matched minibatch order changed')
            saved=trainer.snapshot();saved_digest=weights_digest([v.numpy() for v in saved]);accepted=False
            for attempt in range(trainer.backtracks+1 if guarded else 1):
                trainer.optimizer.learning_rate.assign(trainer.learning_rate*.5**attempt)
                epoch_steps=0;norms=[]
                for first in range(0,count,BATCH_SIZE):
                    budget();ids=order[first:first+BATCH_SIZE]
                    returned=step(ids);norm=float(returned[-1] if isinstance(returned,tuple) else returned)
                    if not np.isfinite(norm):raise FloatingPointError('Nonfinite gradient norm')
                    norms.append(norm);epoch_steps+=1;result['attempted_steps']+=1
                    if epoch_steps in SCAN_STEPS and attempt==0:
                        measured=scan_pair(model,stores,identities,trainer.clip_ratio)
                        result['checkpoints'].append(dict(epoch=epoch+1,attempt=attempt,epoch_step=epoch_steps,
                            attempted_steps=result['attempted_steps'],accepted_steps=result['accepted_steps'],state='tentative',**measured))
                        emit('branch_scan',branch=name,epoch=epoch+1,step=epoch_steps,training_ce=measured['training']['cross_entropy'],
                             validation_ce=measured['validation']['cross_entropy'],mean_kl=measured['training']['mean_kl'])
                proposed=scan_pair(model,stores,identities,trainer.clip_ratio);training=proposed['training']
                actor=-training['clipped_surrogate'];metrics=np.asarray([actor-entropy*training['entropy'],actor,0.,training['entropy'],training['mean_kl'],training['clip_fraction']])
                accepted,finite,reasons=_guard_status(metrics,np.asarray([training['mean_kl'],training['max_state_kl']]),trainer.target_kl,trainer.max_state_kl)
                if not guarded:
                    accepted=bool(finite);reasons=[] if finite else reasons
                event=dict(epoch=epoch+1,attempt=attempt,accepted=bool(accepted),finite=bool(finite),reasons=list(reasons),
                    effective_learning_rate=float(trainer.optimizer.learning_rate.numpy()),steps=epoch_steps,
                    gradient_norm_mean=float(np.mean(norms)),gradient_global_clip_fraction=float(np.mean(np.asarray(norms)>trainer.clip_norm)),
                    proposed_training=training,proposed_validation=proposed['validation'])
                result['proposals'].append(event)
                if accepted:
                    result['accepted_steps']+=epoch_steps
                    result['checkpoints'].append(dict(epoch=epoch+1,attempt=attempt,epoch_step=epoch_steps,
                        attempted_steps=result['attempted_steps'],accepted_steps=result['accepted_steps'],state='accepted',**proposed))
                    emit('branch_epoch_accepted',branch=name,epoch=epoch+1,attempt=attempt,accepted_steps=result['accepted_steps'],
                         validation_ce=proposed['validation']['cross_entropy'],mean_kl=training['mean_kl'])
                    break
                trainer.restore(saved);result['rejected_epoch_attempts']+=1
                if weights_digest([v.numpy() for v in trainer.snapshot()])!=saved_digest:
                    raise ValueError('Guard rollback failed to restore actor and Adam exactly')
                restored=scan_pair(model,stores,identities,trainer.clip_ratio)
                result['checkpoints'].append(dict(epoch=epoch+1,attempt=attempt,epoch_step=0,
                    attempted_steps=result['attempted_steps'],accepted_steps=result['accepted_steps'],state='restored',**restored))
                emit('branch_epoch_rejected',branch=name,epoch=epoch+1,attempt=attempt,reasons=list(reasons))
            if not accepted:
                result['early_stop']=True
                break
        budget();final=scan_pair(model,stores,identities,trainer.clip_ratio)
        result['final']=final
        if int(trainer.optimizer.iterations)!=proof['actor_iterations']+result['accepted_steps']:
            raise ValueError('Final actor counter is not accepted work')
        if weights_digest(model.critic.get_weights())!=proof['critic_weights_sha256']:
            raise ValueError('Diagnostic changed critic weights')
        if weights_digest([v.numpy() for v in trainer.critic_optimizer.variables])!=proof['critic_adam_sha256']:
            raise ValueError('Diagnostic changed critic Adam')
        for variable in list(model.weights)+list(trainer.optimizer.variables)+list(trainer.critic_optimizer.variables):
            if not np.isfinite(variable.numpy()).all():raise FloatingPointError('Nonfinite final diagnostic state')
        target=root/'final.keras';StandardPolicy(model).save(target)
        np.savez(root/'actor-adam.npz',**{f'v{i}':v.numpy() for i,v in enumerate(trainer.optimizer.variables)})
        np.savez(root/'critic-adam.npz',**{f'v{i}':v.numpy() for i,v in enumerate(trainer.critic_optimizer.variables)})
        write(root/'trainer-rng.json',trainer.rng.bit_generator.state)
        files=[target,target.with_suffix('.manifest.json'),root/'actor-adam.npz',root/'critic-adam.npz',root/'trainer-rng.json']
        result.update(passed=True,critic_exact=True,final_actor_iterations=int(trainer.optimizer.iterations),
                      final_critic_iterations=int(trainer.critic_optimizer.iterations),
                      actor_displacement_l2=float(np.linalg.norm(flat(model.actor.get_weights())-initial_actor)),
                      actor_adam_moment_displacement_l2=float(np.linalg.norm(flat([v.numpy() for v in trainer.optimizer.variables[2:]])-initial_moments)),
                      final_artifacts={str(p):sha(p) for p in files},elapsed_seconds=time.monotonic()-began)
        write(root/'branch.json',result)
        emit('branch_complete',branch=name,accepted_steps=result['accepted_steps'],rejected=result['rejected_epoch_attempts'],validation_ce=final['validation']['cross_entropy'])


def assemble(spec,output):
    result=dict(schema=1,passed=True,new_games=0,production_updates=0,synthetic_not_on_policy=True,
                preparation=read(output/'preparation.json'),parity=read(output/'parity.json'),branches={},comparisons={})
    for name in BRANCHES:
        row=read(output/'branches'/name/'branch.json')
        if not row['passed'] or not row['critic_exact']:raise ValueError('Incomplete branch')
        started=read(output/'branches'/name/'started.json')
        if started['preparation_sha256']!=sha(output/'preparation.json') or started['frozen_probability_sha256']!=result['parity']['frozen_probability_sha256']:
            raise ValueError('Branch input provenance changed')
        for key in ('model_sha256','actor_adam_sha256','critic_adam_sha256','rng_state','actor_iterations','critic_iterations'):
            if row['initial_proof'][key]!=result['parity']['initial_proof'][key]:raise ValueError('Branch initial proof differs')
        if row['name']!=name or row['epochs_requested']!=EPOCHS or row['batch_size']!=BATCH_SIZE:
            raise ValueError('Branch identity or update budget changed')
        if row['final_actor_iterations']!=row['initial_proof']['actor_iterations']+row['accepted_steps'] or row['final_critic_iterations']!=row['initial_proof']['critic_iterations']:
            raise ValueError('Final optimizer counter continuity differs')
        if row['entropy_weight']!=(.01 if name.endswith('_entropy') else 0.) or row['learning_rate']!=row['initial_proof']['epoch_learning_rate']:
            raise ValueError('Branch coefficient or learning rate differs')
        verify(row['final_artifacts']);result['branches'][name]=row
    ref=result['branches']['ce']
    for i,name in enumerate(BRANCHES[1:],1):
        row=result['branches'][name]
        result['comparisons'][name+'_vs_ce']=paired_bootstrap(ref['final']['validation']['games'],row['final']['validation']['games'],seed=BOOTSTRAP_SEED+i)
    verify(read(output/'input-hashes.json'));verify(spec.get('protected_files',{}))
    result['artifact_hashes']={str(p.relative_to(output)):sha(p) for p in output.rglob('*') if p.is_file() and 'checkpoints' not in p.parts}
    write(output/'result.json',result)
    emit('diagnostic_complete',branches=len(BRANCHES),new_games=0,production_updates=0)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--spec',type=Path,required=True);parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--phase',choices=('prepare','parity','branch','assemble'),required=True)
    parser.add_argument('--branch',choices=BRANCHES)
    args=parser.parse_args();spec=read(args.spec);output=args.output.resolve()
    protected=[Path(spec['parent_checkpoint']).resolve(),Path(spec['teacher_dataset']).resolve().parent]
    if any(output==p or p in output.parents or output in p.parents for p in protected):
        raise ValueError('Output overlaps protected experiment')
    output.mkdir(parents=True,exist_ok=True)
    verify(spec.get('protected_files',{}))
    if args.phase=='prepare':prepare(spec,output)
    elif args.phase=='parity':parity(spec,output)
    elif args.phase=='branch':branch(spec,output,args.branch)
    else:assemble(spec,output)


if __name__=='__main__':
    main()
