"""Hartford actor behavior cloning with set-valued, response-weighted loss."""
import argparse
from collections import defaultdict
import json
import os
from pathlib import Path
import shutil
import time

import numpy as np

from .cache_hartford_native import atomic_json, digest
from .hartford_native_features import NativeEncoder, VERSION, DECKLIST_VERSION
from .arena_hartford_native import VERSION as ADAPTER_VERSION


def checked_dataset(path, *, converter_smoke=False):
    dataset=json.loads(path.read_text())
    version = dataset.get('representation')
    mode = dataset.get('visibility_mode')
    if version not in (VERSION, DECKLIST_VERSION) or (mode is None) != (version == VERSION):
        raise ValueError('Unsupported packed cache representation or visibility mode')
    if not converter_smoke:
        if version == DECKLIST_VERSION:
            from .decklist_import import verify_cache_receipt
            verify_cache_receipt(path, dataset)
        else:
            from .staged_readiness import verify_training_receipt
            verify_training_receipt(path, dataset)
    encoder=NativeEncoder(dataset['encoder']['cards'], visibility_mode=mode)
    if (dataset.get('adapter')!=ADAPTER_VERSION
            or encoder.manifest()['fingerprint']!=dataset['encoder']['fingerprint']):
        raise ValueError('Packed cache and learner feature contracts differ; rebuild the cache before training')
    partitions={p:[] for p in ('training','validation')};matches={p:set() for p in partitions}
    for shard in dataset['shards']:
        directory=(path.parent/shard['path']).resolve()
        if not directory.is_relative_to(path.parent.resolve()):raise ValueError('Shard outside dataset')
        for name,info in shard['files'].items():
            if Path(name).name!=name or digest(directory/name)!=info['sha256']:raise ValueError('Shard checksum differs: '+str(directory/name))
        partitions[shard['partition']].append((directory,shard['samples']))
        matches[shard['partition']].update(shard['match_ids'])
    if matches['training']&matches['validation']:raise ValueError('Train/validation match overlap')
    if not all(partitions.values()):raise ValueError('Both partitions required')
    return dataset,encoder,partitions


def arrays_at(directory, *, allow_all_positive=False):
    arrays={p.stem:np.load(p,mmap_mode='r',allow_pickle=False) for p in directory.glob('*.npy')}
    if any(a.dtype.hasobject for a in arrays.values()):raise ValueError('Object array in packed cache')
    lengths=np.diff(arrays['action_splits'])
    if np.any(lengths<2) or len(arrays['sample_weight'])!=len(lengths) or len(arrays['positive'])!=sum(lengths):
        raise ValueError('Invalid cache dimensions')
    positives=np.add.reduceat(arrays['positive'].astype(np.int32),arrays['action_splits'][:-1])
    if np.any(positives<1) or (not allow_all_positive and np.any(positives>=lengths)) or np.any(arrays['sample_weight']<=0):raise ValueError('Invalid target mask/weight')
    return arrays


def fit(args):
    # A small explicit overfit/reload test checks array/model compatibility only;
    # it must not be mistaken for the full experiment or semantic validation.
    dataset,encoder,partitions=checked_dataset(args.dataset, converter_smoke=args.smoke)
    from ..neural.devices import configure_runtime,device_scope,assert_model_device
    configure_runtime(args.device,hide_gpu=args.device=='cpu')
    import keras
    import tensorflow as tf
    from .hartford_native_model import HartfordNativeActorCritic,TensorStore
    from ..neural.standard_policy import StandardPolicy
    from ..neural.inference_processes import weights_digest

    args.output.mkdir(parents=True,exist_ok=True)
    protocol=dict(dataset_sha256=digest(args.dataset),seed=args.seed,learning_rate=args.learning_rate,
                  batch_size=args.batch_size,epochs=args.epochs,patience=args.patience,
                  optimizer='Adam',gradient_clip_norm=1.,initialization='fresh_random',
                  loss='weighted negative log probability of the set of correct next selections',
                  critic='unchanged; no value training',device=args.device,smoke=args.smoke,
                  architecture=dict(actor_width=32,critic_width=32,identity_width=16,use_identity=True,use_rules=False),
                  checkpoint_selection='lowest complete validation cross entropy')
    parent = getattr(args, 'parent', None)
    parent_sha = getattr(args, 'parent_sha256', None)
    if (parent is None) != (parent_sha is None):
        raise ValueError('Specify --parent and --parent-sha256 together')
    if encoder.visibility_mode is not None:
        if parent is None:
            raise ValueError('Decklist training requires a pinned Hartford parent')
        protocol.update(visibility_mode=encoder.visibility_mode, representation=DECKLIST_VERSION,
                        encoder_fingerprint=dataset['encoder']['fingerprint'])
    if parent is not None:
        if digest(parent) != parent_sha:
            raise ValueError('Warm-start checkpoint checksum differs')
        protocol.update(initialization='frozen_checkpoint', parent_sha256=parent_sha,
                        parent_manifest_sha256=digest(parent.with_suffix('.manifest.json')))
    tactical_path = getattr(args, 'tactical_dataset', None)
    tactical = None
    if tactical_path is not None:
        from .tactical_learning import training_shards
        tactical = training_shards(tactical_path, dataset['encoder']['fingerprint'])
        fraction = args.tactical_weight
        if not 0 < fraction < 1:
            raise ValueError('Tactical training weight must be between zero and one')
        protocol['tactical'] = dict(dataset_sha256=digest(tactical_path), weight=fraction,
            sampling='one shuffled tactical minibatch per replay update; cycle training shards',
            checkpoint_selection='original replay validation loss')
    failures = None
    generalized = getattr(args, 'backup_examples', None) is not None
    failure_key = 'backup' if generalized else 'block_cancel'
    failure_root = args.backup_examples if generalized else getattr(args, 'block_cancel_examples', None)
    if failure_root is not None and tactical is not None:
        raise ValueError('Choose one auxiliary supervision source')
    if failure_root is not None:
        from .block_cancel_loss import BackupExamples, grouped_rejected_choice_loss, rejected_choice_loss
        if not np.isfinite(args.block_cancel_weight) or args.block_cancel_weight <= 0:
            raise ValueError('Backup loss weight must be finite and positive')
        failures = BackupExamples(failure_root, dataset['encoder']['fingerprint'], cache_packed=generalized)
        protocol[failure_key] = dict(examples=len(failures.files), sha256=failures.digest,
            weight=args.block_cancel_weight, objective='negative log probability of avoiding the rejected Block',
            sampling='up to one distinct failure per imitation minibatch, once per epoch')
        if generalized:
            protocol[failure_key].update(failures.coverage(failures.files),
                objective='mean per-event negative log probability of avoiding the selected action on a witnessed backup',
                sampling='all verified labels exactly once per epoch, balanced across the original positive updates')
        elif any(tag[0] != 'block' or tag[2] != 'avoidable_combat_dead_end' for tag in failures.tags.values()):
            raise ValueError('Use --backup-examples for generalized backup labels')
    if (args.output/'protocol.json').exists() and json.loads((args.output/'protocol.json').read_text())!=protocol:
        raise ValueError('Cannot resume a different experiment protocol')
    atomic_json(args.output/'protocol.json',protocol)
    if (args.output/'result.json').exists():
        print(json.dumps({'already_complete':str(args.output)}));return
    keras.utils.set_random_seed(args.seed);rng=np.random.default_rng(args.seed)
    with device_scope(args.device):
        if parent is None:
            model=HartfordNativeActorCritic(encoder.cards);model(model.example_inputs())
        else:
            if encoder.visibility_mode is None:
                model = StandardPolicy.load(parent, encoder=encoder).model
            else:
                from .hartford_native_model import transfer_decklist
                source = StandardPolicy.load(parent)
                if source.model.input_format == VERSION:
                    model = transfer_decklist(source.model, encoder.visibility_mode)
                elif source.encoder.manifest()['fingerprint'] == dataset['encoder']['fingerprint']:
                    model = source.model
                else:
                    raise ValueError('Warm-start model has a different decklist visibility contract')
            if tuple(model.native_cards) != tuple(encoder.cards):
                raise ValueError('Warm-start model has a different card vocabulary')
        assert_model_device(model,args.device)
        actor_initial=weights_digest(model.actor.get_weights());critic_initial=weights_digest(model.critic.get_weights())
        optimizer=keras.optimizers.Adam(args.learning_rate);optimizer.build(model.actor.trainable_variables)
        example=arrays_at(partitions['training'][0][0])
        signature=[{k:tf.TensorSpec((None,*v.shape[1:]),tf.as_dtype(v.dtype)) for k,v in example.items()},tf.TensorSpec((None,),tf.int32)]
        if generalized and failures.files:
            # Only the selected small ragged batch crosses to the GPU. Keep the
            # full validated corpus in host RAM and do not reopen NPZs per epoch.
            with tf.device('/CPU:0'):
                negative_store = TensorStore(failures.packed)
            failures.packed = None

        def objective(logits,b,arrays,ids):
            owner=b['action_owner'];n=b['n_examples']
            maximum=tf.math.unsorted_segment_max(logits,owner,n)
            exp=tf.exp(logits-tf.gather(maximum,owner))
            positive=tf.gather(arrays['positive'],b['action_indices'])
            denominator=tf.math.unsorted_segment_sum(exp,owner,n)
            numerator=tf.math.unsorted_segment_sum(exp*tf.cast(positive,tf.float32),owner,n)
            losses=tf.math.log(denominator)-tf.math.log(tf.maximum(numerator,tf.constant(1.e-30)))
            indices=tf.range(tf.size(logits))
            first_best=tf.math.unsorted_segment_min(tf.where(logits==tf.gather(maximum,owner),indices,tf.fill(tf.shape(indices),tf.int32.max)),owner,n)
            hits=tf.cast(tf.gather(positive,first_best),tf.float32)
            weights=tf.gather(arrays['sample_weight'],ids)
            return losses,hits,weights

        @tf.function(input_signature=signature)
        def evaluate(arrays,ids):
            b=TensorStore.batch_data(arrays,ids)
            logits=tf.debugging.check_numerics(model.actor(b,training=False),'Nonfinite logits')
            losses,hits,weights=objective(logits,b,arrays,ids)
            return losses,hits,weights,tf.gather(arrays['family'],ids)

        def update(arrays,ids,failure=None,tactical_batch=None):
            b=TensorStore.batch_data(arrays,ids)
            with tf.GradientTape() as tape:
                losses,hits,weights=objective(model.actor(b,training=True),b,arrays,ids)
                imitation_loss=tf.reduce_sum(losses*weights)/tf.reduce_sum(weights)
                auxiliary_loss=tf.constant(0.,tf.float32)
                loss=imitation_loss
                if tactical_batch is not None:
                    ta, ti = tactical_batch
                    tb = TensorStore.batch_data(ta, ti)
                    tactical_logits = model.actor(tb, training=True)
                    indices = tb['action_indices']
                    positive = tf.gather(ta['positive'], indices)
                    eligible = tf.gather(ta['eligible'], indices)
                    def log_sum(mask):
                        selected = tf.where(mask, tactical_logits, -float('inf'))
                        maximum = tf.math.unsorted_segment_max(selected, tb['action_owner'], tb['n_examples'])
                        shifted = selected - tf.gather(maximum, tb['action_owner'])
                        total = tf.math.unsorted_segment_sum(tf.exp(shifted), tb['action_owner'], tb['n_examples'])
                        return maximum + tf.math.log(total)
                    tw = tf.gather(ta['sample_weight'], ti)
                    auxiliary_loss = tf.reduce_sum((log_sum(eligible) - log_sum(positive)) * tw) / tf.reduce_sum(tw)
                    loss = (1 - fraction) * imitation_loss + fraction * auxiliary_loss
                if failure is not None:
                    if generalized:
                        with tf.device('/CPU:0'):
                            fb = negative_store.batch(failure)
                        auxiliary_loss = grouped_rejected_choice_loss(model.actor(fb, training=True),
                                                                      fb['action_owner'], fb['labels'])
                    else:
                        fb=TensorStore.batch_data(failure,tf.constant([0],tf.int32))
                        auxiliary_loss=rejected_choice_loss(model.actor(fb,training=True),fb['labels'][0])
                    loss=loss+args.block_cancel_weight*auxiliary_loss
                loss=tf.debugging.check_numerics(loss,'Nonfinite loss')
            variables=model.actor.trainable_variables;gradients=tape.gradient(loss,variables)
            if any(g is None for g in gradients):raise ValueError('An actor variable has no gradient')
            norm=tf.debugging.check_numerics(tf.linalg.global_norm(gradients),'Nonfinite gradient')
            clipped,_=tf.clip_by_global_norm(gradients,1.,use_norm=norm);optimizer.apply_gradients(zip(clipped,variables))
            return imitation_loss,norm,tf.reduce_sum(weights),auxiliary_loss

        step=tf.function(update,input_signature=signature)
        if failures is not None and failures.files:
            if generalized:
                failure_spec = tf.TensorSpec((None,), tf.int32)
            else:
                sample=failures.arrays(failures.files[0])
                failure_spec={k:tf.TensorSpec((None,*v.shape[1:]),tf.as_dtype(v.dtype)) for k,v in sample.items()}
            mixed_step=tf.function(update,input_signature=[*signature,failure_spec])
        if failures is not None:
            make_schedule = failures.grouped_schedule if generalized else failures.schedule

        if tactical is not None:
            tactical_example = arrays_at(tactical[0][0], allow_all_positive=True)
            tactical_signature = {k:tf.TensorSpec((None,*v.shape[1:]),tf.as_dtype(v.dtype))
                                  for k,v in tactical_example.items()}
            @tf.function(input_signature=[*signature, tactical_signature, signature[1]])
            def mixed_tactical(arrays, ids, ta, ti):
                return update(arrays, ids, tactical_batch=(ta, ti))

        def train_batch(arrays, ids, selected):
            if tactical is not None:
                ta, ti = next(tactical_batches)
                return mixed_tactical(arrays, ids, ta, ti)
            if selected is None:
                return step(arrays,ids)
            return mixed_step(arrays,ids,selected if generalized else failures.arrays(selected))

        def batches(shards,shuffle=False,random=rng,*,allow_all_positive=False):
            order=random.permutation(len(shards)) if shuffle else range(len(shards))
            for i in order:
                path,count=shards[i];store=TensorStore(arrays_at(path, allow_all_positive=allow_all_positive))
                ids=random.permutation(count).astype(np.int32) if shuffle else np.arange(count,dtype=np.int32)
                for offset in range(0,count,args.batch_size):yield store.data,ids[offset:offset+args.batch_size]
                del store

        def cycle_tactical(epoch):
            # Independent deterministic stream preserves the replay-only arm's update order.
            random = np.random.default_rng([args.seed, epoch])
            while True:
                yield from batches(tactical, shuffle=True, random=random, allow_all_positive=True)

        def measure(shards):
            totals=np.zeros(4,np.float64);family=defaultdict(lambda:np.zeros(4,np.float64))
            for arrays,ids in batches(shards):
                loss,hits,weights,kinds=[v.numpy() for v in evaluate(arrays,ids)]
                totals += (len(ids),weights.sum(),(loss*weights).sum(),(hits*weights).sum())
                for kind in np.unique(kinds):
                    mask=kinds==kind
                    family[int(kind)] += (mask.sum(),weights[mask].sum(),(loss[mask]*weights[mask]).sum(),(hits[mask]*weights[mask]).sum())
            def metrics(values):
                n,w,l,h=values
                return dict(samples=int(n),weight=float(w),cross_entropy=float(l/w),top1_accuracy=float(h/w))
            return dict(**metrics(totals),by_response_family={dataset['families'][i]:metrics(v) for i,v in sorted(family.items())})

        def save(name):
            if shutil.disk_usage(args.output).free<args.reserve_gib*2**30:raise OSError('Checkpoint disk reserve reached')
            target=args.output/(name+'.keras');temporary=args.output/(name+'.partial.keras')
            StandardPolicy(model,encoder).save(temporary)
            temporary.replace(target);temporary.with_suffix('.manifest.json').replace(target.with_suffix('.manifest.json'))

        if args.smoke:
            tactical_batches = cycle_tactical(0) if tactical is not None else None
            store=TensorStore(example);ids=np.arange(min(128,len(example['action'])),dtype=np.int32)
            before=evaluate(store.data,ids);before_loss=float(np.average(before[0].numpy(),weights=before[2].numpy()))
            started=time.monotonic();maxnorm=0.
            smoke_failures=make_schedule(100,args.seed,0) if failures is not None else {}
            used = 0
            for iteration in range(100):
                loss,norm,w,_=train_batch(store.data,ids,smoke_failures.get(iteration));maxnorm=max(maxnorm,float(norm))
                if iteration in smoke_failures:
                    used += len(smoke_failures[iteration]) if generalized else 1
            after=evaluate(store.data,ids);after_loss=float(np.average(after[0].numpy(),weights=after[2].numpy()))
            if not after_loss<before_loss*.8 or maxnorm<=0:raise ValueError(f'Overfit check failed: {before_loss} -> {after_loss}')
            if weights_digest(model.critic.get_weights())!=critic_initial:raise ValueError('Critic changed in actor-only fit')
            save('overfit')
            restored=StandardPolicy.load(args.output/'overfit.keras')
            if weights_digest(restored.model.get_weights())!=weights_digest(model.get_weights()):raise ValueError('Serialization changed weights')
            result=dict(success=True,before_cross_entropy=before_loss,after_cross_entropy=after_loss,
                        overfit_steps=100,samples=len(ids),seconds=time.monotonic()-started,critic_unchanged=True,
                        reload_verified=True,device=args.device,parameters=model.count_params(),
                        dataset_sha256=protocol['dataset_sha256'],encoder_fingerprint=dataset['encoder']['fingerprint'],
                        **(dict(converter_config_sha256=dataset['config_sha256']) if encoder.visibility_mode else
                           dict(converter_sha256=dataset['producer']['binary_sha256'])),
                        checkpoint_sha256=digest(args.output/'overfit.keras'))
            if failures is not None:
                result[f'{failure_key}_training_examples']=used
                if generalized:
                    result[failure_key] = failures.epoch_receipt(smoke_failures,100,used)
            atomic_json(args.output/'result.json',result);print(json.dumps(result),flush=True);return

        history=[];start_epoch=1;stale=0;best=float('inf');best_epoch=0;started=time.monotonic()
        if (args.output/'state.json').exists():
            state=json.loads((args.output/'state.json').read_text())
            if digest(args.output/'last.keras')!=state['last_sha256'] or digest(args.output/'optimizer.npz')!=state['optimizer_sha256']:
                raise ValueError('Interrupted checkpoint transaction; model/optimizer receipt mismatch')
            restored=StandardPolicy.load(args.output/'last.keras');model.set_weights(restored.model.get_weights())
            with np.load(args.output/'optimizer.npz',allow_pickle=False) as saved:
                for i,v in enumerate(optimizer.variables):v.assign(saved[str(i)])
            history=state['history'];start_epoch=state['epoch']+1;stale=state['stale'];best=state['best'];best_epoch=state['best_epoch']
            rng.bit_generator.state=state['rng'];initial=state['initial']
            if state['actor_initial']!=actor_initial or state['critic_initial']!=critic_initial:raise ValueError('Fresh seed initialization differs on resume')
        else:
            save('initial')
            initial=measure(partitions['validation']);best=initial['cross_entropy'];save('best')
            print(json.dumps(dict(phase='initial',seed=args.seed,validation=initial)),flush=True)
        for epoch in range(start_epoch,args.epochs+1):
            if stale>=args.patience:break
            total=weight=0.;steps=samples=0;maxnorm=0.;epoch_start=last=time.monotonic()
            batch_count=sum((n+args.batch_size-1)//args.batch_size for _,n in partitions['training'])
            scheduled=make_schedule(batch_count,args.seed,epoch) if failures is not None else {}
            failure_loss_sum=0.; used=0
            tactical_batches = cycle_tactical(epoch) if tactical is not None else None
            tactical_loss_sum = 0.
            for arrays,ids in batches(partitions['training'],shuffle=True):
                loss,norm,w,failure_loss=train_batch(arrays,ids,scheduled.get(steps))
                if tactical is not None:
                    tactical_loss_sum += float(failure_loss)
                if steps in scheduled:
                    count = len(scheduled[steps]) if generalized else 1
                    failure_loss_sum+=float(failure_loss)*count
                    used+=count
                total+=float(loss)*float(w);weight+=float(w);steps+=1;samples+=len(ids);maxnorm=max(maxnorm,float(norm))
                if time.monotonic()-last>30:
                    atomic_json(args.output/'progress.json',dict(seed=args.seed,epoch=epoch,samples=samples,steps=steps,
                        training_cross_entropy=total/weight,seconds=time.monotonic()-epoch_start,phase='training',
                        **({'backup_examples': used} if generalized else {})))
                    print(json.dumps(dict(seed=args.seed,epoch=epoch,samples=samples,steps=steps,cross_entropy=total/weight,seconds=round(time.monotonic()-epoch_start))),flush=True);last=time.monotonic()
            validation=measure(partitions['validation'])
            history.append(dict(epoch=epoch,training_cross_entropy=total/weight,samples=samples,
                                optimizer_steps=int(optimizer.iterations),max_gradient_norm=maxnorm,
                                validation=validation,seconds=time.monotonic()-epoch_start))
            if tactical is not None:
                history[-1]['tactical_cross_entropy_per_update'] = tactical_loss_sum / steps
            if scheduled:
                history[-1][failure_key]=dict(examples=used,mean_unlikelihood=failure_loss_sum/used)
                if generalized:
                    if steps != batch_count:
                        raise ValueError('Positive update count changed while applying the backup schedule')
                    history[-1][failure_key].update(failures.epoch_receipt(scheduled,steps,used))
            if weights_digest(model.critic.get_weights())!=critic_initial:raise ValueError('Critic changed')
            if validation['cross_entropy']<best:
                best=validation['cross_entropy'];best_epoch=epoch;stale=0;save('best')
            else:stale+=1
            save('last')
            temporary=args.output/'optimizer.partial.npz'
            np.savez(temporary,**{str(i):v.numpy() for i,v in enumerate(optimizer.variables)});temporary.replace(args.output/'optimizer.npz')
            atomic_json(args.output/'state.json',dict(epoch=epoch,history=history,best=best,best_epoch=best_epoch,stale=stale,
                actor_initial=actor_initial,critic_initial=critic_initial,initial=initial,rng=rng.bit_generator.state,
                last_sha256=digest(args.output/'last.keras'),optimizer_sha256=digest(args.output/'optimizer.npz')))
            print(json.dumps(dict(phase='epoch_complete',seed=args.seed,best_epoch=best_epoch,**history[-1])),flush=True)
        restored=StandardPolicy.load(args.output/'best.keras')
        if weights_digest(restored.model.critic.get_weights())!=critic_initial:raise ValueError('Saved critic changed')
        result=dict(protocol=protocol,initial_validation=initial,epochs=history,best_epoch=best_epoch,
                    best_validation_cross_entropy=best,stop_reason='early_stopping' if stale>=args.patience else 'epoch_limit',
                    actor_initial=actor_initial,critic_initial=critic_initial,critic_unchanged=True,
                    best_actor_sha256=weights_digest(restored.model.actor.get_weights()),
                    best_checkpoint_sha256=digest(args.output/'best.keras'),initial_checkpoint_sha256=digest(args.output/'initial.keras'),
                    seconds=time.monotonic()-started,parameters=model.count_params())
        atomic_json(args.output/'result.json',result);print(json.dumps(dict(phase='complete',seed=args.seed,best_epoch=best_epoch,validation_loss=best)),flush=True)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('dataset',type=Path);parser.add_argument('output',type=Path)
    parser.add_argument('--seed',type=int,default=42);parser.add_argument('--epochs',type=int,default=10)
    parser.add_argument('--patience',type=int,default=3);parser.add_argument('--batch-size',type=int,default=256)
    parser.add_argument('--learning-rate',type=float,default=3e-4);parser.add_argument('--device',choices=('cpu','gpu'),default='gpu')
    parser.add_argument('--reserve-gib',type=int,default=100);parser.add_argument('--smoke',action='store_true')
    sources = parser.add_mutually_exclusive_group()
    sources.add_argument('--block-cancel-examples', type=Path,
                        help='Directory of training-only confirmed block dead-end .npz examples')
    sources.add_argument('--backup-examples', type=Path,
                         help='Training-only packed causal choices from native backup events, including legacy blocks')
    parser.add_argument('--block-cancel-weight', '--backup-weight', type=float, default=0.1,
                        help='Coefficient of the direct negative-choice loss in mixed minibatches')
    sources.add_argument('--tactical-dataset', type=Path,
                         help='Packed tactical dataset.json; reads only its training partition')
    parser.add_argument('--tactical-weight', type=float, default=.2,
                        help='Tactical fraction of each mixed optimization update')
    parser.add_argument('--parent', type=Path, help='Initial Hartford checkpoint')
    parser.add_argument('--parent-sha256', help='Expected initial checkpoint digest')
    args=parser.parse_args()
    if min(args.epochs,args.patience,args.batch_size)<1 or args.learning_rate<=0:parser.error('Positive training settings required')
    os.environ.setdefault('KERAS_BACKEND','tensorflow');os.environ.setdefault('MPLCONFIGDIR','/tmp/arena-native-mpl')
    fit(args)


if __name__=='__main__':main()
