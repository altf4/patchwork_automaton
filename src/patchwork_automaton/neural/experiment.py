"""Streaming on-policy updates and atomic round-boundary checkpoints."""
import gzip
import itertools
import json
from pathlib import Path
import pickle
import os
import shutil
import numpy as np
import tensorflow as tf

from .batching import example_batch, input_signature
from .features import Encoder, collate
from .policy import NeuralPolicy
from .training import TerminalActorCritic


class TrajectoryWriter:
    def __init__(self,path):
        storage = os.environ.get('PATCHWORK_ROLLOUT_STORAGE','pickle')
        if storage not in ('pickle','indexed'): raise ValueError('Unknown rollout storage')
        self.numeric = None
        if storage == 'indexed':
            from .indexed_rollouts import IndexedTrajectoryWriter
            self.numeric = IndexedTrajectoryWriter(path)
            self.path, self.file, self.count = self.numeric.path, self.numeric.file, 0
            return
        self.path = Path(path)
        self.path.parent.mkdir(parents=True,exist_ok=True)
        self.file = gzip.open(self.path,'wb',compresslevel=1)
        self.count = 0
    def write(self,sample):
        # Only locally generated trusted rollouts are read back by this module.
        if self.numeric is not None:
            self.numeric.write(sample); self.count = self.numeric.count
            return
        pickle.dump(sample,self.file,protocol=5)
        self.count += 1
    def close(self):
        if self.numeric is not None: self.numeric.close()
        else: self.file.close()


def read_trajectory(path):
    if Path(path).suffix == '.rlt':
        from .indexed_rollouts import IndexedTrajectoryReader
        with IndexedTrajectoryReader(path) as reader: yield from reader
        return
    with gzip.open(path,'rb') as stream:
        while True:
            try: yield pickle.load(stream)
            except EOFError: return


class StreamingTrainer(TerminalActorCritic):
    def compile(self):
        batch = example_batch(self.model.memory_size, self.model.feature_spec)
        self.model(batch,training=False)
        self.optimizer.build(self.model.trainable_variables)
        signature=[input_signature(batch),tf.TensorSpec([None],tf.int32),
                   tf.TensorSpec([None],tf.float32),tf.TensorSpec([None],tf.float32)]
        self.gradient_fn=tf.function(self._gradients,input_signature=signature,autograph=False)
        self.gradient_fn(batch,np.zeros(1,np.int32),np.ones(1,np.float32),np.zeros(1,np.float32))

    def _gradients(self,inputs,actions,returns,old_values):
        with tf.GradientTape() as tape:
            output=self.model(inputs,training=True)
            logp=tf.nn.log_softmax(output['logits'])
            chosen=tf.gather(logp,actions,axis=1,batch_dims=1)
            entropy=-tf.reduce_sum(tf.exp(logp)*logp,axis=1)
            actor=-tf.reduce_mean(chosen*tf.stop_gradient(returns-old_values))
            critic=tf.reduce_mean(tf.square(tf.squeeze(output['value'],-1)-returns)*inputs['advance_memory'][:,0])
            exploration=tf.reduce_mean(entropy)
            loss=actor+self.value_weight*critic-self.entropy_weight*exploration
        gradients=tape.gradient(loss,self.model.trainable_variables)
        gradients=[tf.zeros_like(v) if g is None else tf.convert_to_tensor(g)
                   for g,v in zip(gradients,self.model.trainable_variables)]
        return gradients,tf.stack([loss,actor,critic,exploration])

    def update_files(self,trajectories):
        total=sum(t['samples'] for t in trajectories)
        if not total: raise ValueError('Empty training round')
        def stream():
            for trajectory in trajectories:
                if trajectory['reward'] not in (-1.,0.,1.): raise ValueError('Invalid terminal reward')
                seen=0
                for sample in read_trajectory(trajectory['path']):
                    seen+=1
                    yield sample,trajectory['reward']
                if seen!=trajectory['samples']: raise ValueError('Incomplete trajectory file')
        iterator=stream(); accumulated=[tf.zeros_like(v) for v in self.model.trainable_variables]
        totals=np.zeros(4,np.float64); seen=0
        while chunk:=list(itertools.islice(iterator,self.batch_size)):
            samples,returns=zip(*chunk)
            inputs=collate([s.arrays for s in samples])
            inputs['memory_in']=np.stack([s.memory for s in samples])
            inputs['advance_memory']=np.asarray([[float(s.advance)] for s in samples],np.float32)
            gradients,metrics=self.gradient_fn(inputs,np.asarray([s.action for s in samples],np.int32),
                np.asarray(returns,np.float32),np.asarray([s.value for s in samples],np.float32))
            weight=len(samples)/total
            accumulated=[a+weight*g for a,g in zip(accumulated,gradients)]
            totals+=weight*np.asarray(metrics); seen+=len(samples)
        if seen!=total: raise ValueError('Trajectory count mismatch')
        for gradient in accumulated:tf.debugging.assert_all_finite(gradient,'Nonfinite gradient')
        clipped,norm=tf.clip_by_global_norm(accumulated,self.clip_norm)
        self.optimizer.apply_gradients(zip(clipped,self.model.trainable_variables))
        return dict(zip(('loss','policy_loss','value_loss','entropy'),totals.tolist()),
                    samples=total,gradient_norm=float(norm),optimizer_steps=int(self.optimizer.iterations))


def _fsync_directory(directory):
    # Python does not expose a portable Windows directory flush. File fsync is
    # still used there; on POSIX, directory errors must propagate rather than
    # publishing a checkpoint whose rename may not be durable.
    if os.name == 'nt':
        return
    descriptor = os.open(directory, os.O_RDONLY | getattr(os, 'O_DIRECTORY', 0))
    try:
        os.fsync(descriptor)
    finally:
        os.close(descriptor)


def _fsync_file(path):
    with Path(path).open('rb') as stream:
        os.fsync(stream.fileno())


def atomic_json(path,value):
    path=Path(path); temporary=path.with_suffix(path.suffix+'.tmp')
    with temporary.open('w') as stream:
        stream.write(json.dumps(value,indent=2)+'\n')
        stream.flush()
        os.fsync(stream.fileno())
    temporary.replace(path)
    _fsync_directory(path.parent)


def save_checkpoint(directory,model,trainer,state,*,policy_type=NeuralPolicy):
    directory=Path(directory); directory.mkdir(parents=True,exist_ok=True)
    name=f"round-{state['round']:04d}"
    destination=directory/name
    if destination.exists(): raise FileExistsError(destination)
    temporary=directory/(name+'.tmp')
    if temporary.exists():shutil.rmtree(temporary)
    temporary.mkdir()
    policy_type(model).save(temporary/'policy.keras')
    np.savez(temporary/'optimizer.npz',**{f'v{i}':np.asarray(v) for i,v in enumerate(trainer.optimizer.variables)})
    saved_state=dict(state,optimizer_steps=int(trainer.optimizer.iterations))
    if hasattr(trainer, 'critic_optimizer'):
        np.savez(temporary/'critic-optimizer.npz', **{f'v{i}':np.asarray(v) for i,v in enumerate(trainer.critic_optimizer.variables)})
        saved_state['critic_optimizer_steps'] = int(trainer.critic_optimizer.iterations)
    if hasattr(trainer,'rng'):saved_state['trainer_rng_state']=trainer.rng.bit_generator.state
    atomic_json(temporary/'state.json',saved_state)
    # Closing Keras/NumPy files and atomically renaming the directory alone do
    # not force their data to storage. Persist every artifact before publishing
    # the directory, then persist that rename before advancing latest.json.
    for artifact in sorted(temporary.iterdir()):
        if artifact.is_file():
            _fsync_file(artifact)
    _fsync_directory(temporary)
    temporary.rename(destination)
    _fsync_directory(directory)
    atomic_json(directory/'latest.json',{'checkpoint':name})
    return destination


def load_checkpoint(directory, *, gru_backend=None, policy_type=None):
    """Restore model, Adam and PCG; optionally select GRU execution before tracing."""
    directory=Path(directory)
    name=json.loads((directory/'latest.json').read_text())['checkpoint']
    if Path(name).name!=name:raise ValueError('Invalid checkpoint path')
    root=directory/name
    state=json.loads((root/'state.json').read_text())
    manifest=json.loads((root/'policy.manifest.json').read_text())
    if manifest.get('backend') == 'rustmage':
        from .rustmage_policy import RustMagePolicy
        model=(policy_type or RustMagePolicy).load(root/'policy.keras').model
    else:
        model=NeuralPolicy.load(root/'policy.keras').model
    # Runtime-only selection must precede trainer construction/compilation.
    # Callers that do not opt in retain portable, unfused checkpoint loading.
    if gru_backend is not None and not getattr(model,'stateless',False):
        from .recurrent import configure_gru_backend
        configure_gru_backend(model, gru_backend)
    config=state['config']
    trainer=make_trainer(model,config)
    trainer.compile()
    with np.load(root/'optimizer.npz',allow_pickle=False) as archive:
        if len(archive.files)!=len(trainer.optimizer.variables):raise ValueError('Optimizer variable mismatch')
        for i,variable in enumerate(trainer.optimizer.variables):
            value=archive[f'v{i}']
            if tuple(value.shape)!=tuple(variable.shape):raise ValueError('Optimizer shape mismatch')
            variable.assign(value)
    if int(trainer.optimizer.iterations)!=state.get('optimizer_steps',state['round']):raise ValueError('Optimizer/checkpoint mismatch')
    if hasattr(trainer, 'critic_optimizer'):
        with np.load(root/'critic-optimizer.npz', allow_pickle=False) as archive:
            if len(archive.files) != len(trainer.critic_optimizer.variables): raise ValueError('Critic optimizer variable mismatch')
            for i, variable in enumerate(trainer.critic_optimizer.variables):
                value = archive[f'v{i}']
                if tuple(value.shape) != tuple(variable.shape): raise ValueError('Critic optimizer shape mismatch')
                variable.assign(value)
        if int(trainer.critic_optimizer.iterations) != state['critic_optimizer_steps']:
            raise ValueError('Critic optimizer/checkpoint mismatch')
    if hasattr(trainer,'rng') and 'trainer_rng_state' in state:
        trainer.rng.bit_generator.state=state['trainer_rng_state']
    return model,trainer,state


def make_trainer(model,config):
    if config.get('algorithm') == 'value-imitation':
        from .value_imitation import ValueImitationTrainer
        return ValueImitationTrainer(model, learning_rate=config['learning_rate'],
            batch_size=config['train_batch'], unroll=config['unroll'],
            seed=config['seed'], device=config['learner_device'])
    if config.get('algorithm') == 'imitation':
        from .imitation import ImitationTrainer
        return ImitationTrainer(model, learning_rate=config['learning_rate'],
            batch_size=config['train_batch'], epochs=config['epochs'],
            unroll=config['unroll'], seed=config['seed'] + 5000,
            action_kinds=config.get('action_kinds'), device=config.get('learner_device', 'cpu'))
    if config.get('algorithm','actor-critic')=='ppo':
        from .compact_dispatch import ARENA, DECKLIST, HARTFORD
        if config.get('architecture') == DECKLIST or getattr(model, 'input_format', None) == DECKLIST:
            if (config.get('architecture') != model.input_format
                    or config.get('visibility_mode') != model.visibility_mode):
                raise ValueError('PPO configuration and checkpoint disagree on decklist visibility')
        if config.get('architecture') in ('compact-standard-v1','compact-identity-standard-v2','compact-attention-standard-v1',
                                           'arena-hartford-sparse-v4', *HARTFORD):
            from .compact_ppo import CompactPPOTrainer
            trainer_type = CompactPPOTrainer
            temperature = {}
            if config.get('architecture') in ('arena-hartford-sparse-v4', *HARTFORD):
                from ..replay.hartford_native_ppo import NativePPOTrainer
                if 'policy_temperature' not in config:
                    raise ValueError('Native PPO checkpoints require explicit sampling temperature')
                trainer_type = NativePPOTrainer
                temperature = dict(temperature=config['policy_temperature'])
                if 'intermediate_rewards' in config:
                    temperature['intermediate_rewards'] = config['intermediate_rewards']
                if config.get('protocol') == 'arena-staged-v6-current-selfplay-ppo-v1':
                    if config['architecture'] != ARENA or not config.get('prune_rolled_back'):
                        raise ValueError('Staged self-play requires the native actor and verified outcome pruning')
                    temperature['backup_weight'] = config['backup_weight']
            trainer = trainer_type(model,learning_rate=config['learning_rate'],batch_size=config['train_batch'],
                **temperature,
                advantage_estimator=config.get('advantage_estimator','monte-carlo'),gae_lambda=config.get('gae_lambda',.95),
                seed=config.get('seed',0)+5000,epochs=config.get('ppo_epochs',2),clip_ratio=config.get('ppo_clip',.2),
                target_kl=config.get('target_kl',.01),max_state_kl=config.get('max_state_kl',.05),
                advantage_scale_floor=config.get('advantage_scale_floor',1.),trust_guard=True,
                advantage_baseline=config.get('advantage_baseline','critic'),entropy_weight=config.get('entropy_weight',.01),
                critic_update_scope=config.get('critic_update_scope','all'),critic_unroll=config.get('critic_unroll',1),
                concurrent_updates=config.get('concurrent_updates',False),
                value_learning_rate=config.get('value_learning_rate'),value_max_steps=config.get('value_max_steps'),
                input_budget_bytes=config.get('compact_input_mib',512)*1024**2)
            for key in ('measurement_batch_size', 'admission_batch_size', 'critic_group_size'):
                if key in config:
                    setattr(trainer, key, config[key])
            return trainer
        from .streaming_ppo import StreamingPPOTrainer
        return StreamingPPOTrainer(model,learning_rate=config['learning_rate'],batch_size=config['train_batch'],
            seed=config.get('seed',0)+5000,epochs=config.get('ppo_epochs',2),clip_ratio=config.get('ppo_clip',.2),
            target_kl=config.get('target_kl',.01),max_state_kl=config.get('max_state_kl',.05),
            advantage_scale_floor=config.get('advantage_scale_floor',1.),trust_guard=True,
            advantage_baseline=config.get('advantage_baseline','critic'),
            entropy_weight=config.get('entropy_weight',.01),
            critic_update_scope=config.get('critic_update_scope','all'),
            critic_unroll=config.get('critic_unroll',1),
            concurrent_updates=config.get('concurrent_updates',False),
            value_learning_rate=config.get('value_learning_rate'),
            value_max_steps=config.get('value_max_steps'),
            prefetch_batches=config.get('prefetch_batches',0),
            measurement_workers=config.get('measurement_workers',1),
            guard_audit=config.get('guard_audit',False),
            cache_bytes=config.get('rollout_cache_mib',256)*1024**2)
    if config.get('algorithm','actor-critic')!='actor-critic':raise ValueError('Unknown training algorithm')
    return StreamingTrainer(model,learning_rate=config['learning_rate'],batch_size=config['train_batch'])
