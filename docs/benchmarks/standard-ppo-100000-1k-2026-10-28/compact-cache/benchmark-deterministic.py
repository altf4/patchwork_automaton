"""Bounded private replay; never resumes or writes the canceled experiment."""
import argparse
from pathlib import Path
import hashlib,json,os,signal,tempfile,time
import numpy as np

ROOT=Path('/home/altf4/benchmarks/standard-ppo-100000-1k-20261028')

def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def expire(*args):raise TimeoutError('Private compact-cache replay exceeded 900 seconds')

def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--compact',action='store_true')
    parser.add_argument('--deterministic',action='store_true')
    parser.add_argument('--output',type=Path,required=True)
    args=parser.parse_args()
    signal.signal(signal.SIGALRM,expire);signal.alarm(900)
    args.output.mkdir();(args.output/'cache').mkdir()
    tempfile.tempdir=str(args.output/'cache')
    report=json.loads((ROOT/'run/report.json').read_text())
    assert report['status']=='cancelled_by_user_for_pipeline_optimization'
    original=report['rounds'][2]
    checkpoint_root=ROOT/'run/checkpoints'
    before={str(p):sha(p) for p in checkpoint_root.rglob('*') if p.is_file()}
    for folder in ('neural/model.py','neural/standard_features.py','neural/rustmage_features.py','neural/standard_policy.py'):
        assert sha(Path('src/patchwork_automaton')/folder)==sha(ROOT/'project/src/patchwork_automaton'/folder)
    pointer=args.output/'pointer';pointer.mkdir()
    (pointer/'round-0002').symlink_to(checkpoint_root/'round-0002',target_is_directory=True)
    (pointer/'latest.json').write_text(json.dumps(dict(checkpoint='round-0002')))
    from patchwork_automaton.neural.devices import configure_runtime,device_scope
    configure_runtime('gpu')
    from patchwork_automaton.neural.standard_policy import StandardPolicy
    from patchwork_automaton.neural.experiment import load_checkpoint
    from patchwork_automaton.neural.update_pipeline import resolve_update_pipeline,apply_update_pipeline
    from patchwork_automaton.neural.inference_processes import weights_digest
    from examples.train_rustmage import place_trainer
    from examples.train_standard_ppo import Resources
    import tensorflow as tf
    if args.deterministic:
        tf.keras.utils.set_random_seed(47621)
        tf.config.experimental.enable_op_determinism()
    with device_scope('gpu'):
        model,trainer,state=load_checkpoint(pointer,policy_type=StandardPolicy,gru_backend='cudnn-memory')
    assert state['round']==2
    assert weights_digest(model.get_weights())==original['behavior_weights_sha256']
    initial=dict(weights_sha256=weights_digest(model.get_weights()),rng=trainer.rng.bit_generator.state,
        actor_adam_sha256=weights_digest([np.asarray(v) for v in trainer.optimizer.variables]),
        critic_adam_sha256=weights_digest([np.asarray(v) for v in trainer.critic_optimizer.variables]))
    place_trainer(trainer,'gpu')
    apply_update_pipeline(trainer,resolve_update_pipeline('gpu','gpu',policy_cache_mib=8192,
        actor_epoch_cache_mib=8192,compact_inputs=args.compact))
    trainer.numeric_disk_limit_bytes=128*1024**3;trainer.policy_disk_limit_bytes=64*1024**3
    trainer.update_timeout_seconds=840
    def progress(event):print(json.dumps(dict(event='progress',update=event)),flush=True)
    trainer.progress_callback=progress
    trajectories=[t for g in original['games'] if g['partition']=='training' for t in g['trajectories']]
    tf.config.experimental.reset_memory_stats('GPU:0')
    with Resources(args.output) as resources:
        start=time.monotonic();update=trainer.update_files(trajectories);elapsed=time.monotonic()-start
    arrays={}
    for prefix,values in [('model',model.get_weights()),('actor_adam',trainer.optimizer.variables),
                          ('critic_adam',trainer.critic_optimizer.variables)]:
        for i,v in enumerate(values):arrays[f'{prefix}_{i:03d}']=np.asarray(v)
    np.savez(args.output/'final-arrays.npz',**arrays)
    assert all(np.isfinite(v).all() for v in arrays.values())
    assert update['exact_kl']<=.02001 and update['max_state_kl']<=.50001
    assert before=={str(p):sha(p) for p in checkpoint_root.rglob('*') if p.is_file()}
    assert not list((args.output/'cache').iterdir())
    result=dict(status='complete',compact=args.compact,deterministic=args.deterministic,seconds=elapsed,update=update,
        initial=initial,final_rng=trainer.rng.bit_generator.state,
        gpu_memory=tf.config.experimental.get_memory_info('GPU:0'),resources=resources.result(),
        production_checkpoints_unchanged=True,model_source_unchanged=True,
        params=dict(actor=model.actor.count_params(),critic=model.critic.count_params()),
        final_arrays_sha256=sha(args.output/'final-arrays.npz'))
    (args.output/'result.json').write_text(json.dumps(result,indent=2)+'\n')
    print(json.dumps(dict(event='complete',compact=args.compact,seconds=elapsed,
        accepted_steps=update['accepted_steps'],rejected_proposals=update['rejected_epochs'])),flush=True)
    signal.alarm(0)

if __name__=='__main__':main()
