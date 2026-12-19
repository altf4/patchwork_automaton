"""Compare GPU PPO updates with the baseline and benchmark native reader.

A control and instrumented run load identical immutable inputs separately.
No source checkpoint or original rollout is modified and no result is promoted.
"""
import argparse
from contextlib import contextmanager
from datetime import datetime,timezone
import hashlib
import json
import os
from pathlib import Path
import subprocess
import tempfile
import time


def sha(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as f:
        for b in iter(lambda:f.read(1024*1024),b''):h.update(b)
    return h.hexdigest()


def save(path,data):
    path=Path(path);tmp=path.with_suffix('.tmp')
    tmp.write_text(json.dumps(data,indent=2,allow_nan=False)+'\n');tmp.replace(path)


@contextmanager
def checkpoint_view(path):
    with tempfile.TemporaryDirectory(prefix='training-profile-checkpoint-') as temp:
        root=Path(temp);(root/path.name).symlink_to(path,target_is_directory=True)
        (root/'latest.json').write_text(json.dumps({'checkpoint':path.name}))
        yield root


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--checkpoint',type=Path,required=True);p.add_argument('--games',type=Path,required=True)
    p.add_argument('--output',type=Path,required=True);p.add_argument('--instrumented',action='store_true')
    p.add_argument('--trace-seconds',type=float,default=30)
    p.add_argument('--smoke-games',type=int,default=None,help='Use a small training subset for an untimed setup check')
    p.add_argument('--reader',choices=('baseline','single','native'),required=True)
    p.add_argument('--audit-batches',action='store_true',help='Compare every native gather to the baseline; not for timing')
    a=p.parse_args()
    if a.audit_batches and a.reader!='native':p.error('Batch audit requires the native reader')
    output=a.output.resolve();output.mkdir(parents=True,exist_ok=False)
    (output/'cache').mkdir();tempfile.tempdir=str(output/'cache')
    checkpoint=a.checkpoint.resolve(strict=True);games=a.games.resolve(strict=True)
    report={'status':'preparing','mode':'profile' if a.instrumented else 'control',
            'reader':a.reader,'audit_batches':a.audit_batches,
            'checkpoint':str(checkpoint),'games':str(games),'checkpoint_sha256':{},'trajectory_sha256':{},
            'script_sha256':sha(Path(__file__)),'source_files':{}}
    save(output/'report.json',report)
    import numpy as np
    import keras
    import tensorflow as tf
    from patchwork_automaton.neural.devices import configure_runtime,device_scope,assert_model_device
    from patchwork_automaton.neural.inference_processes import weights_digest
    from patchwork_automaton.neural.experiment import load_checkpoint
    from patchwork_automaton.neural.standard_policy import StandardPolicy
    from patchwork_automaton.neural.update_pipeline import resolve_update_pipeline,apply_update_pipeline
    from examples.train_rustmage import place_trainer,neural_call
    from examples.profile_ppo_update import Probe,instrument
    configure_runtime('gpu')
    from patchwork_automaton.neural import packed_rollouts
    from native_reader import NativeNumericRollout
    original_reader=packed_rollouts.NumericRollout
    audit_counts={'batches':0,'fields':0}
    if a.reader=='single':
        class SingleWorkerReader(original_reader):
            def __init__(self,*args,**kwargs):
                kwargs['read_workers']=1
                super().__init__(*args,**kwargs)
            def stats(self):
                return dict(super().stats(),implementation='benchmark-single-worker')
        packed_rollouts.NumericRollout=SingleWorkerReader
    elif a.reader=='native':
        if a.audit_batches:
            class AuditedNativeReader(NativeNumericRollout):
                def _gather_coalesced(self,indices):
                    expected=original_reader._gather_coalesced(self,indices)
                    actual=NativeNumericRollout._gather_coalesced(self,indices)
                    if set(expected)!=set(actual):raise ValueError('Gather field keys differ')
                    for key in expected:
                        x,y=expected[key],actual[key]
                        if (x.shape!=y.shape or x.dtype!=y.dtype or
                            hashlib.sha256(memoryview(x).cast('B')).digest()!=hashlib.sha256(memoryview(y).cast('B')).digest()):
                            raise ValueError(f'Gather output mismatch: {key}')
                        audit_counts['fields']+=1
                    audit_counts['batches']+=1
                    return actual
            packed_rollouts.NumericRollout=AuditedNativeReader
        else:
            packed_rollouts.NumericRollout=NativeNumericRollout
    rows=sorted((json.loads(line) for line in games.read_text().splitlines()),key=lambda g:g['index'])
    if len(rows)!=1000 or len({r['index'] for r in rows})!=1000:
        raise ValueError('Expected 1,000 unique scheduled games')
    training=[r for r in rows if r.get('partition')=='training']
    validation=[r for r in rows if r.get('partition')=='validation']
    if len(training)!=800 or len(validation)!=200:
        raise ValueError('Expected 800/200 whole-game partition')
    if a.smoke_games is not None:
        if not 1 <= a.smoke_games < 800:raise ValueError('Invalid smoke subset size')
        training=training[:a.smoke_games]
    expected='12f263e2024014574c96130fc707fee95cdb9837130e498f27d27661fa5ce623'
    paths=('policy.keras','policy.manifest.json','optimizer.npz','critic-optimizer.npz','state.json')
    report['checkpoint_sha256']={name:sha(checkpoint/name) for name in paths}
    if report['checkpoint_sha256']['policy.keras']!=expected:
        raise ValueError('Unexpected 250K checkpoint')
    if any(r.get('behavior_version')!=250 or r.get('opponent_checkpoint_sha256')!=expected or
           r['status'] not in ('win','loss','draw') or r.get('adjudicated') or len(r['trajectories'])!=1
           for r in rows):
        raise ValueError('Playback rows do not match frozen checkpoint or contain incomplete games')
    trajectories=[dict(t) for r in training for t in r['trajectories']]
    report['games_sha256']=sha(games)
    report['trajectory_sha256']={t['path']:sha(t['path']) for t in trajectories}
    report['training_games']=len(training);report['validation_games_excluded']=len(validation)
    report['training_samples']=sum(t['samples'] for t in trajectories)
    tracked=['src/patchwork_automaton/neural/model.py','src/patchwork_automaton/neural/ppo.py',
             'src/patchwork_automaton/neural/streaming_ppo.py','src/patchwork_automaton/neural/packed_rollouts.py',
             'src/patchwork_automaton/neural/rollout_cache.py','src/patchwork_automaton/neural/features.py',
             'src/patchwork_automaton/neural/recurrent.py','src/patchwork_automaton/neural/update_pipeline.py',
             'src/patchwork_automaton/neural/update_progress.py','examples/train_rustmage.py',
             'examples/profile_ppo_update.py']
    report['source_files']={x:sha(x) for x in tracked}
    here=Path(__file__).resolve().parent
    report['experimental_files']={name:sha(here/name) for name in ('native_reader.py','gather.c','libgather.so')}
    state_json=json.loads((checkpoint/'state.json').read_text());config=state_json['config']
    if state_json['round']!=250 or config['train_batch']!=512 or config['ppo_epochs']!=2:
        raise ValueError('Unexpected checkpoint training recipe')
    with device_scope('gpu'),checkpoint_view(checkpoint) as view:
        model,trainer,state=load_checkpoint(view,policy_type=StandardPolicy,gru_backend='cudnn-memory')
        placements=assert_model_device(model,'gpu');traces=place_trainer(trainer,'gpu')
    pipeline=resolve_update_pipeline('gpu','gpu',policy_cache_mib=config['policy_cache_mib'],
        actor_epoch_cache_mib=config['actor_cache_mib'],compact_inputs=True)
    apply_update_pipeline(trainer,pipeline)
    trainer.numeric_disk_limit_bytes=128*1024**3;trainer.policy_disk_limit_bytes=64*1024**3
    trainer.update_timeout_seconds=1800
    def update_progress(event):
        save(output/'progress.json', event)
        print(json.dumps(dict(event='update_progress', update=event)),flush=True)
    trainer.progress_callback=update_progress
    def digest_variables(values):return weights_digest([np.asarray(v) for v in values])
    initial=dict(model=weights_digest(model.get_weights()),actor_optimizer=digest_variables(trainer.optimizer.variables),
        critic_optimizer=digest_variables(trainer.critic_optimizer.variables),rng=trainer.rng.bit_generator.state,
        actor_steps=int(trainer.optimizer.iterations),critic_steps=int(trainer.critic_optimizer.iterations))
    report.update(status='running',config=config,pipeline=pipeline,placements=placements,graph_traces=traces,
        initial=initial,keras_version=keras.__version__,tensorflow_version=tf.__version__,
        runtime={k:os.environ.get(k) for k in ('CUDA_VISIBLE_DEVICES','TF_NUM_INTRAOP_THREADS',
            'TF_NUM_INTEROP_THREADS','TF_ENABLE_ONEDNN_OPTS','OPENBLAS_NUM_THREADS')})
    if state['round']!=250 or initial['actor_steps']!=state['optimizer_steps'] or initial['critic_steps']!=state['critic_optimizer_steps']:
        raise ValueError('Checkpoint optimizer restore mismatch')
    probe=Probe(trace_dir=output/'tf-trace' if a.instrumented and a.trace_seconds else None,
                trace_seconds=a.trace_seconds)
    if a.instrumented:(output/'instrumented-method.py.txt').write_text(instrument(trainer,probe))
    save(output/'report.json',report)
    metrics=(output/'nvidia-smi.csv').open('w');errors=(output/'nvidia-smi.stderr.log').open('w')
    monitor=subprocess.Popen(['nvidia-smi','--query-gpu=timestamp,utilization.gpu,utilization.memory,memory.used,memory.total,power.draw,clocks.sm',
        '--format=csv,noheader,nounits','--loop-ms=500'],stdout=metrics,stderr=errors)
    tf.config.experimental.reset_memory_stats('GPU:0')
    start=time.perf_counter();cpu=time.process_time();report['update_started_wall_ns']=time.time_ns()
    try:
        with probe.span('full_update'):
            result=neural_call('gpu',trainer.update_files,trajectories)
        elapsed=time.perf_counter()-start;cpu_elapsed=time.process_time()-cpu
        final=dict(model=weights_digest(model.get_weights()),actor_optimizer=digest_variables(trainer.optimizer.variables),
            critic_optimizer=digest_variables(trainer.critic_optimizer.variables),rng=trainer.rng.bit_generator.state,
            actor_steps=int(trainer.optimizer.iterations),critic_steps=int(trainer.critic_optimizer.iterations))
        report.update(status='complete',update_seconds=elapsed,process_cpu_seconds=cpu_elapsed,result=result,
                      final=final,gpu_memory=tf.config.experimental.get_memory_info('GPU:0'),audit=audit_counts)
        final_arrays={}
        for name,values in (('model',model.weights),('actor_optimizer',trainer.optimizer.variables),
                            ('critic_optimizer',trainer.critic_optimizer.variables)):
            for i,value in enumerate(values):final_arrays[f'{name}_{i}']=np.asarray(value)
        np.savez(output/'final-arrays.npz',**final_arrays)
    except BaseException as error:
        report.update(status='failed',error=f'{type(error).__name__}: {error}');raise
    finally:
        monitor.terminate()
        try:monitor.wait(timeout=10)
        except subprocess.TimeoutExpired:monitor.kill();monitor.wait()
        metrics.close();errors.close()
        report['profiling']=probe.finish(output)
        report['checkpoint_unchanged']=all(sha(checkpoint/name)==v for name,v in report['checkpoint_sha256'].items())
        report['games_unchanged']=sha(games)==report['games_sha256']
        report['trajectories_unchanged']=all(sha(k)==v for k,v in report['trajectory_sha256'].items())
        report['source_unchanged']=all(sha(k)==v for k,v in report['source_files'].items())
        report['experimental_files_unchanged']=all(sha(here/k)==v for k,v in report['experimental_files'].items())
        report['finished_utc']=datetime.now(timezone.utc).isoformat();save(output/'report.json',report)
    if not all(report[k] for k in ('checkpoint_unchanged','games_unchanged','trajectories_unchanged','source_unchanged','experimental_files_unchanged')):
        raise RuntimeError('Frozen benchmark input or source changed')
    print(json.dumps({k:report[k] for k in ('status','mode','update_seconds','process_cpu_seconds','training_games','training_samples','initial','final')}),flush=True)

if __name__=='__main__':main()
