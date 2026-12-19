"""Profile the frozen 250K model using saved real learner playback decisions.

This is a single-process microprofile, not an end-to-end playback benchmark.
Inputs are recombined into synthetic batches; no game or training is run.
"""
import argparse
import hashlib
import json
import os
from pathlib import Path
import statistics
import time


def sha(path):
    h=hashlib.sha256()
    with path.open('rb') as f:
        for block in iter(lambda:f.read(1024*1024),b''):h.update(block)
    return h.hexdigest()


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--checkpoint',type=Path,required=True);p.add_argument('--games',type=Path,required=True)
    p.add_argument('--output',type=Path,required=True);p.add_argument('--repeats',type=int,default=3)
    p.add_argument('--iterations',type=int,default=25);a=p.parse_args()
    a.output.mkdir(parents=True,exist_ok=False)
    import numpy as np
    import tensorflow as tf
    tf.config.threading.set_intra_op_parallelism_threads(1)
    from patchwork_automaton.neural.devices import configure_runtime,device_scope
    from patchwork_automaton.neural.standard_policy import StandardPolicy
    from patchwork_automaton.neural.rollout_records import read_trajectory
    from patchwork_automaton.neural.features import collate
    from patchwork_automaton.neural.batching import example_batch,input_signature
    from tensorflow.python.util import _pywrap_util_port
    configure_runtime('cpu',hide_gpu=True)
    digest=sha(a.checkpoint)
    rows=[json.loads(x) for x in a.games.read_text().splitlines()]
    eligible=[r for r in rows if not r.get('adjudicated') and len(r.get('trajectories',[]))==1]
    rng=np.random.default_rng(921031)
    chosen=rng.choice(len(eligible),size=24,replace=False)
    samples=[];provenance=[]
    for idx in chosen:
        row=eligible[int(idx)]
        stream=read_trajectory(row['trajectories'][0]['path'])
        # Uniform reservoir sample avoids retaining whole game trajectories.
        picked=None;count=0
        for count,sample in enumerate(stream,1):
            if rng.integers(count)==0:picked=sample
        if picked is None:raise RuntimeError('Empty saved trajectory')
        samples.append(picked);provenance.append(dict(game_index=row['index'],decision_count=count))
    def batch(size):
        selected=samples[:size]
        result=collate([s.arrays for s in selected])
        result['memory_in']=np.stack([s.memory for s in selected])
        result['advance_memory']=np.asarray([[float(s.advance)] for s in selected],dtype=np.float32)
        return result
    inputs={n:batch(n) for n in (1,4,6,8,16,24)}
    for n, arrays in inputs.items():
        np.savez(a.output/f'batch-{n:02d}.npz', **arrays)
    with device_scope('cpu'):
        model=StandardPolicy.load(a.checkpoint).model
        if not getattr(model,'separate_value',False):raise ValueError('Expected separate actor and critic')
        sig=[input_signature(example_batch(model.memory_size,model.feature_spec))]
        full=tf.function(model.call,input_signature=sig,autograph=False)
        actor=tf.function(model.actor_output,input_signature=sig,autograph=False)
        critic=tf.function(model.value_output,input_signature=sig,autograph=False)
        def materialize(fn,x):
            return {key:value.numpy() for key,value in fn(x).items()}
        for fn in (full,actor,critic):
            for n in inputs: materialize(fn,inputs[n])
        correctness=[]
        for n,x in inputs.items():
            f=materialize(full,x);ac=materialize(actor,x);cr=materialize(critic,x)
            differences=dict(logits=float(np.max(np.abs(f['logits']-ac['logits']))),
                value=float(np.max(np.abs(f['value']-cr['value']))),
                actor_memory=float(np.max(np.abs(f['memory_out'][:,:model.actor_memory]-ac['memory_out']))),
                critic_memory=float(np.max(np.abs(f['memory_out'][:,model.actor_memory:]-cr['memory_out']))))
            if any(v>1e-5 for v in differences.values()):raise RuntimeError('Split graph differs: '+repr(differences))
            correctness.append(dict(batch_size=n,max_abs=differences))
        timings=[]
        for n,x in inputs.items():
            times={}
            for name,fn in (('full',full),('actor',actor),('critic',critic)):
                repeats=[]
                for _ in range(a.repeats):
                    started=time.perf_counter()
                    for _ in range(a.iterations):materialize(fn,x)
                    repeats.append((time.perf_counter()-started)*1000/a.iterations)
                times[name]=dict(median_ms=statistics.median(repeats),repeats_ms=repeats)
            timings.append(dict(batch_size=n,entities=x['entities'].shape[1],
                candidates=x['candidates'].shape[1],semantics=x['semantics'].shape[2],
                history=x['history'].shape[1],timings=times))
        opts=tf.profiler.experimental.ProfilerOptions(host_tracer_level=3,python_tracer_level=0,device_tracer_level=0)
        tf.profiler.experimental.start(str(a.output/'tf-trace'),options=opts)
        try:
            for i in range(50):
                with tf.profiler.experimental.Trace('playback_forward',step_num=i,_r=1):
                    materialize(full,inputs[6])
        finally:tf.profiler.experimental.stop()
    if sha(a.checkpoint)!=digest:raise RuntimeError('Checkpoint changed')
    report=dict(status='complete',checkpoint_sha256=digest,source_games=str(a.games),
        source_games_sha256=sha(a.games),sample_selection_seed=921031,provenance=provenance,
        tensorflow_version=tf.__version__,onednn_env=os.environ.get('TF_ENABLE_ONEDNN_OPTS'),
        onednn_runtime=bool(_pywrap_util_port.IsMklEnabled()),intra_op_threads=1,
        inter_op_env=os.environ.get('TF_NUM_INTEROP_THREADS'),repeats=a.repeats,
        iterations=a.iterations,synthetic_batching=True,correctness=correctness,timings=timings,
        note='Single-process isolated microprofile; representative real saved learner inputs recombined into synthetic batches.')
    (a.output/'summary.json').write_text(json.dumps(report,indent=2)+'\n')
    print(json.dumps(report,indent=2),flush=True)
if __name__=='__main__':main()
