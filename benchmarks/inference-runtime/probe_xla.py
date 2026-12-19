"""Guarded XLA CPU microprobe on saved real playback inputs, not a game benchmark."""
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
    p.add_argument('--checkpoint',type=Path,required=True);p.add_argument('--profile',type=Path,required=True)
    p.add_argument('--output',type=Path,required=True);p.add_argument('--iterations',type=int,default=30)
    a=p.parse_args();a.output.mkdir(parents=True,exist_ok=False)
    import numpy as np
    import tensorflow as tf
    tf.config.threading.set_intra_op_parallelism_threads(1)
    from patchwork_automaton.neural.devices import configure_runtime,device_scope
    from patchwork_automaton.neural.standard_policy import StandardPolicy
    from patchwork_automaton.neural.batching import example_batch,input_signature
    configure_runtime('cpu',hide_gpu=True)
    with device_scope('cpu'):
        model=StandardPolicy.load(a.checkpoint).model
        spec=[input_signature(example_batch(model.memory_size,model.feature_spec))]
        regular=tf.function(model.call,input_signature=spec,autograph=False)
        compiled=tf.function(model.call,input_signature=spec,autograph=False,jit_compile=True)
        result=dict(status='running',checkpoint_sha256=sha(a.checkpoint),tensorflow_version=tf.__version__,
            onednn_env=os.environ.get('TF_ENABLE_ONEDNN_OPTS'),intra_op_threads=1,iterations=a.iterations,
            note='Single-process synthetic batches assembled from real saved learner inputs; not playback throughput.',batches=[])
        try:
            for n in (6,4):
                source=a.profile/f'batch-{n:02d}.npz'
                with np.load(source) as archive:batch={k:archive[k] for k in archive.files}
                def call(fn):return {k:v.numpy() for k,v in fn(batch).items()}
                standard=call(regular)
                start=time.perf_counter();fast=call(compiled);cold=time.perf_counter()-start
                errors={k:float(np.max(np.abs(fast[k]-standard[k]))) for k in standard}
                agrees={k:bool(np.allclose(fast[k],standard[k],rtol=1e-5,atol=1e-6)) for k in standard}
                measures={}
                for name,fn in (('regular',regular),('xla',compiled)):
                    repeats=[]
                    for _ in range(3):
                        start=time.perf_counter()
                        for _ in range(a.iterations):call(fn)
                        repeats.append(1000*(time.perf_counter()-start)/a.iterations)
                    measures[name]=dict(median_ms=statistics.median(repeats),repeats_ms=repeats)
                result['batches'].append(dict(batch_size=n,batch_sha256=sha(source),
                    cold_xla_seconds=cold,max_abs_error=errors,within_tolerance=agrees,timings=measures))
                (a.output/'summary.json').write_text(json.dumps(result,indent=2)+'\n')
                print(json.dumps(result['batches'][-1]),flush=True)
            result['status']='complete'
        except Exception as error:
            result.update(status='unsupported_or_failed',error=f'{type(error).__name__}: {error}')
        (a.output/'summary.json').write_text(json.dumps(result,indent=2)+'\n')
        print(json.dumps(result),flush=True)
if __name__=='__main__':main()
