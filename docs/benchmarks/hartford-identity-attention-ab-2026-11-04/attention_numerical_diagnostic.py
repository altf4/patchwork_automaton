"""Diagnose frozen benchmark rounding without modifying its original evidence."""
import argparse
import hashlib
import json
from pathlib import Path
import types
import numpy as np


def sha(path):
    with Path(path).open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def read(path):
    return json.loads(Path(path).read_text())


def difference(a, b, atol=2e-6, rtol=5e-6):
    a=np.asarray(a,dtype=np.float64);b=np.asarray(b,dtype=np.float64)
    if a.shape!=b.shape or not np.isfinite(a).all() or not np.isfinite(b).all():
        raise ValueError('Nonfinite/mismatched witness')
    d=np.abs(a-b)
    return dict(max_absolute_error=float(d.max(initial=0)),
        mean_absolute_error=float(d.mean()) if d.size else 0.,
        tolerance_violations=int((d>atol+rtol*np.abs(b)).sum()),atol=atol,rtol=rtol)


def run(args):
    from patchwork_automaton.neural.devices import configure_runtime,device_scope,assert_model_device
    configure_runtime('gpu')
    import tensorflow as tf
    from patchwork_automaton.neural.standard_policy import StandardPolicy
    from patchwork_automaton.neural.rollout_records import read_trajectory
    from patchwork_automaton.neural.batching import record_batch,input_signature
    from patchwork_automaton.neural import compact_attention_model as module
    # The import is the unchanged staged benchmark file, not the subsequently
    # edited local copy. It supplies only source-method extraction/binding.
    from attention_benchmark import original_methods,bind_original
    args.output.mkdir(exist_ok=False)
    request=read(args.benchmark/'request.json')
    checkpoint=Path(request['checkpoint']);results=Path(request['games'])
    original_source=Path(request['original_source'])
    original=read(args.benchmark/'reference-compare/result.json')
    candidate=read(args.benchmark/'candidate-compare/result.json')
    pins=dict(original['artifact_hashes_before_and_after'])
    for p in args.benchmark.rglob('*'):
        if p.is_file():pins[str(p)]=sha(p)
    pins[str(Path(__file__).resolve())]=sha(__file__)
    for path,digest in pins.items():
        if sha(path)!=digest:raise ValueError('Frozen benchmark input changed: '+path)
    ids=original['selected_flat_indices'][1024:1536]
    if ids!=candidate['selected_flat_indices'][1024:1536]:raise ValueError('Different compared samples')
    wanted=set(ids);records={};cursor=0
    games=[read(p) for p in sorted(results.glob('game-*.json'))]
    for game in games:
        if game['partition']!='training':continue
        for trajectory in game['trajectories']:
            for sample in read_trajectory(trajectory['path']):
                if cursor in wanted:records[cursor]=sample
                cursor+=1
    ordered=[records[i] for i in ids]
    methods=original_methods(original_source,tf)
    models={};repeats={};captures={};witness=[]
    with device_scope('gpu'):
        for variant in ('reference','candidate'):
            model=StandardPolicy.load(checkpoint/'policy.keras').model
            if variant=='reference':bind_original(model,methods)
            assert_model_device(model,'gpu')
            models[variant]=model
            batch=record_batch(model,ordered)
            @tf.function(input_signature=[input_signature(batch)],autograph=False)
            def forward(b):
                out=model(b,training=False)
                return out['logits'],out['value']
            series=[]
            for repeat in range(6):
                out=[v.numpy() for v in forward(batch)]
                series.append(out)
                np.savez(args.output/f'{variant}-repeat-{repeat}.npz',logits=out[0],value=out[1])
            with np.load(args.benchmark/f'{variant}-compare/batch-2.npz',allow_pickle=False) as prior:
                repeats[variant]=dict(
                    unchanged_model_pairs=[dict(logits=difference(series[i][0],series[0][0]),
                        value=difference(series[i][1],series[0][1])) for i in range(1,6)],
                    preserved_benchmark_comparisons=[dict(logits=difference(out[0],prior['logits']),
                        value=difference(out[1],prior['value'])) for out in series])
            captured=[]
            for branch in ('actor','critic'):
                layer=getattr(model,branch).attention
                original_attend=layer.attend
                def capture(self,q,k,v,ql,kl,_function=original_attend,_branch=branch):
                    captured.append((_branch,[x.numpy() for x in (q,k,v,ql,kl)]))
                    return _function(q,k,v,ql,kl)
                layer.attend=types.MethodType(capture,layer)
            model(batch,training=False)
            if len(captured)!=4:raise ValueError('Expected self/cross attention in both branches')
            captures[variant]=captured
            for i,(branch,arrays) in enumerate(captured):
                np.savez(args.output/f'{variant}-qkv-{i}-{branch}.npz',
                    **dict(zip(('q','k','v','query_lengths','key_lengths'),arrays)))
    # Compare the exact same real Q/K/V in float64 to separate mathematical
    # equivalence from float32 reduction/launch ordering. No model conversion.
    with tf.device('/CPU:0'):
        layer=module.IdentityAttentionResidual()
        signature=[tf.TensorSpec([None,32],tf.float64)]*3+[tf.TensorSpec([None],tf.int32)]*2
        def evaluator(function):
            @tf.function(input_signature=signature,autograph=False)
            def evaluate(q,k,v,ql,kl):
                with tf.GradientTape() as tape:
                    tape.watch((q,k,v));out=function(layer,q,k,v,ql,kl)
                    weights=tf.sin(tf.cast(tf.range(tf.size(out)),tf.float64)+.3)
                    loss=tf.reduce_sum(tf.reshape(out,[-1])*weights)
                grads=tape.gradient(loss,(q,k,v),unconnected_gradients=tf.UnconnectedGradients.ZERO)
                return [out]+[tf.convert_to_tensor(g) for g in grads]
            return evaluate
        old=evaluator(methods['attend']);new=evaluator(module.IdentityAttentionResidual.attend)
        for variant,items in captures.items():
            for i,(branch,arrays) in enumerate(items):
                tensors=[tf.convert_to_tensor(a,tf.float64 if n<3 else tf.int32) for n,a in enumerate(arrays)]
                expected=[v.numpy() for v in old(*tensors)]
                actual=[v.numpy() for v in new(*tensors)]
                checks={}
                for name,a,b in zip(('output','dq','dk','dv'),actual,expected):
                    checks[name]=difference(a,b,atol=1e-10,rtol=1e-10)
                    if checks[name]['tolerance_violations']:
                        raise ValueError('Float64 real-QKV mathematical witness failed')
                witness.append(dict(variant=variant,branch=branch,call=i,checks=checks))
    for path,digest in pins.items():
        if sha(path)!=digest:raise ValueError('Numerical diagnostic changed preserved evidence: '+path)
    result=dict(passed=True,purpose='Investigate float32 execution differences, not loosen production guards',
        original_benchmark=str(args.benchmark),original_artifact_pins=pins,
        source_model_sha256=sha(module.__file__),script_sha256=sha(__file__),
        offending_batch=2,offending_state=82,offending_flat_sample=ids[82],
        repeated_unchanged_models=repeats,real_qkv_float64_witnesses=witness,
        production_updates=0,new_games=0,benchmark_v1_modified=False)
    with (args.output/'result.json').open('x') as f:json.dump(result,f,indent=2,allow_nan=False);f.write('\n')
    print(json.dumps(dict(passed=True,repeated_unchanged_models=repeats,
        float64_max_error=max(x['checks']['output']['max_absolute_error'] for x in witness))),flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--benchmark',type=Path,required=True)
    parser.add_argument('--output',type=Path,required=True)
    run(parser.parse_args())
