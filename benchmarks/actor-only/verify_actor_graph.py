"""Verify that the 250K actor graph captures actor but no critic variables."""
import argparse
import hashlib
import json
import os
from pathlib import Path

os.environ.setdefault('KERAS_BACKEND','tensorflow')
os.environ.setdefault('CUDA_VISIBLE_DEVICES','-1')
os.environ.setdefault('OPENBLAS_NUM_THREADS','1')
os.environ.setdefault('TF_NUM_INTEROP_THREADS','2')
os.environ.setdefault('TF_CPP_MIN_LOG_LEVEL','3')


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--checkpoint',type=Path,required=True); p.add_argument('--output',type=Path,required=True)
    args=p.parse_args()
    import numpy as np
    import tensorflow as tf
    tf.config.threading.set_intra_op_parallelism_threads(1)
    from patchwork_automaton.neural.devices import configure_runtime, device_scope
    from patchwork_automaton.neural.standard_policy import StandardPolicy
    from patchwork_automaton.neural.batching import example_batch, input_signature
    configure_runtime('cpu',hide_gpu=True)
    with device_scope('cpu'):
        model=StandardPolicy.load(args.checkpoint).model
        if not getattr(model,'separate_value',False): raise ValueError('Expected separate actor/critic')
        batch=example_batch(model.memory_size,model.feature_spec)
        @tf.function(input_signature=[input_signature(batch)],autograph=False)
        def actor_only(inputs):
            output=model.actor_output(inputs,training=False)
            return dict(logits=output['logits'],memory_out=tf.concat(
                [output['memory_out'],inputs['memory_in'][:,model.actor_memory:]],axis=-1))
        full=tf.function(model.call,input_signature=[input_signature(batch)],autograph=False)
        a=actor_only(batch); f=full(batch)
    def refs(weights):
        out=set()
        for weight in weights:
            variable=getattr(weight,'value',weight)
            if callable(variable): variable=variable()
            out.add(variable.handle.ref())
        return out
    def captures(fn):
        return {x.ref() for x in fn.get_concrete_function().graph.external_captures if x.dtype==tf.resource}
    actor,critic=refs(model.actor.weights),refs(model.critic.weights)
    ac,fc=captures(actor_only),captures(full)
    logits_exact=np.array_equal(a['logits'].numpy(),f['logits'].numpy())
    memory_exact=np.array_equal(a['memory_out'].numpy()[:,:model.actor_memory],f['memory_out'].numpy()[:,:model.actor_memory])
    if not (ac & actor) or ac & critic or not (fc & actor) or not (fc & critic) or not logits_exact or not memory_exact:
        raise AssertionError('Actor graph captured critic weights or outputs did not match')
    result=dict(status='complete',checkpoint_sha256=hashlib.sha256(args.checkpoint.read_bytes()).hexdigest(),
        actor_variables=len(actor),critic_variables=len(critic),actor_graph_actor_captures=len(ac & actor),
        actor_graph_critic_captures=len(ac & critic),full_graph_actor_captures=len(fc & actor),
        full_graph_critic_captures=len(fc & critic),synthetic_logits_exact=bool(logits_exact),
        synthetic_actor_memory_exact=bool(memory_exact),actor_memory=model.actor_memory,critic_memory=model.critic_memory)
    args.output.write_text(json.dumps(result,indent=2)+'\n');print(json.dumps(result),flush=True)

if __name__=='__main__':main()
