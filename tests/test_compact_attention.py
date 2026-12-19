"""Attention math, exact transfer, information boundaries, gradients and workers."""
import asyncio
import multiprocessing as mp
import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import keras
import numpy as np
import tensorflow as tf

from test_compact_identity import record
from patchwork_automaton.neural.compact_identity import pack
from patchwork_automaton.neural.compact_identity_model import CompactIdentityActorCritic,TensorStore
from patchwork_automaton.neural.compact_attention_model import (IdentityAttentionResidual,
    CompactAttentionActorCritic,transfer_identity,inherited_variable_pairs,novel_variables,
    assert_identity_transfer)


def batch(records,ids=None):
    return TensorStore(pack(records)).batch(tf.constant(ids if ids is not None else range(len(records)),tf.int32))


def fixture():
    keras.utils.set_random_seed(190)
    parent=CompactIdentityActorCritic();parent(parent.example_inputs())
    # Exercise transfer of a learned identity residual, not an untouched zero one.
    for branch in (parent.actor,parent.critic):
        branch.residual.output_layer.kernel.assign(tf.ones_like(branch.residual.output_layer.kernel)*.02)
    return parent,transfer_identity(parent)


def enable(model):
    for branch in (model.actor,model.critic):
        branch.attention.output_layer.kernel.assign(tf.ones_like(branch.attention.output_layer.kernel)*.03)


class AttentionTests(unittest.TestCase):
    def test_batched_kernel_preserves_original_forward_and_gradients_without_cpu_only_ragged_ops(self):
        _,model=fixture();enable(model)
        b=batch([record(lands=0),record(lands=6),record(lands=1)])
        before=[v.numpy().copy() for v in model.weights]
        def original(layer,q,k,v,query_lengths,key_lengths):
            rows=tuple(tf.RaggedTensor.from_row_lengths(x,lengths,validate=False)
                for x,lengths in ((q,query_lengths),(k,key_lengths),(v,key_lengths)))
            return tf.map_fn(layer._one_attention,rows,parallel_iterations=8,
                fn_output_signature=tf.RaggedTensorSpec([None,layer.width],q.dtype,ragged_rank=0)).flat_values
        with patch.object(IdentityAttentionResidual,'attend',original):
            with tf.GradientTape() as tape:
                expected=model(b)
                loss=tf.reduce_sum(expected['logits'])+tf.reduce_sum(tf.square(expected['value']))
            gradients=tape.gradient(loss,model.trainable_variables)
        with tf.GradientTape() as tape:
            actual=model(b)
            loss=tf.reduce_sum(actual['logits'])+tf.reduce_sum(tf.square(actual['value']))
        changed=tape.gradient(loss,model.trainable_variables)
        for key in ('logits','value'):np.testing.assert_allclose(actual[key],expected[key],rtol=2e-5,atol=2e-6)
        for a,c in zip(gradients,changed):
            np.testing.assert_allclose(tf.convert_to_tensor(a),tf.convert_to_tensor(c),rtol=2e-5,atol=2e-6)
        for old,var in zip(before,model.weights):np.testing.assert_array_equal(old,var.numpy())
        # Audit both the forward graph and its differentiated loop bodies. The
        # former map_fn used RaggedTensorToVariant, which has only a CPU kernel.
        from tensorflow.python.framework import kernels
        from patchwork_automaton.neural.batching import input_signature
        @tf.function(input_signature=[input_signature(b)],autograph=False)
        def forward_and_gradient(inputs):
            with tf.GradientTape() as tape:
                output=model(inputs)
                loss=tf.reduce_sum(output['logits'])+tf.reduce_sum(output['value'])
            return output,[tf.convert_to_tensor(g) for g in tape.gradient(loss,model.trainable_variables)]
        graph=forward_and_gradient.get_concrete_function().graph.as_graph_def()
        nodes=list(graph.node)+[n for f in graph.library.function for n in f.node_def]
        self.assertFalse({n.op for n in nodes if n.op.startswith('Ragged')})
        loop_ops={n.op for n in nodes if n.op.startswith('TensorList')}
        self.assertIn('TensorListConcatV2',loop_ops)
        for op in loop_ops:
            devices={k.device_type for k in kernels.get_registered_kernels_for_op(op).kernel}
            self.assertTrue(devices & {'GPU','DEFAULT'},(op,devices))
        output,gradients=forward_and_gradient(b)
        for key in ('logits','value'):np.testing.assert_allclose(output[key],actual[key],rtol=1e-5,atol=2e-6)
        self.assertTrue(all(np.isfinite(g).all() for g in gradients))

    def test_ragged_attention_matches_independent_numpy_with_empty_and_unequal_rows(self):
        layer=IdentityAttentionResidual(width=4,heads=2)
        rng=np.random.default_rng(12)
        q,k,v=(rng.normal(size=(n,4)).astype(np.float32) for n in (6,5,5))
        qlens=[2,3,1];klens=[3,0,2]
        actual=layer.attend(tf.constant(q),tf.constant(k),tf.constant(v),qlens,klens).numpy()
        expected=[];qi=ki=0
        for nq,nk in zip(qlens,klens):
            if not nk:expected.append(np.zeros((nq,4),np.float32))
            else:
                def heads(x):return x.reshape(-1,2,2).transpose(1,0,2)
                scores=heads(q[qi:qi+nq])@heads(k[ki:ki+nk]).transpose(0,2,1)/np.sqrt(2)
                weights=np.exp(scores-np.max(scores,axis=-1,keepdims=True));weights/=weights.sum(axis=-1,keepdims=True)
                expected.append((weights@heads(v[ki:ki+nk])).transpose(1,0,2).reshape(nq,4))
            qi+=nq;ki+=nk
        np.testing.assert_allclose(actual,np.concatenate(expected),rtol=1e-6,atol=1e-6)
        # Replacing the final game's entire state must not change earlier rows.
        k[-2:]=1000;v[-2:]=-2000
        changed=layer.attend(tf.constant(q),tf.constant(k),tf.constant(v),qlens,klens).numpy()
        np.testing.assert_array_equal(actual[:5],changed[:5])
        for qlens,klens in [([],[]),([0,0],[0,0]),([0],[2])]:
            output=layer.attend(tf.zeros((sum(qlens),4)),tf.zeros((sum(klens),4)),
                tf.zeros((sum(klens),4)),tf.constant(qlens,tf.int32),tf.constant(klens,tf.int32))
            self.assertEqual(tuple(output.shape),(0,4))

    def test_ragged_softmax_gradient_matches_finite_difference(self):
        layer=IdentityAttentionResidual(width=4,heads=2)
        rng=np.random.default_rng(17)
        q,k,v=(tf.constant(rng.normal(size=(n,4)).astype(np.float32)*.3) for n in (3,5,5))
        exact,numeric=tf.test.compute_gradient(lambda qq:layer.attend(qq,k,v,[2,1],[3,2]),[q],delta=1.e-3)
        np.testing.assert_allclose(exact[0],numeric[0],rtol=3e-3,atol=2e-5)

    def test_exact_inherited_transfer_variable_partition_and_deterministic_new_weights(self):
        parent,model=fixture();b=batch([record(),record(lands=0),record(names=('Forest','Island'),life=2)],[2,0,1,0])
        for key in ('logits','value'):np.testing.assert_array_equal(parent(b)[key],model(b)[key])
        self.assertTrue(assert_identity_transfer(parent,model)['actor']['output_head_zero'])
        keras.utils.set_random_seed(999)
        second=transfer_identity(parent)
        for branch in ('actor','critic'):
            inherited=[b for a,b in inherited_variable_pairs(parent,model,branch)]
            new=novel_variables(model,branch)
            self.assertEqual({id(v) for v in inherited+new},{id(v) for v in getattr(model,branch).trainable_variables})
            self.assertFalse({id(v) for v in inherited}&{id(v) for v in new})
            for a,bv in zip(new,novel_variables(second,branch)):np.testing.assert_array_equal(a.numpy(),bv.numpy())
        with self.assertRaisesRegex(ValueError,'identity-only'):
            CompactAttentionActorCritic(use_rules=True)
        with self.assertRaisesRegex(ValueError,'divisible'):IdentityAttentionResidual(width=31,heads=2)
        model.actor.attention.output_layer.bias.assign([.1])
        with self.assertRaises(AssertionError):assert_identity_transfer(parent,model)

    def test_visible_identity_interacts_before_readout_and_exact_action_references(self):
        _,model=fixture();enable(model)
        b=batch([record()]);side=model.actor
        nodes,g=side.encode_state(b)
        def tokens(bb):
            ids=bb['identity_ids'];ident=side.residual.identity(ids)*tf.cast(ids!=0,tf.float32)[:,None]
            return side.attention.encode(bb,nodes,ident)[0].numpy()
        original=tokens(b)
        ids=b['identity_ids'].numpy().copy()
        source=int(b['identity_roles'][0,0]);other=int(b['identity_roles'][1,0])
        ids[other]=ids[source]
        changed=tokens(dict(b,identity_ids=tf.constant(ids)))
        # A different object's identity changes this source token via self-attention.
        self.assertGreater(float(np.max(np.abs(original[source]-changed[source]))),1e-7)
        output=model(b)
        self.assertGreater(abs(float(output['logits'][0,0]-output['logits'][0,1])),1e-7)
        swapped=model(dict(b,identity_roles=tf.reverse(b['identity_roles'],axis=[0])))
        np.testing.assert_allclose(swapped['logits'][0],output['logits'][0,::-1],rtol=1e-5,atol=1e-6)
        np.testing.assert_array_equal(swapped['value'],output['value'])

    def test_transfer_rejects_matching_nonfinite_weights(self):
        parent,model=fixture()
        parent.actor.score.bias.assign([np.nan]);model.actor.score.bias.assign([np.nan])
        with self.assertRaisesRegex(ValueError,'Nonfinite'):assert_identity_transfer(parent,model)
        with self.assertRaisesRegex(ValueError,'Nonfinite'):transfer_identity(parent)

    def test_permutation_masking_hidden_identity_and_batch_isolation(self):
        _,model=fixture();enable(model)
        records=[record(),record(lands=0,life=1),record(lands=8,life=19)]
        b=batch(records,[0,2,1,0]);expected=model(b)
        for i,index in enumerate([0,2,1,0]):
            single=model(batch([records[index]]))
            for key in ('logits','value'):np.testing.assert_allclose(expected[key][i],single[key][0],rtol=2e-5,atol=2e-6)
        # Permute each identity object list, remapping all exact references.
        owners=b['identity_owner'].numpy()
        order=np.concatenate([np.flatnonzero(owners==i)[::-1] for i in range(4)])
        inverse=np.argsort(order);permuted=dict(b)
        for name in ('identity_ids','identity_owner','identity_present','identity_board','identity_base_nodes'):
            permuted[name]=tf.gather(b[name],order)
        for name in ('identity_roles','identity_context'):permuted[name]=tf.gather(inverse,b[name])
        for key in ('logits','value'):np.testing.assert_allclose(model(permuted)[key],expected[key],rtol=2e-5,atol=2e-6)
        # A masked sentinel with arbitrary identity/livefacts cannot enter attention.
        extra=dict(b)
        for name,value in [('identity_ids',2),('identity_owner',3),('identity_present',False),
                           ('identity_board',False),('identity_base_nodes',0)]:
            extra[name]=tf.concat([b[name],tf.constant([value],b[name].dtype)],axis=0)
        for key in ('logits','value'):np.testing.assert_array_equal(model(extra)[key],expected[key])
        hidden=batch([record(hidden=True),record(hidden=True,names=('Forest','Island'))])
        np.testing.assert_array_equal(hidden['identity_ids'][hidden['identity_owner']==0],
            hidden['identity_ids'][hidden['identity_owner']==1])
        for key in ('logits','value'):np.testing.assert_allclose(model(hidden)[key][0],model(hidden)[key][1],rtol=1e-6,atol=2e-7)

    def test_empty_object_attention_finite_gradients_and_first_update_preserves_deep_new_parameters(self):
        _,model=fixture();b=batch([record(),record(lands=0)])
        for branch in ('actor','critic'):
            side=getattr(model,branch)
            with tf.GradientTape() as tape:
                output=side(b);loss=tf.reduce_sum(tf.square(output-.7))
            gradients=tape.gradient(loss,side.trainable_variables)
            self.assertTrue(all(g is not None and np.isfinite(tf.convert_to_tensor(g)).all() for g in gradients))
            by_id={id(v):tf.convert_to_tensor(g).numpy() for v,g in zip(side.trainable_variables,gradients)}
            self.assertGreater(float(np.linalg.norm(by_id[id(side.attention.output_layer.kernel)])),0)
            for var in side.attention.trainable_variables:
                if var is not side.attention.output_layer.kernel and var is not side.attention.output_layer.bias:
                    np.testing.assert_array_equal(by_id[id(var)],np.zeros(var.shape))
        enable(model)
        for branch in ('actor','critic'):
            side=getattr(model,branch)
            with tf.GradientTape() as tape:loss=tf.reduce_sum(tf.square(side(b)-.7))
            grads=tape.gradient(loss,side.trainable_variables)
            self.assertTrue(all(g is not None and np.isfinite(tf.convert_to_tensor(g)).all() for g in grads))
            by_id={id(v):tf.convert_to_tensor(g).numpy() for v,g in zip(side.trainable_variables,grads)}
            for layer in (side.attention.token,side.attention.self_v,side.attention.cross_v):
                self.assertGreater(float(np.linalg.norm(by_id[id(layer.kernel)])),0)
        empty=dict(b,identity_board=tf.zeros_like(b['identity_board']))
        for value in model(empty).values():self.assertTrue(np.isfinite(value).all())

    def test_save_load_and_compiled_dynamic_batches(self):
        _,model=fixture();enable(model)
        b=batch([record(),record(lands=7)], [1,0,1])
        expected=model(b)
        from patchwork_automaton.neural.standard_policy import StandardPolicy
        with tempfile.TemporaryDirectory() as temp:
            path=Path(temp)/'attention.keras';StandardPolicy(model).save(path)
            loaded=StandardPolicy.load(path).model
            self.assertIs(type(loaded),CompactAttentionActorCritic)
            for key in ('logits','value'):np.testing.assert_array_equal(loaded(b)[key],expected[key])
            from patchwork_automaton.neural.batching import input_signature
            compiled=tf.function(loaded.call,input_signature=[input_signature(b)],autograph=False)
            for current in (b,batch([record(lands=0)]),batch([record(lands=1),record(lands=2)])):
                for key in ('logits','value'):np.testing.assert_allclose(compiled(current)[key],loaded(current)[key],rtol=1e-5,atol=2e-6)


class ReplicaTests(unittest.TestCase):
    def test_attention_payload_through_fresh_compiled_cpu_process(self):
        from examples.experiment_hartford_identity import with_executor_shutdown
        from patchwork_automaton.neural.inference_processes import InferenceProcessGroup
        from patchwork_automaton.rl.rustmage_processes import _RemoteInference
        async def run():
            _,model=fixture();enable(model);r=record();expected=model(batch([r]))
            server,client=mp.get_context('spawn').Pipe()
            group=InferenceProcessGroup([server],replicas=1,timeout=30)
            try:
                await group.start(model)
                payload=dict(_compact=r,candidate_mask=np.ones(2,bool),memory_in=np.zeros(0,np.float32),
                    advance_memory=np.ones(1,np.float32))
                prediction=await asyncio.to_thread(_RemoteInference(client).predict,payload,
                    version=0,identity=('attention-replica',),unbatched=True)
                for key in ('logits','value'):np.testing.assert_allclose(prediction[key],expected[key],rtol=1e-5,atol=2e-6)
                self.assertEqual((await group.refresh_stats())['requests'],1)
            finally:await group.close();client.close()
        with patch.dict(os.environ,{'PATCHWORK_ARENA_POLL_INFERENCE':'1'}):
            asyncio.run(with_executor_shutdown(run()))


if __name__=='__main__':unittest.main()
