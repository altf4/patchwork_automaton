"""Identity-aware object attention with an exactly transferable residual output.

The unchanged identity model is the base path.  This branch joins its learned
visible identities to live object facts *before* object interaction.  It uses no
positions, hidden information, rule categories, or simulated future states.
Attention uses bounded groups of similarly sized examples. Padding is masked
out, and query tiling retains every key in each softmax; states never interact.
"""
import numpy as np
import tensorflow as tf
import keras

from .compact_identity_model import (CompactIdentityActorCritic, IdentityPolicy,
    IdentityValue, TensorStore, codec, json_normalized, manifest)


@keras.saving.register_keras_serializable(package='patchwork')
class IdentityAttentionResidual(keras.layers.Layer):
    # Execution limits, not model parameters. Bound each dense score tensor and
    # padded token workspace without changing minibatch membership or updates.
    _attention_group_size = 128
    _attention_query_tile = 128
    _attention_score_elements = 1024 * 1024
    _attention_token_elements = 256 * 1024

    def __init__(self, width=32, heads=2, seed=562611040, **kwargs):
        super().__init__(**kwargs)
        if width <= 0 or heads <= 0 or width % heads:
            raise ValueError('Attention width must be positive and divisible by heads')
        self.width=int(width);self.heads=int(heads);self.seed=int(seed)
        def dense(units, offset, **options):
            return keras.layers.Dense(units,
                kernel_initializer=keras.initializers.GlorotUniform(seed=self.seed+offset),
                bias_initializer='zeros', **options)
        self.token=dense(width, 1, activation='relu')
        self.self_q=dense(width, 2, use_bias=False)
        self.self_k=dense(width, 3, use_bias=False)
        self.self_v=dense(width, 4, use_bias=False)
        self.self_out=dense(width, 5, use_bias=False)
        self.norm=keras.layers.LayerNormalization(epsilon=1.e-5)
        self.query=dense(width, 6, activation='relu')
        self.cross_q=dense(width, 7, use_bias=False)
        self.cross_k=dense(width, 8, use_bias=False)
        self.cross_v=dense(width, 9, use_bias=False)
        self.hidden=dense(64, 10, activation='relu')
        self.output_layer=keras.layers.Dense(1, kernel_initializer='zeros', bias_initializer='zeros')

    def get_config(self):
        return dict(super().get_config(),width=self.width,heads=self.heads,seed=self.seed)

    def _one_attention(self, rows):
        q,k,v=rows
        def nonempty():
            def split(x):
                return tf.transpose(tf.reshape(x,(-1,self.heads,self.width//self.heads)),(1,0,2))
            scores=tf.matmul(split(q),split(k),transpose_b=True)
            scores*=tf.math.rsqrt(tf.cast(self.width//self.heads,q.dtype))
            result=tf.matmul(tf.nn.softmax(scores,axis=-1),split(v))
            return tf.reshape(tf.transpose(result,(1,0,2)),(-1,self.width))
        return tf.cond(tf.shape(k)[0]>0,nonempty,
            lambda:tf.zeros((tf.shape(q)[0],self.width),q.dtype))

    def attend(self,q,k,v,query_lengths,key_lengths):
        """Batched masked attention, returned in the original packed row order.

        Sort only this call's examples by key length, then process bounded
        groups. Query chunks share the group's keys; softmax is always over the
        complete board, never independently over key chunks. No object/action
        is truncated and no randomness or optimizer-batch assignment changes.

        Limits bound the dense score tensor and padded token workspaces per
        tile, except the unavoidable storage for one complete key set if a
        single board itself exceeds the token limit. The gradient tape still
        retains the tiles needed for backward execution. Empty keys produce a
        zero readout without applying softmax to an all-masked row.
        """
        query_lengths=tf.cast(query_lengths,tf.int32)
        key_lengths=tf.cast(key_lengths,tf.int32)
        query_offsets=tf.concat([tf.zeros((1,),tf.int32),tf.cumsum(query_lengths)],axis=0)
        key_offsets=tf.concat([tf.zeros((1,),tf.int32),tf.cumsum(key_lengths)],axis=0)
        active=tf.cast(tf.where((query_lengths>0)&(key_lengths>0))[:,0],tf.int32)
        order=tf.gather(active,tf.argsort(tf.gather(key_lengths,active),stable=True))
        count=tf.size(order)
        def split(x):
            shape=tf.shape(x)
            return tf.transpose(tf.reshape(x,(shape[0],shape[1],self.heads,self.width//self.heads)),(0,2,1,3))
        def compute():
            parts=tf.TensorArray(q.dtype,size=0,dynamic_size=True,infer_shape=False,
                element_shape=tf.TensorShape([None,self.width]))
            positions=tf.TensorArray(tf.int32,size=0,dynamic_size=True,infer_shape=False,
                element_shape=tf.TensorShape([None]))
            def group(i,part,parts,positions):
                end=tf.minimum(i+self._attention_group_size,count)
                # A large outlier cannot pad the entire minibatch. Reduce the
                # group before gathering either K or V, then recalculate its
                # actual maximum (the selected rows are sorted by key length).
                largest=tf.gather(key_lengths,order[end-1])
                max_group=tf.maximum(1,self._attention_token_elements//(2*largest*self.width))
                end=tf.minimum(end,i+max_group)
                examples=order[i:end]
                nk=tf.gather(key_lengths,examples)
                nq=tf.gather(query_lengths,examples)
                key_width=tf.reduce_max(nk)
                batch_size=tf.size(examples)
                key_columns=tf.range(key_width)[None,:]
                key_mask=key_columns<nk[:,None]
                key_rows=tf.gather(key_offsets,examples)[:,None]+key_columns
                # Safe gathers also handle padding beyond the last packed row.
                key_rows=tf.where(key_mask,key_rows,tf.zeros_like(key_rows))
                keys=split(tf.gather(k,key_rows))
                values=split(tf.gather(v,key_rows))
                query_width=tf.reduce_max(nq)
                tile=tf.maximum(1,tf.minimum(self._attention_query_tile,
                    tf.minimum(self._attention_score_elements//(batch_size*self.heads*key_width),
                        self._attention_token_elements//(batch_size*self.width))))
                def queries(start,part,parts,positions):
                    columns=tf.range(start,tf.minimum(start+tile,query_width))[None,:]
                    mask=columns<nq[:,None]
                    rows=tf.gather(query_offsets,examples)[:,None]+columns
                    queries=split(tf.gather(q,tf.where(mask,rows,tf.zeros_like(rows))))
                    scores=tf.matmul(queries,keys,transpose_b=True)
                    scores*=tf.math.rsqrt(tf.cast(self.width//self.heads,q.dtype))
                    scores=tf.where(key_mask[:,None,None,:],scores,tf.cast(-np.inf,q.dtype))
                    readout=tf.matmul(tf.nn.softmax(scores,axis=-1),values)
                    readout=tf.reshape(tf.transpose(readout,(0,2,1,3)),
                        (batch_size,-1,self.width))
                    parts=parts.write(part,tf.boolean_mask(readout,mask))
                    positions=positions.write(part,tf.boolean_mask(rows,mask))
                    return start+tile,part+1,parts,positions
                _,part,parts,positions=tf.while_loop(
                    lambda start,part,parts,positions:start<query_width,queries,
                    (tf.constant(0),part,parts,positions),parallel_iterations=1)
                return end,part,parts,positions
            _,_,parts,positions=tf.while_loop(lambda i,part,parts,positions:i<count,group,
                (tf.constant(0),tf.constant(0),parts,positions),parallel_iterations=1)
            return tf.scatter_nd(positions.concat()[:,None],parts.concat(),tf.shape(q))
        # Keep empty inputs connected to autodiff as zeros, including an entire
        # minibatch of empty boards. The populated branch also scatters zeros
        # for examples whose boards were empty.
        return tf.cond(count>0,compute,
            lambda:q*tf.cast(0,q.dtype)+(tf.reduce_sum(k)+tf.reduce_sum(v))*tf.cast(0,q.dtype))

    def encode(self,b,nodes,identity):
        x=self.token(tf.concat([tf.gather(nodes,b['identity_base_nodes']),identity],axis=-1))
        x*=tf.cast(b['identity_present'],x.dtype)[:,None]
        indices=tf.where(b['identity_board'])[:,0]
        board=tf.gather(x,indices)
        lengths=tf.math.unsorted_segment_sum(tf.cast(b['identity_board'],tf.int32),
            b['identity_owner'],b['n_examples'])
        mixed=self.attend(self.self_q(board),self.self_k(board),self.self_v(board),lengths,lengths)
        board=self.norm(board+self.self_out(mixed))
        # Exact source/target references now see the contextualized object token.
        # Non-board public role/context tokens keep their own live facts/identity.
        x=tf.tensor_scatter_nd_update(x,indices[:,None],board)
        return x,board,lengths

    def call(self,b,nodes,g,identity,*,actor,action_features=None):
        x,board,lengths=self.encode(b,nodes,identity)
        context=tf.gather(x,b['identity_context'])
        if actor:
            roles=tf.reshape(tf.gather(x,b['identity_roles']),(-1,3*self.width))
            features=tf.concat([tf.gather(g,b['action_owner']),
                tf.gather(context,b['action_owner']),roles,action_features],axis=-1)
            query_lengths=tf.math.unsorted_segment_sum(tf.ones_like(b['action_owner']),
                b['action_owner'],b['n_examples'])
        else:
            owners=tf.boolean_mask(b['identity_owner'],b['identity_board'])
            pooled=tf.math.unsorted_segment_sum(board,owners,b['n_examples'])
            features=tf.concat([g,context,pooled/tf.maximum(tf.cast(lengths,tf.float32)[:,None],1.)],axis=-1)
            query_lengths=tf.ones((b['n_examples'],),tf.int32)
        query=self.query(features)
        readout=self.attend(self.cross_q(query),self.cross_k(board),self.cross_v(board),query_lengths,lengths)
        return self.output_layer(self.hidden(tf.concat([features,query,readout],axis=-1)))


def _identity(side,b):
    # Reuse the learned table and its inherited Adam state, rather than relearn
    # the card vocabulary in a second randomly initialized table.
    ids=b['identity_ids']
    return side.residual.identity(ids)*tf.cast(ids!=0,tf.float32)[:,None]


@keras.saving.register_keras_serializable(package='patchwork')
class AttentionPolicy(IdentityPolicy):
    def __init__(self,width=32,identity_width=16,use_identity=True,use_rules=False,
                 attention_width=32,attention_heads=2,attention_seed=562611040,**kwargs):
        if not use_identity or use_rules:raise ValueError('Attention requires identity-only inputs')
        super().__init__(width,identity_width,use_identity,use_rules,**kwargs)
        self.attention_width=attention_width;self.attention_heads=attention_heads;self.attention_seed=attention_seed
        self.attention=IdentityAttentionResidual(attention_width,attention_heads,attention_seed)

    def call(self,b):
        nodes,g=self.encode_state(b)
        roles=tf.gather(nodes,b['roles']);global_actions=tf.gather(g,b['action_owner'])
        local=tf.gather(self.bag(self.local_embedding,b,'local',b['local_count']),b['local_map'])
        refs=b['refs']
        parts=[local,global_actions,tf.reshape(roles,(-1,3*self.width)),
            tf.reshape(roles*global_actions[:,None,:],(-1,3*self.width)),
            tf.math.unsorted_segment_sum(tf.gather(nodes,refs[:,1])*b['ref_values'][:,None],refs[:,0],b['n_actions'])]
        old=tf.squeeze(self.score(self.hidden(tf.concat(parts,axis=-1))),axis=-1)
        old=old+tf.squeeze(self.residual(b,nodes,g,actor=True,action_features=local),axis=-1)
        return old+tf.squeeze(self.attention(b,nodes,g,_identity(self,b),actor=True,action_features=local),axis=-1)

    def get_config(self):
        return dict(super().get_config(),attention_width=self.attention_width,
            attention_heads=self.attention_heads,attention_seed=self.attention_seed)


@keras.saving.register_keras_serializable(package='patchwork')
class AttentionValue(IdentityValue):
    def __init__(self,width=32,identity_width=16,use_identity=True,use_rules=False,
                 attention_width=32,attention_heads=2,attention_seed=562611040,**kwargs):
        if not use_identity or use_rules:raise ValueError('Attention requires identity-only inputs')
        super().__init__(width,identity_width,use_identity,use_rules,**kwargs)
        self.attention_width=attention_width;self.attention_heads=attention_heads;self.attention_seed=attention_seed
        self.attention=IdentityAttentionResidual(attention_width,attention_heads,attention_seed)

    def call(self,b):
        nodes,g=self.encode_state(b)
        old=self.value_head(g)+self.residual(b,nodes,g,actor=False)
        return old+self.attention(b,nodes,g,_identity(self,b),actor=False)

    def get_config(self):
        return dict(super().get_config(),attention_width=self.attention_width,
            attention_heads=self.attention_heads,attention_seed=self.attention_seed)


@keras.saving.register_keras_serializable(package='patchwork')
class CompactAttentionActorCritic(CompactIdentityActorCritic):
    architecture='compact-attention-standard-v1'

    def __init__(self,card_count=1,feature_spec=None,actor_width=32,critic_width=32,
                 identity_width=16,use_identity=True,use_rules=False,identity_manifest=None,
                 attention_width=32,attention_heads=2,attention_seed=562611040,**kwargs):
        keras.Model.__init__(self,**kwargs)
        if dict(feature_spec or codec.SPEC)!=dict(codec.SPEC):raise ValueError('Base feature vocabulary mismatch')
        current=manifest()
        if identity_manifest is not None and json_normalized(identity_manifest)!=json_normalized(current):
            raise ValueError('Identity/rule vocabulary mismatch')
        if not use_identity or use_rules:raise ValueError('Attention requires identity-only inputs')
        self.card_count=card_count;self.feature_spec=dict(codec.SPEC)
        self.actor_width=actor_width;self.critic_width=critic_width;self.identity_width=identity_width
        self.use_identity=use_identity;self.use_rules=use_rules;self.identity_manifest=current
        self.attention_width=attention_width;self.attention_heads=attention_heads;self.attention_seed=attention_seed
        args=dict(identity_width=identity_width,use_identity=use_identity,use_rules=use_rules,
            attention_width=attention_width,attention_heads=attention_heads)
        self.actor=AttentionPolicy(actor_width,attention_seed=attention_seed,**args)
        self.critic=AttentionValue(critic_width,attention_seed=attention_seed+100,**args)

    def get_config(self):
        return dict(super().get_config(),attention_width=self.attention_width,
            attention_heads=self.attention_heads,attention_seed=self.attention_seed)


def inherited_variable_pairs(source,target,branch='actor'):
    """Ordered old/new trainable variables for exact model and Adam transfer."""
    if type(source) is not CompactIdentityActorCritic or type(target) is not CompactAttentionActorCritic:
        raise ValueError('Transfer requires identity source and attention target')
    if branch not in ('actor','critic'):raise ValueError('Unknown actor/critic branch')
    old,new=getattr(source,branch),getattr(target,branch)
    names=['node_embedding','context_embedding','relation_embedding','node_projection',
        'message_projection','global_projection','residual']
    names+=['local_embedding','hidden','score'] if branch=='actor' else ['value_head']
    mapping={}
    for name in names:
        av,bv=getattr(old,name).trainable_variables,getattr(new,name).trainable_variables
        if len(av)!=len(bv):raise ValueError('Inherited variable count mismatch')
        for a,b in zip(av,bv):
            if a.shape!=b.shape or a.dtype!=b.dtype:raise ValueError('Inherited variable schema mismatch')
            mapping[id(a)]=b
    if len(mapping)!=len(old.trainable_variables):raise ValueError('Unmapped inherited variable')
    return [(a,mapping[id(a)]) for a in old.trainable_variables]


def novel_variables(target,branch='actor'):
    if type(target) is not CompactAttentionActorCritic or branch not in ('actor','critic'):
        raise ValueError('Expected attention actor/critic')
    return list(getattr(target,branch).attention.trainable_variables)


def transfer_identity(source,*,attention_width=32,attention_heads=2,attention_seed=562611040):
    """Preserve every old weight and add deterministic zero-output attention.

    This constructs a new model, not an in-place mutation or production resume.
    Optimizers/RNG must be transferred separately using the explicit mapping.
    """
    if type(source) is not CompactIdentityActorCritic or not source.use_identity or source.use_rules:
        raise ValueError('Transfer requires an unchanged identity-only compact model')
    if not source.built:raise ValueError('Source model must already be built')
    if len(source.weights)!=len(source.trainable_variables):
        raise ValueError('Transfer requires the original fully trainable identity model')
    if any(not np.isfinite(v.numpy()).all() for v in source.weights):
        raise ValueError('Nonfinite source model arrays')
    model=CompactAttentionActorCritic(source.card_count,source.feature_spec,source.actor_width,source.critic_width,
        identity_width=source.identity_width,identity_manifest=source.identity_manifest,
        attention_width=attention_width,attention_heads=attention_heads,attention_seed=attention_seed)
    model(model.example_inputs())
    for branch in ('actor','critic'):
        for old,new in inherited_variable_pairs(source,model,branch):new.assign(old)
    return model


def assert_identity_transfer(source,target):
    """Audit transfer's structural all-input guarantee plus deterministic probes."""
    evidence={}
    if any(not np.isfinite(v.numpy()).all() for model in (source,target) for v in model.weights):
        raise ValueError('Nonfinite transfer model arrays')
    template=transfer_identity(source,attention_width=target.attention_width,
        attention_heads=target.attention_heads,attention_seed=target.attention_seed)
    for branch in ('actor','critic'):
        pairs=inherited_variable_pairs(source,target,branch)
        for old,new in pairs:np.testing.assert_array_equal(old.numpy(),new.numpy())
        head=getattr(target,branch).attention.output_layer
        for var in head.trainable_variables:np.testing.assert_array_equal(var.numpy(),np.zeros(var.shape,var.dtype))
        fresh=novel_variables(template,branch);actual=novel_variables(target,branch)
        for a,b in zip(fresh,actual):np.testing.assert_array_equal(a.numpy(),b.numpy())
        evidence[branch]=dict(inherited_variables=len(pairs),new_variables=len(actual),
            inherited_equal=True,output_head_zero=True,new_initialization_deterministic=True)
    b={k:tf.convert_to_tensor(v) for k,v in target.example_inputs().items()}
    for key in ('logits','value'):np.testing.assert_array_equal(source(b)[key].numpy(),target(b)[key].numpy())
    # Also exercise known, distinct visible identities, exact source/target
    # references, and a public context token instead of only the zero-ID schema.
    rich=dict(b,identity_ids=tf.constant([0,1,2],tf.int32),
        identity_roles=tf.constant([[1,2,0]],tf.int32),identity_context=tf.constant([2],tf.int32))
    for key in ('logits','value'):np.testing.assert_array_equal(source(rich)[key].numpy(),target(rich)[key].numpy())
    evidence.update(exact_output_probe=True,exact_output_probes=2,
        all_input_guarantee='unchanged base path plus identically zero finite residual')
    return evidence
