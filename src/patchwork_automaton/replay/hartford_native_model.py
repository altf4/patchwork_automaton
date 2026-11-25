"""The Hartford identity network with expanded, versioned input vocabularies.

All message passing, pooling, action scoring, nonlinearities and hidden widths
are inherited unchanged. Only input embedding cardinalities are different.
"""
import keras
import numpy as np
import tensorflow as tf

from ..neural.compact_identity_model import (IdentityPolicy, IdentityValue, IdentityResidual,
                                            TensorStore, example_store as identity_example_store)
from ..neural.compact_standard_model import CompactActorCritic
from ..neural.identity_features import CARDS, descriptor_matrix
from . import hartford_native_features as codec


def example_store():
    """Match native packed keys when tracing independent inference replicas.

    These arrays remain provenance: TensorStore excludes them from model inputs.
    TensorFlow still requires the raw packed dictionary to match its signature.
    """
    result=identity_example_store()
    for name in ('source_ability_group','source_ability_unique'):
        result[name]=np.zeros(len(result['roles']),np.int64)
    return result


class NativeResidual(IdentityResidual):
    def __init__(self, cards, width, **kwargs):
        keras.layers.Layer.__init__(self, **kwargs)
        self.width=width; self.use_identity=True; self.use_rules=False
        self.identity=keras.layers.Embedding(len(cards)+1,width,
            embeddings_initializer=keras.initializers.RandomNormal(stddev=.02))
        original=descriptor_matrix()
        self.rules=tf.constant(np.pad(original, ((0,len(cards)-len(CARDS)),(0,0))))
        self.node=keras.layers.Dense(width,activation='relu')
        self.hidden=keras.layers.Dense(64,activation='relu')
        self.output_layer=keras.layers.Dense(1,kernel_initializer='zeros',bias_initializer='zeros')


def _base_layers(model,width):
    model.width=width
    model.node_embedding=keras.layers.Embedding(codec.ROLE,width)
    model.context_embedding=keras.layers.Embedding(codec.SPEC['context'],width)
    model.relation_embedding=keras.layers.Embedding(4,width)
    model.node_projection=keras.layers.Dense(width,activation='relu')
    model.message_projection=keras.layers.Dense(width,activation='relu')
    model.global_projection=keras.layers.Dense(width,activation='relu')


class NativePolicy(IdentityPolicy):
    def __init__(self,cards,width,identity_width):
        keras.Model.__init__(self)
        _base_layers(self,width)
        self.reference_readout=True
        self.identity_width=identity_width;self.use_identity=True;self.use_rules=False
        self.local_embedding=keras.layers.Embedding(codec.LOCAL,width)
        self.hidden=keras.layers.Dense(64,activation='relu')
        self.score=keras.layers.Dense(1,kernel_initializer=keras.initializers.RandomNormal(stddev=.01))
        self.residual=NativeResidual(cards,identity_width)


class NativeValue(IdentityValue):
    def __init__(self,cards,width,identity_width):
        keras.Model.__init__(self)
        _base_layers(self,width)
        self.identity_width=identity_width;self.use_identity=True;self.use_rules=False
        self.value_head=keras.Sequential([keras.layers.Dense(64,activation='gelu'),keras.layers.Dense(1)])
        self.residual=NativeResidual(cards,identity_width)


@keras.saving.register_keras_serializable(package='patchwork')
class HartfordNativeActorCritic(CompactActorCritic):
    input_format=codec.VERSION

    def __init__(self,cards,card_count=1,feature_spec=None,actor_width=32,critic_width=32,
                 identity_width=16,feature_version=codec.VERSION,**kwargs):
        keras.Model.__init__(self,**kwargs)
        if feature_version != codec.VERSION:
            raise ValueError('Native Hartford model feature contract differs; rebuild the cache and retrain')
        if (actor_width,critic_width,identity_width)!=(32,32,16):
            raise ValueError('This experiment preserves the Hartford hidden widths')
        if feature_spec is not None and dict(feature_spec)!=codec.SPEC:
            raise ValueError('Native Hartford feature vocabulary differs')
        if tuple(cards[:len(CARDS)])!=tuple(CARDS):
            raise ValueError('Hartford base identity indices changed')
        self.native_cards=list(cards)
        self.card_count=card_count;self.feature_spec=dict(codec.SPEC)
        self.actor_width=actor_width;self.critic_width=critic_width;self.identity_width=identity_width
        self.actor=NativePolicy(cards,actor_width,identity_width)
        self.critic=NativeValue(cards,critic_width,identity_width)

    @staticmethod
    def example_inputs():
        return {key:value.numpy() for key,value in TensorStore(example_store()).batch(tf.constant([0],tf.int32)).items()}

    def get_config(self):
        return dict(super().get_config(),cards=self.native_cards,identity_width=self.identity_width,
                    feature_version=codec.VERSION)

    @classmethod
    def from_config(cls, config):
        # A legacy .keras file otherwise acquires the current class's version
        # while retaining weights trained on the response-type shortcut.
        if config.get('feature_version') != codec.VERSION:
            raise ValueError('Legacy Arena model requires its frozen source; rebuild the v4 cache and retrain')
        return super().from_config(config)
