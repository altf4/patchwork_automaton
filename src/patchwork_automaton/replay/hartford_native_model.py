"""Hartford actor/critic and the opt-in starting-deck summary input."""
import keras
import numpy as np
import tensorflow as tf

from ..neural.compact_identity_model import (IdentityPolicy, IdentityValue, IdentityResidual,
                                            TensorStore as IdentityStore, example_store as identity_example_store)
from ..neural.compact_standard_model import CompactActorCritic
from ..neural.identity_features import CARDS, descriptor_matrix
from . import hartford_native_features as codec, decklist_features as decklists


class TensorStore(IdentityStore):
    @classmethod
    def batch_data(cls, data, ids, *, deduplicate=True):
        batch = super().batch_data(data, ids, deduplicate=deduplicate)
        if 'deck_schema_version' in data:
            tf.debugging.assert_equal(data['deck_schema_version'], [decklists.SCHEMA],
                                      message='Unsupported packed decklist schema')
            # Side numbers are local to this minibatch, including repeated or
            # reordered examples. Both decks of each decision are contiguous.
            sides = tf.reshape(2 * ids[:, None] + tf.range(2), [-1])
            positions, owner, _ = cls.ranges(data['deck_splits'], sides)
            batch.update(deck_status=tf.gather(data['deck_status'], ids),
                         deck_card_ids=tf.gather(data['deck_card_ids'], positions),
                         deck_copy_counts=tf.gather(data['deck_copy_counts'], positions),
                         deck_side=owner)
        return batch


def example_store(*, decklist=False):
    """Match native packed keys when tracing independent inference replicas.

    These arrays remain provenance: TensorStore excludes them from model inputs.
    TensorFlow still requires the raw packed dictionary to match its signature.
    """
    result=identity_example_store()
    for name in ('source_ability_group','source_ability_unique'):
        result[name]=np.zeros(len(result['roles']),np.int64)
    if decklist:
        result.update(deck_status=np.zeros((1, 2), np.int32), deck_splits=np.zeros(3, np.int32),
                      deck_card_ids=np.zeros(0, np.int32), deck_copy_counts=np.zeros(0, np.int32),
                      deck_schema_version=np.asarray([decklists.SCHEMA], np.int32))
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


class _DeckState:
    def encode_state(self, batch):
        nodes, state = super().encode_state(batch)
        if self.deck_projection is not None:
            # Share the existing card table in this actor or critic. A weighted
            # sum retains copy counts. Hidden sides contribute exactly zero.
            weights = tf.cast(batch['deck_copy_counts'], tf.float32)[:, None] / 8.
            cards = self.residual.identity(batch['deck_card_ids']) * weights
            pooled = tf.math.unsorted_segment_sum(cards, batch['deck_side'], batch['n_examples'] * 2)
            status = tf.one_hot(batch['deck_status'] - 1, depth=2)
            summaries = tf.concat([tf.reshape(pooled, [-1, 2, self.identity_width]), status], axis=-1)
            state = state + self.deck_projection(tf.reshape(summaries, [-1, 2 * (self.identity_width + 2)]))
        return nodes, state


class NativePolicy(_DeckState, IdentityPolicy):
    def __init__(self,cards,width,identity_width,*,decklist=False):
        keras.Model.__init__(self)
        _base_layers(self,width)
        self.reference_readout=True
        self.identity_width=identity_width;self.use_identity=True;self.use_rules=False
        self.local_embedding=keras.layers.Embedding(codec.LOCAL,width)
        self.hidden=keras.layers.Dense(64,activation='relu')
        self.score=keras.layers.Dense(1,kernel_initializer=keras.initializers.RandomNormal(stddev=.01))
        self.residual=NativeResidual(cards,identity_width)
        self.deck_projection = (keras.layers.Dense(width, use_bias=False, kernel_initializer='zeros')
                                if decklist else None)


class NativeValue(_DeckState, IdentityValue):
    def __init__(self,cards,width,identity_width,*,decklist=False):
        keras.Model.__init__(self)
        _base_layers(self,width)
        self.identity_width=identity_width;self.use_identity=True;self.use_rules=False
        self.value_head=keras.Sequential([keras.layers.Dense(64,activation='gelu'),keras.layers.Dense(1)])
        self.residual=NativeResidual(cards,identity_width)
        self.deck_projection = (keras.layers.Dense(width, use_bias=False, kernel_initializer='zeros')
                                if decklist else None)


@keras.saving.register_keras_serializable(package='patchwork')
class HartfordNativeActorCritic(CompactActorCritic):
    input_format=codec.VERSION

    def __init__(self,cards,card_count=1,feature_spec=None,actor_width=32,critic_width=32,
                 identity_width=16,feature_version=codec.VERSION,visibility_mode=None,**kwargs):
        keras.Model.__init__(self,**kwargs)
        if feature_version not in (codec.VERSION, codec.DECKLIST_VERSION):
            raise ValueError('Native Hartford model feature contract differs; rebuild the cache and retrain')
        if (actor_width,critic_width,identity_width)!=(32,32,16):
            raise ValueError('This experiment preserves the Hartford hidden widths')
        if feature_spec is not None and dict(feature_spec)!=codec.SPEC:
            raise ValueError('Native Hartford feature vocabulary differs')
        if tuple(cards[:len(CARDS)])!=tuple(CARDS):
            raise ValueError('Hartford base identity indices changed')
        if (visibility_mode is None) != (feature_version == codec.VERSION):
            raise ValueError('Hartford decklist schema and visibility mode must agree')
        self.visibility_mode = None if visibility_mode is None else decklists.check_mode(visibility_mode)
        self.input_format = feature_version
        self.native_cards=list(cards)
        self.card_count=card_count;self.feature_spec=dict(codec.SPEC)
        self.actor_width=actor_width;self.critic_width=critic_width;self.identity_width=identity_width
        self.actor=NativePolicy(cards,actor_width,identity_width,decklist=visibility_mode is not None)
        self.critic=NativeValue(cards,critic_width,identity_width,decklist=visibility_mode is not None)

    def packed_example_store(self):
        return example_store(decklist=self.visibility_mode is not None)

    def example_inputs(self):
        store = TensorStore(self.packed_example_store())
        return {key:value.numpy() for key,value in store.batch(tf.constant([0],tf.int32)).items()}

    def get_config(self):
        return dict(super().get_config(),cards=self.native_cards,identity_width=self.identity_width,
                    feature_version=self.input_format,
                    **({'visibility_mode': self.visibility_mode} if self.visibility_mode else {}))

    @classmethod
    def from_config(cls, config):
        # A legacy .keras file otherwise acquires the current class's version
        # while retaining weights trained on the response-type shortcut.
        if config.get('feature_version') not in (codec.VERSION, codec.DECKLIST_VERSION):
            raise ValueError('Legacy Arena model requires its frozen source; rebuild the v4 cache and retrain')
        return super().from_config(config)


def transfer_decklist(parent, visibility_mode):
    """Start each visibility arm with identical parent weights and zero new weights."""
    if not isinstance(parent, HartfordNativeActorCritic) or parent.input_format != codec.VERSION:
        raise ValueError('Decklist transfer requires a native v6 Hartford parent')
    model = HartfordNativeActorCritic(parent.native_cards, card_count=parent.card_count,
                                      actor_width=parent.actor_width, critic_width=parent.critic_width,
                                      identity_width=parent.identity_width, feature_version=codec.DECKLIST_VERSION,
                                      visibility_mode=visibility_mode)
    model(model.example_inputs())
    shared = ('node_embedding', 'context_embedding', 'relation_embedding', 'node_projection',
              'message_projection', 'global_projection', 'residual')
    for old, new, heads in ((parent.actor, model.actor, ('local_embedding', 'hidden', 'score')),
                            (parent.critic, model.critic, ('value_head',))):
        for name in (*shared, *heads):
            getattr(new, name).set_weights(getattr(old, name).get_weights())
    _verify_transfer(parent, model)
    return model


def _verify_transfer(parent, model):
    """Verify a non-forced decision with nonempty disclosed lists before any update."""
    from .arena_hartford_native import Projector
    response_type = 'ClientMessageType_SubmitAttackersReq'
    response = dict(index=0, seat=1, response_type=response_type, response=dict(type=response_type))
    prompt = dict(declareAttackersReq=dict(qualifiedAttackers=[
        dict(attackerInstanceId=10, legalDamageRecipients=[dict(playerSystemSeatId=2)])]))
    decision = Projector({}).convert(response, {}, prompt).decisions[0]
    old = decision.encode(codec.NativeEncoder(parent.native_cards))
    mode = model.visibility_mode
    statuses = decklists.ARM_STATUS[mode]
    view = dict(version=decklists.SCHEMA, mode=mode)
    for side, status, card in zip(('own', 'opponent'), statuses, ('Island', 'Forest'), strict=True):
        view[side] = dict(status=status, cards=[] if status == 'hidden' else [[card, 60 if status == 'complete' else 2]])
    decision.raw = dict(decision.raw, decklist_visibility=view)
    new = decision.encode(codec.NativeEncoder(model.native_cards, visibility_mode=mode))
    def output(network, record):
        batch = TensorStore(codec.pack([record])).batch(tf.constant([0], tf.int32))
        return network(batch, training=False)
    original, expanded = output(parent, old), output(model, new)
    if len(old.roles) < 2:
        raise ValueError('Transfer check requires competing legal actions')
    np.testing.assert_array_equal(tf.nn.softmax(original['logits']), tf.nn.softmax(expanded['logits']))
    np.testing.assert_array_equal(original['value'], expanded['value'])
