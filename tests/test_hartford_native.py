from copy import deepcopy
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from patchwork_automaton.hartford.hartford_native_features import NativeEncoder,catalog


def assert_same_features(left, right):
    # Action/kind/deck are supervised bookkeeping, never actor inputs.
    assert vars(left).keys() == vars(right).keys()
    for name in vars(left).keys() - {'action', 'kind', 'deck'}:
        a, b = getattr(left, name), getattr(right, name)
        if isinstance(a, tuple):
            assert len(a) == len(b)
            for x, y in zip(a, b, strict=True):
                np.testing.assert_array_equal(x, y, err_msg=name)
        else:
            np.testing.assert_array_equal(a, b, err_msg=name)


@pytest.mark.parametrize('decision', ['attackers', 'blockers'])
def test_live_combat_inputs_ignore_selection_hints(decision):
    from patchwork_automaton.core import Handle
    from patchwork_automaton.neural.rustmage_observation import learning_observation
    from patchwork_automaton.neural.standard_inference import StandardInferencePolicy
    from patchwork_automaton.hartford.hartford_native_features import VERSION

    fixture = json.loads((Path(__file__).parent / 'fixtures/hartford-native-combat.json').read_text())
    raw = next(r for r in fixture['positions'] if r['decision'] == decision)
    original = deepcopy(raw)
    match = SimpleNamespace(session='parity', handle=Handle('rustmage', 'game', 'parity'),
                            _raw=lambda _: raw)
    obs = learning_observation(match, raw['actor'])
    encoder = NativeEncoder(catalog([]))
    choices = encoder.expand_options(obs.decision)
    actions = [a for _, a in choices]
    live = encoder.encode(obs, choices=choices).arrays['_compact']
    for hints in ({}, dict(minimum=0, maximum=len(actions)-1, selected_count=0),
                  dict(minimum=0, maximum=999, selected_count=4, group_index=3)):
        enriched = encoder.encode(obs, choices=choices, context_extra=hints).arrays['_compact']
        assert_same_features(live, enriched)
        enriched_raw = dict(raw, _native_context=hints)
        enriched = encoder.encode(obs._replace(native=enriched_raw), choices=choices).arrays['_compact']
        assert_same_features(live, enriched)

    class CaptureBatcher:
        def predict(self, batch, **kwargs):
            self.record = batch['_compact']
            return dict(logits=np.zeros((1, len(actions)), np.float32),
                        memory_out=np.zeros((1, 0), np.float32))

    model = SimpleNamespace(input_format=VERSION, native_cards=encoder.cards,
                            feature_spec=encoder.feature_spec, memory_size=0)
    batcher = CaptureBatcher()
    policy = StandardInferencePolicy(model, batcher=batcher, greedy=True)
    assert policy.act(obs).response == choices[0][0]
    assert_same_features(live, batcher.record)
    assert raw == original


def test_target_selection_uses_the_shared_context_contract():
    from patchwork_automaton.hartford.hartford_native_context import canonical_context
    hints = dict(minimum=0, maximum=20, selected_count=3, group_index=2)
    assert canonical_context('targets', hints) == {}
    # Large numeric domains need their causal range/prefix on both paths.
    numeric = dict(hints, number_digit=True, prefix=2, remaining_digits=3)
    assert canonical_context('targets', numeric) == numeric
    assert canonical_context('x', numeric) == numeric


@pytest.mark.parametrize('representation', ['arena-hartford-sparse-v1', 'arena-hartford-sparse-v2',
                                           'arena-hartford-sparse-v3'])
def test_legacy_arena_checkpoint_is_rejected_before_loading_weights(tmp_path, representation):
    pytest.importorskip('tensorflow')
    from patchwork_automaton.neural.standard_policy import StandardPolicy
    path = tmp_path / 'old.keras'
    path.with_suffix('.manifest.json').write_text(json.dumps(dict(representation=representation)))
    with pytest.raises(ValueError, match='v4 action-semantics features'):
        StandardPolicy.load(path)


def test_feature_fingerprint_covers_semantic_column_order(monkeypatch):
    from patchwork_automaton.hartford import native_action_features
    encoder = NativeEncoder(catalog([]))
    frozen = encoder.manifest()
    keys = native_action_features.KEYS
    assert keys and frozen['action_semantics']['keys'] == keys
    monkeypatch.setattr(native_action_features, 'KEYS', keys[::-1])
    assert encoder.manifest()['feature_spec'] == frozen['feature_spec']
    assert encoder.manifest()['fingerprint'] != frozen['fingerprint']


def test_expanded_model_preserves_hartford_computation(tmp_path):
    pytest.importorskip('tensorflow')
    from patchwork_automaton.neural.compact_identity_model import CompactIdentityActorCritic
    from patchwork_automaton.hartford.hartford_native_model import HartfordNativeActorCritic
    from patchwork_automaton.neural.standard_policy import StandardPolicy
    old=CompactIdentityActorCritic();old(old.example_inputs())
    new=HartfordNativeActorCritic(catalog(['A future unimplemented card']));new(new.example_inputs())
    legacy_config = new.get_config()
    legacy_config.pop('feature_version')
    with pytest.raises(ValueError, match='Legacy Arena model'):
        HartfordNativeActorCritic.from_config(legacy_config)
    common=('node_embedding','context_embedding','relation_embedding','node_projection','message_projection','global_projection')
    for a,b,is_actor in ((old.actor,new.actor,True),(old.critic,new.critic,False)):
        names=common+(('local_embedding','hidden','score') if is_actor else ('value_head',))
        for name in names:
            source=getattr(a,name).get_weights();destination=getattr(b,name).get_weights()
            for i,(x,y) in enumerate(zip(source,destination,strict=True)):
                if x.shape!=y.shape:
                    y[:]=0;y[:len(x)]=x;source[i]=y
            getattr(b,name).set_weights(source)
        for name in ('identity','node','hidden','output_layer'):
            x=getattr(a.residual,name).get_weights();y=getattr(b.residual,name).get_weights()
            if x[0].shape!=y[0].shape:y[0][:len(x[0])]=x[0];x=y
            getattr(b.residual,name).set_weights(x)
    before=old(old.example_inputs());after=new(old.example_inputs())
    for key in ('logits','value'):np.testing.assert_allclose(before[key],after[key],rtol=1e-6,atol=1e-7)
    StandardPolicy(new,NativeEncoder(new.native_cards)).save(tmp_path/'policy.keras')
    restored=StandardPolicy.load(tmp_path/'policy.keras')
    for a,b in zip(new.get_weights(),restored.model.get_weights(),strict=True):np.testing.assert_array_equal(a,b)


def test_native_provenance_payload_through_independent_compiled_replica(monkeypatch):
    """V4 meanings and provenance cross the independent compiled worker intact."""
    pytest.importorskip('tensorflow')
    import asyncio
    import multiprocessing as mp
    from dataclasses import replace
    import tensorflow as tf
    from examples.experiment_hartford_identity import with_executor_shutdown
    from patchwork_automaton.neural.inference_processes import InferenceProcessGroup
    from patchwork_automaton.rl.rustmage_processes import _RemoteInference
    from patchwork_automaton.hartford.hartford_native_features import pack
    from patchwork_automaton.hartford.hartford_native_model import HartfordNativeActorCritic,TensorStore
    from test_native_action_semantics import board, encode

    async def run():
        encoder = NativeEncoder(catalog(['Ghost Vacuum']))
        actions = [dict(kind='AnnounceActivate', card=20, ability=0, counter_payment={}), dict(kind='Pass')]
        record = encode(encoder, board('Ghost Vacuum'), actions)
        model=HartfordNativeActorCritic(encoder.cards);model(model.example_inputs())
        changed=replace(record,ability_group_ids=np.array([987654,1],np.int64),
                        ability_unique_ids=np.array([999999,2],np.int64))
        examples=[record,changed]
        expected=[model(TensorStore(pack([item])).batch(tf.constant([0],tf.int32))) for item in examples]
        for key in ('logits','value'):
            np.testing.assert_array_equal(expected[0][key],expected[1][key])
        server,client=mp.get_context('spawn').Pipe()
        group=InferenceProcessGroup([server],replicas=1,timeout=30)
        try:
            await group.start(model)
            remote = _RemoteInference(client)
            for item,reference in zip(examples,expected,strict=True):
                payload=dict(_compact=item,candidate_mask=np.ones(len(item.roles),bool),
                    memory_in=np.zeros(0,np.float32),advance_memory=np.ones(1,np.float32))
                prediction=await asyncio.to_thread(remote.predict,payload,
                    version=0,identity=('native-provenance',),unbatched=True)
                for key in ('logits','value'):
                    np.testing.assert_allclose(prediction[key],reference[key],rtol=1e-5,atol=1e-6)
            assert (await group.refresh_stats())['requests']==len(examples)
        finally:
            await group.close();client.close()
    monkeypatch.setenv('PATCHWORK_ARENA_POLL_INFERENCE','1')
    asyncio.run(with_executor_shutdown(run()))
