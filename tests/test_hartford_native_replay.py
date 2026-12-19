from copy import deepcopy
import gzip
import hashlib
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from patchwork_automaton.replay.arena_hartford_native import Projector
from patchwork_automaton.replay.hartford_native_features import NativeEncoder,catalog


def row(kind,body):
    return dict(index=0,seat=1,response_type='ClientMessageType_'+kind,
                response=dict(type='ClientMessageType_'+kind,**body))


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
def test_combat_selection_and_submit_have_the_same_inputs(decision):
    """A client reply type must not reveal whether the human selected or stopped."""
    if decision == 'attackers':
        prompt = dict(declareAttackersReq=dict(qualifiedAttackers=[
            dict(attackerInstanceId=i, legalDamageRecipients=[dict(playerSystemSeatId=2)])
            for i in (10, 11)]))
        select = row('DeclareAttackersResp', dict(declareAttackersResp=dict(selectedAttackers=[
            dict(attackerInstanceId=10, selectedDamageRecipient=dict(playerSystemSeatId=2))])))
        stop = row('SubmitAttackersReq', {})
    else:
        prompt = dict(declareBlockersReq=dict(blockers=[
            dict(blockerInstanceId=i, attackerInstanceIds=[20]) for i in (10, 11)]))
        select = row('DeclareBlockersResp', dict(declareBlockersResp=dict(selectedBlockers=[
            dict(blockerInstanceId=10, selectedAttackerInstanceIds=[20])])))
        stop = row('SubmitBlockersReq', {})
    encoder = NativeEncoder(catalog([]))
    selected = Projector({}).convert(select, {}, prompt).decisions[0]
    finished = Projector({}).convert(stop, {}, prompt).decisions[0]
    assert selected.actions == finished.actions
    assert selected.positives != finished.positives
    assert selected.context == finished.context
    assert_same_features(selected.encode(encoder), finished.encode(encoder))


@pytest.mark.parametrize('decision', ['attackers', 'blockers'])
def test_replay_and_live_combat_inputs_match_on_recorded_engine_positions(decision):
    from patchwork_automaton.backends.rustmage import OBSERVATION_SCHEMA
    from patchwork_automaton.core import Handle
    from patchwork_automaton.neural.rustmage_observation import learning_observation
    from patchwork_automaton.neural.standard_inference import StandardInferencePolicy
    from patchwork_automaton.replay.arena_hartford_native import Atomic
    from patchwork_automaton.replay.hartford_native_features import VERSION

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
    replay_raw = dict(raw, schema=OBSERVATION_SCHEMA)
    for hints in ({}, dict(minimum=0, maximum=len(actions)-1, selected_count=0),
                  dict(minimum=0, maximum=999, selected_count=4, group_index=3)):
        for label in (0, len(actions)-1):
            replay = Atomic(replay_raw, actions, (label,), context=hints).encode(encoder)
            assert_same_features(live, replay)
        # The inference caller cannot reintroduce the old shortcut either.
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
    from patchwork_automaton.replay.hartford_native_context import canonical_context
    prompt = dict(selectTargetsReq=dict(targets=[dict(targetIdx=1, minTargets=0, maxTargets=1,
        targets=[dict(targetInstanceId=i, legalAction='SelectAction_Select') for i in (10, 11)])]))
    response = row('SelectTargetsResp', dict(selectTargetsResp=dict(target=dict(targetIdx=1,
        targets=[dict(targetInstanceId=10, legalAction='SelectAction_Select')]))))
    atom = Projector({}).convert(response, {}, prompt).decisions[0]
    assert 'group_index' not in atom.context
    hints = dict(minimum=0, maximum=20, selected_count=3, group_index=2)
    assert canonical_context('targets', hints) == {}
    # Large numeric domains need their causal range/prefix on both paths.
    numeric = dict(hints, number_digit=True, prefix=2, remaining_digits=3)
    assert canonical_context('targets', numeric) == numeric
    assert canonical_context('x', numeric) == numeric


@pytest.mark.parametrize('representation', ['arena-hartford-sparse-v1', 'arena-hartford-sparse-v2',
                                           'arena-hartford-sparse-v3'])
def test_learner_rejects_the_old_projection_cache(tmp_path, representation):
    from patchwork_automaton.replay.train_hartford_native import checked_dataset
    path = tmp_path / 'dataset.json'
    path.write_text(json.dumps(dict(representation=representation, adapter='arena-hartford-projection-v1',
                                    encoder=NativeEncoder(catalog([])).manifest(), shards=[])))
    with pytest.raises(ValueError, match='rebuild the cache'):
        checked_dataset(path)


@pytest.mark.parametrize('representation', ['arena-hartford-sparse-v1', 'arena-hartford-sparse-v2',
                                           'arena-hartford-sparse-v3'])
def test_legacy_arena_checkpoint_is_rejected_before_loading_weights(tmp_path, representation):
    pytest.importorskip('tensorflow')
    from patchwork_automaton.neural.standard_policy import StandardPolicy
    path = tmp_path / 'old.keras'
    path.with_suffix('.manifest.json').write_text(json.dumps(dict(representation=representation)))
    with pytest.raises(ValueError, match='v4 action-semantics features'):
        StandardPolicy.load(path)


def test_learner_rejects_changed_semantic_vocabulary_even_with_same_dimensions(tmp_path, monkeypatch):
    from patchwork_automaton.replay import native_action_features
    from patchwork_automaton.replay.arena_hartford_native import VERSION as ADAPTER
    from patchwork_automaton.replay.hartford_native_features import VERSION
    from patchwork_automaton.replay.train_hartford_native import checked_dataset
    encoder = NativeEncoder(catalog([]))
    frozen = encoder.manifest()
    assert frozen['representation'] == 'arena-hartford-sparse-v4'
    keys = native_action_features.KEYS
    assert keys and frozen['action_semantics']['keys'] == keys
    path = tmp_path / 'dataset.json'
    path.write_text(json.dumps(dict(representation=VERSION, adapter=ADAPTER, encoder=frozen, shards=[])))
    # Reordering equal-sized categories changes meaning without changing any
    # tensor shape. The frozen fingerprint must catch it before reading shards.
    monkeypatch.setattr(native_action_features, 'KEYS', keys[::-1])
    assert encoder.manifest()['feature_spec'] == frozen['feature_spec']
    assert encoder.manifest()['fingerprint'] != frozen['fingerprint']
    with pytest.raises(ValueError, match='rebuild the cache'):
        checked_dataset(path)


def test_labels_do_not_change_state_or_candidate_features():
    encoder=NativeEncoder(catalog(['A future unimplemented card']))
    observation=dict(stateComplete=True,gameObjects=[dict(instanceId=20,grpId=123,controllerSeatId=1,zoneId=1)],
                     zones=[dict(zoneId=1,type='ZoneType_Hand',ownerSeatId=1,objectCount=1)],
                     turnInfo=dict(turnNumber=57,activePlayer=2,phase='Phase_Main2'))
    offers=[dict(actionType='ActionType_Cast',instanceId=20),dict(actionType='ActionType_Pass')]
    prompt=dict(actionsAvailableReq=dict(actions=offers))
    records=[]
    for chosen in offers:
        projection=Projector({123:'A future unimplemented card'}).convert(
            row('PerformActionResp',dict(performActionResp=dict(actions=[chosen]))),observation,prompt)
        assert projection.status=='projected'
        records.append(projection.decisions[0].encode(encoder))
    assert records[0].action!=records[1].action
    for name in ('nodes','local','context'):
        for left,right in zip(getattr(records[0],name),getattr(records[1],name),strict=True):np.testing.assert_array_equal(left,right)
    np.testing.assert_array_equal(records[0].identity_ids,records[1].identity_ids)


def test_target_after_256_is_retained_and_encoded():
    targets=[dict(targetInstanceId=i,legalAction='SelectAction_Select') for i in range(10,310)]
    prompt=dict(selectTargetsReq=dict(targets=[dict(targetIdx=1,targets=targets,minTargets=1,maxTargets=1)]))
    response=row('SelectTargetsResp',dict(selectTargetsResp=dict(target=dict(targetIdx=1,targets=[targets[-1]]))))
    projection=Projector({}).convert(response,{},prompt)
    atom=projection.decisions[0]
    assert len(atom.actions)==300 and atom.positives==(299,)
    assert len(atom.encode(NativeEncoder(catalog([]))).roles)==300


def test_unordered_selection_uses_correct_set_and_previous_prefix_only():
    prompt=dict(selectNReq=dict(ids=[10,11,12],idType='IdType_InstanceId',minSel=2,maxSel=2))
    projection=Projector({}).convert(row('SelectNResp',dict(selectNResp=dict(ids=[12,10]))),{},prompt)
    assert projection.status=='projected'
    first,second=projection.decisions
    assert first.positives==(0,2)
    assert len(first.actions)==3 and len(second.actions)==2
    assert not any(o['_native_flags'].get('selected') for o in first.raw['objects'])
    assert {o['id'] for o in second.raw['objects'] if o['_native_flags'].get('selected')}=={12}
    assert sum(a.weight for a in projection.decisions)==1


def test_weighted_cost_selection_does_not_treat_weight_as_card_count():
    prompt=dict(payCostsReq=dict(effectCostReq=dict(costSelection=dict(ids=[10,11,12],weights=[3,2,1],
        idType='IdType_InstanceId',minSel=6,maxSel=2147483647))))
    projection=Projector({}).convert(row('EffectCostResp',dict(effectCostResp=dict(effectCostType='EffectCostType_Select',
        costSelection=dict(ids=[10,11,12])))),{},prompt)
    assert projection.status=='projected'
    assert len(projection.decisions)==4


def test_entire_large_numeric_range_is_factorable_without_label_leakage():
    prompt=dict(numericInputReq=dict(maxValue=2147483647,stepSize=1))
    projections=[Projector({}).convert(row('NumericInputResp',dict(numericInputResp=dict(numericInputValue=value))),{},prompt)
                 for value in (0,2147483647)]
    assert all(p.status=='projected' and len(p.decisions)==10 for p in projections)
    assert projections[0].decisions[0].actions==projections[1].decisions[0].actions
    for p,value in zip(projections,(0,2147483647),strict=True):
        decoded=0
        for atom in p.decisions:decoded=decoded*10+atom.actions[atom.positives[0]]['value']
        assert decoded==value
        assert max(len(a.actions) for a in p.decisions)<=10


def test_missing_server_search_request_is_an_explicit_source_gap():
    projection=Projector({}).convert(row('SearchResp',dict(searchResp=dict(itemsFound=[10]))),{},None)
    assert projection.status=='source_gap' and projection.detail=='search_request_missing'
    assert not projection.decisions


def test_revealed_choice_repair_never_uses_concealed_or_future_objects(tmp_path):
    from patchwork_automaton.replay.arena_native import extract_replay
    from patchwork_automaton.replay.arena_choice_context import recover
    from test_arena_decisions import _write,_room,_server,_state,_client
    state=_state(1);payload=state['gameStateMessage']
    payload['zones'].append(dict(zoneId=90,type='ZoneType_Library',visibility='Visibility_Hidden',ownerSeatId=1,objectInstanceIds=[80,81,82]))
    payload['gameObjects'] += [dict(instanceId=i,grpId=900+i,zoneId=90,visibility=visibility,viewers=[1],controllerSeatId=1)
                              for i,visibility in ((80,'Visibility_Private'),(81,'Visibility_Hidden'))]
    prompt=dict(type='GREMessageType_SearchFromGroupsReq',msgId=2,gameStateId=1,systemSeatIds=[1],
                searchFromGroupsReq=dict(groups=[dict(groupId=3,ids=[80,81,82])],maxFind=1))
    response=dict(type='ClientMessageType_SearchFromGroupsResp',gameStateId=1,respId=2,
                  searchFromGroupsResp=dict(groups=[dict(groupId=3,ids=[80])]))
    later=_state(3,1,gameObjects=[dict(instanceId=82,grpId=982,zoneId=90,visibility='Visibility_Private',viewers=[1],controllerSeatId=1)])
    path=_write(tmp_path,_room(),_server(state,prompt),_client(response),_server(later))
    doc=extract_replay(path);archive=gzip.compress(json.dumps(doc).encode())
    (tmp_path/'arena-native-replays.jsonl.gz').write_bytes(archive)
    source=dict(index=0,archive_offset=0,archive_bytes=len(archive),file=path.name,sha256=hashlib.sha256(path.read_bytes()).hexdigest())
    result=recover((source,str(tmp_path),str(tmp_path)))
    assert [o['instanceId'] for o in result['rows'][0]]==[80]


def test_expanded_model_preserves_hartford_computation(tmp_path):
    pytest.importorskip('tensorflow')
    from patchwork_automaton.neural.compact_identity_model import CompactIdentityActorCritic
    from patchwork_automaton.replay.hartford_native_model import HartfordNativeActorCritic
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
    from patchwork_automaton.replay.arena_hartford_native import Atomic
    from patchwork_automaton.replay.hartford_native_features import pack
    from patchwork_automaton.replay.hartford_native_model import HartfordNativeActorCritic,TensorStore
    from test_arena_state_fidelity import project,state

    async def run():
        fixture=json.loads((Path(__file__).parent/'fixtures/arena-choice-semantics.json').read_bytes())
        mapping={int(k):v for k,v in fixture['mapping'].items()}
        encoder=NativeEncoder(catalog(mapping.values()))
        ability=dict(namespace='arena',group_id=4407,unique_id=888,text=None,engine_slot=None)
        actions=[dict(kind='AnnounceActivate',card=20,ability=ability,counter_payment={}),dict(kind='Pass')]
        record=Atomic(project(state()),actions,(0,)).encode(encoder)
        model=HartfordNativeActorCritic(encoder.cards);model(model.example_inputs())
        changed=replace(record,ability_group_ids=np.array([987654,1],np.int64),
                        ability_unique_ids=np.array([999999,2],np.int64))
        examples=[record,changed]
        for name,decision,family in [('counter','target_counter_removal','counter'),
                                     ('spree','spell_mode','mode')]:
            captured=fixture['rows'][name]
            projection=Projector(mapping).convert(captured['row'],captured['observation'],captured['prompt'])
            atom=next(a for a in projection.decisions if a.raw['decision']==decision)
            semantic=atom.encode(encoder)
            assert all(a['family']==family and a['key'] is not None for a in semantic.semantic_audit)
            if family=='mode':
                assert all(a['additional_mana']==(1,0,0,0,0,0,0) for a in semantic.semantic_audit)
            examples.append(semantic)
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
