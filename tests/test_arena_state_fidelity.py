"""State facts survive projection; labels, hidden objects and future frames do not enter them."""
from copy import deepcopy
import json
from types import SimpleNamespace

import numpy as np
import pytest

from patchwork_automaton.replay.arena_state import (
    ability_identity, counters_for, live_keywords, metadata, normalize_runtime_counters)
from patchwork_automaton.replay.arena_hartford_native import observation_raw, Projector
from patchwork_automaton.replay.hartford_native_features import NativeEncoder, catalog, pack, NODE_COUNTERS


def state():
    return dict(stateComplete=True, recordingSeat=1, _target_visibility_checked=True,
                zones=[dict(zoneId=10, type='ZoneType_Battlefield', objectInstanceIds=[20, 21]),
                       dict(zoneId=11, type='ZoneType_Stack', objectInstanceIds=[30, 31])],
                gameObjects=[dict(instanceId=i, grpId=100+i, controllerSeatId=1, zoneId=zone,
                                  type=typ, uniqueAbilities=[])
                             for i, zone, typ in ((20,10,'GameObjectType_Card'), (21,10,'GameObjectType_Card'),
                                                  (30,11,'GameObjectType_Card'), (31,11,'GameObjectType_Ability'))],
                turnInfo=dict(turnNumber=4, activePlayer=1, step='Step_Main1'))


def annotation(identifier, typ, source=None, affected=(), **details):
    return dict(id=identifier, type=[typ], affectorId=source, affectedIds=list(affected),
                details=[dict(key=k, valueInt32=[v]) for k,v in details.items()])


def project(obs):
    return observation_raw(obs, dict(seat=1,index=0), {}, {120:'Forest',121:'Island',130:'Opt',131:'Wrong ability identity',999:'Llanowar Elves'})


def test_absolute_counters_all_kinds_and_unknown_ids_are_preserved_once():
    obs=state()
    obs['persistentAnnotations']=[annotation(i,'AnnotationType_Counter',affected=[20],counter_type=typ,count=n)
                                  for i,typ,n in ((1,1,3),(2,2,1),(3,172,2),(4,108,4),(5,19,6),(6,9999,7))]
    obs['annotations']=deepcopy(obs['persistentAnnotations']) + [annotation(70,'AnnotationType_CounterAdded',affected=[20],counter_type=1,transaction_amount=3)]
    obj=project(obs)['objects'][0]
    assert {k:obj['counters'][k] for k in ('plus_one','minus_one','stun','lore','charge','arena_counter_9999')} == dict(
        plus_one=3,minus_one=1,stun=2,lore=4,charge=6,arena_counter_9999=7)
    assert obj['counters'].get('loyalty',0)==0
    assert obj['_arena_counter_sources']['charge']['arena_type']==19
    obs['persistentAnnotations']=[];obs['annotations']=[]
    assert project(obs)['objects'][0]['counters'].get('plus_one',0)==0


def test_missing_counter_context_is_unknown_and_explicit_zero_is_known():
    obs=state();obs['stateComplete']=False
    obs['gameObjects'][0]['loyalty']=0
    counters=project(obs)['objects'][0]['counters']
    assert counters['plus_one'] is None and counters['loyalty']==0
    assert project(obs)['objects'][0]['_native_flags']['counters_unknown']


def test_player_poison_and_energy_counters_are_preserved():
    obs=state();obs['players']=[dict(systemSeatNumber=i,lifeTotal=20) for i in (1,2)]
    obs['persistentAnnotations']=[annotation(1,'AnnotationType_Counter',affected=[1],counter_type=3,count=4),
                                  annotation(2,'AnnotationType_Counter',affected=[2],counter_type=35,count=8)]
    raw=project(obs)
    assert raw['players'][0]['poison_counters']==4
    assert raw['players'][1]['counters']['energy']==8
    from patchwork_automaton.replay.arena_hartford_native import Atomic
    encoder=NativeEncoder(catalog([]))
    actions=[dict(kind='Pass'),dict(kind='ChooseTarget',target={'Player':'P1'})]
    first=Atomic(raw,actions,(0,)).encode(encoder)
    # RustMage serializes poison separately from its other player counters.
    runtime=deepcopy(raw)
    for player in runtime['players']:
        named=player.pop('counters')
        player['other_counters']=[dict(kind=name.title(),count=value) for name,value in named.items() if name!='poison']
    equivalent=Atomic(runtime,actions,(0,)).encode(encoder)
    for left,right in zip(first.nodes,equivalent.nodes,strict=True):
        np.testing.assert_array_equal(left,right)
    obs['persistentAnnotations']=[]
    second=Atomic(project(obs),actions,(0,)).encode(encoder)
    assert not np.array_equal(first.nodes[2],second.nodes[2])


def test_live_keywords_follow_added_and_removed_abilities_not_printed_traits():
    obs=state();obj=obs['gameObjects'][0]
    obj['uniqueAbilities']=[dict(grpId=8,id=50),dict(grpId=142,id=51),dict(grpId=104,id=52)]
    raw=project(obs)['objects'][0]
    assert raw['keywords'] & 1 and raw['keywords'] & (1<<15) and raw['keywords'] & (1<<13)
    obj['uniqueAbilities']=[]
    assert project(obs)['objects'][0]['keywords']==0
    obj.pop('uniqueAbilities')
    raw=project(obs)['objects'][0]
    assert raw['keywords']==0 and raw['_keyword_known_mask']==0
    assert raw['_native_flags']['keywords_unknown']
    # A printed flyer with no live flying ability must remain without flying.
    raw=observation_raw(obs,dict(seat=1,index=0),{}, {120:'Deep-Cavern Bat'})['objects'][0]
    assert raw['keywords']==0


def test_stack_targets_keep_player_card_stack_and_group_identity():
    obs=state()
    obs['gameObjects'][-1].update(parentId=20, objectSourceGrpId=999)
    obs['persistentAnnotations']=[
        annotation(1,'AnnotationType_TargetSpec',source=30,affected=[2,20,31],index=1),
        annotation(2,'AnnotationType_TargetSpec',source=31,affected=[21],index=2)]
    raw=project(obs)
    assert raw['stack'][0]['targets']==[dict(group=1,target={'Player':'P1'}),
        dict(group=1,target={'Card':20}),dict(group=1,target={'Stack':31})]
    ability=raw['stack'][1]
    assert ability['source_card']=='Llanowar Elves' and ability['arena_source_id']==20
    assert ability['arena_ability']['group_id']==131
    assert ability['targets']==[dict(group=2,target={'Card':21})]
    assert all(packet['targets_known'] for packet in raw['stack'])


def test_stack_annotation_duplicates_are_not_summed_and_hidden_targets_are_unknown():
    obs=state();a=annotation(1,'AnnotationType_TargetSpec',source=30,affected=[20,999999],index=1)
    obs['persistentAnnotations']=[a];obs['annotations']=[deepcopy(a)]
    packet=project(obs)['stack'][0]
    assert packet['targets']==[dict(group=1,target={'Card':20})]
    assert not packet['targets_known']
    assert '999999' not in json.dumps(packet)


def test_legacy_archive_does_not_assert_complete_target_visibility():
    obs=state();obs.pop('_target_visibility_checked')
    raw=project(obs)
    assert raw['_native_context']['stack_targets_unknown']
    assert all(not p['targets_known'] for p in raw['stack'])


def test_stack_target_edges_reach_policy_tensors():
    from patchwork_automaton.replay.arena_hartford_native import Atomic
    obs=state();obs['persistentAnnotations']=[annotation(1,'AnnotationType_TargetSpec',source=30,affected=[20],index=1)]
    raw=project(obs)
    record=Atomic(raw,[dict(kind='Pass'),dict(kind='ChooseTarget',target={'Stack':30})],(0,)).encode(NativeEncoder(catalog(['Opt'])))
    assert any(edge[2]==2 for edge in record.edges)
    obs['persistentAnnotations']=[]
    other=Atomic(project(obs),[dict(kind='Pass'),dict(kind='ChooseTarget',target={'Stack':30})],(0,)).encode(NativeEncoder(catalog(['Opt'])))
    assert not any(edge[2]==2 for edge in other.edges)


def test_ability_identity_uses_namespace_and_survives_numpy_packing():
    from test_hartford_native_replay import row
    obs=state()
    first=dict(actionType='ActionType_Activate',instanceId=20,abilityGrpId=4407,uniqueAbilityId=888)
    second=dict(actionType='ActionType_Activate',instanceId=20,abilityGrpId=1005)
    prompt=dict(actionsAvailableReq=dict(actions=[first,second]))
    projection=Projector({120:'Forest'}).convert(row('PerformActionResp',dict(performActionResp=dict(actions=[first]))),obs,prompt)
    atom=projection.decisions[0]
    assert atom.actions[0]['ability']['group_id']==4407
    assert atom.actions[0]['ability']['text']=='{oT}: Add {oB} or {oG}.'
    assert atom.actions[0]['ability']['engine_slot'] is None
    record=atom.encode(NativeEncoder(catalog([])))
    arrays=pack([record])
    np.testing.assert_array_equal(arrays['source_ability_group'],[4407,1005])
    np.testing.assert_array_equal(arrays['source_ability_unique'],[888,0])
    # Unknown metadata does not erase the exact source identifier.
    assert ability_identity(dict(abilityGrpId=987654321))['group_id']==987654321
    assert ability_identity(dict(abilityGrpId=987654321))['text'] is None


def test_different_acquisitions_of_the_same_ability_remain_distinct():
    from test_hartford_native_replay import row
    obs=state()
    offers=[dict(actionType='ActionType_Activate',instanceId=20,abilityGrpId=4407,uniqueAbilityId=i) for i in (7,8)]
    projection=Projector({120:'Forest'}).convert(row('PerformActionResp',dict(performActionResp=dict(actions=[offers[1]]))),
        obs,dict(actionsAvailableReq=dict(actions=offers)))
    atom=projection.decisions[0]
    assert atom.positives==(1,)
    assert atom.actions[0]['ability']['unique_id']==7 and atom.actions[1]['ability']['unique_id']==8


def test_unique_ability_reference_resolves_only_from_current_visible_object():
    obj=dict(uniqueAbilities=[dict(id=7,grpId=1005)])
    assert ability_identity(dict(uniqueAbilityId=7),obj)['group_id']==1005
    unresolved=ability_identity(dict(uniqueAbilityId=8),obj)
    assert unresolved['group_id'] is None and unresolved['unique_id']==8
    assert unresolved['text'] is None and unresolved['engine_slot'] is None
    assert ability_identity({}) is None
    from patchwork_automaton.replay.arena_hartford_native import Atomic
    record=Atomic(project(state()),[dict(kind='AnnounceActivate',card=20,ability=unresolved,counter_payment={}),dict(kind='Pass')],(0,)).encode(NativeEncoder(catalog([])))
    arrays=pack([record])
    np.testing.assert_array_equal(arrays['source_ability_group'],[0,0])
    np.testing.assert_array_equal(arrays['source_ability_unique'],[8,0])


def test_ability_source_identity_does_not_unmask_a_facedown_permanent():
    obs=state()
    obs['gameObjects'][0].pop('grpId')
    obs['gameObjects'][0].update(isFacedown=True)
    obs['gameObjects'][-1].update(parentId=20,objectSourceGrpId=999)
    raw=project(obs)
    assert raw['objects'][-1]['card'] is None
    assert raw['stack'][-1]['source_card'] is None


def test_hidden_target_stays_redacted_but_marks_the_target_set_incomplete():
    from patchwork_automaton.replay.arena_native import State
    state=State();state.complete=True
    state.players={1:dict(systemSeatNumber=1),2:dict(systemSeatNumber=2)}
    state.zones={1:dict(zoneId=1,type='ZoneType_Hand',ownerSeatId=2,
                        visibility='Visibility_Private',viewers=[2],objectInstanceIds=[55]),
                 11:dict(zoneId=11,type='ZoneType_Stack',visibility='Visibility_Public',objectInstanceIds=[30])}
    state.objects={55:dict(instanceId=55,zoneId=1,grpId=999999,visibility='Visibility_Private',viewers=[2]),
                   30:dict(instanceId=30,zoneId=11,grpId=130,controllerSeatId=1,visibility='Visibility_Public')}
    state.persistent={1:annotation(1,'AnnotationType_TargetSpec',source=30,affected=[55],index=1)}
    observed=state.observation(1)
    assert observed['persistentAnnotations'][0]['affectedIds']==[]
    assert '999999' not in json.dumps(observed)
    assert not project(observed)['stack'][0]['targets_known']


def test_runtime_named_counter_facts_have_matching_features():
    from patchwork_automaton.replay.hartford_native_features import _BaseEncoder
    assert normalize_runtime_counters(dict(plus_one=1,named=[['Charge',3],['Time',4]]))==dict(plus_one=1,charge=3,time=4)
    assert 'charge' in NODE_COUNTERS and 'time' in NODE_COUNTERS
    # Hot counters are still encoded by the unchanged base feature columns.
    left=_BaseEncoder.entity_row(dict(counters=dict(plus_one=3)),0)
    right=_BaseEncoder.entity_row(dict(counters=dict(plus_one=None)),0)
    assert left!=right


def test_metadata_is_pinned_and_covers_counter_and_keyword_contracts():
    assert metadata()['counter_types']['172']=='Stun'
    assert metadata()['counter_types']['108']=='Lore'
    assert metadata()['abilities']['8']=='Flying'
    assert metadata()['sources']['protocol_sha256']


def test_new_cache_requires_visibility_aware_native_extraction(tmp_path):
    from patchwork_automaton.replay.cache_hartford_native import checked_source
    path=tmp_path/'dataset.json'
    path.write_text(json.dumps(dict(decision_schema='arena-native-replays-v1')))
    with pytest.raises(ValueError,match='Re-extract the original'):
        checked_source(tmp_path)
    path.write_text(json.dumps(dict(decision_schema='arena-native-replays-v2')))
    assert checked_source(tmp_path)['decision_schema']=='arena-native-replays-v2'
