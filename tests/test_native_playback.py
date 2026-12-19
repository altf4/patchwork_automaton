"""Exact native live tensors, legal visibility, ownership and model isolation."""
from copy import deepcopy
import gc
import inspect
import json
from pathlib import Path
from types import SimpleNamespace
from types import MappingProxyType
import numpy as np
import pytest

from patchwork_automaton.core import Handle,Response
from patchwork_automaton.neural.rustmage_observation import learning_observation
from patchwork_automaton.replay.arena_hartford_native import Atomic,Projector
from patchwork_automaton.replay.hartford_native_features import NativeEncoder,catalog
from patchwork_automaton.replay.native_playback import RustNativeEncoder,library_path

pytestmark=pytest.mark.skipif(not library_path().is_file(),reason='Build the native playback encoder')


def compare(left,right):
    for name in ('nodes','local','context'):
        for a,b in zip(getattr(left,name),getattr(right,name),strict=True):
            np.testing.assert_array_equal(a,b,err_msg=name)
    for name in ('roles','edges','refs','ref_values','identity_ids','identity_base_nodes','identity_roles',
                 'identity_context','ability_group_ids','ability_unique_ids','board_nodes','action','kind'):
        np.testing.assert_array_equal(getattr(left,name),getattr(right,name),err_msg=name)
    assert left.semantic_audit==right.semantic_audit


def encode_raw(raw,actions,*,context=None,extras=None,cards=None):
    cards=catalog([]) if cards is None else cards
    match=SimpleNamespace(session='native',handle=Handle('rustmage','game','native'),_raw=lambda _:raw)
    obs=learning_observation(match,raw['actor'])
    choices=tuple((Response(f'action:{i}'),a) for i,a in enumerate(actions))
    def run(encoder):return encoder.encode(obs,choices=choices,context_extra=context,local_extra=extras or None).arrays['_compact']
    a=run(NativeEncoder(cards));b=run(RustNativeEncoder(cards))
    compare(a,b)
    return a,b


def test_real_combat_positions_have_identical_arrays():
    fixture=json.loads((Path(__file__).parent/'fixtures/hartford-native-combat.json').read_text())
    for raw in fixture['positions']:
        match=SimpleNamespace(session='parity',handle=Handle('rustmage','game','parity'),_raw=lambda _:raw)
        obs=learning_observation(match,raw['actor'])
        reference=NativeEncoder(catalog([]));native=RustNativeEncoder(catalog([]))
        a=reference.encode(obs);b=native.encode(obs)
        assert a.responses==b.responses and a.actions==b.actions
        compare(a.arrays['_compact'],b.arrays['_compact'])


def test_captured_mode_counter_and_compound_choices():
    data=json.loads((Path(__file__).parent/'fixtures/arena-choice-semantics.json').read_bytes())
    projector=Projector({int(k):v for k,v in data['mapping'].items()})
    for item in data['rows'].values():
        result=projector.convert(item['row'],item['observation'],item['prompt'])
        assert result.decisions
        for atom in result.decisions:
            compare(atom.encode(NativeEncoder(catalog([]))),atom.encode(RustNativeEncoder(catalog([]))))


@pytest.mark.parametrize('kind',['ability','mode','counter','allocation','new_runtime','digit','named_state','choice_pool','hidden','aliases','player_bool','hidden_stack','source_alias'])
def test_live_semantics_and_visible_state(kind):
    from test_native_action_semantics import board
    raw=board('Ghost Vacuum');raw['schema']=213
    actions=[dict(kind='Pass')]
    context={};extras=[]
    if kind=='ability':
        actions=[dict(kind='AnnounceActivate',card=20,ability=i,counter_payment={}) for i in (0,1,99)]
    elif kind=='mode':
        raw['decision']='spell_mode';raw['announcing']=dict(card=20,source_card='Abrade')
        raw['mode_choices']=[dict(mode=17,text='Abrade deals 3 damage to target creature.'),dict(mode=9,text='Destroy target artifact.')]
        actions=[dict(kind='ChooseMode',mode=i) for i in (9,17,99)]
    elif kind=='counter':
        raw['decision']='target_counter_removal';raw['target_counter_removal']=dict(target=dict(card=20),selected={})
        raw['objects'][0]['counters'].update(named=[['Hexproof',3]],plus_one=4)
        actions=[dict(kind='SelectTargetCounter',counter=x) for x in ('P1P1','Hexproof','Unrecognized')]
    elif kind=='allocation':
        actions=[dict(kind='ChooseCounterRemoval',counters=dict(plus_one=2,named=[['Hexproof',1],['Quest',3]]))]
    elif kind=='new_runtime':
        raw['decision']='resolution_color';actions=[dict(kind='ChooseResolutionColor',color=x) for x in ('White','Black')]
    elif kind=='digit':
        raw['decision']='x';actions=[dict(kind='ChooseX',value=i) for i in range(10)]
        context=dict(number_digit=True,minimum=17,maximum=123456,prefix=92,remaining_digits=3,position=2)
        extras=[dict(digit=i,ordinal=i) for i in range(10)]
    elif kind=='named_state':
        raw['objects'][0]['counters'].update(named=[['Hexproof',2],['Quest',9]])
        raw['players'][0].update(counters=dict(named=[['Energy',7]]),other_counters=[dict(kind='Experience',count=3)])
    elif kind=='choice_pool':
        raw['decision']='library_search';obj=deepcopy(raw['objects'][0]);obj.update(id=999,card='Abrade',name='Abrade',zone='Library')
        concealed=dict(obj,id=998,hideInfo=True)
        raw['search_choice']=dict(cards=[obj,concealed])
        actions=[dict(kind='ChooseSearch',card=999),dict(kind='FinishSearch')]
    elif kind=='hidden':
        raw['objects'][0].update(hideInfo=True,faceDown=True,card='A concealed identity')
    elif kind=='aliases':raw['decision']='optional_search';actions=[dict(kind='ChooseOptional',accept=True)]
    elif kind=='player_bool':raw['players'][0].update(speed=3,speed_triggered_this_turn=True)
    elif kind=='hidden_stack':
        raw['announcing']=dict(source=dict(object=dict(card=999),card='Abrade'),hideInfo=True)
    elif kind=='source_alias':
        from patchwork_automaton.neural.card_traits import ALIASES
        alias=next(k for k,v in ALIASES.items() if k!=v)
        raw['announcing']=dict(source=dict(object=dict(card=999),card=alias))
    encode_raw(raw,actions,context=context,extras=extras)


def test_vocabulary_contexts_are_independent_and_arrays_outlive_encoder():
    from test_native_action_semantics import board
    raw=board('A new private test identity');actions=[dict(kind='AnnounceCast',card=20)]
    _,one=encode_raw(raw,actions,cards=catalog(['A new private test identity']))
    saved=one.identity_ids.copy();nodes=tuple(x.copy() for x in one.nodes)
    _,two=encode_raw(raw,actions,cards=catalog([]))
    assert not np.array_equal(one.identity_ids,two.identity_ids)
    del two;gc.collect()
    np.testing.assert_array_equal(one.identity_ids,saved)
    for x,y in zip(one.nodes,nodes,strict=True):np.testing.assert_array_equal(x,y)
    assert not one.nodes[2].flags.writeable


def test_live_immutable_action_payloads_are_supported():
    from test_native_action_semantics import board
    raw=board();raw['schema']=213
    actions=[MappingProxyType(dict(kind='ChooseOptional',accept=True))]
    raw['actions']=tuple(actions)
    raw['announcing']=dict(source=MappingProxyType(dict(object=MappingProxyType(dict(card=20)),card='Abrade')))
    encode_raw(raw,actions)


def test_future_collection_defaults_use_48_workers():
    from examples.train_native_ppo import parser
    from patchwork_automaton.rl.standard_selfplay_processes import StandardSelfplayCollector
    from patchwork_automaton.rl.rustmage_processes import ProcessGameCollector
    assert next(x for x in parser()._actions if x.dest=='workers').default==48
    for cls in (StandardSelfplayCollector,ProcessGameCollector):
        assert inspect.signature(cls).parameters['workers'].default==48
