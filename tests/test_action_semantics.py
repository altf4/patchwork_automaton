"""Independent source/slot fixtures for cross-engine activation meanings."""
import hashlib
from pathlib import Path

import pytest

from patchwork_automaton.replay.action_semantics import (
    ability_metadata, arena_ability_semantics, manifest, normalize_ability_text,
    runtime_ability_semantics, semantic_keys,
)
from patchwork_automaton.replay.build_activation_semantics import (
    activations, simple_contract,
)


def live(name, slot, kind='AnnounceActivate'):
    return runtime_ability_semantics(dict(objects=[dict(id=37,card=name)]),
        dict(kind=kind,card=37,ability=slot))


@pytest.mark.parametrize('name,groups,slots', [
    ('Escape Tunnel',[88024,170692],[0,1]),
    ('Ghost Vacuum',[174559,174560],[0,1]),
    # Ninjutsu occupies slot 1: choosing by Oracle order is wrong here.
    ('Kaito, Bane of Nightmares',[174524,174525,174526],[0,2,3]),
    ('Fountainport',[174173,174174,174175],[1,2,3]),
])
def test_real_groups_match_independently_reviewed_nonordinal_live_slots(name,groups,slots):
    arena=[arena_ability_semantics(dict(group_id=g),name,'AnnounceActivate') for g in groups]
    engine=[live(name,s) for s in slots]
    assert [r['key'] for r in arena]==[r['key'] for r in engine]
    assert all(r['status']=='verified' for r in arena+engine)
    assert len({r['key'] for r in arena})==len(groups)
    assert [live(name,s)['key'] for s in reversed(slots)]==[r['key'] for r in reversed(engine)]


def test_identical_activation_cost_does_not_merge_different_targets_and_effects():
    rows={r['slot']:r for r in ability_metadata()['abilities'] if r['card']=='Escape Tunnel'}
    assert 'SearchFilter::BasicLand' in rows[0]['typed_slot_source']
    assert 'TargetPredicate::PowerAtMost(2)' in rows[1]['typed_slot_source']
    assert 'Keywords::CANT_BE_BLOCKED' in rows[1]['typed_slot_source']
    assert rows[0]['text'].split(':')[0]==rows[1]['text'].split(':')[0]
    assert rows[0]['key']!=rows[1]['key']


def test_split_mana_groups_share_ability_identity_but_do_not_encode_production():
    # Shockland authored slot0 is a skipped legacy template. Real intrinsic
    # actions have color-specific reserved slots, not the combined printed key.
    blue=arena_ability_semantics(dict(group_id=1002),'Watery Grave','AnnounceMana')
    black=arena_ability_semantics(dict(group_id=1003),'Watery Grave','AnnounceMana')
    assert blue==live('Watery Grave',65533,'AnnounceMana')
    assert black==live('Watery Grave',65532,'AnnounceMana')
    assert blue['key']!=black['key']
    assert blue['production']==(0,1,0,0,0,0)
    assert live('Watery Grave',0,'AnnounceMana')['key'] is None


@pytest.mark.parametrize('name,group,identity,kind', [
    ('Treasure',183,'@token/b60f6cd3b44b22bd289fe4e2','AnnounceMana'),
    ('Clue',152,'@token/a5a792437637731d892720f8','AnnounceActivate'),
    ('Food',197,'@token/283fd83a9aec83a51b736926','AnnounceActivate'),
    ('Map',304,'@token/7a77609ddf2619e2bd02e81a','AnnounceActivate'),
    ('Lander',369,'@token/0b9756e87778a915d2f5da99','AnnounceActivate'),
    ('Mutagen',392,'@token/7506aa37538b239479a880e5','AnnounceActivate'),
])
def test_reviewed_token_factories_match_arena_display_names(name,group,identity,kind):
    assert arena_ability_semantics(dict(group_id=group),name,kind)==live(identity,0,kind)


def test_unverified_source_and_dynamic_abilities_are_explicit_without_losing_source_text():
    known=arena_ability_semantics(dict(group_id=174559),'Unverified Source')
    assert known['status']=='text_only' and known['key'] in semantic_keys()
    assert arena_ability_semantics(dict(group_id=999999999),'Ghost Vacuum')['key'] is None
    assert live('Ghost Vacuum',99)['key'] is None
    assert live('Ghost Vacuum',True)['key'] is None
    assert live('Ghost Vacuum',0,'AnnounceGrantedActivate') is None
    raw=dict(objects=[dict(id=37,card='Ghost Vacuum',face_down=True)])
    assert runtime_ability_semantics(raw,dict(kind='AnnounceActivate',card=37,ability=0))['key'] is None


@pytest.mark.parametrize('kind',[None,'AnnounceActivate','Activate','ChooseReplacement'])
def test_mana_group_never_verified_under_incompatible_action_kind(kind):
    for name,group in [('Plains',1001),('Starting Town',9505)]:
        assert arena_ability_semantics(dict(group_id=group),name,kind)['status']!='verified'
    assert arena_ability_semantics(dict(group_id=174559),'Ghost Vacuum','AnnounceMana')['status']=='text_only'


def test_intrinsic_tap_uses_current_types_and_rejects_ability_removal_ambiguity():
    obj=dict(id=37,card='Watery Grave',kinds=2,abilities=None,granted_subtypes={})
    action=dict(kind='TapMana',card=37)
    raw=dict(objects=[obj])
    blue=runtime_ability_semantics(raw,action)
    assert blue==live('Watery Grave',65533,'AnnounceMana')
    obj['granted_subtypes']={'basic_land':'Mountain'}
    assert runtime_ability_semantics(raw,action)==live('Watery Grave',65531,'AnnounceMana')
    obj['granted_subtypes']={'effective_basic_lands':['Forest']}
    assert runtime_ability_semantics(raw,action)==live('Watery Grave',65530,'AnnounceMana')
    obj['granted_subtypes']={'suppress_printed_land':True}
    assert runtime_ability_semantics(raw,action)['key'] is None
    obj['granted_subtypes']={}
    obj['abilities']={'printed':True,'grants':[]}
    assert runtime_ability_semantics(raw,action)['key'] is None
    obj.pop('abilities')
    assert runtime_ability_semantics(raw,action)['key'] is None


def test_intrinsic_nonland_shortcut_is_printed_and_variable_production_stays_unknown():
    obj=dict(id=37,card='Llanowar Elves',kinds=3,abilities=None,granted_subtypes={'basic_land':'Mountain'})
    assert runtime_ability_semantics(dict(objects=[obj]),dict(kind='TapMana',card=37))['production']==(0,0,0,0,1,0)
    assert live('Starting Town',0,'AnnounceMana')['production']==(0,0,0,0,0,1)
    assert live('Starting Town',1,'AnnounceMana')['production'] is None
    raw=dict(objects=[dict(id=37,card='Watery Grave')])
    inconsistent=dict(kind='AnnounceMana',card=37,ability=65533,production=[1,0,0,0,0,0])
    assert runtime_ability_semantics(raw,inconsistent)['key'] is None


def test_normalization_preserves_semantic_parentheses_and_costs():
    assert normalize_ability_text('{o2oG}, {oT}: Add {oG}.')=='{2}{g}, {t}: add {g}.'
    assert normalize_ability_text('({T}: Add {G}.)')=='{t}: add {g}.'
    assert normalize_ability_text('Draw a card. (Only if you paid life.)')=='draw a card. (only if you paid life.)'
    assert normalize_ability_text('Sacrifice Ghost Vacuum: Draw a card.','Ghost Vacuum')=='sacrifice ~: draw a card.'
    assert normalize_ability_text('Pay 1 life: Draw a card.')!=normalize_ability_text('Draw a card.')


def test_complete_contract_rejects_unknown_effect_guard_target_and_extra_field():
    row=next(r for r in ability_metadata()['abilities'] if r['card']=='Starting Town' and r['slot']==0)
    block=row['typed_slot_source']
    assert simple_contract(block)
    assert not simple_contract(block.replace('ActivationGuard::Always','ActivationGuard::SourceSolved'))
    assert not simple_contract(block.replace('Instruction::AddMana','Instruction::FutureAddMana'))
    assert not simple_contract(block.replace('TargetPlan::NONE','TargetPlan::Future'))
    assert not simple_contract(block.replace('exhaust: false,','exhaust: false, future_constraint: true,'))


def test_registry_retains_frozen_source_receipts_and_deterministic_vocabulary():
    engine=Path(__file__).resolve().parents[1]/'.local/rustmage'
    data=ability_metadata()
    assert data['runtime_revision']=='0ddbc78533db881eee69004ee319aa409a84c2df'
    assert manifest()['metadata_sha256']==data['sha256']
    assert semantic_keys()==tuple(sorted(set(semantic_keys())))
    assert all(r['key'] in semantic_keys() for r in data['abilities'])
    if not engine.exists():
        pytest.skip('Pinned source checkout unavailable; packaged receipt checks remain covered')
    for path,digest in data['source_hashes'].items():
        assert hashlib.sha256((engine/path).read_bytes()).hexdigest()==digest
    checked=set()
    for row in data['abilities']:
        path=engine/row['typed_definition_path']
        if path not in checked:
            assert hashlib.sha256(path.read_bytes()).hexdigest()==row['typed_definition_sha256']
            checked.add(path)
        block=activations(path.read_text())[row['slot']]
        assert block==row['typed_slot_source']
        assert hashlib.sha256(block.encode()).hexdigest()==row['typed_slot_sha256']
