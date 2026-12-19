"""Activation slots and costs in the pinned RustMage ruleset."""
import hashlib
from pathlib import Path

import pytest

from patchwork_automaton.hartford.action_semantics import (
    ability_metadata, manifest, normalize_ability_text,
    runtime_ability_semantics, semantic_keys,
)
from patchwork_automaton.hartford.build_activation_semantics import (
    activations, simple_contract,
)


def live(name, slot, kind='AnnounceActivate'):
    return runtime_ability_semantics(dict(objects=[dict(id=37,card=name)]),
        dict(kind=kind,card=37,ability=slot))


@pytest.mark.parametrize('name,slots', [
    ('Escape Tunnel', [0, 1]),
    ('Ghost Vacuum', [0, 1]),
    # Ninjutsu occupies slot 1. Direct activations skip that slot.
    ('Kaito, Bane of Nightmares', [0, 2, 3]),
    ('Fountainport', [1, 2, 3]),
])
def test_reviewed_nonordinal_live_slots_are_distinct(name, slots):
    engine = [live(name, s) for s in slots]
    assert all(r['status'] == 'verified' for r in engine)
    assert len({r['key'] for r in engine}) == len(slots)
    assert [live(name, s)['key'] for s in reversed(slots)] == [r['key'] for r in reversed(engine)]


def test_identical_activation_cost_does_not_merge_different_targets_and_effects():
    rows={r['slot']:r for r in ability_metadata()['abilities'] if r['card']=='Escape Tunnel'}
    assert 'SearchFilter::BasicLand' in rows[0]['typed_slot_source']
    assert 'TargetPredicate::PowerAtMost(2)' in rows[1]['typed_slot_source']
    assert 'Keywords::CANT_BE_BLOCKED' in rows[1]['typed_slot_source']
    assert rows[0]['text'].split(':')[0]==rows[1]['text'].split(':')[0]
    assert rows[0]['key']!=rows[1]['key']


def test_reserved_mana_slots_encode_color():
    blue = live('Watery Grave', 65533, 'AnnounceMana')
    black = live('Watery Grave', 65532, 'AnnounceMana')
    assert blue['key'] != black['key']
    assert blue['production'] == (0, 1, 0, 0, 0, 0)
    assert black['production'] == (0, 0, 1, 0, 0, 0)
    assert live('Watery Grave', 0, 'AnnounceMana')['key'] is None


@pytest.mark.parametrize('identity,kind', [
    ('@token/b60f6cd3b44b22bd289fe4e2', 'AnnounceMana'),
    ('@token/a5a792437637731d892720f8', 'AnnounceActivate'),
    ('@token/283fd83a9aec83a51b736926', 'AnnounceActivate'),
    ('@token/7a77609ddf2619e2bd02e81a', 'AnnounceActivate'),
    ('@token/0b9756e87778a915d2f5da99', 'AnnounceActivate'),
    ('@token/7506aa37538b239479a880e5', 'AnnounceActivate'),
])
def test_reviewed_token_factories_have_known_activation_keys(identity, kind):
    result = live(identity, 0, kind)
    assert result['status'] == 'verified'
    assert result['key'] in semantic_keys()


def test_unverified_sources_and_dynamic_abilities_are_explicit():
    assert live('Ghost Vacuum',99)['key'] is None
    assert live('Ghost Vacuum',True)['key'] is None
    assert live('Ghost Vacuum',0,'AnnounceGrantedActivate') is None
    raw=dict(objects=[dict(id=37,card='Ghost Vacuum',face_down=True)])
    assert runtime_ability_semantics(raw,dict(kind='AnnounceActivate',card=37,ability=0))['key'] is None


def test_activation_slots_are_scoped_by_action_kind():
    assert live('Plains', 65534, 'AnnounceActivate')['key'] is None
    assert live('Starting Town', 0, 'AnnounceActivate')['key'] is None
    assert live('Ghost Vacuum', 0, 'AnnounceMana')['key'] is None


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


def test_text_metadata_preserves_pinned_encoder_identity_only_for_original_content():
    from patchwork_automaton.hartford._arena_metadata import metadata_fingerprint
    from patchwork_automaton.hartford.card_vocabulary import metadata

    state, activation = metadata(), ability_metadata()
    assert state['sha256'] == '65de30744eb5ad4922c8c6af6ae5a806d6639ee1b3b6a16afa3ce70b4029ef50'
    assert activation['arena_metadata_sha256'] == state['sha256']
    assert activation['sha256'] == '9fe8d42ea18c65848674f442e3107e0971dfe2be7f26be16a50ad76a72b36f1d'
    for table in (state, activation):
        raw = dict(reversed(list(table.items())))
        original = raw.pop('sha256')
        assert metadata_fingerprint(raw) == original
        raw['schema'] += 1
        assert metadata_fingerprint(raw) != original
