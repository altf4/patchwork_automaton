"""Convert captured prompts without treating candidate position as meaning."""
from copy import deepcopy
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from patchwork_automaton.core import Handle, Response
from patchwork_automaton.neural.rustmage_observation import learning_observation
from patchwork_automaton.replay.arena_hartford_native import Projector
from patchwork_automaton.replay.choice_semantics import runtime_counter_semantics, runtime_mode_semantics
from patchwork_automaton.replay.hartford_native_features import NativeEncoder, catalog
from patchwork_automaton.replay.runtime_213 import RUNTIME_SCHEMA


@pytest.fixture(scope='module')
def captures():
    path = Path(__file__).parent / 'fixtures/arena-choice-semantics.json'
    return json.loads(path.read_bytes())


def test_text_metadata_preserves_pinned_encoder_identity_only_for_original_content():
    from patchwork_automaton.replay._arena_metadata import metadata_fingerprint
    from patchwork_automaton.replay.action_semantics import ability_metadata
    from patchwork_automaton.replay.arena_state import metadata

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


def project(captures, name, *, prompt=None, response=None):
    saved = captures['rows'][name]
    mapping = {int(k): v for k, v in captures['mapping'].items()}
    row = deepcopy(saved['row'])
    if response is not None:
        row['response'] = response
    result = Projector(mapping).convert(row, saved['observation'], prompt or saved['prompt'])
    assert result.status == 'projected', result.detail
    return result.decisions


def meaning(action):
    return action.get('_choice_semantics', {}).get('key', action['kind'])


def selected_meanings(atom):
    return {meaning(atom.actions[i]) for i in atom.positives}


def encode_runtime_actions(encoder, atom, actions, **view):
    # Keep the captured game state fixed to isolate the action bridge. Actions
    # and pending views use the pinned engine schema, not projected ordinals.
    raw = dict(atom.raw, schema=RUNTIME_SCHEMA, actions=actions, **view)
    match = SimpleNamespace(session='semantics', handle=Handle('rustmage', 'game', 'semantics'),
                            _raw=lambda _: raw)
    obs = learning_observation(match, raw['actor'])
    return encoder.encode(obs, choices=tuple((Response(f'action:{i}'), action)
                           for i, action in enumerate(actions))).arrays['_compact']


def assert_actor_inputs_equal(arena, live):
    for name in vars(arena).keys() - {'action', 'kind', 'deck', 'semantic_audit'}:
        left, right = getattr(arena, name), getattr(live, name)
        if isinstance(left, tuple):
            for a, b in zip(left, right, strict=True):
                np.testing.assert_array_equal(a, b, err_msg=name)
        else:
            np.testing.assert_array_equal(left, right, err_msg=name)


def test_captured_counter_prompt_preserves_type_target_and_available_inventory(captures):
    atom, = project(captures, 'counter')
    assert len(atom.actions) == 2
    assert [a['kind'] for a in atom.actions] == ['ChooseHandCard'] * 2
    assert [a['object'] for a in atom.actions] == [{'card': 325}] * 2
    live = [runtime_counter_semantics(dict(kind='SelectTargetCounter', counter=kind))
            for kind in ('Hexproof', 'PlusOne')]
    assert [meaning(a) for a in atom.actions] == [a['key'] for a in live]
    assert selected_meanings(atom) == {'counter:plus_one'}
    assert all(a['_choice_semantics']['available_count'] == 1 for a in atom.actions)
    assert len({meaning(a) for a in atom.actions}) == 2

    prompt = deepcopy(captures['rows']['counter']['prompt'])
    prompt['selectCountersReq']['counterPairs'].reverse()
    reordered, = project(captures, 'counter', prompt=prompt)
    assert selected_meanings(reordered) == selected_meanings(atom)
    assert [meaning(a) for a in reordered.actions] == [meaning(a) for a in reversed(atom.actions)]
    assert reordered.positives != atom.positives


def test_multiple_available_counters_are_not_multiple_selected_labels(captures):
    # Original capture8248 row315 offers seven +1/+1 counters, but the request
    # and reply choose one counter type. Inventory is not a response quantity.
    atom, = project(captures, 'counter_multiple_available')
    plus_one = next(a for a in atom.actions if meaning(a) == 'counter:plus_one')
    assert plus_one['_choice_semantics']['available_count'] == 7
    assert plus_one['_choice_semantics']['available_count_known']
    assert len(atom.positives) == 1
    assert atom.weight == 1


@pytest.mark.parametrize('name', ['counter', 'counter_multiple_available'])
def test_captured_counter_actor_inputs_match_runtime_action_types(captures, name):
    atom, = project(captures, name)
    encoder = NativeEncoder(catalog(captures['mapping'].values()))
    types = {'counter:hexproof': 'Hexproof', 'counter:plus_one': 'PlusOne'}
    actions = [dict(kind='SelectTargetCounter', counter=types[meaning(a)]) for a in atom.actions]
    target = atom.actions[0]['object']['card']
    live = encode_runtime_actions(encoder, atom, actions,
        target_counter_removal=dict(target=dict(card=target, generation=1), maximum=1, selected={}))
    arena = atom.encode(encoder)
    assert_actor_inputs_equal(arena, live)
    splits, columns, values = arena.local
    rows = [{int(c): float(v) for c, v in zip(columns[splits[i]:splits[i+1]], values[splits[i]:splits[i+1]])}
            for i in range(len(atom.actions))]
    assert len({tuple(sorted(row.items())) for row in rows}) == len(atom.actions)


@pytest.mark.parametrize('name,slot,text', [
    ('abrade_artifact', 1, 'Destroy target artifact.'),
    ('abrade_damage', 0, 'Abrade deals 3 damage to target creature.'),
])
def test_actual_abrade_captures_match_live_noncontiguous_slots(captures, name, slot, text):
    # These captures each have only one legal mode. Their projected position is
    # zero, while the artifact mode's actual engine slot is one.
    atoms = project(captures, name)
    mode, = [a for a in atoms if a.raw['decision'] == 'spell_mode']
    action, = mode.actions
    raw = dict(announcing=dict(source=dict(card='Abrade', object=dict(card=99, generation=1))),
               mode_choices=[dict(mode=slot, text=text)])
    live = runtime_mode_semantics(raw, dict(kind='ChooseMode', mode=slot))
    assert action['mode'] == 0
    assert action['_choice_semantics']['key'] == live['key']
    assert action['_choice_semantics']['source_name'] == 'Abrade'
    assert action['_choice_semantics']['additional_mana'] == live['additional_mana'] == (0,) * 7
    assert action['_choice_semantics']['status'] == 'text_only'
    assert live['status'] == 'mapped'
    encoder = NativeEncoder(catalog(captures['mapping'].values()))
    runtime = encode_runtime_actions(encoder, mode, [dict(kind='ChooseMode', mode=slot)],
                                      mode_choices=[dict(mode=slot, text=text)])
    assert_actor_inputs_equal(mode.encode(encoder), runtime)


@pytest.mark.parametrize('name', ['multi_mode', 'spree'])
def test_captured_multiple_mode_projection_is_invariant_to_offered_order(captures, name):
    original = project(captures, name)
    prompt = deepcopy(captures['rows'][name]['prompt'])
    prompt['castingTimeOptionsReq']['castingTimeOptionReq'][0]['modalReq']['modalOptions'].reverse()
    reordered = project(captures, name, prompt=prompt)
    assert len(reordered) == len(original)
    assert sum(a.weight for a in original) == pytest.approx(1)
    for before, after in zip(original, reordered, strict=True):
        assert selected_meanings(before) == selected_meanings(after)
        assert {meaning(a) for a in before.actions} == {meaning(a) for a in after.actions}
        assert before.weight == after.weight
    mode = next(a for a in original if a.raw['decision'] == 'spell_mode')
    assert len({meaning(a) for a in mode.actions}) == len(mode.actions)
    assert all(a['_choice_semantics']['source_name'] for a in mode.actions)
    if name == 'spree':
        assert all(a['_choice_semantics']['additional_mana'] == (1, 0, 0, 0, 0, 0, 0)
                   for a in mode.actions)


def test_counter_meaning_is_from_offers_and_never_the_demonstrated_selection(captures):
    saved = captures['rows']['counter']
    response = deepcopy(saved['row']['response'])
    response['selectCountersResp']['selections'][0]['counterType'] = 'CounterType_Hexproof'
    original, = project(captures, 'counter')
    changed, = project(captures, 'counter', response=response)
    assert original.actions == changed.actions
    assert original.raw == changed.raw
    assert original.positives != changed.positives


@pytest.mark.parametrize('id_type', ['IdType_AbilityGrpId', 5])
def test_select_n_only_interprets_ids_explicitly_typed_as_ability_groups(id_type):
    row = dict(index=0, seat=1, response_type='ClientMessageType_SelectNResp',
               response=dict(selectNResp=dict(ids=[22564])))
    request = dict(ids=[147052, 22564], minSel=1, maxSel=1, idType=id_type)
    result = Projector({}).convert(row, {}, dict(selectNReq=request))
    atom, = result.decisions
    assert len({meaning(a) for a in atom.actions}) == 2
    assert selected_meanings(atom) == {'mode:destroy target artifact.'}
    for other in ['IdType_CardGrpId', 'IdType_PromptParameterIndex', 'IdType_CardGrpIdIndex', '']:
        unknown = Projector({}).convert(row, {}, dict(selectNReq=dict(request, idType=other)))
        assert unknown.status == 'projected'
        assert all('_choice_semantics' not in a for a in unknown.decisions[0].actions)
