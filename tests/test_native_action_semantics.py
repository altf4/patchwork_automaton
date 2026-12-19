"""The actor receives the same meaning from replay and live legal choices."""
from copy import deepcopy

import numpy as np
import pytest

from patchwork_automaton.replay.arena_hartford_native import Atomic, observation_raw
from patchwork_automaton.replay.choice_semantics import arena_mode_semantics, arena_counter_semantics
from patchwork_automaton.replay.hartford_native_features import NativeEncoder, catalog, pack
from patchwork_automaton.replay.runtime_213 import RUNTIME_SCHEMA
from patchwork_automaton.replay import native_action_features


def board(name='Abrade'):
    from test_arena_state_fidelity import state
    raw = observation_raw(state(), dict(seat=1, index=0), {}, {120:name, 121:'Island', 130:'Opt'})
    raw['announcing'] = dict(card=20, source_card=name)
    return raw


def assert_model_inputs_equal(left, right):
    for field in ('nodes', 'local', 'context'):
        for a, b in zip(getattr(left, field), getattr(right, field), strict=True):
            np.testing.assert_array_equal(a, b, err_msg=field)
    for field in ('roles', 'edges', 'refs', 'ref_values', 'identity_ids', 'identity_base_nodes',
                  'identity_roles', 'identity_context'):
        np.testing.assert_array_equal(getattr(left, field), getattr(right, field), err_msg=field)


def local_rows(record):
    splits, columns, values = record.local
    return [dict(zip(columns[a:b].tolist(), values[a:b].tolist(), strict=True))
            for a,b in zip(splits[:-1], splits[1:], strict=True)]


def test_actual_abrade_mode_text_has_full_encoder_parity_and_distinct_reorderable_scores():
    encoder = NativeEncoder(catalog(['Abrade']))
    raw = board(); raw['decision'] = 'spell_mode'
    groups = (147052, 22564)
    semantics = [arena_mode_semantics(group, 'Abrade') for group in groups]
    assert all(s['key'] is not None for s in semantics)
    replay_actions = [dict(kind='ChooseMode', mode=i, _choice_semantics=s) for i,s in enumerate(semantics)]
    replay = Atomic(raw, replay_actions, (0,), context=dict(minimum=1, maximum=1, selected_count=0),
                    extras=[dict(ordinal=i) for i in range(2)]).encode(encoder)
    live = deepcopy(raw); live['schema'] = RUNTIME_SCHEMA
    live['mode_choices'] = [dict(mode=17, text='Abrade deals 3 damage to target creature.'),
                            dict(mode=9, text='Destroy target artifact.')]
    live_actions = [dict(kind='ChooseMode', mode=i) for i in (17,9)]
    runtime = Atomic(live, live_actions, (0,)).encode(encoder)
    assert_model_inputs_equal(replay, runtime)
    assert local_rows(replay)[0] != local_rows(replay)[1]
    reordered = Atomic(live, live_actions[::-1], (1,)).encode(encoder)
    assert local_rows(reordered) == local_rows(runtime)[::-1]
    arrays = pack([replay, runtime])
    assert all(not value.dtype.hasobject for value in arrays.values())


def test_named_counter_choice_matches_live_target_and_remaining_inventory():
    encoder = NativeEncoder(catalog([]))
    raw = board('Forest'); raw['decision'] = 'target_counter_removal'
    raw['objects'][0]['counters'].update(plus_one=4, hexproof=1)
    semantics = [dict(arena_counter_semantics(kind), available_count=count)
                 for kind,count in [('CounterType_P1P1',4),('CounterType_Hexproof',1)]]
    replay_actions = [dict(kind='ChooseHandCard', object={'card':20}, _choice_semantics=s) for s in semantics]
    replay = Atomic(raw, replay_actions, (0,), context=dict(minimum=1, maximum=1, selected_count=0),
                    extras=[dict(ordinal=i) for i in range(2)]).encode(encoder)
    live = deepcopy(raw); live['schema'] = RUNTIME_SCHEMA
    live['target_counter_removal'] = dict(target={'card':20,'generation':2}, selected={})
    live_actions = [dict(kind='SelectTargetCounter', counter=kind) for kind in ('PlusOne','Hexproof')]
    runtime = Atomic(live, live_actions, (0,)).encode(encoder)
    assert_model_inputs_equal(replay, runtime)
    assert local_rows(runtime)[0] != local_rows(runtime)[1]
    reordered = Atomic(live, live_actions[::-1], (1,)).encode(encoder)
    assert local_rows(reordered) == local_rows(runtime)[::-1]


def test_unknown_modes_remain_in_legal_candidates_and_have_explicit_missingness():
    encoder = NativeEncoder(catalog([]))
    raw = board(); raw['decision'] = 'spell_mode'
    actions = [dict(kind='ChooseMode', mode=i, _choice_semantics=arena_mode_semantics(987654321+i))
               for i in range(2)]
    record = Atomic(raw, actions, (1,)).encode(encoder)
    assert len(record.roles) == 2 and record.action == 1
    assert all(row['status'] == 'unknown' and row['key'] is None for row in record.semantic_audit)


def test_verified_activated_abilities_ignore_slots_and_preserve_provenance():
    name = 'Kaito, Bane of Nightmares'
    encoder = NativeEncoder(catalog([name]))
    raw = board(name); raw['decision'] = 'priority'
    groups, slots = (174524, 174525, 174526), (0, 2, 3)
    actions = [dict(kind='AnnounceActivate', card=20, counter_payment={},
                    ability=dict(namespace='arena', group_id=g, unique_id=100+i))
               for i, g in enumerate(groups)]
    replay = Atomic(raw, actions, (1,), extras=[dict(ordinal=i) for i in range(3)]).encode(encoder)
    live = deepcopy(raw); live['schema'] = RUNTIME_SCHEMA
    runtime_actions = [dict(kind='AnnounceActivate', card=20, counter_payment={}, ability=slot)
                       for slot in slots]
    runtime = Atomic(live, runtime_actions, (1,)).encode(encoder)
    assert_model_inputs_equal(replay, runtime)
    assert len({tuple(row.items()) for row in local_rows(runtime)}) == 3
    np.testing.assert_array_equal(replay.ability_group_ids, groups)
    np.testing.assert_array_equal(replay.ability_unique_ids, [100, 101, 102])
    reverse = Atomic(live, runtime_actions[::-1], (1,)).encode(encoder)
    assert local_rows(reverse) == local_rows(runtime)[::-1]


def test_intrinsic_mana_shortcut_matches_replay_and_keeps_color_identity():
    encoder = NativeEncoder(catalog(['Island', 'Watery Grave']))
    raw = board('Island'); raw['decision'] = 'priority'
    raw['objects'][0].update(kinds=2, abilities=None, granted_subtypes={})
    arena = dict(kind='AnnounceMana', card=20, counter_payment={}, production=[None]*6,
                 ability=dict(namespace='arena', group_id=1002, unique_id=123))
    replay = Atomic(raw, [arena], (0,)).encode(encoder)
    live = deepcopy(raw); live['schema'] = RUNTIME_SCHEMA
    runtime = Atomic(live, [dict(kind='TapMana', card=20)], (0,)).encode(encoder)
    assert_model_inputs_equal(replay, runtime)
    np.testing.assert_array_equal(replay.ability_group_ids, [1002])
    # The reserved mana slot is color-bound even when it is not the first
    # printed basic-land subtype of the permanent.
    raw['objects'][0]['card'] = 'Watery Grave'
    arena['ability']['group_id'] = 1003
    replay_black = Atomic(raw, [arena], (0,)).encode(encoder)
    live = deepcopy(raw); live['schema'] = RUNTIME_SCHEMA
    runtime_black = Atomic(live, [dict(kind='AnnounceMana', card=20, ability=65532,
                          counter_payment={}, production=[0, 0, 1, 0, 0, 0])], (0,)).encode(encoder)
    assert_model_inputs_equal(replay_black, runtime_black)
    assert local_rows(replay) != local_rows(replay_black)


@pytest.mark.parametrize('kind', ['TapMana', 'AnnounceMana', 'ActivateMana'])
def test_unresolved_live_mana_actions_keep_valid_features_and_original_response(kind):
    raw = board('Island'); raw.update(schema=RUNTIME_SCHEMA, decision='priority')
    # An evaluated ability-removal state deliberately prevents asserting the
    # ordinary printed intrinsic ability. Unknown identity must remain usable.
    raw['objects'][0].update(kinds=2, abilities=[], granted_subtypes={})
    action = dict(kind=kind, card=20)
    if kind != 'TapMana':
        action.update(ability=65535, counter_payment={}, production=[0, 1, 0, 0, 0, 0])
    if kind == 'ActivateMana':
        action['payment'] = {}
    original = deepcopy(action)
    normalized, _, _, audit = native_action_features.normalize(raw, action, {})
    assert set(normalized) == {'kind', 'card', 'ability', 'counter_payment', 'production'}
    assert normalized['kind'] == 'AnnounceMana'
    assert audit['key'] is None and audit['status'] == 'unmapped'
    encoder = NativeEncoder(catalog(['Island']))
    record = Atomic(raw, [action, dict(kind='Pass')], (0,)).encode(encoder)
    assert len(record.roles) == 2 and record.action == 0
    assert record.semantic_audit[0]['key'] is None
    assert action == original
