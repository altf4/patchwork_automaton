"""Exercise the numerical policy inputs with synthetic live RustMage views."""
from copy import deepcopy
from types import SimpleNamespace

import numpy as np
import pytest

from patchwork_automaton.core import Handle, Response
from patchwork_automaton.neural.rustmage_observation import learning_observation
from patchwork_automaton.hartford import native_action_features
from patchwork_automaton.hartford.card_vocabulary import normalize_runtime_counters
from patchwork_automaton.hartford.hartford_native_features import (
    NODE_COUNTERS, NativeEncoder, _BaseEncoder, catalog, pack,
)
from patchwork_automaton.hartford.runtime_213 import RUNTIME_SCHEMA


def board(name='Abrade'):
    return dict(
        schema=RUNTIME_SCHEMA, revision=0, actor='P0', viewer='P0', active='P0',
        decision='priority', turn=4, step='Main1', outcome=None, actions=[],
        players=[dict(life=20, hand_count=4, library_count=50, poison_counters=0,
                      mana=[0] * 6, counters={}) for _ in range(2)],
        objects=[dict(id=20, card=name, name=name, zone='Battlefield', controller='P0',
                      kinds=0, colors=0, keywords=0, tapped=False, counters={})],
        announcing=dict(card=20, source_card=name), stack=[], waiting_triggers=[], blocks=[],
    )


def encode(encoder, raw, actions, index=0):
    view = dict(raw, actions=actions)
    match = SimpleNamespace(session='test', handle=Handle('rustmage', 'game', 'test'),
                            _raw=lambda _: view)
    observation = learning_observation(match, view['actor'])
    choices = tuple((Response(f'action:{i}'), action) for i, action in enumerate(actions))
    record = encoder.encode(observation, choices=choices).arrays['_compact']
    record.action = index
    record.kind = encoder.actions.index(actions[index]['kind'])
    return record


def local_rows(record):
    splits, columns, values = record.local
    return [dict(zip(columns[a:b].tolist(), values[a:b].tolist(), strict=True))
            for a, b in zip(splits[:-1], splits[1:], strict=True)]


def test_abrade_modes_have_distinct_order_independent_features():
    encoder = NativeEncoder(catalog(['Abrade']))
    raw = board()
    raw['decision'] = 'spell_mode'
    raw['mode_choices'] = [dict(mode=17, text='Abrade deals 3 damage to target creature.'),
                           dict(mode=9, text='Destroy target artifact.')]
    actions = [dict(kind='ChooseMode', mode=i) for i in (17, 9)]
    record = encode(encoder, raw, actions)
    assert local_rows(record)[0] != local_rows(record)[1]
    reordered = encode(encoder, raw, actions[::-1], 1)
    assert local_rows(reordered) == local_rows(record)[::-1]
    arrays = pack([record, reordered])
    assert all(not value.dtype.hasobject for value in arrays.values())


def test_named_counter_choice_uses_remaining_inventory():
    encoder = NativeEncoder(catalog([]))
    raw = board('Forest')
    raw['decision'] = 'target_counter_removal'
    raw['objects'][0]['counters'].update(plus_one=4, named=[['Hexproof', 1]])
    raw['target_counter_removal'] = dict(target={'card': 20, 'generation': 2}, selected={'plus_one': 1})
    actions = [dict(kind='SelectTargetCounter', counter=kind) for kind in ('PlusOne', 'Hexproof')]
    record = encode(encoder, raw, actions)
    assert [row['available_count'] for row in record.semantic_audit] == [3, 1]
    assert local_rows(record)[0] != local_rows(record)[1]
    reordered = encode(encoder, raw, actions[::-1], 1)
    assert local_rows(reordered) == local_rows(record)[::-1]


def test_unknown_modes_remain_in_legal_candidates_and_have_explicit_missingness():
    encoder = NativeEncoder(catalog([]))
    raw = board()
    raw['decision'] = 'spell_mode'
    actions = [dict(kind='ChooseMode', mode=i) for i in range(2)]
    record = encode(encoder, raw, actions, 1)
    assert len(record.roles) == 2 and record.action == 1
    assert all(row['status'] == 'unknown' and row['key'] is None for row in record.semantic_audit)


def test_verified_activated_abilities_are_independent_of_offer_order():
    name = 'Kaito, Bane of Nightmares'
    encoder = NativeEncoder(catalog([name]))
    raw = board(name)
    actions = [dict(kind='AnnounceActivate', card=20, counter_payment={}, ability=slot)
               for slot in (0, 2, 3)]
    record = encode(encoder, raw, actions, 1)
    assert len({tuple(row.items()) for row in local_rows(record)}) == 3
    reverse = encode(encoder, raw, actions[::-1], 1)
    assert local_rows(reverse) == local_rows(record)[::-1]


def test_intrinsic_mana_shortcut_matches_reserved_slot_and_keeps_color_identity():
    encoder = NativeEncoder(catalog(['Island', 'Watery Grave']))
    raw = board('Watery Grave')
    raw['objects'][0].update(kinds=2, abilities=None, granted_subtypes={})
    tap = encode(encoder, raw, [dict(kind='TapMana', card=20)])
    blue = encode(encoder, raw, [dict(kind='AnnounceMana', card=20, ability=65533,
                                    counter_payment={}, production=[0, 1, 0, 0, 0, 0])])
    black = encode(encoder, raw, [dict(kind='AnnounceMana', card=20, ability=65532,
                                     counter_payment={}, production=[0, 0, 1, 0, 0, 0])])
    assert local_rows(tap) == local_rows(blue)
    assert local_rows(blue) != local_rows(black)


def test_runtime_named_counter_facts_have_matching_features():
    counters = dict(plus_one=1, named=[['Charge', 3], ['Time', 4]])
    assert normalize_runtime_counters(counters) == dict(plus_one=1, charge=3, time=4)
    assert 'charge' in NODE_COUNTERS and 'time' in NODE_COUNTERS
    left = _BaseEncoder.entity_row(dict(counters=dict(plus_one=3)), 0)
    right = _BaseEncoder.entity_row(dict(counters=dict(plus_one=None)), 0)
    assert left != right


def test_player_poison_and_energy_reach_node_features():
    raw = board()
    encoder = NativeEncoder(catalog([]))
    actions = [dict(kind='Pass'), dict(kind='ChooseTarget', target={'Player': 'P1'})]
    empty = encode(encoder, raw, actions)
    raw['players'][0]['poison_counters'] = 4
    raw['players'][1]['other_counters'] = [dict(kind='Energy', count=8)]
    first = encode(encoder, raw, actions)
    assert not np.array_equal(first.nodes[2], empty.nodes[2])
    raw['players'][1].pop('other_counters')
    raw['players'][1]['counters'] = dict(named=[['Energy', 8]])
    second = encode(encoder, raw, actions)
    for left, right in zip(first.nodes, second.nodes, strict=True):
        np.testing.assert_array_equal(left, right)


def test_stack_targets_reach_policy_edges():
    raw = board()
    raw['objects'].append(dict(id=30, name='Opt', card='Opt', zone='Stack',
                               controller='P0', kinds=0, colors=0, keywords=0, counters={}))
    raw['stack'] = [dict(id=30, card=30, source_card='Opt',
                         targets=[dict(group=1, target={'Card': 20})])]
    actions = [dict(kind='Pass'), dict(kind='ChooseTarget', target={'Stack': 30})]
    encoder = NativeEncoder(catalog(['Opt']))
    assert any(edge[2] == 2 for edge in encode(encoder, raw, actions).edges)
    raw['stack'][0]['targets'] = []
    assert not any(edge[2] == 2 for edge in encode(encoder, raw, actions).edges)


@pytest.mark.parametrize('kind', ['TapMana', 'AnnounceMana', 'ActivateMana'])
def test_unresolved_live_mana_actions_keep_valid_features_and_original_response(kind):
    raw = board('Island')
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
    record = encode(encoder, raw, [action, dict(kind='Pass')])
    assert len(record.roles) == 2 and record.action == 0
    assert record.semantic_audit[0]['key'] is None
    assert action == original
