"""Arena mode/counter meaning agrees with the live schema independently of order."""
from copy import deepcopy

import pytest

from patchwork_automaton.replay.choice_semantics import (
    arena_counter_semantics, arena_mode_mana, arena_mode_semantics,
    manifest, runtime_counter_quantities, runtime_counter_semantics,
    runtime_mode_semantics, semantic_keys,
)


def abrade_view():
    # Text/slots from pinned engine src/card_definitions/soc/abrade.rs.
    return dict(announcing=dict(source=dict(card='Abrade', object=dict(card=41))),
                mode_choices=[dict(mode=0, text='Abrade deals 3 damage to target creature.'),
                              dict(mode=1, text='Destroy target artifact.')])


def test_real_arena_mode_text_and_live_abrade_modes_share_meaning():
    raw = abrade_view()
    arena = [arena_mode_semantics(147052, 'Abrade'), arena_mode_semantics(22564, 'Abrade')]
    live = [runtime_mode_semantics(raw, dict(kind='ChooseMode', mode=i)) for i in (0, 1)]
    assert [row['key'] for row in arena] == [row['key'] for row in live]
    assert arena[0]['key'] != arena[1]['key']
    assert all(row['key'] in semantic_keys() for row in arena)
    assert [row['status'] for row in arena] == ['text_only', 'text_only']
    assert [row['status'] for row in live] == ['mapped', 'mapped']
    assert all(row['additional_mana'] == (0,) * 7 and row['additional_mana_known']
               for row in arena + live)


def test_candidate_reorder_and_noncontiguous_engine_mode_ids_preserve_identity():
    raw = abrade_view()
    original = runtime_mode_semantics(raw, dict(kind='ChooseMode', mode=1))
    raw['mode_choices'].reverse()
    assert runtime_mode_semantics(raw, dict(kind='ChooseMode', mode=1)) == original
    # Filtering can leave a single legal mode with its original nonzero slot.
    raw['mode_choices'] = [raw['mode_choices'][0]]
    assert runtime_mode_semantics(raw, dict(kind='ChooseMode', mode=1)) == original
    assert runtime_mode_semantics(raw, dict(kind='ChooseMode', mode=0))['key'] is None
    # The categorical meaning is not the engine's slot number either.
    raw['mode_choices'][0]['mode'] = 9
    assert runtime_mode_semantics(raw, dict(kind='ChooseMode', mode=9))['key'] == original['key']


def test_duplicate_mode_ids_and_unmatched_composite_text_stay_unknown():
    raw = abrade_view()
    raw['mode_choices'].append(dict(mode=0, text='Draw two cards.'))
    assert runtime_mode_semantics(raw, dict(kind='ChooseMode', mode=0))['status'] == 'unknown'
    # Pinned Three Steps Ahead uses composite engine modes; do not infer their
    # correspondence to several Arena atomic selections from the slot number.
    raw['mode_choices'] = [dict(mode=0, text='Counter a spell and copy a permanent')]
    assert runtime_mode_semantics(raw, dict(kind='ChooseMode', mode=0))['key'] is None
    assert arena_mode_semantics(987654321, 'Abrade')['status'] == 'unknown'
    assert runtime_mode_semantics(raw, dict(kind='Pass')) is None


def test_spree_cost_is_separate_from_effect_and_matches_live_additional_mana():
    arena = arena_mode_semantics(171743)  # '+ {o1} — Destroy target artifact.'
    raw = dict(mode_choices=[dict(mode=2, text='Destroy target artifact.',
                                 additional_mana=dict(generic=1, colored=[0] * 6))])
    live = runtime_mode_semantics(raw, dict(kind='ChooseMode', mode=2))
    free = arena_mode_semantics(22564)
    assert arena['key'] == live['key'] == free['key']
    assert arena['additional_mana'] == live['additional_mana'] == (1, 0, 0, 0, 0, 0, 0)
    assert free['additional_mana'] == (0,) * 7
    assert arena['additional_mana'] != free['additional_mana']


def test_fixed_mode_costs_preserve_generic_colored_and_colorless_requirements():
    costs = [dict(type='CostType_Mana', manaCost=dict(color=[f'ManaColor_{color}'], count=n))
             for color, n in [('Generic', 2), ('Blue', 1), ('Colorless', 3)]]
    assert arena_mode_mana(costs) == (2, 0, 1, 0, 0, 0, 3)
    mode = arena_mode_semantics(22564, mode_costs=costs)
    raw = dict(mode_choices=[dict(mode=0, text='Destroy target artifact.',
        additional_mana=dict(generic=2, colored=[0, 1, 0, 0, 0, 3]))])
    live = runtime_mode_semantics(raw, dict(kind='ChooseMode', mode=0))
    assert live['key'] == mode['key'] and live['additional_mana'] == mode['additional_mana']


@pytest.mark.parametrize('costs', [
    [dict(type='CostType_Mana', manaCost=dict(color=['ManaColor_White', 'ManaColor_Blue'], count=1))],
    [dict(type='CostType_Mana', manaCost=dict(color=['ManaColor_X'], count=1))],
    [dict(type='CostType_Life', lifeCost=dict(count=2))],
    [dict(type='CostType_Mana', manaCost=dict(color=['ManaColor_Blue'], count=-1))],
])
def test_unsupported_or_invalid_cost_is_unknown_instead_of_zero(costs):
    result = arena_mode_semantics(22564, mode_costs=costs)
    assert result['key'] is not None
    assert result['additional_mana'] is None and not result['additional_mana_known']
    # A display prefix must not hide an unsupported explicit cost component.
    spree = arena_mode_semantics(171743, mode_costs=costs)
    assert spree['additional_mana'] is None and not spree['additional_mana_known']


def test_recorded_counter_pair_types_match_runtime_counterkind_without_ordinals():
    # Capture1202 row158 offered Hexproof and +1/+1 on object325. The response
    # selected +1/+1; all33 captured SelectCounters replies choose exactlyone.
    offers = [dict(instanceId=325, counterType='CounterType_Hexproof', count=1),
              dict(instanceId=325, counterType='CounterType_P1P1', count=1)]
    arena = [arena_counter_semantics(row['counterType']) for row in offers]
    live = [runtime_counter_semantics(dict(kind='SelectTargetCounter', counter=kind))
            for kind in ('Hexproof', 'PlusOne')]
    assert [row['key'] for row in arena] == [row['key'] for row in live]
    assert arena[0]['key'] != arena[1]['key']
    assert arena_counter_semantics(1)['key'] == live[1]['key']
    assert arena_counter_semantics('CounterType_P1P1')['key'] == arena_counter_semantics(1)['key']
    assert [arena_counter_semantics(row['counterType'])['key'] for row in reversed(offers)] == [row['key'] for row in reversed(live)]
    assert all(row['status'] == 'mapped' for row in arena + live)


def test_unknown_counter_names_stay_explicit_and_inputs_are_not_mutated():
    action = dict(kind='ChooseSourceCounterKind', counter='FutureCounter')
    before = deepcopy(action)
    assert runtime_counter_semantics(action)['status'] == 'unknown'
    assert action == before
    assert arena_counter_semantics(9999)['key'] is None
    assert arena_counter_semantics(True)['key'] is None
    assert runtime_counter_semantics(dict(kind='Pass')) is None


def test_complete_counter_allocations_preserve_all_quantities():
    action = dict(kind='ChooseCounterRemoval', counters=dict(plus_one=3, minus_one=0,
                  stun=1, named=[['Hexproof', 1], ['Charge', 2]]))
    before = deepcopy(action)
    assert runtime_counter_quantities(action) == dict(plus_one=3, stun=1, hexproof=1, charge=2)
    assert action == before
    assert runtime_counter_quantities(dict(kind='Pass')) is None
    with pytest.raises(ValueError, match='Invalid counter allocation'):
        runtime_counter_quantities(dict(kind='ChooseCounterRemoval', counters=dict(plus_one=-1)))


def test_manifest_and_exact_vocabulary_are_deterministic():
    keys = semantic_keys()
    assert keys == tuple(sorted(set(keys)))
    assert manifest()['metadata_sha256']
    assert manifest()['cost_order'] == ('generic', 'white', 'blue', 'black', 'red', 'green', 'colorless')
