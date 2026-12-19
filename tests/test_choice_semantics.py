"""Live mode and counter meanings are independent of offer order."""
from copy import deepcopy

import pytest

from patchwork_automaton.hartford.choice_semantics import (
    manifest, runtime_counter_quantities, runtime_counter_semantics,
    runtime_mode_semantics, semantic_keys,
)


def abrade_view():
    # Text/slots from pinned engine src/card_definitions/soc/abrade.rs.
    return dict(announcing=dict(source=dict(card='Abrade', object=dict(card=41))),
                mode_choices=[dict(mode=0, text='Abrade deals 3 damage to target creature.'),
                              dict(mode=1, text='Destroy target artifact.')])


def test_live_abrade_modes_have_distinct_keys():
    raw = abrade_view()
    live = [runtime_mode_semantics(raw, dict(kind='ChooseMode', mode=i)) for i in (0, 1)]
    assert [row['key'] for row in live] == ['mode:~ deals 3 damage to target creature.',
                                            'mode:destroy target artifact.']
    assert all(row['key'] in semantic_keys() for row in live)
    assert all(row['status'] == 'mapped' for row in live)
    assert all(row['additional_mana'] == (0,) * 7 and row['additional_mana_known'] for row in live)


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
    raw['mode_choices'] = [dict(mode=0, text='Counter a spell and copy a permanent')]
    assert runtime_mode_semantics(raw, dict(kind='ChooseMode', mode=0))['key'] is None
    assert runtime_mode_semantics(raw, dict(kind='Pass')) is None


def test_spree_cost_is_separate_from_effect_and_matches_live_additional_mana():
    action = dict(kind='ChooseMode', mode=2)
    raw = dict(mode_choices=[dict(mode=2, text='+ {1} — Destroy target artifact.',
                                 additional_mana=dict(generic=1, colored=[0] * 6))])
    live = runtime_mode_semantics(raw, action)
    free = runtime_mode_semantics(abrade_view(), dict(kind='ChooseMode', mode=1))
    assert live['key'] == free['key']
    assert live['additional_mana'] == (1, 0, 0, 0, 0, 0, 0)
    assert free['additional_mana'] == (0,) * 7
    raw['mode_choices'][0]['additional_mana']['generic'] = 2
    assert runtime_mode_semantics(raw, action)['additional_mana'] is None


def test_fixed_mode_costs_preserve_generic_colored_and_colorless_requirements():
    raw = dict(mode_choices=[dict(mode=0, text='Destroy target artifact.',
        additional_mana=dict(generic=2, colored=[0, 1, 0, 0, 0, 3]))])
    live = runtime_mode_semantics(raw, dict(kind='ChooseMode', mode=0))
    assert live['additional_mana'] == (2, 0, 1, 0, 0, 0, 3)


@pytest.mark.parametrize('cost', [
    dict(generic=1, colored=[1] * 5),
    dict(generic=True, colored=[0] * 6),
    dict(generic=0, colored=[-1] * 6),
    dict(generic=-1, colored=[0] * 6),
])
def test_unsupported_or_invalid_cost_is_unknown_instead_of_zero(cost):
    raw = abrade_view()
    raw['mode_choices'][0]['additional_mana'] = cost
    result = runtime_mode_semantics(raw, dict(kind='ChooseMode', mode=0))
    assert result['key'] is not None
    assert result['additional_mana'] is None and not result['additional_mana_known']


def test_counter_names_and_synonyms_resolve_without_ordinals():
    live = [runtime_counter_semantics(dict(kind='SelectTargetCounter', counter=kind))
            for kind in ('Hexproof', 'PlusOne', 'P1P1')]
    assert [row['key'] for row in live] == ['counter:hexproof', 'counter:plus_one', 'counter:plus_one']
    assert all(row['status'] == 'mapped' for row in live)


def test_unknown_counter_names_stay_explicit_and_inputs_are_not_mutated():
    action = dict(kind='ChooseSourceCounterKind', counter='FutureCounter')
    before = deepcopy(action)
    assert runtime_counter_semantics(action)['status'] == 'unknown'
    assert action == before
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
