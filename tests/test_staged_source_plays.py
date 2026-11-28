from collections import namedtuple
from types import MappingProxyType

import pytest

from patchwork_automaton.errors import UnsupportedInteraction
from patchwork_automaton.neural.standard_features import FIELDS, StandardEncoder
from patchwork_automaton.replay import runtime_227 as staged
from patchwork_automaton.replay.hartford_native_features import LOCAL_FLAGS, LOCAL_NUMBERS, NativeEncoder


PERMANENTS = 'GraveyardOrOutsidePermanent'
FINALITY = 'GraveyardArtifactCreatureFinality'
SOURCE = MappingProxyType({'card': 92, 'generation': 3})
CAST = dict(kind='AnnounceSourceGraveyard', card=63, source=SOURCE,
            play_kind=PERMANENTS, face='Normal', flash_surcharge=False)
RAW = dict(schema=227, catalogue=staged.CATALOGUE, action_contract=staged.ACTION_CONTRACT,
           actor='P0', turn=7, decision='priority', exiled_copy_grants=[], source_play_uses=[])


def test_frozen_encoder_retains_engine_response_and_both_card_roles():
    response = object()
    view = namedtuple('View', 'native')(RAW)
    _, choices, _, extras, *_ = NativeEncoder.prepare(None, view, choices=[(response, CAST)])
    saved_response, projected = choices[0]
    assert saved_response is response
    assert projected['kind'] == 'PlayGraveyardPermanent'
    assert set(projected) == {'kind', *FIELDS[projected['kind']]}
    roles = StandardEncoder.action_roles(None, projected)
    assert (roles['card'], roles['attacker']) == (63, 92)
    assert extras[0]['runtime.AnnounceGraveyardPaid']
    assert set(extras[0]) <= set(LOCAL_FLAGS) | set(LOCAL_NUMBERS)


def test_spell_faces_and_once_per_turn_land_keep_their_meanings():
    flags = staged.project_action(dict(CAST, play_kind=FINALITY, flash_surcharge=True))[1]
    assert set(flags) == {'runtime.AnnounceGraveyardPaid', 'runtime.AnnounceGraveyardFinality',
                          'runtime.AnnounceGraveyardFlashSurcharge'}
    assert staged.project_action(dict(CAST, face='Back'))[1]['runtime.AnnounceGraveyardBack']
    rooms = [staged.project_action(dict(CAST, face=face))[1] for face in ('RoomLeft', 'RoomRight')]
    assert all(row['runtime.AnnounceGraveyardRoom'] for row in rooms)
    assert [row['ordinal'] for row in rooms] == [0, 1]
    land = dict(kind='PlaySourceGraveyardLand', card=63, source=SOURCE, play_kind=PERMANENTS)
    assert staged.project_action(land) == (dict(kind='PlayGraveyardPermanent', card=63,
                                                permission=SOURCE, permanent_type='Land'), {})
    with pytest.raises(UnsupportedInteraction):
        staged.project_action(dict(land, play_kind=FINALITY))
    with pytest.raises(UnsupportedInteraction):
        staged.project_action(dict(CAST, new_option=True))


def test_current_turn_permission_receipt_is_valid_after_spending_source():
    receipt = dict(source=SOURCE, kind=PERMANENTS, turn=7)
    assert staged.context(dict(RAW, source_play_uses=[receipt])) == staged.context(RAW)
    for bad in (dict(receipt, turn=6), dict(receipt, kind='Unknown'), dict(receipt, source={'card': 92})):
        with pytest.raises(UnsupportedInteraction, match='source_play_uses'):
            staged.context(dict(RAW, source_play_uses=[bad]))
    with pytest.raises(UnsupportedInteraction, match='exiled_copy_grants'):
        staged.context(dict(RAW, exiled_copy_grants=[{}]))
