from copy import deepcopy

import pytest

from patchwork_automaton.neural.compact_identity import IdentityEncoder, PackedBuilder
from patchwork_automaton.neural.compact_standard import restore
from patchwork_automaton.replay.arena_hartford import UnsupportedDecision, make_record


def _card(instance, group, zone, kind, **fields):
    return dict(instanceId=instance, grpId=group, zoneId=zone, type="GameObjectType_Card",
                ownerSeatId=1, controllerSeatId=1, cardTypes=[f"CardType_{kind}"], **fields)


def _offer(kind, instance, group, **fields):
    return dict(actionType=f"ActionType_{kind}", instanceId=instance, grpId=group,
                facetId=instance, **fields)


def _opening():
    mapping = {100: "Island", 101: "Opt", 102: "Shock"}
    opening = dict(
        match_id="test-match", game_state_id=9, seat=1, selected=2,
        choices=[
            _offer("Cast", 11, 101, manaCost=[dict(color=["ManaColor_Blue"], count=1)]),
            _offer("Cast", 12, 102, manaCost=[dict(color=["ManaColor_Red"], count=1)]),
            _offer("Play", 10, 100),
            dict(actionType="ActionType_Pass"),
        ],
        observation=dict(
            turnInfo=dict(turnNumber=1, phase="Phase_Main1", activePlayer=1,
                          decisionPlayer=1, priorityPlayer=1),
            players=[dict(systemSeatNumber=seat, lifeTotal=20) for seat in (1, 2)],
            zones=[
                dict(zoneId=5, type="ZoneType_Hand", ownerSeatId=1, objectCount=3,
                     objectInstanceIds=[10, 11, 12]),
                dict(zoneId=6, type="ZoneType_Hand", ownerSeatId=2, objectCount=7),
                dict(zoneId=7, type="ZoneType_Library", ownerSeatId=1, objectCount=53),
                dict(zoneId=8, type="ZoneType_Library", ownerSeatId=2, objectCount=53),
                dict(zoneId=9, type="ZoneType_Battlefield", objectCount=0),
                dict(zoneId=10, type="ZoneType_Stack", objectCount=0),
            ],
            gameObjects=[
                _card(10, 100, 5, "Land", subtypes=["SubType_Island"]),
                _card(11, 101, 5, "Instant", color=["CardColor_Blue"]),
                _card(12, 102, 5, "Instant", color=["CardColor_Red"]),
            ],
            annotations=[],
        ),
    )
    return opening, mapping


def _kinds(record, encoder):
    candidates = restore(record)["candidates"]
    return [encoder.actions[index] for index in candidates[:, :len(encoder.actions)].argmax(axis=1)]


def test_opening_priority_drops_unpayable_ui_casts():
    decision, mapping = _opening()
    encoder = IdentityEncoder()
    record = make_record(decision, mapping, encoder=encoder)
    assert encoder.actions[record.kind] == "PlayLand"
    assert _kinds(record, encoder) == ["PlayLand", "Pass"]
    assert record.action == 0
    assert record.identity_roles[record.action, 0] > 0
    builder = PackedBuilder()
    builder.append(record)
    assert builder.finish()["action_splits"].tolist() == [0, 2]

    decision["selected"] = 0
    with pytest.raises(UnsupportedDecision, match="selected_cast_unpayable"):
        make_record(decision, mapping, encoder=encoder)


def test_basic_land_funds_only_the_matching_cast_and_retains_tap_mana():
    decision, mapping = _opening()
    observation = decision["observation"]
    observation["gameObjects"][0]["zoneId"] = 9
    observation["zones"][0].update(objectCount=2, objectInstanceIds=[11, 12])
    observation["zones"][4].update(objectCount=1, objectInstanceIds=[10])
    observation["annotations"].append(dict(
        type=["AnnotationType_EnteredZoneThisTurn"], affectorId=9, affectedIds=[10]))
    decision["choices"][2] = _offer(
        "Activate_Mana", 10, 100, abilityGrpId=1002,
        manaPaymentOptions=[dict(mana=[dict(color="ManaColor_Blue", count=1)])],
    )
    decision["selected"] = 0

    encoder = IdentityEncoder()
    record = make_record(decision, mapping, encoder=encoder)
    assert encoder.actions[record.kind] == "AnnounceCast"
    assert _kinds(record, encoder) == ["AnnounceCast", "TapMana", "Pass"]
    assert record.action == 0
    assert record.identity_roles[1, 0] > 0

    changed = deepcopy(decision)
    changed["choices"][1]["autoTapSolution"] = {"autoTapActions": [{}]}
    with pytest.raises(UnsupportedDecision, match="unmodeled_cast_payment"):
        make_record(changed, mapping, encoder=encoder)

    decision["choices"][2]["abilityGrpId"] = 1001
    with pytest.raises(UnsupportedDecision, match="unsupported_mana_ability"):
        make_record(decision, mapping, encoder=encoder)
