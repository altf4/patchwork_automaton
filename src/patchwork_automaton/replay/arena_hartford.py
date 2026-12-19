"""Project a limited set of Arena priority decisions into Hartford inputs.

Arena offers UI actions, some of which cannot legally finish. This pilot
admits early own-main-phase decisions with basic-land battlefields, normal
land plays, pass, basic mana abilities, and fixed-cost untargeted spells.
Its candidate set comes from checked Arena offers.
"""

import csv
from dataclasses import replace
import json
from math import expm1
from pathlib import Path
from types import SimpleNamespace

from ..backends.rustmage import OBSERVATION_SCHEMA
from ..core import Handle
from ..neural import card_traits, identity_features
from ..neural.rustmage_observation import learning_observation


ADAPTER_VERSION = "arena-hartford-basic-priority-v1"

COLORS = ("White", "Blue", "Black", "Red", "Green", "Colorless")
TYPES = ("Creature", "Land", "Sorcery", "Instant", "Artifact", "Enchantment",
         "Planeswalker", "Kindred", "Battle")
BASIC_MANA = dict(zip(("Plains", "Island", "Swamp", "Mountain", "Forest"), COLORS))
INTRINSIC_MANA = dict(zip(COLORS[:5], range(1001, 1006)))
PLAYER_IDS = {1: "P0", 2: "P1"}
ZONES = {f"ZoneType_{name}": name for name in
         ("Hand", "Battlefield", "Graveyard", "Exile", "Command")}
MAIN_PHASES = {"Phase_Main1": "Main1", "Phase_Main2": "Main2"}
ENTERED_ZONE = "AnnotationType_EnteredZoneThisTurn"
TRAIT_INDEX = {name: index for index, name in enumerate(card_traits.FEATURE_NAMES)}
KEYWORDS = [index for name, index in TRAIT_INDEX.items() if name.startswith("keyword.")]
CAST_FLAGS = ("alternate_face", "x_cost", "hybrid_cost", "phyrexian_cost",
              "snow_cost", "other_cost_symbol", "modal", "nonmana_additional_cost",
              "cost_reduction")
CAST_FIELDS = {"actionType", "grpId", "instanceId", "facetId", "manaCost",
               "shouldStop", "autoTapSolution", "highlight"}
LAND_FIELDS = {"actionType", "grpId", "instanceId", "facetId", "shouldStop", "highlight"}


class UnsupportedDecision(ValueError):
    """A recorded decision outside this projection's validated scope."""

    def __init__(self, reason):
        super().__init__(reason)
        self.reason = reason


def _canonical(name):
    return card_traits.ALIASES.get(name, name)


def load_card_map(csv_path, scryfall_path=None):
    """Read Arena identities from 17Lands and an optional Scryfall ID index."""
    mapping = {}
    with Path(csv_path).open(encoding="utf-8-sig", newline="") as file:
        for row in csv.DictReader(file):
            arena_id, name = int(row["id"]), _canonical(row["name"])
            if mapping.setdefault(arena_id, name) != name:
                raise ValueError(f"Conflicting 17Lands names for Arena ID {arena_id}")
    if scryfall_path is not None:
        for key, row in json.loads(Path(scryfall_path).read_bytes()).items():
            arena_id = int(key)
            name = _canonical(row["name"])
            previous = mapping.get(arena_id)
            faces = tuple(map(_canonical, row["name"].split(" // ")))
            if previous is None:
                mapping[arena_id] = name
            elif previous != name and previous not in faces:
                # A conflicting identity would silently corrupt features and labels.
                del mapping[arena_id]
    return mapping


def _flags(values, prefix, vocabulary):
    names = {value.removeprefix(prefix) for value in values}
    if names.difference(vocabulary):
        raise UnsupportedDecision("unsupported_object_type_or_color")
    return sum(1 << i for i, name in enumerate(vocabulary) if name in names)


def _stat(obj, name):
    value = obj.get(name, 0)
    return value.get("value", 0) if isinstance(value, dict) else value


def _mana_pool(player):
    if player.get("hasManaRestrictions"):
        raise UnsupportedDecision("unsupported_mana_pool")
    pool = [0] * len(COLORS)
    for unit in player.get("manaPool", ()):
        color = unit.get("color", "").removeprefix("ManaColor_")
        count = unit.get("count")
        if color not in COLORS or unit.get("specs") or type(count) is not int or count < 1:
            raise UnsupportedDecision("unsupported_mana_pool")
        pool[COLORS.index(color)] += count
    return pool


def _objects(by_id, zones, actor, mapping, entered_battlefield):
    result = {}
    for zone in zones.values():
        name = ZONES.get(zone["type"])
        if name is None or (name == "Hand" and zone.get("ownerSeatId") != actor):
            continue
        ids = zone.get("objectInstanceIds", ())
        if len(ids) != zone["objectCount"]:
            raise UnsupportedDecision("incomplete_visible_zone")
        for instance in ids:
            obj = by_id.get(instance)
            if (obj is None or obj.get("zoneId") != zone["zoneId"]
                    or obj.get("isFacedown") or obj.get("isCopy")
                    or obj.get("type") != "GameObjectType_Card"):
                raise UnsupportedDecision("unsupported_visible_object")
            card = mapping.get(obj.get("grpId"))
            traits = card_traits.TRAITS.get(card)
            if traits is None or not traits[TRAIT_INDEX["implemented"]]:
                raise UnsupportedDecision("unmapped_or_unimplemented_card")
            controller = PLAYER_IDS.get(obj.get("controllerSeatId"))
            if controller is None:
                raise UnsupportedDecision("unsupported_object_controller")
            if name == "Battlefield" and (
                card not in BASIC_MANA or obj.get("controllerSeatId") != obj.get("ownerSeatId")
            ):
                raise UnsupportedDecision("nonbasic_battlefield")
            kinds = _flags(obj.get("cardTypes", ()), "CardType_", TYPES)
            if card in BASIC_MANA and (
                kinds != 2 or f"SubType_{card}" not in obj.get("subtypes", ())
            ):
                raise UnsupportedDecision("basic_land_identity_mismatch")
            result[instance] = dict(
                id=instance, card=card, name=card, zone=name, controller=controller,
                kinds=kinds, colors=_flags(obj.get("color", ()), "CardColor_", COLORS),
                keywords=sum(1 << i for i, index in enumerate(KEYWORDS) if traits[index]),
                power=_stat(obj, "power"), toughness=_stat(obj, "toughness"),
                damage=_stat(obj, "damage"), tapped=bool(obj.get("isTapped")),
                summoning_sick=bool(obj.get("hasSummoningSickness")
                                    or (name == "Battlefield" and instance in entered_battlefield)),
            )
    return result


def _cast_cost(offer):
    cost = [0] * (len(COLORS) + 1)
    if "manaCost" not in offer:
        raise UnsupportedDecision("unsupported_cast_cost")
    for term in offer["manaCost"]:
        colors, count = term.get("color"), term.get("count")
        if (not colors or len(colors) != 1 or type(count) is not int or count < 1
                or not colors[0].startswith("ManaColor_")):
            raise UnsupportedDecision("unsupported_cast_cost")
        color = colors[0].removeprefix("ManaColor_")
        if color == "Generic":
            cost[-1] += count
        elif color in COLORS:
            cost[COLORS.index(color)] += count
        else:
            raise UnsupportedDecision("unsupported_cast_cost")
    return cost


def _printed_cost(traits):
    names = [f"cost_{color.lower()}" for color in COLORS] + ["generic_cost"]
    if any(not traits[TRAIT_INDEX[f"{name}.known"]] for name in names):
        raise UnsupportedDecision("unknown_printed_cost")
    return [round(expm1(5 * traits[TRAIT_INDEX[f"{name}.log"]])) for name in names]


def _cast(offer, obj, available):
    if obj["zone"] != "Hand" or obj["kinds"] & 2:
        raise UnsupportedDecision("unsupported_cast_origin")
    cost = _cast_cost(offer)
    traits = card_traits.TRAITS[obj["card"]]
    # Arena can offer a spell's announce UI even with no way to pay for it.
    # An auto-tap solution outside the basic mana budget shows that our scoped
    # payment reconstruction is insufficient, so discard the whole decision.
    residual = [available_color - required for available_color, required in zip(available, cost)]
    if min(residual) < 0 or sum(residual) < cost[-1]:
        if (offer.get("autoTapSolution") or traits[TRAIT_INDEX["cost_reduction"]]
                or traits[TRAIT_INDEX["phyrexian_cost"]]):
            raise UnsupportedDecision("unmodeled_cast_payment")
        return None
    if (offer.keys() - CAST_FIELDS or any(traits[TRAIT_INDEX[flag]] for flag in CAST_FLAGS)
            or cost != _printed_cost(traits)):
        raise UnsupportedDecision("unsupported_cast_option")
    descriptors = identity_features.catalogue()["cards"][obj["card"]]["spells"]
    if (len(descriptors) > 1 or any(spell["mode"] is not None or
            any(target["max"] for target in spell["targets"]) for spell in descriptors)):
        raise UnsupportedDecision("targeted_or_modal_cast")
    return {"kind": "AnnounceCast", "card": obj["id"]}


def _candidates(decision, objects, raw_objects, player):
    available = list(player["mana"])
    actor = PLAYER_IDS[decision["seat"]]
    untapped = {}
    for instance, obj in objects.items():
        if obj["zone"] == "Battlefield" and obj["controller"] == actor and not obj["tapped"]:
            color = BASIC_MANA[obj["card"]]
            untapped[instance] = color
            available[COLORS.index(color)] += 1
    actions = []
    picked = None
    tap_actions = set()
    for index, offer in enumerate(decision["choices"]):
        kind = offer["actionType"]
        instance = offer.get("instanceId")
        if kind == "ActionType_FloatMana":
            if index == decision["selected"]:
                raise UnsupportedDecision("selected_float_mana")
            continue
        if kind == "ActionType_Pass":
            action = {"kind": "Pass"}
        else:
            obj = objects.get(instance)
            if (obj is None or obj["controller"] != actor or offer.get("facetId") != instance
                    or offer.get("grpId") != raw_objects[instance]["grpId"]):
                raise UnsupportedDecision("unmatched_action_source")
            if kind == "ActionType_Play" and obj["zone"] == "Hand" and obj["kinds"] == 2:
                if offer.keys() - LAND_FIELDS or card_traits.TRAITS[obj["card"]][TRAIT_INDEX["alternate_face"]]:
                    raise UnsupportedDecision("unsupported_land_option")
                action = {"kind": "PlayLand", "card": instance}
            elif kind == "ActionType_Cast":
                action = _cast(offer, obj, available)
            elif kind == "ActionType_Activate_Mana" and instance in untapped:
                options = offer.get("manaPaymentOptions", ())
                expected = f"ManaColor_{untapped[instance]}"
                if (len(options) != 1 or len(options[0].get("mana", ())) != 1
                        or options[0]["mana"][0].get("color") != expected
                        or options[0]["mana"][0].get("count") != 1 or instance in tap_actions):
                    raise UnsupportedDecision("unsupported_mana_ability")
                if offer.get("abilityGrpId") != INTRINSIC_MANA[untapped[instance]]:
                    raise UnsupportedDecision("unsupported_mana_ability")
                action = {"kind": "TapMana", "card": instance}
                tap_actions.add(instance)
            else:
                raise UnsupportedDecision("unsupported_priority_option")
        if action is None:
            if index == decision["selected"]:
                raise UnsupportedDecision("selected_cast_unpayable")
            continue
        if action in actions:
            raise UnsupportedDecision("duplicate_candidate")
        if index == decision["selected"]:
            picked = len(actions)
        actions.append(action)
    if tap_actions != untapped.keys() or {"kind": "Pass"} not in actions:
        raise UnsupportedDecision("missing_priority_option")
    if picked is None:
        raise UnsupportedDecision("missing_selected_option")
    if len(actions) < 2:
        raise UnsupportedDecision("forced_decision")
    return actions, picked


def make_record(decision, mapping, *, encoder):
    """Encode one scoped Arena decision with the unchanged Hartford encoder."""
    observation = decision["observation"]
    turn = observation["turnInfo"]
    actor = decision["seat"]
    step = MAIN_PHASES.get(turn.get("phase"))
    if (step is None or turn.get("activePlayer") != actor or turn.get("priorityPlayer") != actor
            or turn.get("decisionPlayer") != actor or not 1 <= turn.get("turnNumber", 0) <= 4):
        raise UnsupportedDecision("outside_early_own_main_phase")
    zones = {zone["zoneId"]: zone for zone in observation["zones"]}
    if any(zone["objectCount"] for zone in zones.values()
           if zone["type"] in ("ZoneType_Stack", "ZoneType_Command", "ZoneType_Exile")):
        raise UnsupportedDecision("unsupported_stack_command_or_exile")
    entered_battlefield = set()
    for annotation in observation["annotations"]:
        if annotation["type"] != [ENTERED_ZONE]:
            raise UnsupportedDecision("persistent_effects")
        zone = zones[annotation["affectorId"]]
        if zone["type"] == "ZoneType_Battlefield":
            entered_battlefield.update(annotation["affectedIds"])
    counts = {(zone.get("ownerSeatId"), zone["type"]): zone["objectCount"]
              for zone in zones.values()}
    players = {}
    for player in observation["players"]:
        seat = player["systemSeatNumber"]
        hand = counts.get((seat, "ZoneType_Hand"))
        library = counts.get((seat, "ZoneType_Library"))
        if hand is None or library is None or player.get("lifeTotal", 0) <= 0:
            raise UnsupportedDecision("missing_player_state")
        players[seat] = dict(
            life=player["lifeTotal"], hand_count=hand, library_count=library,
            mana=_mana_pool(player), poison_counters=player.get("poisonCount", 0),
        )
    if set(players) != PLAYER_IDS.keys():
        raise UnsupportedDecision("missing_player_state")
    raw_objects = {obj["instanceId"]: obj for obj in observation["gameObjects"]}
    objects = _objects(raw_objects, zones, actor, mapping, entered_battlefield)
    actions, picked = _candidates(decision, objects, raw_objects, players[actor])
    raw = dict(
        schema=OBSERVATION_SCHEMA, revision=decision["game_state_id"],
        actor=PLAYER_IDS[actor], active=PLAYER_IDS[actor], decision="priority",
        turn=turn["turnNumber"], step=step, players=[players[1], players[2]],
        objects=list(objects.values()), actions=actions, stack=[], waiting_triggers=[], outcome=None,
    )
    match = SimpleNamespace(
        session="arena-replay", handle=Handle("rustmage", "game", decision["match_id"]),
        _raw=lambda _: raw,
    )
    observed = learning_observation(match, PLAYER_IDS[actor])
    choices = encoder.expand_options(observed.decision)
    if [action for _, action in choices] != actions:
        raise ValueError("Hartford priority candidate encoding reordered the Arena projection")
    record = encoder.encode(observed, choices=choices).arrays["_compact"]
    return replace(record, action=picked, kind=encoder.actions.index(actions[picked]["kind"]))
