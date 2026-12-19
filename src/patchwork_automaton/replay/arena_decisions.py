"""Extract recorded-seat Arena priority decisions from Untapped capture logs."""

from collections import Counter
from dataclasses import dataclass, field
import gzip
import json
from pathlib import Path
import re


SCHEMA_VERSION = "arena-priority-decisions-v1"
_HEADER = re.compile(
    r"^\[UnityCrossThreadLogger\][^\r\n]*?: "
    r"(GreToClientEvent|ClientToGremessage|MatchGameRoomStateChangedEvent)[ \t]*\r?\n",
    re.MULTILINE,
)
_ROOM = "MatchGameRoomStateChangedEvent"
_INBOUND = "GreToClientEvent"
_OUTBOUND = "ClientToGremessage"
_PRIORITY = "GREMessageType_ActionsAvailableReq"
_ACTION = "ClientMessageType_PerformActionResp"
_PASS = "ActionType_Pass"
# Numeric action types recorded by the server in UserActionTaken annotations.
_COMMITTED = {"ActionType_Cast": 1, "ActionType_Activate": 2, "ActionType_Play": 3}
_ACTION_IDENTITY = (
    "actionType", "grpId", "instanceId", "facetId", "abilityGrpId", "uniqueAbilityId",
    "alternativeGrpId", "alternativeSourceZcid", "sourceId", "selectionType",
    "selection", "manaCost", "manaPaymentConditions",
)
_ACTION_REFERENCE_FIELDS = {
    "instanceId", "facetId", "alternativeSourceZcid", "sourceId",
    "targetInstanceId", "srcInstanceId",
}
_PUBLIC = "Visibility_Public"
_PRIVATE = "Visibility_Private"
_COUNTER = "AnnotationType_Counter"
_ATTACHMENT = "AnnotationType_Attachment"
_ENTERED_ZONE = "AnnotationType_EnteredZoneThisTurn"
_PLAYER_FIELDS = (
    "systemSeatNumber", "lifeTotal", "startingLifeTotal", "status", "maxHandSize",
    "turnNumber", "mulliganCount", "teamId", "controllerSeatId", "controllerType",
    "poisonCount",
)
# These fields describe the object itself. GRE also sends UI art/skin metadata,
# hidden instance references, and assorted rendering fields.
_OBJECT_FIELDS = (
    "instanceId", "grpId", "type", "visibility", "ownerSeatId", "controllerSeatId",
    "zoneId", "cardTypes", "subtypes", "superTypes", "color", "power", "toughness",
    "isTapped", "hasSummoningSickness", "loyalty", "loyaltyUsed", "damage",
    "attackState", "blockState", "isCopy", "isFacedown", "uniqueAbilities",
)
_FACEDOWN_IDENTITY_FIELDS = ("grpId", "subtypes", "superTypes", "uniqueAbilities")


def _blocks(log):
    decoder = json.JSONDecoder()
    for header in _HEADER.finditer(log):
        start = header.end()
        while start < len(log) and log[start] in " \t\r\n":
            start += 1
        try:
            data, _ = decoder.raw_decode(log, start)
        except ValueError:
            data = None
        yield header[1], data if isinstance(data, dict) else None


def _room_identity(block, player):
    cfg = block.get("matchGameRoomStateChangedEvent", {}).get(
        "gameRoomInfo", {}
    ).get("gameRoomConfig", {})
    match = cfg.get("matchId")
    seats = {
        item.get("systemSeatId") for item in cfg.get("reservedPlayers", [])
        if item.get("userId") == player and item.get("systemSeatId") in (1, 2)
    }
    if isinstance(match, str) and match and len(seats) == 1:
        return match, seats.pop()
    return None


def _visible(item, seat):
    visibility = item.get("visibility")
    return visibility == _PUBLIC or (
        visibility == _PRIVATE and seat in item.get("viewers", [])
    )


def _fields(item, names):
    return {name: item[name] for name in names if name in item}


def _details(annotation, name):
    for detail in annotation.get("details", []):
        if detail.get("key") == name:
            values = detail.get("valueInt32", [])
            return values[0] if len(values) == 1 else None
    return None


def _visible_action_references(value, visible):
    if isinstance(value, dict):
        return {
            key: _visible_action_references(item, visible)
            for key, item in value.items()
            if key not in _ACTION_REFERENCE_FIELDS or isinstance(item, int) and item in visible
        }
    if isinstance(value, list):
        return [_visible_action_references(item, visible) for item in value]
    return value


def _combat_fields(item, visible):
    fields = {}
    for key in ("attackInfo", "blockInfo"):
        if key not in item:
            continue
        info = item[key]
        result = _fields(info, ("damageAssigned",))
        if info.get("targetId") in visible:
            result["targetId"] = info["targetId"]
        if "attackerIds" in info:
            result["attackerIds"] = [i for i in info["attackerIds"] if i in visible]
        for order in ("orderedAttackers", "orderedBlockers"):
            if order in info:
                result[order] = [
                    {"instanceId": relation["instanceId"]} for relation in info[order]
                    if relation.get("instanceId") in visible
                ]
        fields[key] = result
    return fields


@dataclass
class _State:
    number: int
    state_id: int | None = None
    turn: dict = field(default_factory=dict)
    players: dict = field(default_factory=dict)
    zones: dict = field(default_factory=dict)
    objects: dict = field(default_factory=dict)
    persistent: dict = field(default_factory=dict)

    def apply(self, state):
        self.state_id = state["gameStateId"]
        if "turnInfo" in state:
            self.turn = state["turnInfo"]
        for item in state.get("players", []):
            self.players[item["systemSeatNumber"]] = item
        for item in state.get("zones", []):
            self.zones[item["zoneId"]] = item
        for instance in state.get("diffDeletedInstanceIds", []):
            self.objects.pop(instance, None)
        for item in state.get("gameObjects", []):
            self.objects[item["instanceId"]] = item
        for identifier in state.get("diffDeletedPersistentAnnotationIds", []):
            self.persistent.pop(identifier, None)
        for item in state.get("persistentAnnotations", []):
            self.persistent[item["id"]] = item

    def observation(self, seat):
        objects = {
            instance: item for instance, item in self.objects.items()
            if _visible(item, seat)
            and _visible(self.zones.get(item.get("zoneId"), {}), seat)
        }
        visible = objects.keys() | self.players.keys()
        zones = []
        for zone in self.zones.values():
            output = _fields(zone, ("zoneId", "type", "ownerSeatId", "visibility"))
            instances = zone.get("objectInstanceIds", [])
            output["objectCount"] = len(instances)
            if _visible(zone, seat):
                output["objectInstanceIds"] = [i for i in instances if i in objects]
            zones.append(output)
        players = []
        for player in self.players.values():
            output = _fields(player, _PLAYER_FIELDS)
            # Protobuf JSON omits the default scalar value, including life at zero.
            output.setdefault("lifeTotal", 0)
            # Public mana counts, without GRE identifiers tied to mana sources.
            if "manaPool" in player:
                output["manaPool"] = [
                    _fields(mana, ("color", "count")) for mana in player["manaPool"]
                ]
                output["hasManaRestrictions"] = any(mana.get("specs") for mana in player["manaPool"])
            players.append(output)
        annotations = []
        for annotation in self.persistent.values():
            types = annotation.get("type", [])
            affected = annotation.get("affectedIds", [])
            if not affected or not all(i in visible for i in affected):
                continue
            if _COUNTER in types:
                count, counter_type = (_details(annotation, key) for key in ("count", "counter_type"))
                if count is not None and counter_type is not None:
                    annotations.append({
                        "type": [_COUNTER], "affectedIds": affected, "details": [
                            {"key": "count", "valueInt32": [count]},
                            {"key": "counter_type", "valueInt32": [counter_type]},
                        ],
                    })
            if _ATTACHMENT in types and annotation.get("affectorId") in objects:
                annotations.append({
                    "type": [_ATTACHMENT], "affectorId": annotation["affectorId"],
                    "affectedIds": affected,
                })
            if _ENTERED_ZONE in types and annotation.get("affectorId") in self.zones:
                zone = self.zones[annotation["affectorId"]]
                if _visible(zone, seat):
                    annotations.append({
                        "type": [_ENTERED_ZONE], "affectorId": zone["zoneId"],
                        "affectedIds": affected,
                    })
        visible_objects = []
        for item in objects.values():
            output = _fields(item, _OBJECT_FIELDS)
            if item.get("isFacedown") and seat not in item.get("viewers", []):
                for name in _FACEDOWN_IDENTITY_FIELDS:
                    output.pop(name, None)
            output.update(_combat_fields(item, visible))
            if item.get("parentId") in objects:
                output["parentId"] = item["parentId"]
            visible_objects.append(output)
        return {
            "turnInfo": self.turn,
            "players": players,
            "zones": zones,
            "gameObjects": visible_objects,
            "annotations": annotations,
        }


@dataclass
class _Pending:
    record: dict
    instance: int
    abilities: set = field(default_factory=set)

    def committed(self, state, seat):
        response = self.record["response"]
        expected = _COMMITTED[response["actionType"]]
        for annotation in state.get("annotations", []):
            types = annotation.get("type", [])
            if "AnnotationType_ObjectIdChanged" in types:
                previous = _details(annotation, "orig_id")
                current = _details(annotation, "new_id")
                if previous == self.instance and current is not None:
                    self.instance = current
            if (
                "AnnotationType_AbilityInstanceCreated" in types
                and annotation.get("affectorId") == self.instance
            ):
                self.abilities.update(annotation.get("affectedIds", []))
            if (
                "AnnotationType_UserActionTaken" not in types
                or annotation.get("affectorId") != seat
                or _details(annotation, "actionType") != expected
            ):
                continue
            affected = annotation.get("affectedIds", [])
            if expected == _COMMITTED["ActionType_Activate"]:
                if (
                    _details(annotation, "abilityGrpId") == response.get("abilityGrpId")
                    and any(i == self.instance or i in self.abilities for i in affected)
                ):
                    return True
            elif self.instance in affected:
                return True
        return False


class _Extractor:
    def __init__(self, replay, identity):
        self.replay = replay
        self.identity = identity
        self.state = None
        self.prompts = {}
        self.records = []
        self.pending = None
        self.counts = Counter()
        self.index = 0

    def discard_pending(self, reason):
        if self.pending is not None:
            self.counts[reason] += 1
            self.pending = None

    def lose_state(self):
        self.state = None
        self.prompts.clear()
        self.discard_pending("unconfirmed_action")

    def accept_state(self, payload):
        number = payload.get("gameInfo", {}).get("gameNumber")
        match = payload.get("gameInfo", {}).get("matchID")
        state_id = payload.get("gameStateId")
        if (
            self.identity is None or type(state_id) is not int
            or (match is not None and match != self.identity[0])
        ):
            self.lose_state()
            self.counts["invalid_state"] += 1
            return
        if payload.get("update") == "GameStateUpdate_Undo":
            self.discard_pending("unconfirmed_action")
            previous = payload.get("prevGameStateId")
            if type(number) is int and type(previous) is int:
                previous_count = len(self.records)
                self.records = [
                    row for row in self.records
                    if row["game_number"] != number or row["game_state_id"] < previous
                ]
                self.counts["undone_decisions"] += previous_count - len(self.records)
            elif self.state is not None:
                previous_count = len(self.records)
                self.records = [row for row in self.records if row["game_number"] != self.state.number]
                self.counts["undone_decisions"] += previous_count - len(self.records)
        if payload.get("type") == "GameStateType_Full" and type(number) is int:
            if self.state is not None and number != self.state.number:
                self.discard_pending("unconfirmed_action")
            self.state = _State(number)
            self.prompts.clear()
        elif (
            payload.get("type") != "GameStateType_Diff" or self.state is None
            or payload.get("prevGameStateId") != self.state.state_id
            or (number is not None and number != self.state.number)
        ):
            if self.state is not None:
                self.counts["broken_state_chain"] += 1
            self.lose_state()
            return
        elif state_id != self.state.state_id:
            self.prompts.clear()
        try:
            self.state.apply(payload)
        except (KeyError, TypeError, AttributeError):
            self.lose_state()
            self.counts["invalid_state"] += 1
            return
        if self.pending is not None and self.pending.committed(payload, self.identity[1]):
            self.records.append(self.pending.record)
            self.pending = None

    def accept_prompt(self, message):
        self.counts["priority_prompts"] += 1
        state, identity = self.state, self.identity
        if (
            state is None or message.get("gameStateId") != state.state_id
            or identity is None or message.get("systemSeatIds") != [identity[1]]
        ):
            self.counts["prompt_without_visible_state"] += 1
            return
        choices = message.get("actionsAvailableReq", {}).get("actions")
        msg_id = message.get("msgId")
        if (
            type(msg_id) is not int or not isinstance(choices, list) or not choices
            or any(not isinstance(choice, dict) or "actionType" not in choice for choice in choices)
        ):
            self.counts["malformed_prompt"] += 1
            return
        self.prompts[msg_id] = choices

    def accept_client(self, payload):
        kind = payload.get("type")
        if kind == "ClientMessageType_CancelActionReq":
            self.discard_pending("canceled_action")
        elif kind == "ClientMessageType_UndoReq":
            self.discard_pending("canceled_action")
        if kind != _ACTION:
            if isinstance(kind, str):
                self.counts["out_of_scope:" + kind] += 1
            return
        self.counts["action_responses"] += 1
        self.index += 1
        if self.state is None or payload.get("gameStateId") != self.state.state_id:
            self.counts["response_without_visible_state"] += 1
            return
        choices = self.prompts.pop(payload.get("respId"), None)
        if choices is None:
            self.counts["response_without_priority_prompt"] += 1
            return
        self.discard_pending("unconfirmed_action")
        actions = payload.get("performActionResp", {}).get("actions")
        if not isinstance(actions, list) or len(actions) != 1 or not isinstance(actions[0], dict):
            self.counts["unsupported_response_shape"] += 1
            return
        response = actions[0]
        action_type = response.get("actionType")
        if not isinstance(action_type, str):
            self.counts["unsupported_response_shape"] += 1
            return
        if action_type != _PASS and action_type not in _COMMITTED:
            self.counts["unsupported_action:" + str(action_type)] += 1
            return
        matches = [
            i for i, choice in enumerate(choices)
            if all(choice.get(key) == response.get(key) for key in _ACTION_IDENTITY)
        ]
        if len(matches) != 1:
            self.counts["ambiguous_action" if matches else "action_not_offered"] += 1
            return
        match, seat = self.identity
        observation = self.state.observation(seat)
        if not observation["turnInfo"] or len(observation["players"]) != 2:
            self.counts["incomplete_observation"] += 1
            return
        visible = {obj["instanceId"] for obj in observation["gameObjects"]} | {0, 1, 2}
        known = {
            obj["instanceId"] for obj in observation["gameObjects"] if "grpId" in obj
        } | {0, 1, 2}
        if any(
            not isinstance(choice.get("instanceId", 0), int)
            or choice.get("instanceId", 0) not in known
            for choice in choices
        ):
            self.counts["offer_from_hidden_object"] += 1
            return
        record = {
            "replay_id": self.replay,
            "match_id": match,
            "game_number": self.state.number,
            "seat": seat,
            "msg_id": payload["respId"],
            "game_state_id": self.state.state_id,
            "decision_index": self.index,
            "observation": observation,
            "choices": _visible_action_references(choices, visible),
            "selected": matches[0],
            "response": _visible_action_references(response, visible),
        }
        if action_type == _PASS:
            self.records.append(record)
        elif type(response.get("instanceId")) is int:
            self.pending = _Pending(record, response["instanceId"])
        else:
            self.counts["unsupported_response_shape"] += 1

    def accept_block(self, kind, block):
        if block is None:
            self.counts["missing_payload:" + kind] += 1
            if kind == _INBOUND:
                self.lose_state()
            elif kind == _OUTBOUND:
                self.discard_pending("unconfirmed_action")
            return
        if kind == _ROOM:
            return
        if kind == _OUTBOUND:
            payload = block.get("payload")
            if isinstance(payload, dict):
                self.accept_client(payload)
            else:
                self.counts["invalid_client_block"] += 1
                self.discard_pending("unconfirmed_action")
            return
        event = block.get("greToClientEvent")
        messages = event.get("greToClientMessages") if isinstance(event, dict) else None
        if not isinstance(messages, list) or any(not isinstance(item, dict) for item in messages):
            self.lose_state()
            self.counts["invalid_server_block"] += 1
            return
        for message in messages:
            payload = message.get("gameStateMessage")
            if isinstance(payload, dict):
                if self.identity and self.identity[1] not in message.get("systemSeatIds", []):
                    continue
                self.accept_state(payload)
            elif message.get("type") == _PRIORITY:
                self.accept_prompt(message)
            elif message.get("type") == "GREMessageType_IllegalRequest":
                invalid = message.get("illegalRequestMessage", {}).get("invalidMessage", {})
                if invalid.get("type") == _ACTION:
                    self.discard_pending("illegal_action_response")
                    self.records = [
                        row for row in self.records
                        if (row["game_state_id"], row["msg_id"])
                        != (invalid.get("gameStateId"), invalid.get("respId"))
                        or row["game_number"] != (self.state.number if self.state else None)
                    ]

    def finish(self):
        self.discard_pending("unconfirmed_action")
        for row in self.records:
            self.counts["extracted:" + row["response"]["actionType"]] += 1
        self.records.sort(key=lambda row: row["decision_index"])
        self.counts["extracted_decisions"] = len(self.records)
        return self.records, dict(sorted(self.counts.items()))


def extract_replay(path):
    """Return decisions and reason counters for one gzip-compressed Untapped replay.

    This pilot covers explicit priority responses. Casts, activations and land plays
    require a matching server commitment. Complex prompts remain in the raw archive.
    """
    path = Path(path)
    with gzip.open(path, "rt", encoding="utf-8") as stream:
        capture = json.load(stream)
    if not isinstance(capture, dict):
        raise ValueError("Untapped replay envelope must be an object")
    log, player = capture.get("log"), capture.get("playerId")
    if not isinstance(log, str) or not log or not isinstance(player, str) or not player:
        raise ValueError("Untapped replay envelope is missing log or playerId")
    blocks = list(_blocks(log))
    identities = {
        identity for kind, block in blocks if kind == _ROOM and block is not None
        if (identity := _room_identity(block, player)) is not None
    }
    # The room notice can occur after the initial game snapshot. It identifies
    # the recording perspective and contributes no gameplay facts.
    if len(identities) != 1:
        return [], {"ambiguous_recording_seat" if identities else "missing_seat": 1,
                    "extracted_decisions": 0}
    extractor = _Extractor(path.name.removesuffix(".json.gz"), identities.pop())
    for kind, block in blocks:
        extractor.accept_block(kind, block)
    return extractor.finish()
