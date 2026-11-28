"""Capture every recorded Arena client response without a simulator eligibility gate.

The output uses Arena's own state/prompt/response schema. A response is retained
even when its preceding state is partial, its request is absent, or the server
later rejects or rewinds it. These conditions are metadata, never guessed data.
"""

from collections import Counter
from copy import deepcopy
import gzip
import json
from pathlib import Path
import re

from .arena_decisions import _HEADER, _INBOUND, _OUTBOUND, _ROOM, _room_identity, _visible


SCHEMA = "arena-native-replays-v2"
HEADER = re.compile(_HEADER.pattern.replace("ClientToGremessage", "ClientToGre[mM]essage"), _HEADER.flags)
ADMINISTRATIVE = {"ClientMessageType_SetSettingsReq"}
VISIBLE_FACEDOWN = {
    "instanceId", "type", "visibility", "ownerSeatId", "controllerSeatId", "zoneId",
    "power", "toughness", "damage", "isTapped", "hasSummoningSickness", "isFacedown",
    "attackState", "blockState", "attackInfo", "blockInfo", "loyalty", "loyaltyUsed",
}
REFERENCES = {
    "parentId", "sourceId", "targetId", "instanceId", "facetId", "targetInstanceId",
    "srcInstanceId", "attackerInstanceId", "blockerInstanceId", "alternativeSourceZcid",
}
REFERENCE_LISTS = {"attackerIds", "blockerIds", "objectInstanceIds", "affectedIds"}


def sanitize_document(document):
    """Remove opponent action offers from inputs while retaining every response.

GRE state updates can include action offers for both seats. Public permanents
remain visible, but another player's private offer set is not a policy input.
This operation is also used when repacking saved native capture documents.
"""
    observations = document["observations"]
    for observation in observations:
        if "actions" in observation:
            seat = observation.get("recordingSeat")
            offers = observation["actions"] if isinstance(observation["actions"], list) else ()
            observation["actions"] = [entry for entry in offers
                                      if seat is not None and isinstance(entry, dict)
                                      and entry.get("seatId") == seat]
    kept, seen, remap = [], {}, {}
    for index in sorted({row["observation"] for row in document["responses"]}):
        value = observations[index]
        key = json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False)
        if key not in seen:
            seen[key] = len(kept)
            kept.append(value)
        remap[index] = seen[key]
    for row in document["responses"]:
        row["observation"] = remap[row["observation"]]
    document["observations"] = kept
    return document


def blocks(log):
    """Include undecodable blocks in the ledger rather than silently losing them."""
    decoder = json.JSONDecoder()
    headers = list(HEADER.finditer(log))
    for index, header in enumerate(headers):
        end = headers[index + 1].start() if index + 1 < len(headers) else len(log)
        text = log[header.end():end].lstrip()
        try:
            data, _ = decoder.raw_decode(text)
        except ValueError:
            data = None
        direction = _OUTBOUND if header[1] in ("ClientToGremessage", "ClientToGreMessage") else header[1]
        yield index, direction, data if isinstance(data, dict) else None, text


def visible_references(value, visible):
    if isinstance(value, list):
        return [visible_references(item, visible) for item in value]
    if not isinstance(value, dict):
        return value
    result = {}
    for key, item in value.items():
        if key in REFERENCES and isinstance(item, int) and item not in visible:
            continue
        if key in REFERENCE_LISTS and isinstance(item, list):
            item = [identifier for identifier in item if identifier in visible]
        result[key] = visible_references(item, visible)
    return result


class State:
    def __init__(self):
        self.match_id = None
        self.game_number = None
        self.generation = 0
        self.invalidate()

    def invalidate(self):
        self.state_id = None
        self.complete = False
        self.root = {}
        self.players, self.zones, self.objects, self.persistent = {}, {}, {}, {}
        self.generation += 1

    def apply(self, payload, counts):
        info = payload.get("gameInfo", {})
        match = info.get("matchID", self.match_id)
        number = info.get("gameNumber", self.game_number)
        full = payload.get("type") == "GameStateType_Full"
        chain = (payload.get("prevGameStateId") == self.state_id and self.state_id is not None
                 and match == self.match_id and number == self.game_number)
        if full or not chain:
            if not full:
                counts["partial_state_chain"] += 1
            self.invalidate()
        self.complete = full or self.complete
        self.match_id, self.game_number = match, number
        self.state_id = payload.get("gameStateId")
        self.generation += 1
        collections = {"players": (self.players, "systemSeatNumber"),
                       "zones": (self.zones, "zoneId"),
                       "gameObjects": (self.objects, "instanceId"),
                       "persistentAnnotations": (self.persistent, "id")}
        for identifier in payload.get("diffDeletedInstanceIds", ()):
            self.objects.pop(identifier, None)
        for identifier in payload.get("diffDeletedPersistentAnnotationIds", ()):
            self.persistent.pop(identifier, None)
        for field, (collection, key) in collections.items():
            for item in payload.get(field, ()):
                if isinstance(item, dict) and key in item:
                    collection[item[key]] = item
                else:
                    self.complete = False
                    counts["malformed_state_item"] += 1
        self.root.update({key: value for key, value in payload.items()
                          if key not in collections and not key.startswith("diffDeleted")})
        self.root["annotations"] = payload.get("annotations", [])

    def observation(self, seat):
        # Neither unknown cards nor missing simulator implementations are an error.
        objects = {identifier: obj for identifier, obj in self.objects.items()
                   if _visible(obj, seat)
                   and _visible(self.zones.get(obj.get("zoneId"), {}), seat)}
        visible = set(objects) | set(self.players)
        zones = []
        for zone in self.zones.values():
            output = {k: deepcopy(v) for k, v in zone.items() if k not in ("objectInstanceIds", "viewers")}
            identifiers = zone.get("objectInstanceIds", ())
            output["objectCount"] = len(identifiers)
            if _visible(zone, seat):
                output["objectInstanceIds"] = [i for i in identifiers if i in objects]
            zones.append(output)
        public_objects = []
        for obj in objects.values():
            if obj.get("isFacedown") and seat not in obj.get("viewers", ()):
                obj = {key: value for key, value in obj.items() if key in VISIBLE_FACEDOWN}
            public_objects.append(visible_references({k: v for k, v in obj.items() if k != "viewers"}, visible))

        def annotations(rows):
            result = []
            for row in rows:
                affected = row.get("affectedIds", ())
                target_spec = "AnnotationType_TargetSpec" in row.get("type", ()) and row.get("affectorId") in visible
                if affected and not any(i in visible for i in affected) and not target_spec:
                    continue
                if "visibility" in row and not _visible(row, seat):
                    continue
                if row.get("affectorId") not in visible and not affected:
                    continue
                item = visible_references(row, visible)
                if target_spec and any(i not in visible for i in affected):
                    item['_redacted_references'] = True
                if item.get("affectorId") not in visible:
                    item.pop("affectorId", None)
                result.append(item)
            return result

        result = {key: deepcopy(value) for key, value in self.root.items()
                  if key not in ("annotations", "type", "update", "prevGameStateId", "gameStateId")}
        result.update(players=[visible_references(p, visible) for p in self.players.values()],
                      zones=zones, gameObjects=public_objects,
                      persistentAnnotations=annotations(self.persistent.values()),
                      annotations=annotations(self.root.get("annotations", ())),
                      recordingSeat=seat, stateComplete=self.complete,
                      _target_visibility_checked=True)
        # Match IDs identify splits/provenance, not an observation feature.
        if isinstance(result.get("gameInfo"), dict):
            result["gameInfo"].pop("matchID", None)
        return result


def extract_replay(path):
    path = Path(path)
    with gzip.open(path, "rt", encoding="utf-8") as stream:
        capture = json.load(stream)
    if not isinstance(capture, dict) or not isinstance(capture.get("log"), str):
        raise ValueError("Replay has no readable log")
    events = list(blocks(capture["log"]))
    identities = {}
    for _, kind, payload, _ in events:
        if kind == _ROOM and payload is not None:
            identity = _room_identity(payload, capture.get("playerId"))
            if identity:
                identities.setdefault(identity[0], set()).add(identity[1])
    counts = Counter()
    state = State()
    observations, prompts, responses, gaps = [], [], [], []
    observation_cache, prompt_lookup, response_lookup = {}, {}, {}
    state_cache = {}
    state_positions, prompt_positions, prompt_states = {}, {}, {}
    requested_states = {block["payload"]["gameStateId"] for _, direction, block, _ in events
                        if direction == _OUTBOUND and isinstance(block, dict)
                        and isinstance(block.get("payload"), dict)
                        and isinstance(block["payload"].get("gameStateId"), int)}
    last_record = {}

    def identity():
        match = state.match_id
        if match is None and len(identities) == 1:
            match = next(iter(identities))
        seats = identities.get(match, set())
        return match, next(iter(seats)) if len(seats) == 1 else None

    def client(payload, block_index):
        match, seat = identity()
        requested = payload.get("gameStateId") if payload is not None else None
        request_id = payload.get("respId") if payload is not None else None
        request = prompt_lookup.get((match, state.game_number, request_id)) if request_id is not None else None
        entry = prompt_states.get(request)
        prompt_state = entry is not None and (requested is None or requested == entry[0])
        exact = entry[1] if prompt_state else state_cache.get((match, state.game_number, requested, seat))
        state_matches = payload is not None and (requested is None or exact is not None or requested == state.state_id)
        key = state.generation, seat, requested if not state_matches else None
        if exact is None and key not in observation_cache:
            observation_cache[key] = len(observations)
            if (not state_matches and isinstance(requested, int) and isinstance(state.state_id, int)
                    and state.state_id > requested):
                # Never condition on a later game state merely because logger
                # lines arrived out of order. Retain the response with unknown context.
                observed = dict(recordingSeat=seat, stateComplete=False, requestedStateMissing=True)
            else:
                observed = state.observation(seat)
                if not state_matches:
                    observed.update(stateComplete=False, requestedStateMissing=True)
            observations.append(observed)
        observation_index = exact if exact is not None else observation_cache[key]
        kind = payload.get("type", "unknown") if payload is not None else "unparsed"
        if not isinstance(kind, str):
            kind = "unknown"
        number = len(responses)
        previous_key = match, state.game_number, seat
        quality = dict(state_complete=observations[observation_index]["stateComplete"], recording_seat_known=seat is not None,
                       state_id_matches=state_matches,
                       prompt_present=request is not None, has_response=payload is not None)
        row = dict(index=number, block_index=block_index, match_id=match,
                   game_number=state.game_number, seat=seat,
                   game_state_id=entry[0] if prompt_state else requested if requested is not None else state.state_id,
                   observation=observation_index, prompt=request,
                   previous=last_record.get(previous_key), response=payload,
                   response_type=kind, administrative=kind in ADMINISTRATIVE, quality=quality,
                   server_rejected=False, server_rewound=False)
        responses.append(row)
        last_record[previous_key] = number
        # Preserve the server-side input boundary. Several prompts or private
        # reveals can share a gameStateId or arrive in one logger block.
        state_cursor = state_positions.get((match, state.game_number, row['game_state_id'], seat))
        cursor = prompt_positions.get(request) if request is not None else state_cursor
        if cursor is not None and (prompt_state or (state_cursor is not None and state_cursor <= cursor)):
            row['decision_cursor'] = cursor
        if request_id is not None:
            response_lookup.setdefault((match, state.game_number, request_id), []).append(number)
        counts["client_records"] += 1
        counts["response_type:" + kind] += 1
        for flag, present in quality.items():
            if not present:
                counts["quality:" + flag + "_false"] += 1

    for block_index, direction, block, text in events:
        counts["log_blocks"] += 1
        if block is None:
            counts["unparsed:" + direction] += 1
            gaps.append(dict(block_index=block_index, direction=direction, raw=text))
            if direction == _INBOUND:
                state.invalidate()
            elif direction == _OUTBOUND:
                client(None, block_index)
            continue
        if direction == _OUTBOUND:
            payload = block.get("payload")
            if not isinstance(payload, dict):
                gaps.append(dict(block_index=block_index, direction=direction, raw=block))
                counts["malformed_client_payload"] += 1
                payload = None
            client(payload, block_index)
            continue
        if direction != _INBOUND:
            continue
        messages = block.get("greToClientEvent", {}).get("greToClientMessages")
        if not isinstance(messages, list):
            counts["malformed_server_payload"] += 1
            gaps.append(dict(block_index=block_index, direction=direction, raw=block))
            state.invalidate()
            continue
        for message_index, message in enumerate(messages):
            if not isinstance(message, dict):
                counts["malformed_server_message"] += 1
                state.invalidate()
                continue
            counts["server_messages"] += 1
            match, seat = identity()
            recipients = message.get("systemSeatIds", ())
            if seat is not None and recipients and seat not in recipients:
                counts["other_recipient_server_message"] += 1
                continue
            payload = message.get("gameStateMessage")
            if isinstance(payload, dict):
                if payload.get("update") == "GameStateUpdate_Undo":
                    previous = payload.get("prevGameStateId")
                    for row in responses:
                        if (row["match_id"] == match and row["game_number"] == state.game_number
                                and isinstance(previous, int) and isinstance(row["game_state_id"], int)
                                and row["game_state_id"] >= previous):
                            row["server_rewound"] = True
                try:
                    state.apply(payload, counts)
                except (KeyError, TypeError, AttributeError, ValueError) as error:
                    gaps.append(dict(block_index=block_index, direction=direction,
                                     reason="malformed_state", error=str(error), raw=payload))
                    counts["malformed_state"] += 1
                    state.invalidate()
                if state.state_id in requested_states:
                    match, seat = identity()
                    state_positions[(match, state.game_number, state.state_id, seat)] = (block_index, message_index)
                    cache_key = state.generation, seat, None
                    observation_cache[cache_key] = len(observations)
                    state_cache[(match, state.game_number, state.state_id, seat)] = len(observations)
                    observations.append(state.observation(seat))
                continue
            if message.get("type") == "GREMessageType_IllegalRequest":
                invalid = message.get("illegalRequestMessage", {}).get("invalidMessage", {})
                for index in response_lookup.get((match, state.game_number, invalid.get("respId")), ()):
                    responses[index]["server_rejected"] = True
                counts["server_rejections"] += 1
            # A client's respId is the authoritative link. OptionalActionMessage,
            # for example, is a decision prompt without a "Req" suffix.
            if isinstance(message.get("msgId"), int):
                prompt_lookup[(match, state.game_number, message["msgId"])] = len(prompts)
                prompt_positions[len(prompts)] = (block_index, message_index)
                state_id = message.get('gameStateId', state.state_id)
                obs_index = state_cache.get((match, state.game_number, state_id, seat))
                if obs_index is not None:
                    # A later message may replace the cached view under the same state ID.
                    prompt_states[len(prompts)] = state_id, obs_index
                prompts.append(message)

    # Keep only referenced prompts in model inputs. The source archive remains
    # available for timers/UI notices, which are not human decisions.
    referenced = sorted({row["prompt"] for row in responses if row["prompt"] is not None})
    remap = {old: new for new, old in enumerate(referenced)}
    for row in responses:
        if row["prompt"] is not None:
            row["prompt"] = remap[row["prompt"]]
    # Several protocol messages can share an identical public state. Store it
    # once while retaining every response and its exact state reference.
    observed, seen, observation_remap = [], {}, {}
    for index in sorted({row["observation"] for row in responses}):
        value = observations[index]
        key = json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False)
        if key not in seen:
            seen[key] = len(observed)
            observed.append(value)
        observation_remap[index] = seen[key]
    for row in responses:
        row["observation"] = observation_remap[row["observation"]]
    counts["parsed_responses"] = sum(row["response"] is not None for row in responses)
    counts["packed_records"] = len(responses)
    counts["source_client_headers"] = len(re.findall(
        r"(?m)^\[UnityCrossThreadLogger\][^\r\n]*\bClientToGre[mM]essage[ \t]*\r?$", capture["log"]))
    if counts["source_client_headers"] != len(responses):
        raise ValueError("A source client-message header was not converted")
    return sanitize_document(dict(schema=SCHEMA, replay_id=path.name.removesuffix(".json.gz"),
                match_ids=sorted(set(identities) | {r["match_id"] for r in responses if r["match_id"]}), observations=observed,
                prompts=[prompts[i] for i in referenced], responses=responses,
                source_gaps=gaps, counts=dict(sorted(counts.items()))))
