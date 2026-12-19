import gzip
import json

from patchwork_automaton.replay.arena_decisions import extract_replay


_PLAYER = "actor"
_MATCH = "match"
_PASS = {"actionType": "ActionType_Pass"}
_LAND = {"actionType": "ActionType_Play", "instanceId": 20, "grpId": 1000}


def _block(name, data):
    return f"[UnityCrossThreadLogger]00:00: Match to actor: {name}\n{json.dumps(data, indent=2)}\n"


def _server(*messages):
    return _block("GreToClientEvent", {"greToClientEvent": {"greToClientMessages": messages}})


def _room():
    return _block("MatchGameRoomStateChangedEvent", {
        "matchGameRoomStateChangedEvent": {"gameRoomInfo": {"gameRoomConfig": {
            "matchId": _MATCH, "reservedPlayers": [
                {"userId": _PLAYER, "systemSeatId": 1}, {"userId": "other", "systemSeatId": 2},
            ],
        }}},
    })


def _client(payload):
    return _block("ClientToGremessage", {"payload": payload})


def _action(game_state, msg, chosen):
    return _client({
        "type": "ClientMessageType_PerformActionResp", "gameStateId": game_state,
        "respId": msg, "performActionResp": {"actions": [chosen]},
    })


def _prompt(game_state, msg, *choices):
    return {
        "type": "GREMessageType_ActionsAvailableReq", "systemSeatIds": [1],
        "gameStateId": game_state, "msgId": msg, "actionsAvailableReq": {"actions": choices},
    }


def _game_object(instance, zone, visibility, **extra):
    return {"instanceId": instance, "zoneId": zone, "visibility": visibility, **extra}


def _zone(identifier, kind, visibility, objects, **extra):
    return {
        "zoneId": identifier, "type": f"ZoneType_{kind}", "visibility": visibility,
        "objectInstanceIds": objects, **extra,
    }


def _state(state_id, previous=None, **fields):
    if previous is None:
        values = {
            "type": "GameStateType_Full",
            "gameInfo": {"matchID": _MATCH, "gameNumber": 1},
            "turnInfo": {"turnNumber": 1, "activePlayer": 1, "phase": "Phase_Main1"},
            "players": [{"systemSeatNumber": 1, "lifeTotal": 20}, {"systemSeatNumber": 2, "lifeTotal": 20}],
            "zones": [
                _zone(31, "Hand", "Visibility_Private", [20], ownerSeatId=1, viewers=[1]),
                _zone(32, "Hand", "Visibility_Private", [21], ownerSeatId=2, viewers=[2]),
                _zone(33, "Library", "Visibility_Hidden", [22], ownerSeatId=1),
                _zone(34, "Battlefield", "Visibility_Public", [23]),
            ],
            "gameObjects": [
                _game_object(20, 31, "Visibility_Private", viewers=[1], grpId=1000),
                _game_object(21, 32, "Visibility_Private", viewers=[2], grpId=4242),
                _game_object(22, 33, "Visibility_Public", grpId=4242),
                _game_object(23, 34, "Visibility_Public", grpId=4242, isFacedown=True),
            ],
        }
    else:
        values = {"type": "GameStateType_Diff", "prevGameStateId": previous}
    values.update(fields)
    return {
        "type": "GREMessageType_GameStateMessage", "systemSeatIds": [1],
        "gameStateMessage": {"gameStateId": state_id, **values},
    }


def _write(tmp_path, *blocks):
    path = tmp_path / "fake.json.gz"
    with gzip.open(path, "wt", encoding="utf-8") as stream:
        json.dump({"playerId": _PLAYER, "log": "".join(blocks)}, stream)
    return path


def _annotation_int(name, value):
    return {"key": name, "valueInt32": [value]}


def test_extract_preserves_pre_prompt_visible_state_and_committed_land(tmp_path):
    transfer = {
        "type": ["AnnotationType_ObjectIdChanged"],
        "details": [_annotation_int("orig_id", 20), _annotation_int("new_id", 24)],
    }
    committed = {
        "type": ["AnnotationType_UserActionTaken"], "affectorId": 1, "affectedIds": [24],
        "details": [_annotation_int("actionType", 3)],
    }
    path = _write(
        tmp_path, _server(_state(1), _prompt(1, 2, _PASS, _LAND)), _action(1, 2, _LAND),
        _server(_state(
            3, 1,
            zones=[
                _zone(31, "Hand", "Visibility_Private", [], ownerSeatId=1, viewers=[1]),
                _zone(34, "Battlefield", "Visibility_Public", [23, 24]),
            ],
            diffDeletedInstanceIds=[20],
            gameObjects=[_game_object(24, 34, "Visibility_Public", grpId=1000)],
            annotations=[transfer, committed],
        ), _prompt(3, 4, _PASS)),
        _action(3, 4, _PASS), _room(),
    )
    rows, stats = extract_replay(path)
    assert stats["extracted_decisions"] == 2
    first, second = rows
    assert first["selected"] == 1
    assert first["response"] == _LAND
    assert [row["decision_index"] for row in rows] == [1, 2]
    before = first["observation"]
    after = second["observation"]
    assert [obj["instanceId"] for obj in before["gameObjects"]] == [20, 23]
    assert [obj["instanceId"] for obj in after["gameObjects"]] == [23, 24]
    assert "4242" not in json.dumps(rows)
    hidden_hand = next(zone for zone in before["zones"] if zone["zoneId"] == 32)
    assert hidden_hand["objectCount"] == 1
    assert "objectInstanceIds" not in hidden_hand


def test_skips_missing_state_until_full_and_discards_canceled_action(tmp_path):
    path = _write(
        tmp_path, _room(), _server(_state(1), _prompt(1, 2, _PASS, _LAND)),
        _action(1, 2, _LAND), _client({"type": "ClientMessageType_CancelActionReq"}),
        "[UnityCrossThreadLogger]00:00: Match to actor: GreToClientEvent\n"
        "[Message summarized because one or more GameStateMessages exceeded the limit.]\n",
        _server(_state(3, 2), _prompt(3, 4, _PASS)), _action(3, 4, _PASS),
        _server(_state(5), _prompt(5, 6, _PASS)), _action(5, 6, _PASS),
    )
    rows, stats = extract_replay(path)
    assert [row["decision_index"] for row in rows] == [3]
    assert stats["canceled_action"] == 1
    assert stats["missing_payload:GreToClientEvent"] == 1
    assert stats["response_without_visible_state"] == 1


def test_drops_ambiguous_offers_and_actions_rewound_by_server(tmp_path):
    path = _write(
        tmp_path, _room(), _server(_state(1), _prompt(1, 2, _PASS, _LAND, _LAND)),
        _action(1, 2, _LAND), _server(_state(3, 1), _prompt(3, 4, _PASS)),
        _action(3, 4, _PASS), _server(_state(
            5, prevGameStateId=3, update="GameStateUpdate_Undo",
        ), _prompt(5, 6, _PASS)), _action(5, 6, _PASS),
    )
    rows, stats = extract_replay(path)
    assert [row["decision_index"] for row in rows] == [3]
    assert stats["ambiguous_action"] == 1
    assert stats["undone_decisions"] == 1
