from copy import deepcopy
import gzip
import json

import numpy as np

from patchwork_automaton.replay.arena_native import extract_replay
from patchwork_automaton.replay.arena_numpy import Vocabulary, Dataset, encode_capture, validate, compact_tokens
from patchwork_automaton.replay.convert_arena_native import convert
from test_arena_decisions import _write, _room, _server, _state, _client, _prompt, _PASS


def test_keeps_midgame_combat_targets_unknown_cards_and_every_response(tmp_path):
    game = _state(80)
    state = game["gameStateMessage"]
    state["turnInfo"] = dict(turnNumber=27, activePlayer=2, phase="Phase_Combat")
    state["gameObjects"][-1].update(isFacedown=False, grpId=987654321,
                                     cardTypes=["CardType_Creature"], power={"value": 9})
    state["persistentAnnotations"] = [dict(id=42, type=["AnnotationType_CustomRule"],
                                           affectorId=23, affectedIds=[23],
                                           details=[dict(key="custom", valueString=["keep me"])])]
    kinds = ["DeclareAttackersResp", "DeclareBlockersResp", "SelectTargetsResp", "MulliganResp",
             "SelectNResp", "PerformAutoTapActionsResp", "SubmitDeckResp", "FutureChoiceResp"]
    blocks = [_room(), _server(game)]
    responses = []
    for index, kind in enumerate(kinds, 100):
        prompt = dict(type="GREMessageType_" + kind.removesuffix("Resp") + "Req", msgId=index,
                      gameStateId=80, systemSeatIds=[1], options={"ids": [20, 23]})
        response = dict(type="ClientMessageType_" + kind, gameStateId=80, respId=index,
                        customSelection={"selected": [23, 20], "nested": {"x": True}})
        blocks.extend((_server(prompt), _client(response)))
        responses.append(response)
    document = extract_replay(_write(tmp_path, *blocks))
    assert len(document["responses"]) == len(responses)
    assert [row["response"] for row in document["responses"]] == responses
    assert all(row["quality"]["state_complete"] for row in document["responses"])
    observed = document["observations"][0]
    assert observed["turnInfo"]["turnNumber"] == 27
    assert observed["gameObjects"][-1]["grpId"] == 987654321
    assert observed["persistentAnnotations"][0]["details"][0]["valueString"] == ["keep me"]
    # Hidden hand/library identities are still unavailable to the learner.
    assert "4242" not in json.dumps(observed)
    vocab, arrays = encode_capture(document, lambda _: 0)
    validate(arrays, len(vocab))
    codec = Vocabulary(vocab)
    for index, expected in enumerate(responses):
        assert codec.decode(Dataset.tokens(arrays, "responses", index)) == expected


def test_missing_state_prompt_and_malformed_response_are_retained(tmp_path):
    response = dict(type="ClientMessageType_SelectNResp", gameStateId=12, respId=17,
                    selectNResp={"ids": [13]})
    path = _write(tmp_path, _room(), _client(response),
                  "[UnityCrossThreadLogger]00:00: Match to actor: ClientToGremessage\nnot JSON\n")
    document = extract_replay(path)
    assert len(document["responses"]) == 2
    assert document["responses"][0]["response"] == response
    assert not document["responses"][0]["quality"]["state_complete"]
    assert not document["responses"][0]["quality"]["prompt_present"]
    assert document["responses"][1]["response"] is None
    assert not document["responses"][1]["quality"]["has_response"]
    assert document["source_gaps"][0]["raw"] == "not JSON\n"


def test_private_opponent_offers_are_masked_without_dropping_responses(tmp_path):
    state = _state(1)
    state["gameStateMessage"]["actions"] = [
        dict(seatId=1, action=dict(actionType="ActionType_Play", instanceId=20)),
        dict(seatId=2, action=dict(actionType="ActionType_Cast", instanceId=21, grpId=4242)),
    ]
    response = dict(type="ClientMessageType_PerformActionResp", gameStateId=1, respId=2,
                    performActionResp={"actions": [_PASS]})
    path = _write(tmp_path, _room(), _server(state, _prompt(1, 2, _PASS)), _client(response))
    document = extract_replay(path)
    assert len(document["responses"]) == 1
    assert document["responses"][0]["response"] == response
    observed = document["observations"][0]
    assert observed["actions"] == state["gameStateMessage"]["actions"][:1]
    assert "4242" not in json.dumps(observed)
    original = tmp_path / "original"
    first = convert([path], original, workers=1)
    reused = convert([path], tmp_path / "reused", workers=1, reuse_from=original)
    assert first["shards"] == reused["shards"]
    assert first["archive"] == reused["archive"]
    assert first["vocabulary"] == reused["vocabulary"]


def test_observation_is_causal_and_canceled_actions_are_not_removed(tmp_path):
    response = dict(type="ClientMessageType_PerformActionResp", gameStateId=1, respId=2,
                    performActionResp={"actions": [_PASS]})
    update = _state(3, 1, players=[dict(systemSeatNumber=1, lifeTotal=7),
                                  dict(systemSeatNumber=2, lifeTotal=20)])
    path = _write(tmp_path, _room(), _server(_state(1), _prompt(1, 2, _PASS)), _client(response),
                  _server(update), _client(dict(type="ClientMessageType_CancelActionReq")))
    document = extract_replay(path)
    assert len(document["responses"]) == 2
    first, second = document["responses"]
    assert document["observations"][first["observation"]]["players"][0]["lifeTotal"] == 20
    assert document["observations"][second["observation"]]["players"][0]["lifeTotal"] == 7
    assert second["previous"] == 0


def test_older_state_reference_does_not_use_a_later_state(tmp_path):
    response = dict(type="ClientMessageType_PerformActionResp", gameStateId=1, respId=2,
                    performActionResp={"actions": [_PASS]})
    update = _state(3, 1, players=[dict(systemSeatNumber=1, lifeTotal=7),
                                  dict(systemSeatNumber=2, lifeTotal=20)])
    path = _write(tmp_path, _room(), _server(_state(1), _prompt(1, 2, _PASS)),
                  _server(update), _client(response), _client(dict(response, gameStateId=0)))
    document = extract_replay(path)
    first, missing = document["responses"]
    assert document["observations"][first["observation"]]["players"][0]["lifeTotal"] == 20
    assert first["quality"]["state_id_matches"]
    assert not missing["quality"]["state_complete"]
    assert "players" not in document["observations"][missing["observation"]]


def test_codec_preserves_json_types_unicode_escapes_and_long_responses():
    value = dict(integer=2**63, negative=-2**31, decimal=1.5e-30, boolean=True, empty=None,
                 string='line\n"quoted" \\ ☃', list=[{"x": i} for i in range(3000)])
    vocabulary = Vocabulary()
    encoded = vocabulary.encode(value)
    assert encoded.dtype == np.uint32
    assert vocabulary.decode(encoded) == value
    assert len(encoded) > 10000


def test_local_token_dictionary_expands_instead_of_overflowing():
    for count, dtype in ((200, np.uint16), (70000, np.uint32)):
        tokens = np.arange(4, count, dtype=np.uint32)
        packed = compact_tokens(dict(observations=tokens, prompts=tokens[:0], responses=tokens[:0]), count)
        assert packed["observations"].dtype == dtype
        np.testing.assert_array_equal(packed["global_token_ids"][packed["observations"]], tokens)


def test_resumed_conversion_matches_uninterrupted_conversion(tmp_path, monkeypatch):
    from patchwork_automaton.replay import convert_arena_native as converter
    import pytest
    path = _write(tmp_path, _room(), _server(_state(1)),
                  _client(dict(type="ClientMessageType_ConcedeReq", concedeReq={"scope": "MatchScope_Game"})))
    paths = []
    for index in range(129):
        target = tmp_path / f"capture-{index:03d}.json.gz"
        target.write_bytes(path.read_bytes())
        paths.append(target)
    original = converter.results

    def interrupted(tasks, workers):
        for index, item in enumerate(original(tasks, workers)):
            if index == 128:
                raise RuntimeError("test interruption")
            yield item

    monkeypatch.setattr(converter, "results", interrupted)
    with pytest.raises(RuntimeError, match="test interruption"):
        converter.convert(paths, tmp_path / "resumed", workers=1)
    monkeypatch.setattr(converter, "results", original)
    resumed = converter.convert(paths, tmp_path / "resumed", workers=1, resume=True)
    complete = converter.convert(paths, tmp_path / "complete", workers=1)
    assert resumed == complete


def test_shared_matches_keep_connected_replays_in_one_partition(tmp_path):
    from patchwork_automaton.replay.convert_arena import partition_for
    other = next(f"other-{i}" for i in range(100) if partition_for(f"other-{i}", 42) != partition_for("match", 42))
    own = _room() + _server(_state(1)) + _client(dict(type="ClientMessageType_ConcedeReq"))
    other_room = _room().replace('"match"', json.dumps(other))
    texts = [own, other_room + own, own.replace('"match"', json.dumps(other))]
    paths = []
    for index, text in enumerate(texts):
        path = tmp_path / f"{index}.json.gz"
        with gzip.open(path, "wt") as stream:
            json.dump(dict(playerId="actor", log=text), stream)
        paths.append(path)
    output = tmp_path / "connected"
    manifest = convert(paths, output, workers=1)
    assignments = np.load(output / manifest["split"]["path"])
    assert len(set(assignments.tolist())) == 1


def test_full_converter_numpy_reader_matches_native_archive(tmp_path):
    path = _write(tmp_path, _room(), _server(_state(1), _prompt(1, 2, _PASS)),
                  _client(dict(type="ClientMessageType_PerformActionResp", gameStateId=1,
                               respId=2, performActionResp={"actions": [_PASS]})),
                  _client(dict(type="ClientMessageType_FutureAction", arbitrary={"v": [1, "2"]})))
    output = tmp_path / "converted"
    manifest = convert([path], output, workers=1, shard_mib=1)
    assert manifest["captures"] == 1
    assert manifest["records"] == manifest["parsed_responses"] == 2
    reader = Dataset(output / "dataset.json")
    arrays = reader.shard(manifest["shards"][0])
    with gzip.open(output / manifest["archive"]["path"], "rt") as stream:
        source = json.loads(next(stream))
    for index, row in enumerate(source["responses"]):
        sample = reader.sample(arrays, index, decode=True)
        assert sample["response"] == row["response"]
        assert sample["observation"] == source["observations"][row["observation"]]
        assert sample["prompt"] == (None if row["prompt"] is None else source["prompts"][row["prompt"]])
        context, target = reader.sample(arrays, index)
        assert context[0] == 2 and target[-1] == 3
    assert arrays["rows"]["previous"].tolist() == [-1, 0]
    from patchwork_automaton.replay.arena_batches import teacher_forcing_batch
    batch = teacher_forcing_batch(reader, arrays, [0, 1])
    for index in (0, 1):
        context, target = reader.sample(arrays, index)
        active = batch["loss_mask"][index].astype(bool)
        np.testing.assert_array_equal(batch["labels"][index, active], target)
        assert not batch["loss_mask"][index, :len(context) - 1].any()
        assert batch["attention_mask"][index].sum() == len(context) + len(target) - 1
