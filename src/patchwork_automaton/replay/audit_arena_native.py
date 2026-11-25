"""Independently audit native Arena shards against archives and source responses."""

import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from contextlib import ExitStack
import gzip
import json
import multiprocessing as mp
from pathlib import Path
import time

import numpy as np

from .arena_native import HEADER, _OUTBOUND
from .arena_numpy import Dataset, FLAGS, validate
from .convert_arena import file_hash, write_json, gzip_writer, write_row


_READER = None
_SHARD = None
_ARRAYS = None


def initialize(path):
    global _READER
    _READER = Dataset(path)


def source_responses(path):
    """Decode only outbound payloads, independently of the state reconstructor."""
    with gzip.open(path, "rt", encoding="utf-8") as stream:
        replay = json.load(stream)
    decoder = json.JSONDecoder()
    result = []
    for header in HEADER.finditer(replay["log"]):
        if header[1] not in (_OUTBOUND, "ClientToGreMessage"):
            continue
        start = header.end()
        while start < len(replay["log"]) and replay["log"][start] in " \t\r\n":
            start += 1
        try:
            block, _ = decoder.raw_decode(replay["log"], start)
        except ValueError:
            block = None
        payload = block.get("payload") if isinstance(block, dict) else None
        result.append(payload if isinstance(payload, dict) else None)
    return result, {key: value for key, value in replay.items() if key != "log"}


def audit_capture(task):
    global _SHARD, _ARRAYS
    source, source_path, location, verify_sources = task
    with (_READER.root / _READER.manifest["archive"]["path"]).open("rb") as stream:
        stream.seek(source["archive_offset"])
        compressed = stream.read(source["archive_bytes"])
    document = json.loads(gzip.decompress(compressed))
    responses = document["responses"]
    for observation in document["observations"]:
        if any(entry.get("seatId") != observation.get("recordingSeat")
               for entry in observation.get("actions", ())):
            raise ValueError("Observation contains another player's private action offers")
    if len(responses) != source["records"]:
        raise ValueError("Archive response count differs from source ledger")
    if verify_sources:
        if file_hash(source_path) != source["sha256"]:
            raise ValueError(f"Original capture changed: {source_path}")
        original, metadata = source_responses(source_path)
        if original != [row["response"] for row in responses]:
            raise ValueError(f"Native response values differ from original: {source_path}")
    if not responses:
        if location is not None:
            raise ValueError("Empty capture unexpectedly has packed rows")
        result = dict(captures=1, responses=0, observations_checked=0, prompts_checked=0)
        if verify_sources:
            result["source_metadata"] = dict(capture=source["index"], file=source["file"], metadata=metadata)
        return result
    if location is None:
        raise ValueError("Capture responses were not packed")
    shard_index, start, end = location
    if _SHARD != shard_index:
        _ARRAYS = _READER.shard(_READER.manifest["shards"][shard_index])
        _SHARD = shard_index
    arrays = _ARRAYS
    rows = arrays["rows"][start:end]
    if len(rows) != len(responses):
        raise ValueError("Packed response count differs from archive")
    observation_base = int(rows[0]["observation"]) - responses[0]["observation"]
    prompt_base = None
    for index, (packed, row) in enumerate(zip(rows, responses, strict=True)):
        if (int(packed["capture"]) != source["index"] or int(packed["index"]) != index
                or int(packed["observation"]) != observation_base + row["observation"]):
            raise ValueError("Packed capture/response/state reference differs")
        expected_metadata = dict(block=row["block_index"],
                                 game=-1 if row["game_number"] is None else row["game_number"],
                                 seat=0 if row["seat"] is None else row["seat"],
                                 state=-1 if row["game_state_id"] is None else row["game_state_id"])
        if any(int(packed[key]) != value for key, value in expected_metadata.items()):
            raise ValueError("Packed response game/seat/state metadata differs")
        if json.loads(_READER.vocabulary.values[int(packed["kind"])]) != row["response_type"]:
            raise ValueError("Packed response type differs")
        if int(packed["previous"]) != (-1 if row["previous"] is None else start + row["previous"]):
            raise ValueError("Packed causal history differs")
        if row["prompt"] is None:
            if packed["prompt"] != -1:
                raise ValueError("Unexpected packed prompt")
        else:
            if prompt_base is None:
                prompt_base = int(packed["prompt"]) - row["prompt"]
            if int(packed["prompt"]) != prompt_base + row["prompt"]:
                raise ValueError("Packed prompt reference differs")
        expected_flags = sum(bit for key, bit in FLAGS.items() if row.get(key, row["quality"].get(key, False)))
        if int(packed["flags"]) != expected_flags:
            raise ValueError("Packed quality flags differ")
        actual = _READER.vocabulary.decode(Dataset.tokens(arrays, "responses", start + index))
        if actual != row["response"]:
            raise ValueError("Packed response did not round-trip")
    # Every response is checked. State/prompt trees are checked at a fixed,
    # reproducible sample within every capture, including first and last.
    observed = sorted(set(range(0, len(document["observations"]), 32)) |
                      {0, len(document["observations"]) - 1})
    for index in observed:
        actual = _READER.vocabulary.decode(Dataset.tokens(arrays, "observations", observation_base + index))
        if actual != document["observations"][index]:
            raise ValueError("Packed observation did not round-trip")
    prompted = []
    if document["prompts"]:
        prompted = sorted(set(range(0, len(document["prompts"]), 16)) | {0, len(document["prompts"]) - 1})
        for index in prompted:
            actual = _READER.vocabulary.decode(Dataset.tokens(arrays, "prompts", prompt_base + index))
            if actual != document["prompts"][index]:
                raise ValueError("Packed prompt did not round-trip")
    result = dict(captures=1, responses=len(responses), observations_checked=len(observed), prompts_checked=len(prompted))
    if verify_sources:
        result["source_metadata"] = dict(capture=source["index"], file=source["file"], metadata=metadata)
    return result


def audit(path, *, workers=4, verify_sources=True):
    path = Path(path)
    reader = Dataset(path)
    manifest, root = reader.manifest, reader.root
    started = last_report = time.monotonic()
    for key in ("vocabulary", "archive", "capture_ledger"):
        if file_hash(root / manifest[key]["path"]) != manifest[key]["sha256"]:
            raise ValueError(f"Checksum differs for {key}")
    with gzip.open(root / manifest["capture_ledger"]["path"], "rt") as stream:
        sources = [json.loads(line) for line in stream]
    inventory = json.loads((root / "inventory.json").read_bytes())
    if (len(sources) != len(inventory) or len(sources) != manifest["captures"]
            or [r["index"] for r in sources] != list(range(len(sources)))
            or [r["file"] for r in sources] != [Path(r["file"]).name for r in inventory]):
        raise ValueError("Source capture inventory differs")
    assignments = np.load(root / manifest["split"]["path"], allow_pickle=False)
    if file_hash(root / manifest["split"]["path"]) != manifest["split"]["sha256"]:
        raise ValueError("Split assignments checksum differs")
    if file_hash(root / manifest["split"]["groups"]) != manifest["split"]["groups_sha256"]:
        raise ValueError("Capture group checksum differs")
    if "card_map" in manifest and file_hash(root / manifest["card_map"]["path"]) != manifest["card_map"]["sha256"]:
        raise ValueError("Card map checksum differs")
    matches = {0: set(), 1: set()}
    for source in sources:
        matches[int(assignments[source["index"]])].update(source["match_ids"])
    if matches[0] & matches[1]:
        raise ValueError("A match occurs in both training and validation")
    locations, kinds, partitions = {}, Counter(), Counter()
    for index, shard in enumerate(manifest["shards"]):
        for name, expected in shard["files"].items():
            if file_hash(root / shard["path"] / name) != expected["sha256"]:
                raise ValueError(f"Shard checksum differs: {shard['path']}/{name}")
        arrays = reader.shard(shard)
        validate(arrays, len(reader.vocabulary.values))
        rows = arrays["rows"]
        if len(rows) != shard["records"]:
            raise ValueError("Shard row count differs")
        if not np.array_equal(rows["partition"], assignments[rows["capture"]]):
            raise ValueError("A row has a different split than its capture")
        for token, count in zip(*np.unique(rows["kind"], return_counts=True)):
            kinds[json.loads(reader.vocabulary.values[int(token)])] += int(count)
        for label, count in zip(*np.unique(rows["partition"], return_counts=True)):
            partitions[("training", "validation")[int(label)]] += int(count)
        if not len(rows):
            continue
        boundaries = np.r_[0, np.flatnonzero(rows["capture"][1:] != rows["capture"][:-1]) + 1, len(rows)]
        for start, end in zip(boundaries[:-1], boundaries[1:]):
            capture = int(rows[int(start)]["capture"])
            if capture in locations:
                raise ValueError("A capture is unexpectedly split across shards")
            locations[capture] = index, int(start), int(end)
    expected_kinds = {key.removeprefix("response_type:"): value for key, value in manifest["counts"].items()
                      if key.startswith("response_type:")}
    if kinds != Counter(expected_kinds) or partitions != Counter(manifest["partitions"]):
        raise ValueError("Packed response family or split totals differ")
    tasks = [(source, Path(inventory[source["index"]]["file"]), locations.get(source["index"]), verify_sources)
             for source in sources]
    totals = Counter()
    metadata_temp = root / "capture-metadata.jsonl.gz.tmp"
    with ExitStack() as stack:
        metadata_stream = stack.enter_context(gzip_writer(metadata_temp)) if verify_sources else None
        pool = stack.enter_context(ProcessPoolExecutor(max_workers=workers, mp_context=mp.get_context("spawn"),
                                                        initializer=initialize, initargs=(path,)))
        # Bound queued results; complete captures can contain large snapshots.
        pending, iterator = [], iter(tasks)
        for _ in range(workers * 2):
            task = next(iterator, None)
            if task is not None:
                pending.append(pool.submit(audit_capture, task))
        while pending:
            checked = pending.pop(0).result()
            if verify_sources:
                write_row(metadata_stream, checked.pop("source_metadata"))
            totals.update(checked)
            task = next(iterator, None)
            if task is not None:
                pending.append(pool.submit(audit_capture, task))
            now = time.monotonic()
            if now - last_report >= 30 or totals["captures"] == manifest["captures"]:
                print(json.dumps(dict(phase="audit-native", **totals, total=manifest["captures"],
                                      seconds=round(now-started))), flush=True)
                last_report = now
    if totals["responses"] != manifest["records"] or totals["captures"] != manifest["captures"]:
        raise ValueError("Incomplete audit")
    metadata_info = None
    if verify_sources:
        metadata_target = root / "capture-metadata.jsonl.gz"
        metadata_temp.replace(metadata_target)
        metadata_info = dict(path=metadata_target.name, sha256=file_hash(metadata_target),
                             captures=totals["captures"], use="Provenance only; excluded from learner inputs")
    result = dict(verified=True, **totals, sources_verified=verify_sources,
        records=manifest["records"], parsed_responses=manifest["parsed_responses"],
        source_client_headers=manifest["counts"]["source_client_headers"],
        match_disjoint=True, partitions=dict(partitions), response_types=dict(kinds),
        bytes=dict(packed=sum(v["bytes"] for s in manifest["shards"] for v in s["files"].values()),
                   canonical=manifest["archive"]["bytes"]),
        dataset_sha256=file_hash(path), capture_metadata=metadata_info, elapsed_seconds=time.monotonic()-started)
    write_json(root / "audit.json", result)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dataset", type=Path)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--skip-originals", action="store_true", help="Verify archived/packed data only")
    args = parser.parse_args()
    if args.workers < 1:
        parser.error("--workers must be positive")
    print(json.dumps(audit(args.dataset, workers=args.workers, verify_sources=not args.skip_originals), indent=2))


if __name__ == "__main__":
    main()
