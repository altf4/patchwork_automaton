"""Convert complete Arena captures to native decisions and lossless NumPy shards."""

import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
import gzip
from hashlib import sha256
import json
import multiprocessing as mp
import os
from pathlib import Path
import shutil
import time

import numpy as np

from . import arena_native, arena_numpy
from .convert_arena import file_hash, partition_for, write_json


ARCHIVE = "arena-native-replays.jsonl.gz"
LEDGER = "captures.jsonl.gz"


def json_bytes(value):
    return (json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False) + "\n").encode()


def save_gzip(path, value):
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_bytes(gzip.compress(json_bytes(value), compresslevel=5, mtime=0))
    temporary.replace(path)


def process_capture(task):
    path, index, seed, reused = task
    try:
        source_hash = file_hash(path)
        if reused is None:
            document = arena_native.extract_replay(path)
        else:
            if source_hash != reused["sha256"]:
                raise ValueError("Original changed since saved native capture")
            with Path(reused["archive"]).open("rb") as stream:
                stream.seek(reused["archive_offset"])
                document = json.loads(gzip.decompress(stream.read(reused["archive_bytes"])))
            if document["schema"] != arena_native.SCHEMA or document["replay_id"] != path.name.removesuffix(".json.gz"):
                raise ValueError("Saved native capture schema or identity differs")
            document = arena_native.sanitize_document(document)
        document["split_seed"] = seed

        def split(match):
            return int(partition_for(match or "unidentified-capture:" + path.name, seed) == "validation")

        vocabulary, arrays = arena_numpy.encode_capture(document, split)
        arena_numpy.validate(arrays, len(vocabulary))
        arrays["rows"]["capture"] = index
        source = dict(index=index, file=path.name, bytes=path.stat().st_size,
                      sha256=source_hash, records=len(arrays["rows"]),
                      match_ids=document["match_ids"], counts=document["counts"],
                      partitions={name: int(np.sum(arrays["rows"]["partition"] == i))
                                  for i, name in enumerate(("training", "validation"))})
        archive = gzip.compress(json_bytes(document), compresslevel=5, mtime=0)
        return source, archive, vocabulary, arrays
    except Exception as error:
        raise RuntimeError(f"Failed to convert {path.name}: {error}") from error


def results(tasks, workers):
    tasks = iter(tasks)
    if workers == 1:
        yield from map(process_capture, tasks)
        return
    with ProcessPoolExecutor(max_workers=workers, mp_context=mp.get_context("spawn")) as pool:
        pending = []
        for _ in range(workers * 2):
            task = next(tasks, None)
            if task is not None:
                pending.append(pool.submit(process_capture, task))
        while pending:
            result = pending.pop(0).result()
            task = next(tasks, None)
            if task is not None:
                pending.append(pool.submit(process_capture, task))
            yield result


def assign_partitions(stage, shards, seed, total):
    """Keep all captures connected by any shared match in one partition.

This also assigns pregame responses without a match ID alongside their replay.
It avoids leakage when a capture contains reconnects or more than one match.
"""
    parent, captures = {}, []

    def find(key):
        parent.setdefault(key, key)
        while parent[key] != key:
            parent[key] = parent[parent[key]]
            key = parent[key]
        return key

    with gzip.open(stage / LEDGER, "rt") as stream:
        for line in stream:
            capture = json.loads(line)
            keys = capture["match_ids"] or ["unidentified-capture:" + capture["file"]]
            for key in keys[1:]:
                a, b = sorted((find(keys[0]), find(key)))
                parent[b] = a
            captures.append((capture["index"], keys[0], capture["records"]))
    if len(captures) != total or [row[0] for row in captures] != list(range(total)):
        raise ValueError("Incomplete capture ledger")
    assignments = np.zeros(total, dtype=np.uint8)
    groups = []
    for index, key, records in captures:
        group = find(key)
        label = partition_for(group, seed)
        assignments[index] = int(label == "validation")
        groups.append(dict(capture=index, group=group, partition=label, records=records))
    target = stage / "capture_partitions.npy"
    np.save(target, assignments, allow_pickle=False)
    group_path = stage / "capture_groups.jsonl.gz"
    group_path.write_bytes(gzip.compress(b"".join(json_bytes(row) for row in groups), mtime=0))
    partitions = Counter()
    for shard in shards:
        path = stage / shard["path"] / "rows.npy"
        rows = np.load(path, mmap_mode="r+", allow_pickle=False)
        rows["partition"] = assignments[rows["capture"]]
        rows.flush()
        shard["partitions"] = {name: int(np.sum(rows["partition"] == i))
                               for i, name in enumerate(("training", "validation"))}
        partitions.update(shard["partitions"])
        shard["files"]["rows.npy"]["sha256"] = file_hash(path)
    return partitions, dict(strategy="connected_capture_match", path=target.name,
                            sha256=file_hash(target), groups=group_path.name,
                            groups_sha256=file_hash(group_path))


def convert(captures, output, *, workers=4, seed=42, shard_mib=64, resume=False, card_map=None,
            reuse_from=None):
    output = Path(output).resolve()
    captures = [Path(path).resolve() for path in captures]
    if not captures or workers < 1 or shard_mib < 1:
        raise ValueError("Expected captures and positive worker/shard limits")
    if output.exists():
        raise FileExistsError(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    stage = output.with_name("." + output.name + ".inprogress")
    inventory = [{"file": str(path), "bytes": path.stat().st_size, "mtime_ns": path.stat().st_mtime_ns}
                 for path in captures]
    reused = {}
    reuse_info = None
    if reuse_from is not None:
        reuse_from = Path(reuse_from).resolve()
        checkpoint_source = reuse_from / ".checkpoint.json.gz"
        if checkpoint_source.exists():
            with gzip.open(checkpoint_source, "rt") as stream:
                saved = json.load(stream)
            with (reuse_from / LEDGER).open("rb") as stream:
                ledger_bytes = gzip.decompress(stream.read(saved["ledger_offset"]))
        else:
            ledger_bytes = gzip.decompress((reuse_from / LEDGER).read_bytes())
        for line in ledger_bytes.splitlines():
            row = json.loads(line)
            reused[row["file"]] = dict(archive=str(reuse_from / ARCHIVE),
                **{key: row[key] for key in ("archive_offset", "archive_bytes", "sha256")})
        reuse_info = dict(path=str(reuse_from), captures=len(reused),
                          ledger_sha256=sha256(ledger_bytes).hexdigest())
    config = dict(schema=arena_native.SCHEMA, representation=arena_numpy.VERSION,
                  seed=seed, shard_mib=shard_mib, split_strategy="connected_capture_match",
                  reused_native_captures=reuse_info,
                  inventory_sha256=sha256(json_bytes(inventory)).hexdigest(),
                  code_sha256={path.name: file_hash(path) for path in
                               (Path(__file__), Path(arena_native.__file__), Path(arena_numpy.__file__))})
    checkpoint_path = stage / ".checkpoint.json.gz"
    if stage.exists():
        if not resume or not checkpoint_path.exists():
            raise FileExistsError(f"Unfinished conversion at {stage}; use --resume for a saved checkpoint")
        with gzip.open(checkpoint_path, "rt") as stream:
            checkpoint = json.load(stream)
        if checkpoint["config"] != config:
            raise ValueError("Source inventory, schema, or converter changed since checkpoint")
        vocabulary = arena_numpy.Vocabulary(checkpoint["vocabulary"])
        processed, shards = checkpoint["processed"], checkpoint["shards"]
        counts, partitions = Counter(checkpoint["counts"]), Counter(checkpoint["partitions"])
        for path in (stage / "packed").glob("shard-*"):
            if path.name not in {Path(row["path"]).name for row in shards}:
                shutil.rmtree(path)
    else:
        stage.mkdir()
        (stage / "packed").mkdir()
        write_json(stage / "inventory.json", inventory)
        checkpoint = dict(archive_offset=0, ledger_offset=0)
        vocabulary, processed, shards, counts, partitions = arena_numpy.Vocabulary(), 0, [], Counter(), Counter()
    parts, buffered_bytes, buffered_captures = [], 0, 0
    started = last_report = time.monotonic()

    with (stage / ARCHIVE).open("r+b" if (stage / ARCHIVE).exists() else "w+b") as archive, \
         (stage / LEDGER).open("r+b" if (stage / LEDGER).exists() else "w+b") as ledger:
        for stream, key in ((archive, "archive_offset"), (ledger, "ledger_offset")):
            stream.seek(checkpoint[key])
            stream.truncate()

        def flush():
            nonlocal parts, buffered_bytes, buffered_captures
            if parts:
                arrays = arena_numpy.compact_tokens(arena_numpy.concatenate(parts), len(vocabulary.values))
                arena_numpy.validate(arrays, len(vocabulary.values))
                path = Path("packed") / f"shard-{len(shards):05d}"
                target = stage / path
                target.mkdir()
                files = {}
                for name, values in arrays.items():
                    file = target / (name + ".npy")
                    np.save(file, values, allow_pickle=False)
                    files[file.name] = dict(sha256=file_hash(file), bytes=file.stat().st_size)
                shards.append(dict(path=str(path), records=len(arrays["rows"]), files=files,
                    partitions={name: int(np.sum(arrays["rows"]["partition"] == i))
                                for i, name in enumerate(("training", "validation"))}))
            archive.flush()
            ledger.flush()
            os.fsync(archive.fileno())
            os.fsync(ledger.fileno())
            save_gzip(checkpoint_path, dict(config=config, vocabulary=vocabulary.values,
                processed=processed, shards=shards, counts=counts, partitions=partitions,
                archive_offset=archive.tell(), ledger_offset=ledger.tell()))
            parts, buffered_bytes, buffered_captures = [], 0, 0

        tasks = [(path, index, seed, reused.get(path.name)) for index, path in enumerate(captures) if index >= processed]
        for source, compressed, local_vocabulary, arrays in results(tasks, workers):
            mapping = np.fromiter((vocabulary.intern(token) for token in local_vocabulary),
                                  dtype=np.uint32, count=len(local_vocabulary))
            for name in arena_numpy.STREAMS:
                arrays[name] = mapping[arrays[name]]
            arrays["rows"]["kind"] = mapping[arrays["rows"]["kind"]]
            source["archive_offset"] = archive.tell()
            source["archive_bytes"] = len(compressed)
            archive.write(compressed)
            ledger.write(gzip.compress(json_bytes({k: v for k, v in source.items() if k != "partitions"}),
                                       compresslevel=5, mtime=0))
            counts.update(source["counts"])
            partitions.update(source["partitions"])
            parts.append(arrays)
            buffered_bytes += sum(array.nbytes for array in arrays.values())
            buffered_captures += 1
            processed += 1
            if buffered_bytes >= shard_mib * 1024**2 or buffered_captures >= 128:
                flush()
            current = time.monotonic()
            if current - last_report >= 30 or processed == len(captures):
                print(json.dumps(dict(phase="convert-native", captures=processed, total=len(captures),
                    records=counts["packed_records"], vocabulary=len(vocabulary.values),
                    shards=len(shards), seconds=round(current-started))), flush=True)
                last_report = current
        flush()
    if counts["client_records"] != counts["packed_records"] or sum(row["records"] for row in shards) != counts["client_records"]:
        raise ValueError("Not every client record was packed")
    partitions, split = assign_partitions(stage, shards, seed, processed)
    vocabulary_path = stage / "vocabulary.json.gz"
    save_gzip(vocabulary_path, vocabulary.values)
    if card_map is not None:
        shutil.copyfile(card_map, stage / "arena-card-map.json.gz")
    manifest = dict(schema=1, representation=arena_numpy.VERSION, decision_schema=arena_native.SCHEMA,
        captures=processed, records=counts["packed_records"], parsed_responses=counts["parsed_responses"],
        counts=dict(counts), partitions=dict(partitions), split_seed=seed, validation_fraction=0.2, split=split,
        flags=arena_numpy.FLAGS, row_dtype=arena_numpy.ROW_DTYPE.descr,
        vocabulary=dict(path=vocabulary_path.name, tokens=len(vocabulary.values), sha256=file_hash(vocabulary_path)),
        archive=dict(path=ARCHIVE, bytes=(stage / ARCHIVE).stat().st_size, sha256=file_hash(stage / ARCHIVE)),
        capture_ledger=dict(path=LEDGER, sha256=file_hash(stage / LEDGER)),
        shards=shards, conversion=config,
        contract=dict(observations="Causal recorded-seat views; missing state is explicitly marked incomplete",
            responses="Every outbound client record, including all decision types, settings, canceled and rewound actions",
            unparsed="Undecodable source blocks are retained in source_gaps; response-null rows are marked has_response=false",
            tokens="Lossless dictionary-encoded JSON lexical tokens; no sequence truncation or simulator/card whitelist",
            history="The previous row reference preserves the causal response chain within each game/perspective",
            training="Use the supplied native reader; this is not the Hartford simulator feature representation"))
    if card_map is not None:
        manifest["card_map"] = dict(path="arena-card-map.json.gz", sha256=file_hash(stage / "arena-card-map.json.gz"))
    write_json(stage / "dataset.json", manifest)
    checkpoint_path.unlink()
    stage.rename(output)
    return manifest


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--shard-mib", type=int, default=64)
    parser.add_argument("--limit", type=int, help="Explicit test subset; the default converts every capture")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--card-map", type=Path)
    parser.add_argument("--reuse-from", type=Path, help="Repack saved native captures before reading remaining originals")
    args = parser.parse_args()
    captures = sorted(args.source.glob("*.json.gz"))
    if args.limit is not None:
        if args.limit < 1:
            parser.error("--limit must be positive")
        captures = captures[:args.limit]
    result = convert(captures, args.output, workers=args.workers, seed=args.seed,
                     shard_mib=args.shard_mib, resume=args.resume, card_map=args.card_map,
                     reuse_from=args.reuse_from)
    print(json.dumps({key: result[key] for key in ("captures", "records", "parsed_responses", "partitions")}, indent=2))


if __name__ == "__main__":
    main()
