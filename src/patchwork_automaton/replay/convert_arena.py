"""Convert Arena captures to complete native decisions and NumPy shards.

The former narrow Hartford projection is retained only behind --hartford-pilot.
"""

import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from contextlib import contextmanager
import gzip
from hashlib import file_digest, sha256
from io import TextIOWrapper
import json
from pathlib import Path
import random
import multiprocessing as mp
from shutil import copyfile
from tempfile import TemporaryDirectory
import time


PARTITIONS = ("training", "validation")
DECISIONS = "arena-decisions.jsonl.gz"
INDEX = "samples.jsonl.gz"


def file_hash(path):
    with path.open("rb") as stream:
        return file_digest(stream, "sha256").hexdigest()


def write_json(path, data):
    path.write_text(json.dumps(data, indent=2, sort_keys=True, allow_nan=False) + "\n", encoding="utf-8")


@contextmanager
def gzip_writer(path):
    # Suppress filename and timestamp fields so the same data yields the same archive.
    with path.open("wb") as raw:
        with gzip.GzipFile(filename="", mode="wb", fileobj=raw, compresslevel=5, mtime=0) as compressed:
            with TextIOWrapper(compressed, encoding="utf-8", newline="\n") as stream:
                yield stream


def write_row(stream, row):
    stream.write(json.dumps(row, separators=(",", ":"), sort_keys=True, allow_nan=False) + "\n")


def select_captures(root, cohort, *, cohort_limit, random_limit, seed, all_captures=False):
    if cohort_limit < 0 or random_limit < 0:
        raise ValueError("Capture counts must be nonnegative")
    available = {path.name: path for path in root.glob("*.json.gz") if path.is_file()}
    if all_captures:
        if not available:
            raise ValueError("No gzip replay captures found")
        return [(available[name], "all_downloads") for name in sorted(available)]
    cohort_names = set()
    if cohort is not None:
        data = json.loads(cohort.read_bytes())
        if data.get("schema") != 1:
            raise ValueError("Unknown coverage cohort schema")
        cohort_names = {
            Path(capture["file"]).name.removesuffix(".gz") + ".gz"
            for game in data["games"] if game["reached_play"] for capture in game["captures"]
        }
    rng = random.Random(seed)
    groups = []
    for group, names, limit in (
        ("coverage_cohort", available.keys() & cohort_names, cohort_limit if cohort is not None else 0),
        ("other_downloads", available.keys() - cohort_names, random_limit),
    ):
        if len(names) < limit:
            raise ValueError(f"Requested {limit} captures from {group}, but found {len(names)}")
        groups.extend((available[name], group) for name in rng.sample(sorted(names), limit))
    if not groups:
        raise ValueError("The pilot needs at least one capture")
    return groups


def partition_for(match_id, seed):
    bucket = int.from_bytes(sha256(f"{seed}/{match_id}".encode()).digest()[:8], "big")
    return "validation" if bucket < (1 << 64) // 5 else "training"


def _extract_capture(task):
    from .arena_decisions import extract_replay

    path, group, seed = task
    source = {"file": path.name, "group": group, "sha256": file_hash(path)}
    try:
        decisions, stats = extract_replay(path)
    except (EOFError, OSError, ValueError) as error:
        source["error"] = f"{type(error).__name__}: {error}"
        decisions, stats = [], {"unreadable_capture": 1}
    groups = {}
    for decision in decisions:
        key = decision["match_id"], decision["game_number"], decision["seat"]
        decision["partition"] = partition_for(decision["match_id"], seed)
        groups.setdefault(key, []).append(decision)
    segments = []
    for key, rows in groups.items():
        kinds = Counter(row["choices"][row["selected"]]["actionType"] for row in rows)
        payload = "".join(json.dumps(row, separators=(",", ":"), sort_keys=True,
                                     allow_nan=False) + "\n" for row in rows).encode()
        segments.append((key, len(rows), kinds, gzip.compress(payload, compresslevel=5, mtime=0)))
    return source, stats, segments


def capture_results(captures, seed, workers):
    tasks = iter((path, group, seed) for path, group in captures)
    if workers == 1:
        yield from map(_extract_capture, tasks)
        return
    with ProcessPoolExecutor(max_workers=workers, mp_context=mp.get_context("spawn")) as pool:
        pending = [pool.submit(_extract_capture, next(tasks)) for _ in range(min(workers, len(captures)))]
        while pending:
            future = pending.pop(0)
            yield future.result()
            task = next(tasks, None)
            if task is not None:
                pending.append(pool.submit(_extract_capture, task))


def extract_decisions(captures, output, *, seed, workers=1):
    from .arena_decisions import SCHEMA_VERSION

    counters, kinds = Counter(), Counter()
    seen_perspectives = set()
    sources = []
    started = last_report = time.monotonic()
    with output.open("wb") as stream:
        for source, stats, segments in capture_results(captures, seed, workers):
            counters.update(stats)
            written = 0
            for key, count, selected_kinds, compressed in segments:
                if key in seen_perspectives:
                    counters["duplicate_perspective_decision"] += count
                    continue
                stream.write(compressed)
                written += count
                kinds.update(selected_kinds)
                seen_perspectives.add(key)
            source.update(decisions=written, extraction=stats)
            sources.append(source)
            now = time.monotonic()
            if now - last_report >= 30 or len(sources) == len(captures):
                print(json.dumps(dict(phase="extract", captures=len(sources), total=len(captures),
                                      decisions=sum(kinds.values()), seconds=round(now-started))), flush=True)
                last_report = now
        if not kinds:
            stream.write(gzip.compress(b"", mtime=0))
    return {
        "schema": 1, "decision_schema": SCHEMA_VERSION, "path": output.name,
        "sha256": file_hash(output), "bytes": output.stat().st_size,
        "count": sum(kinds.values()), "selected_actions": kinds, "counts": counters, "sources": sources,
    }


class ShardWriter:
    def __init__(self, root, partition, limit):
        self.root = root
        self.partition = partition
        self.limit = limit
        self.rows = []
        self.entries = []
        self.builder = self.new_builder()

    @staticmethod
    def new_builder():
        from ..neural.compact_identity import PackedBuilder

        return PackedBuilder()

    def append(self, record, decision, line_number):
        self.builder.append(record)
        self.rows.append({
            "decision_line": line_number, "match_id": decision["match_id"],
            "replay_id": decision["replay_id"], "game_number": decision["game_number"],
            "seat": decision["seat"], "decision_index": decision["decision_index"],
            "selected": int(record.action), "candidates": len(record.roles),
        })
        if len(self.rows) == self.limit:
            self.flush()

    def flush(self):
        import numpy as np

        if not self.rows:
            return
        relative = Path("packed") / f"{self.partition}-{len(self.entries):05d}"
        directory = self.root / relative
        directory.mkdir(parents=True)
        files = {}
        for name, array in sorted(self.builder.finish().items()):
            target = directory / f"{name}.npy"
            np.save(target, array, allow_pickle=False)
            files[target.name] = {"bytes": target.stat().st_size, "sha256": file_hash(target)}
        target = directory / INDEX
        with gzip_writer(target) as stream:
            for row in self.rows:
                write_row(stream, row)
        files[target.name] = {"bytes": target.stat().st_size, "sha256": file_hash(target)}
        self.entries.append({
            "partition": self.partition, "path": relative.as_posix(), "samples": len(self.rows),
            "match_ids": sorted({row["match_id"] for row in self.rows}), "files": files,
        })
        self.rows.clear()
        self.builder = self.new_builder()


def pack_decisions(decisions_path, output, mapping, *, samples_per_shard):
    from ..neural.compact_identity import IdentityEncoder, VERSION
    from .arena_hartford import ADAPTER_VERSION, UnsupportedDecision, make_record

    if samples_per_shard < 1:
        raise ValueError("Shard sample limit must be positive")
    encoder = IdentityEncoder()
    writers = {part: ShardWriter(output, part, samples_per_shard) for part in PARTITIONS}
    rejects, kinds = Counter(), {part: Counter() for part in PARTITIONS}
    started = last_report = time.monotonic()
    with gzip.open(decisions_path, "rt", encoding="utf-8") as stream:
        for line_number, line in enumerate(stream, 1):
            now = time.monotonic()
            if now - last_report >= 30:
                print(json.dumps(dict(phase="pack", decisions=line_number,
                                      admitted=sum(sum(c.values()) for c in kinds.values()),
                                      seconds=round(now-started))), flush=True)
                last_report = now
            decision = json.loads(line)
            try:
                record = make_record(decision, mapping, encoder=encoder)
            except UnsupportedDecision as error:
                rejects[error.reason] += 1
                continue
            part = decision["partition"]
            writers[part].append(record, decision, line_number)
            kinds[part][decision["choices"][decision["selected"]]["actionType"]] += 1
    for writer in writers.values():
        writer.flush()
    return {
        "representation": VERSION, "encoder": encoder.manifest(), "adapter": ADAPTER_VERSION,
        "packed_selected_actions": kinds, "packing_rejections": rejects,
        "shards": [entry for writer in writers.values() for entry in writer.entries],
    }


@contextmanager
def staged_output(output):
    if output.exists() and (not output.is_dir() or any(output.iterdir())):
        raise FileExistsError(f"Pilot output must be new or empty: {output}")
    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=output.parent, prefix=".arena-conversion-") as directory:
        stage = Path(directory) / output.name
        stage.mkdir()
        yield stage
        stage.rename(output)


def read_saved_card_map(path):
    with gzip.open(path, "rt", encoding="utf-8") as stream:
        return {int(key): value for key, value in json.load(stream).items()}


def convert(root, output, *, cohort, card_csv, scryfall, seed, cohort_limit, random_limit, samples_per_shard,
            saved_card_map=None, all_captures=False, workers=1):
    from .arena_hartford import load_card_map

    if workers < 1:
        raise ValueError("Expected positive converter workers")
    captures = select_captures(root, cohort, cohort_limit=cohort_limit, random_limit=random_limit,
                              seed=seed, all_captures=all_captures)
    if saved_card_map is not None:
        mapping = read_saved_card_map(saved_card_map)
        card_sources = (saved_card_map,)
    else:
        mapping = load_card_map(card_csv, scryfall)
        card_sources = (card_csv, scryfall)
    with staged_output(output) as stage:
        decisions_path = stage / DECISIONS
        extraction = extract_decisions(captures, decisions_path, seed=seed, workers=workers)
        packed = pack_decisions(decisions_path, stage, mapping, samples_per_shard=samples_per_shard)
        card_map = stage / "arena-card-map.json.gz"
        with gzip_writer(card_map) as stream:
            write_row(stream, mapping)
        manifest = {
            "schema": 1, "split_seed": seed, "validation_fraction": 0.2,
            "replay_directory": str(root.resolve()),
            "coverage_cohort": None if cohort is None else {"name": cohort.name, "sha256": file_hash(cohort)},
            "card_map": {
                "path": card_map.name, "sha256": file_hash(card_map), "cards": len(mapping),
                "sources": [{"name": path.name, "sha256": file_hash(path)}
                            for path in card_sources if path is not None],
            },
            "decisions": DECISIONS, "extraction": extraction, **packed,
        }
        write_json(stage / "dataset.json", manifest)
    return manifest


def repack(root, output, *, samples_per_shard):
    from .arena_decisions import SCHEMA_VERSION

    manifest = json.loads((root / "dataset.json").read_bytes())
    if manifest.get("schema") != 1 or manifest["extraction"]["decision_schema"] != SCHEMA_VERSION:
        raise ValueError("Unsupported Arena decision dataset schema")
    with staged_output(output) as stage:
        for name, expected in ((manifest["decisions"], manifest["extraction"]["sha256"]),
                               (manifest["card_map"]["path"], manifest["card_map"]["sha256"])):
            if Path(name).name != name:
                raise ValueError(f"Invalid dataset filename: {name}")
            target = stage / name
            copyfile(root / name, target)
            if file_hash(target) != expected:
                raise ValueError(f"Dataset hash mismatch: {name}")
        mapping = read_saved_card_map(stage / manifest["card_map"]["path"])
        manifest.update(pack_decisions(stage / manifest["decisions"], stage, mapping,
                                       samples_per_shard=samples_per_shard))
        write_json(stage / "dataset.json", manifest)
    return manifest


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path, help="Directory of .json.gz Arena captures or a saved decision dataset")
    parser.add_argument("output", type=Path, help="New or empty dataset directory")
    parser.add_argument("--cohort", type=Path, help="Optional existing RustMage coverage cohort")
    cards = parser.add_mutually_exclusive_group()
    cards.add_argument("--card-csv", type=Path, help="17Lands Arena card identity CSV")
    cards.add_argument("--card-map", type=Path, help="Saved arena-card-map.json.gz from an earlier conversion")
    cards.add_argument("--repack", action="store_true", help="Reuse the saved decisions and card map from source")
    parser.add_argument("--scryfall", type=Path, help="Optional Scryfall Arena card ID lookup")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--cohort-limit", type=int, default=40)
    parser.add_argument("--random-limit", type=int, default=24)
    parser.add_argument("--samples-per-shard", type=int, default=8192)
    parser.add_argument("--all", action="store_true", help="Convert every .json.gz capture")
    parser.add_argument("--workers", type=int, default=1, help="Parallel replay extraction processes")
    parser.add_argument("--hartford-pilot", action="store_true",
                        help="Explicitly request the old, restricted Hartford opening-play projection")
    parser.add_argument("--shard-mib", type=int, default=64, help="Native NumPy shard size target")
    parser.add_argument("--resume", action="store_true", help="Resume a checkpointed native conversion")
    args = parser.parse_args()
    if not args.hartford_pilot:
        if args.repack or args.cohort or args.card_csv or args.scryfall:
            parser.error("These legacy projection options require --hartford-pilot; native conversion reads all captures")
        from .convert_arena_native import convert as convert_native
        manifest = convert_native(sorted(args.source.glob("*.json.gz")), args.output,
                                  workers=args.workers, seed=args.seed, shard_mib=args.shard_mib,
                                  resume=args.resume, card_map=args.card_map)
        print(json.dumps({key: manifest[key] for key in
                          ("captures", "records", "parsed_responses", "partitions")}, indent=2))
        return
    if args.scryfall and not args.card_csv:
        parser.error("--scryfall requires --card-csv")
    if args.repack:
        manifest = repack(args.source, args.output, samples_per_shard=args.samples_per_shard)
    elif args.card_csv or args.card_map:
        manifest = convert(
            args.source, args.output, cohort=args.cohort, card_csv=args.card_csv, scryfall=args.scryfall,
            seed=args.seed, cohort_limit=args.cohort_limit, random_limit=args.random_limit,
            samples_per_shard=args.samples_per_shard, saved_card_map=args.card_map,
            all_captures=args.all, workers=args.workers,
        )
    else:
        parser.error("specify --card-csv, --card-map, or --repack")
    print(json.dumps({
        "dataset": str(args.output / "dataset.json"), "extracted": manifest["extraction"]["count"],
        "packed": {part: sum(row["samples"] for row in manifest["shards"] if row["partition"] == part)
                   for part in PARTITIONS},
        "packing_rejections": manifest["packing_rejections"],
    }, indent=2))


if __name__ == "__main__":
    main()
