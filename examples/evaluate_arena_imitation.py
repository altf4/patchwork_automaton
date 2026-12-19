"""Evaluate an Arena imitation checkpoint against all ten scripted Hartford agents."""

import argparse
import asyncio
from collections import Counter
import json
import math
import os
from pathlib import Path
import time

from examples.verify_hartford_imitation import schedule, validate_eval_row, write_once
from patchwork_automaton.baselines.standard_decks import HARTFORD_DECKS
from patchwork_automaton.rl.hartford_evaluation import atomic_json, sha256, summarize, outcome_summary


def evaluation_schedule(seed, repeats, smoke=False):
    if repeats < 1:
        raise ValueError("Expected a positive matchup repeat count")
    base = schedule(seed, smoke=smoke, evaluation=True)
    return [dict(row, index=i * len(base) + row["index"], seed=seed + i * len(base) + row["index"])
            for i in range(repeats) for row in base]


def runtime_pins():
    from patchwork_automaton.backends.rustmage import load_binding, runtime_observation_schema, RUSTMAGE_REVISION
    binding = load_binding()
    root = Path(binding.__file__).parents[1]
    library = Path(os.environ.get("RUSTMAGE_LIBRARY", root / "target/release/librustmage.so")).resolve()
    return dict(revision=os.environ.get("PATCHWORK_RUSTMAGE_RUNTIME_REVISION", RUSTMAGE_REVISION),
                observation_schema=runtime_observation_schema(), library=str(library),
                library_sha256=sha256(library), binding_sha256=sha256(Path(binding.__file__)),
                schema_sha256=sha256(root / "data/observation-schema.txt"))


def evaluation_row(row):
    if row.get("status") == "cutoff" and row.get("reason") == "decision_limit":
        return dict(row, status="draw", draw=True, adjudicated=True,
                    winner_seat=None, winner_deck=None, learner_won=False)
    return row


async def evaluate(args):
    from patchwork_automaton.baselines.hartford import HartfordBaseline
    from patchwork_automaton.neural.standard_policy import StandardPolicy
    from patchwork_automaton.neural.inference_processes import weights_digest
    from patchwork_automaton.rl.rustmage_processes import ProcessGameCollector

    policy = StandardPolicy.load(args.policy)
    model_digest = weights_digest(policy.model.get_weights())
    expected = evaluation_schedule(args.seed, args.repeats, args.smoke)
    args.output.mkdir(parents=True, exist_ok=True)
    write_once(args.output / "protocol.json", dict(
        policy_sha256=sha256(args.policy), model_weights_sha256=model_digest,
        policy_manifest_sha256=sha256(args.policy.with_suffix(".manifest.json")),
        runtime=runtime_pins(), evaluator_sha256=sha256(Path(__file__)),
        opponent="patchwork_automaton.baselines.hartford.HartfordBaseline",
        baseline_source_sha256=sha256(Path(__import__(HartfordBaseline.__module__, fromlist=["x"]).__file__)),
        decklist_sha256=sha256(Path(__file__).parents[1] / "src/patchwork_automaton/data/hartford-standard-decklists.json"),
        deck_ids=list(HARTFORD_DECKS), mode="greedy" if args.greedy else "sampled",
        temperature=args.temperature,
        games=len(expected), seed=args.seed, repeats=args.repeats, smoke=args.smoke,
        game_timeout=args.game_timeout, max_turns=50, max_decisions=6000,
        decision_limit_policy="adjudicated_draw",
    ))
    write_once(args.output / "schedule.json", expected)
    rows, missing = {}, []
    for planned in expected:
        target = args.output / "outcomes" / f"game-{planned['index']}.json"
        handoff = args.output / "handoffs" / target.name
        if target.exists():
            row = json.loads(target.read_bytes())
        elif handoff.exists():
            saved = json.loads(handoff.read_bytes())
            payload = json.dumps(saved["row"], sort_keys=True, separators=(",", ":"), allow_nan=False).encode()
            from hashlib import sha256 as digest
            if digest(payload).hexdigest() != saved["sha256"]:
                raise ValueError("Completed game handoff checksum differs")
            row = saved["row"]
            write_once(target, row)
        else:
            missing.append(planned)
            continue
        row = evaluation_row(row)
        validate_eval_row(row, planned)
        rows[planned["index"]] = row

    started = time.monotonic()
    collector = ProcessGameCollector(policy.model, workers=args.workers, inference_processes=2,
                                     inference_device="cpu") if missing else None
    try:
        if collector:
            await collector.start(version=0)

            def completed(row):
                row = evaluation_row(row)
                target = args.output / "outcomes" / f"game-{row['index']}.json"
                write_once(target, row)
                validate_eval_row(row, expected[row["index"]])
                rows[row["index"]] = row
                if len(rows) % 20 == 0 or len(rows) == len(expected):
                    progress = dict(completed=len(rows), total=len(expected), seconds=time.monotonic()-started,
                                    outcomes=outcome_summary(rows.values()))
                    atomic_json(args.output / "progress.json", progress)
                    print(json.dumps(progress), flush=True)

            jobs = [dict(index=row["index"], seed=row["seed"], game=row) for row in missing]
            await collector.run_schedule(
                jobs, game_runner="standard_ppo", output=None,
                diagnostics=str(args.output / "diagnostics"), game_timeout=args.game_timeout,
                max_turns=50, max_decisions=6000, greedy=args.greedy, temperature=args.temperature,
                opponent_policy_factory=HartfordBaseline,
                completed_result_directory=str(args.output / "handoffs"), progress=completed,
            )
    finally:
        if collector:
            await collector.close()
    if weights_digest(policy.model.get_weights()) != model_digest or len(rows) != len(expected):
        raise ValueError("Evaluation changed policy weights or has missing games")
    games = [rows[i] for i in range(len(expected))]
    result = dict(
        overall=summarize(games, HARTFORD_DECKS),
        by_learner_deck={deck: outcome_summary(row for row in games if row["learner_deck"] == deck)
                         for deck in HARTFORD_DECKS},
        by_opponent_deck={deck: outcome_summary(row for row in games if row["opponent_deck"] == deck)
                          for deck in HARTFORD_DECKS},
        adjudications=dict(Counter(row.get("reason", "unspecified") for row in games if row.get("adjudicated"))),
        policy_sha256=sha256(args.policy), games=games,
    )
    write_once(args.output / "result.json", result)
    print(json.dumps({"evaluation_complete": str(args.output), "overall": outcome_summary(games)}), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("policy", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--seed", type=int, default=832611130000)
    parser.add_argument("--repeats", type=int, default=5, help="Four seat/start games per matchup per repeat")
    parser.add_argument("--workers", type=int, default=48)
    parser.add_argument("--game-timeout", type=float, default=60)
    parser.add_argument("--temperature", type=float, default=0.5,
                        help="Gameplay sampling temperature (default: %(default)s)")
    parser.add_argument("--greedy", action="store_true", help="Choose the highest-scoring action")
    parser.add_argument("--smoke", action="store_true", help="One opponent per deck for 40 games per repeat")
    args = parser.parse_args()
    if args.workers < 2 or args.game_timeout <= 0:
        parser.error("Expected at least two workers and a positive game timeout")
    if not math.isfinite(args.temperature) or args.temperature <= 0:
        parser.error("Expected a finite positive temperature; use --greedy for argmax")
    os.environ.setdefault("KERAS_BACKEND", "tensorflow")
    os.environ.setdefault("TF_NUM_INTRAOP_THREADS", "2")
    os.environ.setdefault("TF_NUM_INTEROP_THREADS", "2")
    from patchwork_automaton.neural.devices import configure_runtime
    configure_runtime("cpu", hide_gpu=True)
    asyncio.run(evaluate(args))


if __name__ == "__main__":
    main()
