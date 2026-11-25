"""Evaluate the same frozen imitation checkpoint on both seats across Hartford decks."""

import argparse
import asyncio
from collections import Counter
import json
import math
import os
from pathlib import Path
import time

from examples.verify_hartford_imitation import schedule, validate_eval_row, write_once
from patchwork_automaton.replay import payment_menu_experiment
from patchwork_automaton.baselines.standard_decks import HARTFORD_DECKS
from patchwork_automaton.replay import auto_payment, pre_payment_filter, spell_witness, autotap_ab, combat_declarations, staged_priority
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


def check_mode(mode, record_backups, record_block_failures):
    if mode == 'score' and (record_backups or record_block_failures):
        raise ValueError('Scoring cannot produce training examples; use --mode collect for demonstration collection')
    if mode == 'collect' and not (record_backups or record_block_failures):
        raise ValueError('Collection requires --record-backups or --record-block-failures')


async def evaluate(args):
    check_mode(getattr(args,'mode','score'), args.record_backups, args.record_block_failures)
    from patchwork_automaton.neural.standard_policy import StandardPolicy
    from patchwork_automaton.neural.inference_processes import weights_digest
    from patchwork_automaton.rl.standard_selfplay_processes import StandardSelfplayCollector

    policy = StandardPolicy.load(args.policy)
    model_digest = weights_digest(policy.model.get_weights())
    checkpoint_sha = sha256(args.policy)
    reference = [dict(r, opponent_kind='frozen_neural')
                 for r in evaluation_schedule(args.seed, args.repeats, args.smoke)]
    expected = autotap_ab.select_schedule(reference)
    by_index = {row['index']: row for row in expected}
    runtime = runtime_pins()
    staged_runtime = runtime.get('observation_schema') == staged_priority.RUNTIME_SCHEMA
    staged_budget = args.staged_failure_budget if staged_runtime else 0
    combat_guard = staged_runtime and args.combat_declaration_guard
    block_failure_directory = None
    backup_failure_directory = None
    recorder_protocol = None
    if args.record_block_failures:
        if not combat_guard:
            raise ValueError('Recording block failures requires the staged combat declaration guard')
        from patchwork_automaton.replay import block_failure_records
        recorder_protocol = dict(format=block_failure_records.FORMAT,
                                 source_sha256=sha256(Path(block_failure_records.__file__)))
        block_failure_directory = str((args.output / 'block-failures').resolve())
    if args.record_backups:
        if not combat_guard or not staged_budget:
            raise ValueError('Recording all backups requires the schema 227 staged and combat guards')
        from patchwork_automaton.replay import backup_failure_records
        backup_failure_directory = str((args.output / 'backup-failures').resolve())
    args.output.mkdir(parents=True, exist_ok=True)
    write_once(args.output / "protocol.json", dict(
        autotap_arm=autotap_ab.arm(), payment_reset_limit=3,
        pre_payment_filter_sha256=sha256(Path(pre_payment_filter.__file__)),
        menu_filter=payment_menu_experiment.configuration(), menu_config_sha256=sha256(Path(payment_menu_experiment.__file__)),
        pre_payment_filter_in_both_arms=False, native_abi_panic_policy="discard-and-censor-at-last-native-revision",
        pre_payment_ability_costs_sha256=sha256(Path(pre_payment_filter.__file__).with_name('pre_payment_ability_costs.json')),
        spell_witness_sha256=sha256(Path(spell_witness.__file__)),
        payment_treatment="automatic_mana_for_spells_only", controller_sha256=sha256(Path(auto_payment.__file__)),
        helper_sha256=sha256(Path(autotap_ab.__file__)), workers=args.workers, inference_replicas=2,
        purpose=getattr(args,'mode','score'), policy_sha256=sha256(args.policy), model_weights_sha256=model_digest,
        policy_manifest_sha256=sha256(args.policy.with_suffix(".manifest.json")),
        runtime=runtime, evaluator_sha256=sha256(Path(__file__)),
        staged_failure_budget=staged_budget,
        staged_guard_sha256=sha256(Path(staged_priority.__file__)) if staged_budget else None,
        combat_guard_sha256=sha256(Path(combat_declarations.__file__)) if combat_guard else None,
        record_block_failures=args.record_block_failures,
        record_backups=args.record_backups,
        backup_recorder_sha256=(sha256(Path(backup_failure_records.__file__)) if args.record_backups else None),
        block_failure_recorder=recorder_protocol,
        opponent="same_frozen_imitation_policy", opponent_checkpoint_sha256=checkpoint_sha,
        opponent_model_weights_sha256=model_digest, opponent_inference_replicas=2,
        auto_tap_actors="both_neural_seats",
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
    collector = StandardSelfplayCollector(
        policy.model, policy.model, workers=args.workers,
        inference_processes=2, opponent_inference_processes=2) if missing else None
    try:
        if collector:
            if len(missing) != len(expected):
                raise ValueError('A timed block must start fresh')
            await collector.start(version=0, opponent_version=0)
            if collector.policy_digest != model_digest or collector.opponent_digest != model_digest:
                raise ValueError('Inference replicas did not load the identical frozen policy')
            server_start = collector.stats()
            collect_started = time.monotonic()

            def completed(row):
                row = evaluation_row(row)
                target = args.output / "outcomes" / f"game-{row['index']}.json"
                write_once(target, row)
                validate_eval_row(row, by_index[row["index"]])
                rows[row["index"]] = row
                if len(rows) % 20 == 0 or len(rows) == len(expected):
                    progress = dict(completed=len(rows), total=len(expected), seconds=time.monotonic()-started,
                                    outcomes=outcome_summary(rows.values()))
                    atomic_json(args.output / "progress.json", progress)
                    print(json.dumps(progress), flush=True)

            jobs = [dict(index=row['index'], seed=row['seed'],
                         game=dict(row, opponent_checkpoint_sha256=checkpoint_sha, opponent_version=0))
                    for row in missing]
            await collector.run_schedule(
                jobs, game_runner="standard_ppo", output=None,
                diagnostics=str(args.output / "diagnostics"), game_timeout=args.game_timeout,
                max_turns=50, max_decisions=6000, greedy=args.greedy, temperature=args.temperature,
                staged_failure_budget=staged_budget, payment_reset_limit=3,
                combat_declaration_guard=combat_guard,
                block_failure_directory=block_failure_directory,
                backup_failure_directory=backup_failure_directory,
                opponent_version=0, opponent_sha256=checkpoint_sha,
                completed_result_directory=str(args.output / "handoffs"), progress=completed,
            )
            write_once(args.output / 'timing.json', dict(
                collection_seconds=time.monotonic() - collect_started, games=len(expected),
                inference_server_delta={side: {k: counters[k] - server_start[side][k] for k in ('requests', 'calls')}
                                        for side, counters in collector.stats().items()},
                workers=args.workers, arm=autotap_ab.arm()))
    finally:
        if collector:
            await collector.close()
    if weights_digest(policy.model.get_weights()) != model_digest or len(rows) != len(expected):
        raise ValueError("Evaluation changed policy weights or has missing games")
    games = [rows[plan['index']] for plan in expected]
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
    parser.add_argument("--mode", choices=("score","collect"), default="score")
    parser.add_argument("policy", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--seed", type=int, default=832611130000)
    parser.add_argument("--repeats", type=int, default=5, help="Four seat/start games per matchup per repeat")
    parser.add_argument("--workers", type=int, default=48)
    parser.add_argument("--game-timeout", type=float, default=60)
    parser.add_argument("--staged-failure-budget", type=int, default=staged_priority.DEFAULT_FAILURE_BUDGET,
                        help="PR 687 failed attempts per priority window (0 disables the guard)")
    parser.add_argument("--combat-declaration-guard", action=argparse.BooleanOptionalAction, default=True,
                        help="Bound declaration retries when evaluating PR 687 with Python playback")
    parser.add_argument("--record-block-failures", action="store_true",
                        help="Save confirmed learner block failures under OUTPUT/block-failures for supervised training")
    parser.add_argument("--record-backups", action="store_true",
                        help="Audit all learner backups and save attributable choices under OUTPUT/backup-failures")
    parser.add_argument("--temperature", type=float, default=0.5,
                        help="Gameplay sampling temperature (default: %(default)s)")
    parser.add_argument("--greedy", action="store_true", help="Choose the highest-scoring action")
    parser.add_argument("--smoke", action="store_true", help="One opponent per deck for 40 games per repeat")
    args = parser.parse_args()
    try:
        check_mode(args.mode, args.record_backups, args.record_block_failures)
    except ValueError as error:
        parser.error(str(error))
    if args.workers < 2 or args.game_timeout <= 0:
        parser.error("Expected at least two workers and a positive game timeout")
    if args.staged_failure_budget < 0:
        parser.error("Expected a nonnegative staged failure budget")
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
