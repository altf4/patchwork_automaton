"""Pair the refreshed imitation policy with the original 30k policy on the frozen expanded panel."""

import argparse
import asyncio
from collections import Counter, defaultdict
import fcntl
import importlib.util
import json
import os
from pathlib import Path
import sys


from panel_contract import (
    BASELINE, BASELINE_SHA, ENGINE, EXPANDED, FULL, NEW_FP, ORIGINAL, OLD_FP, PROBE,
    REFERENCE_PROTOCOL, REFERENCE_SCHEDULE, RUN, check_inputs, check_manifests, check_probe,
    hashed as digest_object, read, require, sha as file_sha,
)


BENCH = Path.home() / "benchmarks"
RUNTIME = BENCH / "arena-ppo-weighted-families-admission-50k-20261124/direct-runtime-stackfix/runtime"
RECIPE = BENCH / "base-models/experiment-e-round-0050/training-manifest.json"
RECIPE_SHA = "e35052c0d7dc8609d2ab207b25cf2fe90ca72f28713d4b2463bbc4d048c6e8b8"
GAMES = 10000
GAMES_PER_DEAL = 4
GAMES_PER_COHORT = 1000
COHORT_SEEDS = tuple(2026121435000 + index * 1000000 for index in range(GAMES // GAMES_PER_COHORT))
BOOTSTRAP_SEED = 20261214
CATALOG_SHA = "e18ddcbc2ec63ff9f393b26ec3afdfee970ae8a2e1eee1b8a6a398edd3b828c4"
MAX_NEW_GAMES = 2000


def reference_schedule():
    protocol = ORIGINAL / "protocol.json"
    require(file_sha(protocol) == REFERENCE_PROTOCOL, "Reference evaluation protocol changed")
    previous, schedule = read(protocol), read(ORIGINAL / "schedule.json")
    require(digest_object(schedule) == previous["schedule_sha256"] == REFERENCE_SCHEDULE,
            "Reference schedule changed")
    return previous, schedule


def validate_encoders(candidate, runtime):
    """Run the mixed-encoder admission test in the match driver's live environment."""
    from patchwork_automaton.replay.hartford_native_features import NativeEncoder
    from patchwork_automaton.replay.native_playback import buffers, encoder, RustNativeEncoder

    old, new, result = check_manifests(candidate)
    proof = read(RUN / "coverage.json")
    first, second = old["cards"], new["cards"]
    for manifest, fp in ((old, OLD_FP), (new, NEW_FP)):
        enc = NativeEncoder(manifest["cards"])
        require(manifest["fingerprint"] == fp == enc.manifest()["fingerprint"],
                "Encoder fingerprint differs from admission")
    spec = importlib.util.spec_from_file_location("mixed_encoder_probe", PROBE)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    evidence = module.probe()
    check_probe(evidence, runtime)
    result["live_probe"] = evidence

    # Use the same .so and two independent contexts as a game worker. A new
    # name must be visible to the retrained policy and unknown to the old one.
    a, b = encoder(tuple(second)), encoder(tuple(first))
    require(isinstance(a, RustNativeEncoder) and isinstance(b, RustNativeEncoder)
            and a.context.pointer != b.context.pointer, "Expected separate live Rust contexts")
    names = ["Forest", *proof["additions"]]
    objects = [dict(id=100+i, card=name, name=name, controller="P0", zone="Hand")
               for i, name in enumerate(names)]
    objects.append(dict(objects[-1], id=2000, faceDown=True))
    n = len(objects)
    payload = json.dumps(dict(raw=dict(schema=198, actor="P0", players=[{}, {}],
                decision="Priority", objects=objects), actions=[dict(kind="AnnounceCast", card=obj["id"])
                for obj in objects], extras=[{}]*n, context={}, semantics=[[]]*n, audits=[None]*n,
                ability_groups=[0]*n, ability_unique=[0]*n)).encode()
    for live in (a, b, a):
        ids = {name:i for i,name in enumerate(live.cards, 1)}
        expected = [ids.get(name,0) for name in names] + [0]
        arrays = buffers(live.lib, live.lib.pn_encode(live.context.pointer, payload, len(payload)))
        require(arrays[13][arrays[15][:,0]].tolist() == expected,
                "Live cast identities do not match this policy's manifest")
    print(json.dumps(dict(encoder_probe=evidence, new_names_tested=n-2, face_down_preserved=True)), flush=True)
    return result


def load_models(args):
    from patchwork_automaton.neural.standard_policy import StandardPolicy

    models = []
    for path in (args.candidate, args.baseline):
        model = StandardPolicy.load(path).model
        cards = read(path.with_suffix(".manifest.json"))["cards"]
        require(list(model.native_cards) == cards, "Saved model disagrees with its card manifest")
        for head in (model.actor, model.critic):
            require(int(head.residual.identity.embeddings.shape[0]) == 1 + len(cards),
                    "Embedding dimensions disagree with the model's card manifest")
        models.append(model)
    return models


def make_schedule(config, candidate_sha, paired_deals):
    plan = []
    for cohort, seed in enumerate(COHORT_SEEDS):
        for row in paired_deals(dict(config, seed=seed), "weighted"):
            plan.append(dict(row, index=row["index"] + cohort * GAMES_PER_COHORT,
                             block_id=row["block_id"] + cohort * (GAMES_PER_COHORT // GAMES_PER_DEAL),
                             behavior_version=1, opponent_version=0,
                             learner_checkpoint_sha256=candidate_sha, opponent_checkpoint_sha256=BASELINE_SHA))
    blocks = defaultdict(list)
    for row in plan:
        blocks[row["block_id"]].append(row)
    deals = GAMES // GAMES_PER_DEAL
    if (len(plan) != GAMES or len({r["index"] for r in plan}) != GAMES
            or len(blocks) != deals or len({r["seed"] for r in plan}) != deals):
        raise ValueError(f"Expected {GAMES} unique games on {deals} distinct deals")
    for legs in blocks.values():
        if (len(legs) != 4 or {(r["learner_seat"], r["starting_player"]) for r in legs}
                != {(0, "P0"), (0, "P1"), (1, "P0"), (1, "P1")}
                or len({(r["seed"], tuple(r["decks"]), tuple(r["deck_variants"])) for r in legs}) != 1):
            raise ValueError("Broken seat, start or deck crossing")
    return plan


def read_results(directory, plan):
    """Read the game worker's durable handoffs directly, including unsuccessful games."""
    from patchwork_automaton.rl.hartford_evaluation import validate_row

    expected = {row["index"]: row for row in plan}
    results = {}
    for path in (directory / "handoffs").glob("game-*.json"):
        saved = json.loads(path.read_bytes())
        row = saved["row"]
        index = row["index"]
        if (saved["sha256"] != digest_object(row) or path.name != f"game-{index}.json"
                or index not in expected or index in results):
            raise ValueError(f"Invalid or unexpected game handoff at {path}")
        if (any(row.get(key) != value for key, value in expected[index].items())
                or row.get("trajectories") != []):
            raise ValueError(f"Game identity or trajectory output differs at {path}")
        if row["status"] in ("win", "loss", "draw"):
            validate_row(row, expected[index], checkpoint_round=1)
        elif row["status"] not in ("cutoff", "error"):
            raise ValueError(f"Unknown game outcome at {path}")
        if not row.get("reason") and row["status"] in ("win", "loss", "draw"):
            if row.get("playback_pipeline") != "direct":
                raise ValueError(f"Terminal result lacks the registered playback mode at {path}")
        results[index] = row
    return results


async def play(args, plan):
    from patchwork_automaton.neural.inference_processes import weights_digest
    from patchwork_automaton.rl.standard_selfplay_processes import StandardSelfplayCollector

    completed = read_results(args.output, plan)
    jobs = [dict(index=r["index"], seed=r["seed"], game=r) for r in plan if r["index"] not in completed]
    jobs = jobs[:MAX_NEW_GAMES]
    if jobs:
        learner, opponent = load_models(args)
        replicas = min(2, args.workers)
        collector = StandardSelfplayCollector(learner, opponent, workers=args.workers,
                                              inference_processes=replicas, opponent_inference_processes=replicas)
        count = len(completed)

        def progress(_):
            nonlocal count
            count += 1
            if count % 100 == 0 or count == len(plan):
                print(f"{count}/{len(plan)} game handoffs", flush=True)

        try:
            await collector.start(version=1, opponent_version=0)
            if (collector.policy_digest != weights_digest(learner.get_weights())
                    or collector.opponent_digest != weights_digest(opponent.get_weights())):
                raise ValueError("Inference replica weights differ from the frozen models")
            await collector.run_schedule(jobs, game_runner="standard_ppo", output=None, game_timeout=60,
                max_turns=50, max_decisions=6000, greedy=False, temperature=0.5,
                staged_failure_budget=5, combat_declaration_guard=True, payment_reset_limit=3,
                opponent_sha256=BASELINE_SHA, diagnostics=str(args.output / "diagnostics"),
                completed_result_directory=str(args.output / "handoffs"), progress=progress)
        finally:
            await collector.close()
        completed = read_results(args.output, plan)
    if len(completed) != len(plan):
        if not jobs or not all(r["index"] in completed for r in jobs):
            raise ValueError("Some assigned games missing")
        print(f"Saved {len(completed)} verified games. Releasing workers for the next batch.",flush=True)
        return None
    return [completed[r["index"]] for r in plan]


def summarize(rows):
    import numpy as np

    groups = defaultdict(lambda: [0, 0, 0, 0])  # wins, losses, natural draws, incomplete
    reasons = Counter()
    for row in rows:
        if row.get("adjudicated") or row.get("reason") or row["status"] in ("error", "cutoff"):
            column = 3
            reasons[row.get("reason") or row["status"]] += 1
        elif row["draw"]:
            column = 2
        else:
            column = 0 if row["learner_won"] else 1
        groups[row["block_id"]][column] += 1
    blocks = np.asarray(list(groups.values()), dtype=np.int64)
    wins, losses, draws, incomplete = map(int, blocks.sum(axis=0))
    games = len(rows)
    natural = games - incomplete
    # Resample complete deal vectors to keep correlated game outcomes together.
    values, frequencies = np.unique(blocks, axis=0, return_counts=True)
    rng = np.random.default_rng(BOOTSTRAP_SEED)
    counts = rng.multinomial(len(blocks), frequencies / len(blocks), size=10000) @ values
    points = counts[:, 0] + counts[:, 2] / 2
    natural_counts = counts[:, :3].sum(axis=1)
    valid = natural_counts > 0
    def quantiles(samples):
        return np.quantile(samples, [.025, .975]).tolist()

    earned = wins + draws / 2
    return dict(games=games, deals=len(groups), new_wins=wins, old_wins=losses, natural_draws=draws,
                incomplete=incomplete, incomplete_reasons=dict(reasons),
                all_scheduled_score=(earned + incomplete / 2) / games,
                all_scheduled_ci95=quantiles((points + counts[:, 3] / 2) / counts.sum(axis=1)),
                natural_score=earned / natural if natural else None,
                natural_ci95=quantiles(points[valid] / natural_counts[valid]) if np.any(valid) else None,
                score_range_assigning_all_incomplete_to_either_player=[earned / games, (earned + incomplete) / games])


def run(args):
    engine = args.engine_project.resolve(strict=True)
    sys.path[:0] = [str(engine / "src"), str(engine)]
    os.environ.update(PYTHONPATH=os.pathsep.join((str(engine / "src"), str(engine))),
                      PYTHONDONTWRITEBYTECODE="1", KERAS_BACKEND="tensorflow", CUDA_VISIBLE_DEVICES="-1",
                      TF_ENABLE_ONEDNN_OPTS="0", TF_NUM_INTRAOP_THREADS="2", TF_NUM_INTEROP_THREADS="2",
                      OMP_NUM_THREADS="2", OPENBLAS_NUM_THREADS="1", MKL_NUM_THREADS="1",
                      PATCHWORK_ROLLOUT_STORAGE="pickle")
    os.environ.pop("AUTOTAP_SCHEDULE_FILE", None)
    os.environ.pop("PATCHWORK_CARD_TRAITS", None)
    os.environ["PATCHWORK_NATIVE_ENCODER"] = "rust"
    from examples import train_native_ppo as trainer
    from patchwork_automaton.replay.experiment_d_training import configure_workers
    from patchwork_automaton.replay.experiment_e_training import paired_deals
    from patchwork_automaton.replay.native_ppo_experiment import pin_json

    if file_sha(args.recipe) != RECIPE_SHA or file_sha(args.baseline) != BASELINE_SHA:
        raise ValueError("Baseline or weighted-family recipe differs from the registered release")
    manifest = json.loads(args.recipe.read_bytes())
    config = manifest["config"]
    catalog_path=EXPANDED/"family-decks.json"
    if file_sha(catalog_path) != CATALOG_SHA:
        raise ValueError("Expanded catalog changed")
    catalog=json.loads(catalog_path.read_bytes())
    families=catalog["families"]
    require(sum(f["weight"] for f in families) == 119581 and
            sum(len(f["variants"]) for f in families) == 13234, "Unexpected expanded catalog size")
    config.update(family_deck_catalog=str(catalog_path),family_deck_catalog_sha256=CATALOG_SHA,
                  family_capture_weights={f["id"]:f["weight"] for f in families},
                  family_variant_counts={f["id"]:len(f["variants"]) for f in families},
                  training_decks=[f["id"] for f in families])
    previous, original_plan = reference_schedule()
    require(previous["baseline"] == str(args.baseline.resolve())
            and file_sha(args.baseline.with_suffix(".manifest.json")) ==
                previous["model_files"][str(args.baseline.with_suffix(".manifest.json").resolve())],
            "Frozen 30k baseline manifest changed")
    runtime = args.runtime.resolve(strict=True)
    trainer.staged_environment(argparse.Namespace(intermediate_rewards="universal", playback="direct",
        rustmage_root=runtime, rustmage_library=runtime / "librustmage.so",
        encoder_library=runtime / "libpatchwork_replay_converter.so"))
    runtime_receipt = trainer.runtime_receipt(config)
    if runtime_receipt != manifest["runtime"]:
        raise ValueError("Engine differs from the frozen weighted-family runtime")
    configure_workers(config)
    source = trainer.source_pins(outcome_only=True)
    require(trainer.PROJECT.resolve() == engine, "Wrong evaluation project imported")
    adapter = check_inputs(previous, source)
    require(runtime_receipt == previous["runtime"], "Runtime differs from the previous panel")
    require(args.workers == (4 if args.smoke else 32), "Unexpected worker count")
    old_sha = previous["model_files"][previous["candidate"]]
    from patchwork_automaton.baselines.family_decks import resolve_family_game_decks
    if args.preflight or args.check_only:
        for row in original_plan:
            resolve_family_game_decks(row)
    if args.preflight:
        encoders = validate_encoders(None, runtime_receipt)
        require(make_schedule(config, old_sha, paired_deals) == original_plan,
                "The expanded 10k game schedule no longer reproduces")
        print(json.dumps(dict(preflight="passed", games=len(original_plan), encoders=encoders)))
        return
    policies = {str(path.resolve(strict=True)): file_sha(path) for model in (args.candidate, args.baseline)
                for path in (model, model.with_suffix(".manifest.json"))}
    new_sha = policies[str(args.candidate.resolve())]
    require(new_sha not in (BASELINE_SHA, old_sha), "Reuse of a previous checkpoint")
    encoders = validate_encoders(args.candidate, runtime_receipt)
    plan = make_schedule(config, new_sha, paired_deals)
    expected = [dict(row, learner_checkpoint_sha256=new_sha) for row in original_plan]
    require(plan == expected, "Schedule changed beyond the candidate's digest")
    training_hash = None
    if args.smoke:
        # Generate the smoke deals from a fresh cohort. Family and variant
        # choices are functions of the game seed, so draw them together.
        smoke_seed = COHORT_SEEDS[0] + 100_000_000
        plan = [dict(r, behavior_version=1, opponent_version=0,
                     learner_checkpoint_sha256=new_sha, opponent_checkpoint_sha256=BASELINE_SHA)
                for r in paired_deals(dict(config, seed=smoke_seed), "weighted")
                if r["block_id"] in (0, 50)]
        require(len(plan) == 8 and not {r["seed"] for r in plan} & {r["seed"] for r in original_plan},
                "Unexpected smoke schedule")
        for row in plan:
            resolve_family_game_decks(row)
            # Both sides of deal 50 contain cards added in the new vocabulary.
            if row["block_id"] == 50:
                require(row["deck_variants"] == ["051dbd71934ee822", "114433ebeab18867"],
                        "Smoke test lacks the selected new-card decks")
        args.output = FULL / "smoke-evaluation" / new_sha
    else:
        args.output = FULL / "head-to-head"
        training_path = FULL / "training-completion.json"
        training = read(training_path)
        training_hash = file_sha(training_path)
        require(training["success"] and training["baseline_sha256"] == BASELINE_SHA
                and training["encoder_fingerprint"] == NEW_FP and training["initialization"] == "fresh_random"
                and training["best_checkpoint_sha256"] == new_sha
                and args.candidate.resolve() == (FULL / "seeds/42/best.keras").resolve(),
                "Candidate isn't the selected checkpoint from the completed training run")
    protocol = dict(candidate=str(args.candidate.resolve()), baseline=str(args.baseline.resolve()),
                    model_files=policies, runtime=runtime_receipt, source=source,
                    evaluation_driver_sha256=file_sha(__file__), sampling="sampled", temperature=0.5,
                    cohort_seeds=[smoke_seed] if args.smoke else list(COHORT_SEEDS), schedule_sha256=digest_object(plan),
                    deck_sampling=config["deck_sampling"], family_catalog_sha256=config["family_deck_catalog_sha256"],
                    games=len(plan), deals=len(plan) // GAMES_PER_DEAL, workers=args.workers,
                    inference_replicas_per_side=min(2, args.workers),
                    turn_limit=50, decision_limit=6000, seconds_per_game=60, staged_failure_budget=5,
                    primary=f"All {len(plan):,} scheduled games count. Natural draws and incomplete games score 0.5.",
                    sensitivity="Natural results only and bounds assigning all incomplete games to either policy.",
                    interval="10,000 percentile bootstrap replicates of entire game-seed blocks.",
                    bootstrap_seed=BOOTSTRAP_SEED)
    for k in ("baseline","runtime","sampling","temperature","deck_sampling","family_catalog_sha256",
              "inference_replicas_per_side","turn_limit","decision_limit","seconds_per_game",
              "staged_failure_budget","interval","sensitivity","bootstrap_seed"):
        require(previous[k] == protocol[k], f"Mismatch to previous panel in {k}")
    if not args.smoke:
        for k in ("workers","primary","cohort_seeds","games","deals"):
            require(previous[k] == protocol[k], f"Mismatch to previous panel in {k}")
    protocol.update(pool_provenance=catalog["provenance"], original_schedule=REFERENCE_SCHEDULE,
                    reference_protocol_sha256=REFERENCE_PROTOCOL, reference_candidate_sha256=old_sha,
                    mixed_encoder=adapter, encoders=encoders, training_completion_sha256=training_hash, smoke=args.smoke,
                    max_new_games_per_process=MAX_NEW_GAMES)
    args.output.mkdir(parents=True, exist_ok=True)
    with (args.output / "evaluation.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        pin_json(args.output / "protocol.json", protocol)
        pin_json(args.output / "schedule.json", plan)
        if args.check_only:
            load_models(args)
            print(json.dumps(dict(games=len(plan), schedule_sha256=protocol["schedule_sha256"])))
            return
        rows = asyncio.run(play(args, plan))
        if rows is None: return
        if any(file_sha(path) != digest for path, digest in policies.items()):
            raise ValueError("A frozen checkpoint changed during evaluation")
        require(check_inputs(previous, trainer.source_pins(outcome_only=True)) == adapter,
                "Mixed-encoder source or evaluation inputs changed during play")
        summary = summarize(rows)
        summary["on_play"] = summarize([r for r in rows if r["starting_player"] == f"P{r['learner_seat']}"])
        summary["on_draw"] = summarize([r for r in rows if r["starting_player"] != f"P{r['learner_seat']}"])
        summary.update(candidate_sha256=new_sha, baseline_sha256=BASELINE_SHA, schedule_sha256=digest_object(plan),
                       protocol_sha256=file_sha(args.output / "protocol.json"))
        if args.smoke:
            require(len(rows)-summary["incomplete"] >= 4, "Fewer than four completed smoke games")
            require(all(r["status"] != "error" and r.get("game_inference_requests", 0) > 0
                        and r.get("opponent_game_inference_requests", 0) > 0 for r in rows),
                    "Smoke game error or missing requests from one policy")
            print(json.dumps(dict(smoke_games=len(rows), both_policies_used=True,
                                  output=str(args.output))), flush=True)
        pin_json(args.output / "summary.json", summary)
        print(json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--candidate", type=Path, default=FULL / "seeds/42/best.keras")
    parser.add_argument("--check-only", action="store_true")
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument("--smoke", action="store_true")
    modes.add_argument("--preflight", action="store_true")
    args = parser.parse_args()
    args.engine_project, args.runtime, args.baseline, args.recipe = ENGINE, RUNTIME, BASELINE, RECIPE
    args.workers = 4 if args.smoke else 32
    run(args)
