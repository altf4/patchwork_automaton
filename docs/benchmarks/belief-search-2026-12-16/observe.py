"""Measure closed-list observer eligibility on frozen-actor self-play, without search.

Run from the archived match-v6 environment on Raytracer. The helper arm exposes
intermediate native observations during spell payments. Neither arm uses beliefs
to play the game. No private trajectory, model input or hidden identity is saved.
"""

import argparse
import asyncio
import hashlib
import json
import os
import sys
from collections import Counter
from pathlib import Path
from unittest.mock import patch

import numpy as np

import patchwork_automaton
from patchwork_automaton.neural.batching import InferenceBatcher
from patchwork_automaton.neural.standard_inference import StandardInferencePolicy
from patchwork_automaton.neural.standard_policy import StandardPolicy
from patchwork_automaton.replay.auto_payment import SOURCES
from patchwork_automaton.replay.experiment_d_training import configure_workers
from patchwork_automaton.rl import standard_imitation as playback

BELIEF = Path.home() / "benchmarks/belief-shared-20261216"

ACTOR = Path("seeds/42/best.keras")
ACTOR_SHA = "5bcd7f66ae653503da4b3f890c79ebdb4c527d91dee9f6d0c99d1800f449fede"
CATALOG_SHA = "e18ddcbc2ec63ff9f393b26ec3afdfee970ae8a2e1eee1b8a6a398edd3b828c4"


def sample_at_decision(position, sampler, rng, counts, failures):
    """Accept the observer's position alone. Never supply the game or opponent's deck."""
    from patchwork_automaton.belief.sampler import UnsupportedPosition, check_position

    if position.hidden:
        # The playback probe does not yet interpret the visible casting-method masks.
        failures["needs hidden-object rule metadata"] += 1
        return
    try:
        size, exposed, _ = check_position(position, len(sampler.names))
        forecast = sampler.infer(position, game=1, queue=None, allow_repair=False)
        if not forecast.supported:
            failures["no compatible catalogue main"] += 1
            return
        worlds = forecast.sample(8, rng)
    except UnsupportedPosition as err:
        failures[str(err)] += 1
        return
    if len(worlds) != 8:
        raise ValueError("Incomplete sample")
    for w in worlds:
        observed = Counter([*exposed, *w.hand, *w.library])
        if (
            w.objects
            or w.deck is None
            or w.list_id is None
            or observed.total() != size
            or observed != Counter(dict(w.deck.main))
            or len(w.hand) != position.events[-1, 5]
            or len(w.library) != position.events[-1, 7]
            or Counter(position.known_hand) - Counter(w.hand)
            or any(w.library[index] != name for index, name in position.known_library)
        ):
            raise ValueError("Inconsistent simulated inventory")
    counts["positions_sampled"] += 1
    counts["worlds_checked"] += len(worlds)
    counts["multiple_mains"] += int(len({w.deck.main for w in worlds}) > 1)
    counts["multiple_hands"] += int(len({tuple(sorted(w.hand)) for w in worlds}) > 1)


def run_game(row, model, service, names, expand, sampler, rng):
    from patchwork_automaton.belief.observer import RustMageObserver, UnsupportedPosition

    viewer = f"P{row['learner_seat']}"
    reader = RustMageObserver(viewer, names)
    counts = Counter()
    errors = []
    eligible = {}
    sampling_errors = Counter()
    digest = hashlib.sha256()
    decisions = Counter()
    last_revision = -1

    def see(raw):
        nonlocal last_revision
        if raw["viewer"] != viewer or raw["revision"] < last_revision:
            raise ValueError("Wrong viewer or reordered frame")
        # The last payment frame is also returned at the next outer iteration.
        if raw["revision"] == last_revision:
            return
        counts["missed_revisions"] += raw["revision"] - last_revision - 1
        last_revision = raw["revision"]
        if errors:
            return
        try:
            pos = reader.observe(raw)
        except UnsupportedPosition as err:
            errors.append(str(err))
            return
        if pos is not None:
            counts["boundaries"] += 1
            if raw["actor"] == viewer:
                eligible[last_revision] = pos
                counts["acting_boundaries"] += 1

    get_view = playback.learning_observation
    act = StandardInferencePolicy.act
    advance = playback.SpellPaymentController.advance

    def observed(match, player):
        obs = get_view(match, player)
        if player == viewer:
            see(obs.native)
        return obs

    def checked_act(policy, obs):
        before = policy.batcher.requests
        result = act(policy, obs)
        raw = obs.native
        revision = raw["revision"]
        digest.update(
            repr((revision, raw["viewer"], result.response.option, result.response.value)).encode()
        )
        if raw["viewer"] == viewer and policy.batcher.requests > before:
            counts["decisions"] += 1
            decisions[raw["decision"]] += 1
            strategic = False
            if raw["decision"] == "priority":
                strategic = any(
                    option.kind != "finite"
                    or option.constraints["action"]["kind"] not in SOURCES | {"Concede", "Pass"}
                    for option in obs.decision.options
                )
                counts["priority_with_other_option"] += int(strategic)
                if not (raw["stack"] or raw["waiting_triggers"]):
                    counts["empty_stack_priority"] += 1
                    counts["empty_stack_with_other_option"] += int(strategic)
            if revision in eligible:
                counts["eligible"] += 1
                counts["eligible_" + raw["step"]] += 1
                counts["eligible_with_other_option"] += int(strategic)
                if expand and sampler is not None:
                    sample_at_decision(eligible[revision], sampler, rng, counts, sampling_errors)
        return result

    def with_frames(controller, match, raw, remaining):
        # Run the exact plan with the engine's normal single-action path.
        # The payment controller's helper has an existing path for small budgets.
        # Observe each intermediate frame at the correct viewer, inside the driver.
        if not expand:
            return advance(controller, match, raw, remaining)
        native = match.native_game
        submit = native.act

        def step(obs, action):
            after = submit(obs, action)
            see(after if after["viewer"] == viewer else native.observe(viewer))
            return after

        def pay(obs):
            plan = native.plan_mana_payment(obs)
            current = obs
            for action in plan["actions"]:
                current = step(current, action)
            return dict(observation=current, auto_tap=plan)

        with patch.object(native, "auto_pay_mana", pay), patch.object(native, "act", step):
            return advance(controller, match, raw, remaining)

    game = dict(row, opponent_checkpoint_sha256=ACTOR_SHA, opponent_version=1)
    with (
        patch.object(playback, "learning_observation", observed),
        patch.object(StandardInferencePolicy, "act", checked_act),
        patch.object(playback.SpellPaymentController, "advance", with_frames),
    ):
        result = playback.play_standard_game(
            game,
            learner_seat=row["learner_seat"],
            model=model,
            batcher=service,
            version=1,
            opponent_model=model,
            opponent_batcher=service,
            opponent_version=1,
            opponent_sha256=ACTOR_SHA,
            temperature=0.5,
            greedy=False,
            staged_failure_budget=5,
            payment_reset_limit=3,
            combat_declaration_guard=True,
        )
    if result["status"] == "error":
        raise RuntimeError(
            {k: str(v)[-1400:] for k, v in result.items() if k in ("error", "traceback", "reason")}
        )
    counts["games_with_eligible_decision"] += int(counts["eligible"] > 0)
    counts["games_with_gaps"] += int(counts["missed_revisions"] > 0)
    return (
        digest.digest(),
        result["status"],
        result.get("winner_seat"),
        result["decisions"],
    ), dict(
        counts=counts,
        decisions=decisions,
        observer_errors=Counter(errors),
        sampling_errors=sampling_errors,
        statuses=Counter([result["status"]]),
    )


async def main(n, sample):
    # Keep the archived match-v6 features and append just the joint reader.
    patchwork_automaton.__path__.append(str(BELIEF / "src/patchwork_automaton"))
    os.environ.update(AUTOTAP_ARM="on", PATCHWORK_PAYMENT_MENU_ARM="native")
    configure_workers(
        dict(
            family_deck_catalog=str(Path("../../expanded-pool/family-decks.json").resolve()),
            family_deck_catalog_sha256=CATALOG_SHA,
        )
    )
    if hashlib.sha256(ACTOR.read_bytes()).hexdigest() != ACTOR_SHA:
        raise ValueError("Unexpected actor")
    schedule = Path("head-to-head/schedule.json")
    rows = json.loads(schedule.read_text())
    # The old schedule is grouped by seat and starting player within each cohort.
    # Take one leg per distinct deal and balance all four assignments.
    legs = {}
    for row in rows:
        key = row["learner_seat"], row["starting_player"]
        choices = legs.setdefault(row["seed"], {})
        if key in choices:
            raise ValueError("Duplicate seat and starting player")
        choices[key] = row
    if n % 4 or not 0 < n <= len(legs):
        raise ValueError("Use a positive multiple of four within the deal count")
    games = [block[(i // 2 % 2, f"P{i % 2}")] for i, block in enumerate(list(legs.values())[:n])]
    names = json.loads((BELIEF / "vocab.json").read_text())["names"]
    sampler = None
    rng = np.random.default_rng(42)
    if sample:
        from patchwork_automaton.belief.shared.api import JointSampler

        sampler = JointSampler.load(BELIEF)
        if list(sampler.names) != names:
            raise ValueError("Wrong belief vocabulary")
    model = StandardPolicy.load(ACTOR).model
    service = InferenceBatcher(model, max_batch=1, wait_ms=0)
    await service.start()
    service.set_version(1)
    totals = {key: {} for key in ("normal", "per_action")}
    try:
        for i, game in enumerate(games, start=1):
            signatures = []
            for arm in totals:
                signature, report = await asyncio.to_thread(
                    run_game, game, model, service, names, arm == "per_action", sampler, rng
                )
                signatures.append(signature)
                for key, values in report.items():
                    totals[arm].setdefault(key, Counter()).update(values)
            if signatures[0] != signatures[1]:
                raise RuntimeError(f"Policy replay diverged at game {game['index']}")
            if i % 8 == 0:
                print(f"Verified {i}/{n} games", file=sys.stderr, flush=True)
    finally:
        await service.close()
    print(
        json.dumps(
            dict(
                games=n,
                schedule="first n distinct deals of the expanded panel, rotating seat and starter",
                seat_and_starter=Counter(
                    f"P{g['learner_seat']}/{g['starting_player']}" for g in games
                ),
                deals=len({game["seed"] for game in games}),
                schedule_file_sha256=hashlib.sha256(schedule.read_bytes()).hexdigest(),
                actor_sha256=ACTOR_SHA,
                seats="both use refreshed actor, count only the scheduled learner",
                temperature=0.5,
                sampling=dict(worlds=8, seed=42, game=1, queue=None) if sample else None,
                selection="sampled",
                matched_policy_choices_and_results=n,
                arms=totals,
            ),
            sort_keys=True,
            indent=2,
        )
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--games", type=int, default=64)
    parser.add_argument("--sample", action="store_true", help="Draw worlds at eligible decisions")
    args = parser.parse_args()
    asyncio.run(main(args.games, args.sample))
