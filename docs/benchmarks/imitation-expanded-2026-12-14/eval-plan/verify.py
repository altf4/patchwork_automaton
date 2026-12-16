"""Verify all 10,000 scheduled games and compare to the previous 10k deals."""

import argparse
from collections import Counter, defaultdict
import gzip
import json
import math
from pathlib import Path


from panel_contract import (
    BASELINE as OLD, BASELINE_SHA, FULL as ROOT, NEW_FP, ORIGINAL, PLAN,
    REFERENCE_PROTOCOL, REFERENCE_SCHEDULE, REFERENCE_SUMMARY, check_inputs,
    check_manifests, check_probe, hashed, read, require, sha,
)


NEW = ROOT / "seeds/42/best.keras"
FIELDS = ("new_wins", "old_wins", "natural_draws", "incomplete")
ROLES = {(0, "P0"), (0, "P1"), (1, "P0"), (1, "P1")}


def verify_schedule(evaluation, summary, protocol):
    plan = read(evaluation / "schedule.json")
    require(hashed(plan) == protocol["schedule_sha256"] == summary["schedule_sha256"],
            "Schedule digest differs from the protocol or summary")
    require(sha(evaluation / "protocol.json") == summary["protocol_sha256"], "Protocol changed")
    require(protocol["sampling"] == "sampled" and protocol["temperature"] == 0.5,
            "Wrong action selection protocol")
    training = read(ROOT / "training-completion.json")
    old, new = sha(OLD), sha(NEW)
    require(new == training["best_checkpoint_sha256"] == summary["candidate_sha256"],
            "Candidate differs from the selected model")
    require(old == training["baseline_sha256"] == summary["baseline_sha256"] == BASELINE_SHA and old != new,
            "Baseline differs from the frozen 30k model")
    for role, local in (("candidate", NEW), ("baseline", OLD)):
        remote = Path(protocol[role])
        require(remote == local.resolve(), f"Unexpected {role} file path")
        for suffix in (".keras", ".manifest.json"):
            require(protocol["model_files"][str(remote.with_suffix(suffix))] == sha(local.with_suffix(suffix)),
                    f"Incorrect {role} {suffix} digest")

    require(protocol["smoke"] is False and sha(ROOT / "training-completion.json") ==
            protocol["training_completion_sha256"] and training["success"], "Incomplete training or smoke results")
    require(sha(PLAN / "evaluate.py") == protocol["evaluation_driver_sha256"], "Evaluation driver changed")
    require(sha(ORIGINAL / "protocol.json") == REFERENCE_PROTOCOL == protocol["reference_protocol_sha256"],
            "Original expanded protocol changed")
    prior = read(ORIGINAL / "protocol.json")
    require(prior["model_files"][prior["candidate"]] == protocol["reference_candidate_sha256"] and
            prior["model_files"][str(OLD.with_suffix(".manifest.json").resolve())] ==
            sha(OLD.with_suffix(".manifest.json")), "Wrong reference candidate or 30k manifest")
    require(check_inputs(prior, protocol["source"]) == protocol["mixed_encoder"],
            "Mixed adapter, probe or evaluation driver differs from admission")
    require(training["encoder_fingerprint"] == NEW_FP and training["initialization"] == "fresh_random",
            "Unexpected training inputs")
    for k in ("baseline","runtime","sampling","temperature","deck_sampling","family_catalog_sha256",
              "inference_replicas_per_side","turn_limit","decision_limit","seconds_per_game",
              "staged_failure_budget","interval","sensitivity","bootstrap_seed","cohort_seeds","deals","games",
              "workers","primary"):
        require(prior[k] == protocol[k], f"Difference in {k} from the previous panel")
    previous_plan = read(ORIGINAL / "schedule.json")
    require(hashed(previous_plan) == prior["schedule_sha256"] == REFERENCE_SCHEDULE == protocol["original_schedule"],
            "Reference schedule changed")
    require(plan == [dict(row, learner_checkpoint_sha256=new) for row in previous_plan],
            "Any change beyond the new learner digest invalidates the paired comparison")
    _, _, enc = check_manifests(NEW)
    live = protocol["encoders"]["live_probe"]
    require(protocol["encoders"] == dict(enc, live_probe=live), "Encoder receipts differ from manifests")
    check_probe(live, protocol["runtime"])
    seeds = {row["seed"] for row in plan}
    by_id = {row["index"]: row for row in plan}
    require(len(plan) == len(by_id) == protocol["games"] == 10000, "Wrong game count or duplicate IDs")
    require(len(seeds) == protocol["deals"] == 2500, "Expected 2,500 distinct seeds")
    blocks = defaultdict(list)
    for row in plan:
        index = row["index"]
        require(row["opponent_checkpoint_sha256"] == old and row["learner_checkpoint_sha256"] == new,
                f"Unexpected checkpoint in game {index}")
        require(row["outcome_only"] and row["opponent_kind"] == "frozen_neural"
                and row["partition"] == "evaluation" and row["behavior_version"] == 1
                and row["opponent_version"] == 0, f"Unexpected policy roles in game {index}")
        require(row["deck_manifest_sha256"] == protocol["family_catalog_sha256"],
                f"Unexpected deck catalog in game {index}")
        seat = row["learner_seat"]
        require(row["learner_deck"] == row["decks"][seat] and row["opponent_deck"] == row["decks"][1-seat],
                f"Wrong deck assignment in game {index}")
        blocks[row["block_id"]].append(row)
    require(len(blocks) == 2500, "Incorrect number of deal blocks")
    for block, rows in blocks.items():
        roles = {(row["learner_seat"], row["starting_player"]) for row in rows}
        deals = {(row["seed"], tuple(row["decks"]), tuple(row["deck_variants"])) for row in rows}
        require(len(rows) == 4 and roles == ROLES and len(deals) == 1, f"Unbalanced deal {block}")
    return by_id


def classify(row):
    status = row["status"]
    if row.get("reason") or row.get("adjudicated") or status in ("cutoff", "error"):
        return "incomplete"
    require(row["playback_pipeline"] == "direct" and row["policy_temperature"] == 0.5
            and row["game_inference_requests"] > 0 and row["opponent_game_inference_requests"] > 0,
            f"Wrong inference settings in game {row['index']}")
    winner = row["winner_seat"]
    if status == "draw":
        require(winner is None and row["draw"] and not row["learner_won"], f"Bad draw {row['index']}")
        return "natural_draws"
    # The engine's win/loss string is relative to seat 0, which can be either model.
    require(winner in (0, 1) and not row["draw"] and status == ("win" if winner == 0 else "loss")
            and row["learner_won"] == (winner == row["learner_seat"]), f"Bad winner {row['index']}")
    return "new_wins" if winner == row["learner_seat"] else "old_wins"


def verify_score(counts, reasons, summary, side):
    total = counts.total()
    require(total == summary["games"] and summary["deals"] == 2500, f"Wrong {side} panel size")
    require(all(counts[field] == summary[field] for field in FIELDS)
            and reasons == summary["incomplete_reasons"], f"Wrong {side} outcomes")
    points = counts["new_wins"] + counts["natural_draws"] / 2
    incomplete = counts["incomplete"]
    require(math.isclose((points + incomplete / 2) / total, summary["all_scheduled_score"]),
            f"Wrong {side} scheduled score")
    natural = total - incomplete
    require(summary["natural_score"] == (points / natural if natural else None),
            f"Wrong {side} natural score")
    require(summary["score_range_assigning_all_incomplete_to_either_player"] ==
            [points / total, (points + incomplete) / total], f"Wrong {side} bounds")


def verify(evaluation, games):
    summary = read(evaluation / "summary.json")
    protocol = read(evaluation / "protocol.json")
    expected = verify_schedule(evaluation, summary, protocol)
    seen = set()
    outcomes = defaultdict(Counter)
    reasons = defaultdict(Counter)
    families, variants = [Counter(), Counter()], [Counter(), Counter()]
    margins = Counter()
    with gzip.open(games, "rt") as stream:
        for record in map(json.loads, stream):
            row = record["row"]
            key = row["index"]
            require(record["sha256"] == hashed(row) and key not in seen and key in expected,
                    f"Corrupt, duplicate or unscheduled game {key}")
            seen.add(key)
            require(all(row[k] == v for k, v in expected[key].items()) and row["trajectories"] == [],
                    f"Game {key} differs from its schedule")
            seat = row["learner_seat"]
            for policy, actual in enumerate((seat, 1-seat)):
                families[policy][row["decks"][actual]] += 1
                variants[policy][row["deck_variants"][actual]] += 1
            result = classify(row)
            on_play = row["starting_player"] == f"P{seat}"
            for side in ("all", "on_play" if on_play else "on_draw"):
                outcomes[side][result] += 1
                if result == "incomplete":
                    reasons[side][row.get("reason") or row["status"]] += 1
            margins[row["seed"]] += (result == "new_wins") - (result == "old_wins")
    require(seen == expected.keys(), "Missing scheduled games")
    require(variants[0] == variants[1] and families[0] == families[1], "Unequal deck exposure")
    for side, counts in outcomes.items():
        verify_score(counts, reasons[side], summary if side == "all" else summary[side], side)
    quartets = Counter("new_ahead" if margin > 0 else "old_ahead" if margin < 0 else "tied"
                       for margin in margins.values())
    return dict(verified_games=len(seen), verified_deals=len(margins), equal_exposure=True,
                deck_families=len(families[0]), deck_variants=len(variants[0]),
                family_catalog_sha256=protocol["family_catalog_sha256"], paired_to_previous_panel=True,
                mixed_encoder=protocol["mixed_encoder"], live_probe=protocol["encoders"]["live_probe"],
                outcomes=outcomes, deal_results=quartets, reasons=reasons["all"],
                saved_game_file_sha256=sha(games), summary_sha256=sha(evaluation / "summary.json"))



def handoffs(evaluation):
    paths = list((evaluation / "handoffs").glob("game-*.json"))
    expected = {f"game-{row['index']}.json" for row in read(evaluation / "schedule.json")}
    require(len(paths) == 10000 and {p.name for p in paths} == expected, "Missing or unexpected handoffs")
    for path in sorted(paths):
        record = read(path)
        require(path.name == f"game-{record['row']['index']}.json", "Misnamed result")
        yield record


def write_archive(evaluation):
    path = evaluation / "games.jsonl.gz"
    if path.exists():
        return path
    temp = path.with_suffix(".partial")
    with temp.open("wb") as stream, gzip.GzipFile(mode="wb", fileobj=stream, mtime=0, compresslevel=4) as output:
        for record in handoffs(evaluation):
            output.write(json.dumps(record, separators=(",",":"), allow_nan=False).encode() + b"\n")
    verify(evaluation, temp)
    temp.replace(path)
    return path


def prior_scores():
    # The reference archive may live only on the laptop. Read the original
    # durable handoffs on raytracer directly when the archive is absent.
    def previous_rows():
        path = ORIGINAL / "games.jsonl.gz"
        if path.is_file():
            with gzip.open(path, "rt") as f:
                yield from map(json.loads, f)
        else:
            yield from handoffs(ORIGINAL)
    require(sha(ORIGINAL / "summary.json") == REFERENCE_SUMMARY, "Prior summary digest differs")
    reference = read(ORIGINAL / "summary.json")
    require(reference["protocol_sha256"] == REFERENCE_PROTOCOL and reference["schedule_sha256"] == REFERENCE_SCHEDULE,
            "Wrong prior summary")
    plan = {r["index"]:r for r in read(ORIGINAL / "schedule.json")}
    seen = set()
    results = {}
    for record in previous_rows():
        row = record["row"]
        i = row["index"]
        require(i in plan and i not in seen and record["sha256"] == hashed(row) and
                all(row[k] == v for k,v in plan[i].items()), "Corrupt prior result")
        seen.add(i)
        results[i] = classify(row)
    require(len(results) == 10000 and all(Counter(results.values())[k] == reference[k] for k in FIELDS),
            "Prior panel totals disagree")
    return results


def compare(evaluation, games):
    """Direct comparison against the same 30k model on exactly paired deals."""
    import numpy as np

    previous = prior_scores()
    prior_score = read(ORIGINAL / "summary.json")["all_scheduled_score"]
    new_score = read(evaluation / "summary.json")["all_scheduled_score"]
    points = dict(new_wins=2, old_wins=0, natural_draws=1, incomplete=1)
    diff = Counter()
    tab = Counter()
    with gzip.open(games, "rt") as stream:
        for record in map(json.loads, stream):
            row = record["row"]
            old, new = previous[row["index"]], classify(row)
            tab[old + "_to_" + new] += 1
            diff[row["block_id"]] += points[new] - points[old]
    require(len(diff) == 2500 and math.isclose(diff.total()/20000, new_score-prior_score, abs_tol=1e-12),
            "Paired comparison failed to reconcile")
    values, frequencies = np.unique(list(diff.values()), return_counts=True)
    samples = np.random.default_rng(20261214).multinomial(2500, frequencies/2500, size=10_000) @ values
    return dict(previous_score=prior_score, new_score=new_score, change=new_score-prior_score,
                paired_95pct_ci=np.quantile(samples/20000,[.025,.975]).tolist(),
                method="10,000 paired bootstrap resamples of 2,500 four-game deals, counting incomplete results as half.",
                paired_games=tab)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("evaluation", type=Path, help="Directory containing protocol, schedule and summary")
    parser.add_argument("games", type=Path, nargs="?", help="Defaults to EVALUATION/games.jsonl.gz")
    args = parser.parse_args()
    games = args.games or write_archive(args.evaluation)
    report = verify(args.evaluation, games)
    report["paired_comparison"] = compare(args.evaluation, games)
    encoded = json.dumps(report, indent=2) + "\n"
    target = args.evaluation / "verification.json"
    temporary = target.with_suffix(".partial")
    temporary.write_text(encoded)
    temporary.replace(target)
    print(encoded, end="")
