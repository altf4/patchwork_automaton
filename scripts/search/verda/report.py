#!/usr/bin/env python3
"""Verify completed native Control mirrors and compare identical schedules."""

import argparse
import gzip
import hashlib
import json
import math
from collections import Counter
from pathlib import Path


DEALS = 625
SEED = 202612180625
SCHEDULE_SHA256 = "8857c43db3e80f5ba327be06c48ebef637bdbdde5817183ef76938ce8b1137b4"
CATALOG = "e18ddcbc2ec63ff9f393b26ec3afdfee970ae8a2e1eee1b8a6a398edd3b828c4"
# Raw evaluation digest and canonical digest of its settings, player and values.
RELEASES = {
    "belief-search-rl-100k-2026-12-18": (
        "a6b980795dafc21985824a65489c99f6af62008aea87bd9df002ad1318d7d257",
        "a1daf1fa2943ae730a9b77cf7baa425160cc75879b9a1d7b74c90b00316fbf70",
    ),
    "belief-search-150k-2026-12-17": (
        "7988774fd11afbe80cc0a8f095fa846336bacf23f85c9c8012689a07b156b579",
        "35f3f8e56d395da101547e62f23685af54b69990e544fbabbde6c05042752a6b",
    ),
}


def check(condition, message):
    if not condition:
        raise ValueError(message)


def digest(value):
    data = json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False)
    return hashlib.sha256(data.encode()).hexdigest()


def verify_protocol(p, deals):
    cfg = p["config"]
    check(p["selection"] == p["opponent_selection"] == "search"
          and p["baseline_selection"] == "sampled" and p["temperature"] == 0.5
          and cfg.get("control_opponent") and cfg["opponent"] is None,
          "expected search on both seats with a Control opponent")
    profile = dict(settings=cfg["player"], player=p["player"], values=p["values"])
    release = p["opponent"].get("release")
    check(release in RELEASES, "unknown opponent release")
    evaluation, expected = RELEASES[release]
    check(digest(profile) == expected, "player settings or model hashes differ from Control")
    check(p["opponent"] == dict(profile, release=release, evaluation_protocol_sha256=evaluation),
          "opponent release, settings or model hashes differ from Control")
    check(p["catalog"] == CATALOG and p["schema"] == 227
          and p["rules"] == "91a7111f4d2557fb9a7f92c8d194b979c158ba67"
          and not cfg["reference_encoder"] and not cfg["audit_graphs"],
          "unexpected catalog, rules, schema or encoder")
    check(cfg["deals"] == deals and cfg["schedule_seed"] == SEED
          and cfg["seconds"] == 480 and 1 <= cfg["workers"] <= 96,
          "unexpected deal count, schedule seed, watchdog or worker count")


def verify_schedule(data, expected, deals):
    check(hashlib.sha256(data).hexdigest() == expected, "schedule digest mismatch")
    if deals == DEALS:
        check(expected == SCHEDULE_SHA256, "unexpected benchmark schedule")
    schedule = json.loads(data)
    check(len(schedule) == 4 * deals, "incomplete schedule")
    for i, game in enumerate(schedule):
        first = schedule[i - i % 4]
        check(game["index"] == i and game["block_id"] == i // 4
              and game["learner_seat"] == i % 2 and game["starting_player"] == f"P{i // 2 % 2}"
              and all(game[k] == first[k] for k in ("seed", "decks", "deck_variants")),
              f"broken four-game block at index {i}")


def read_games(path, deals, result):
    # Receipts arrive out of order. Keep only compact per-index comparison data.
    games = {}
    times = []
    outcomes, failures = Counter(), Counter()
    peak = attempts = completed = changes = opponent = 0
    opener = gzip.open if path.suffix == ".gz" else open
    with opener(path, "rt", encoding="utf-8") as rows:
        for line in rows:
            game = json.loads(line)
            i, outcome, reason = game["index"], game["outcome"], game["reason"]
            check(0 <= i < 4 * deals and i not in games, f"duplicate or invalid index {i}")
            check(outcome in ("win", "loss", "draw", "unfinished")
                  and (outcome == "unfinished") == bool(reason), f"invalid outcome at {i}")
            outcomes[outcome] += 1
            if reason:
                failures[reason] += 1
            # The supervisor synthesizes a zero-time receipt on child failure.
            other = game.get("opponent_changes")
            if game["us"] or not reason:
                check(game["us"] > 0 and isinstance(other, int) and 0 <= other <= 80,
                      f"missing game timing or opponent search counters at {i}")
                times.append(game["us"])
                opponent += other
            peak = max(peak, game["peak_kib"])
            player = game["player"]
            decisions = player["attempts"]
            changed = sum(d["changed"] for d in decisions if not d.get("failure"))
            check(changed == player["changed"], f"inconsistent player overrides at {i}")
            attempts += len(decisions)
            completed += sum(not d.get("failure") for d in decisions)
            changes += changed
            games[i] = ((outcome, reason), game["transcript"], game["future_draws"],
                        (changed, other))

    n = 4 * deals
    check(len(games) == n and result["deals"] == deals and result["results"]["games"] == n,
          f"expected {n} unique game receipts, saw {len(games)}")
    for key, name in (("win", "wins"), ("loss", "losses"), ("draw", "draws"),
                      ("unfinished", "unfinished")):
        check(outcomes[key] == result["results"][name], f"mismatched {name} total")
    check(dict(failures) == result["unfinished"], "mismatched failure counts")
    search = result["search"]
    check((attempts, completed, changes) ==
          (search["attempts"], search["completed"], search["changed"]),
          "mismatched search totals")
    if deals == DEALS:
        check(changes and opponent, "missing real search overrides on one or both seats")
    check(peak == result["peak_kib_max_child"], "mismatched child memory peak")
    times.sort()
    # Match native report.rs. Worker timeouts have no measured game duration.
    check(times and len(times) == result["game_us"]["n"], "invalid duration count")
    durations = {}
    for key, pct in (("median", 50), ("p95", 95), ("p99", 99)):
        us = times[(len(times) - 1) * pct // 100]
        check(us == result["game_us"][key], f"mismatched {key} game duration")
        durations[key] = us / 1e6
    elapsed = result["elapsed_seconds"]
    check(elapsed > 0 and math.isfinite(elapsed)
          and math.isclose(result["games_per_hour"], 3600 * n / elapsed),
          "invalid elapsed time or game rate")
    natural = n - outcomes["unfinished"]
    stats = dict(scheduled=n, natural=natural, elapsed_seconds=elapsed,
                 scheduled_per_minute=60 * n / elapsed, natural_per_minute=60 * natural / elapsed,
                 unfinished=dict(failures), timeouts=failures["worker_timeout"],
                 game_seconds=durations, timed_games=len(times), peak_child_mib=peak / 1024,
                 player_overrides=changes, opponent_overrides=opponent,
                 player_searches=completed)
    if deals == DEALS:
        stats["projected_minutes_10k_scheduled"] = 10000 * elapsed / (60 * n)
    return stats, games


def inspect_panel(folder, deals):
    p = json.loads((folder / "protocol.json").read_bytes())
    verify_protocol(p, deals)
    verify_schedule((folder / "schedule.json").read_bytes(), p["schedule"], deals)
    path = folder / "games.jsonl"
    if not path.exists():
        path = folder / "games.jsonl.gz"
    stats, games = read_games(path, deals, json.loads((folder / "result.json").read_bytes()))
    stats.update(panel=str(folder), release=p["opponent"]["release"],
                 workers=p["config"]["workers"], schedule=p["schedule"],
                 binary=p["binary"], source_sha256=digest(p["source"]))
    telemetry = folder / "telemetry.json"
    if telemetry.exists():
        data = json.loads(telemetry.read_bytes())
        check(data["workers"] == stats["workers"], "telemetry worker count differs")
        stats["telemetry"] = data
    return stats, games


def compare(folders, deals):
    reports = []
    for folder in folders:
        try:
            stats, games = inspect_panel(folder, deals)
        except (OSError, EOFError, KeyError, ValueError, TypeError) as error:
            raise ValueError(f"{folder} — {error}") from error
        if not reports:
            reference = games
        else:
            baseline = reports[0]
            check(stats["release"] == baseline["release"], f"{folder} uses a different Control release")
            check(stats["schedule"] == baseline["schedule"], f"{folder} has a different schedule")
            stats["differences_from_first"] = {
                name: sum(row[k] != reference[i][k] for i, row in games.items())
                for k, name in enumerate(("outcome_or_reason", "transcript", "future_draws", "overrides"))
            }
            stats["same_binary"] = stats["binary"] == baseline["binary"]
            stats["same_source"] = stats["source_sha256"] == baseline["source_sha256"]
        reports.append(stats)
    return reports


def display(s):
    print(f"{s['panel']}  {s['workers']} workers  {s['elapsed_seconds']:.1f}s")
    projection = s.get("projected_minutes_10k_scheduled")
    suffix = f"10k scheduled ≈ {projection:.1f} min" if projection else "smoke test"
    print(f"  {s['scheduled']} scheduled at {s['scheduled_per_minute']:.2f}/min, "
          f"{s['natural']} natural at {s['natural_per_minute']:.2f}/min, {suffix}")
    times = s["game_seconds"]
    print(f"  {s['timed_games']} timed games, median {times['median']:.2f}s, "
          f"p95 {times['p95']:.2f}s, p99 {times['p99']:.2f}s, "
          f"peak child RSS {s['peak_child_mib']:.1f} MiB")
    print(f"  Overrides by player/opponent {s['player_overrides']}/{s['opponent_overrides']}, "
          f"unfinished {s['scheduled'] - s['natural']}, timeouts {s['timeouts']}")
    if s["unfinished"]:
        print("  " + ", ".join(f"{k}={v}" for k, v in sorted(s["unfinished"].items())))
    if "telemetry" in s:
        t = s["telemetry"]
        fields = [str(t.get("cpu_model") or "CPU")]
        if t.get("cpu_percent") is not None:
            fields.append(f"{t['cpu_percent']/100:.1f} CPUs used on average")
        if t.get("peak_pss_kib") is not None:
            fields.append(f"sampled peak process tree PSS {t['peak_pss_kib']/1024:.1f} MiB")
        print("  " + ", ".join(fields))
    if "differences_from_first" in s:
        diffs = [f"{k}={v}" for k, v in s["differences_from_first"].items()]
        diffs += [f"{k} differs" for k in ("source", "binary") if not s[f"same_{k}"]]
        print("  Differences from first panel  " + ", ".join(diffs))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("panels", nargs="+", type=Path)
    parser.add_argument("--deals", type=int, default=DEALS, help="expected deals per panel (625, or fewer for smoke tests)")
    parser.add_argument("--json", action="store_true", help="print the reports as a JSON array")
    args = parser.parse_args()
    if not 1 <= args.deals <= DEALS:
        parser.error(f"--deals must be between 1 and {DEALS}")
    try:
        reports = compare(args.panels, args.deals)
    except ValueError as error:
        parser.error(str(error))
    if args.json:
        print(json.dumps(reports, indent=2))
    else:
        for report in reports:
            display(report)


if __name__ == "__main__":
    main()
