# Belief search for the RustMage player

[Four-network RL](../search-learner/README.md) · [Verda rollouts](../search-fleet/README.md) · [Run results](../../docs/belief-search-rl.md) · [Design and limitations](../../docs/belief-search.md) · [Control weights](../../models/belief-search-rl-20261218/README.md)

The Rust executable runs the frozen actor, recurrent joint reader, whole-deck and hand sampler, game driver, automatic payments, paired rollouts, information-set tree, outcome training and comparison tools on the CPU. Search is opt-in. The archived v6 codec is an in-process Rust library. Gameplay needs no interpreter, GPU, inference server or access to the recorded games.

## Build

Use the project root on Linux. The tested compiler is Rust 1.98.0. Use the archived source revision and runtime package from the original head-to-head. The static card-feature export used a different revision. The build script checks the codec and the archived runtime patch, stages the pinned Git revision in a fresh directory, applies both patches and builds with RustMage's single-job resource guard. The guard uses Python 3 for build supervision. The script expects Cargo's locked dependencies in the local cache.

```sh
B="$PWD/.local/search"
mkdir -p "$B"
tar -xzf ../outputs/rustmage-runtime-fix/rustmage-10531-fixed-runtime-package.tar.gz -C "$B"
native/belief-search/build.sh "$B/engine" "$B/runtime" ../../rustmage
native/belief-search/build.sh "$B/engine" "$B/runtime" ../../rustmage --test
(cd models/belief-search-20261217 && sha256sum -c native-models.tar.xz.sha256)
mkdir -p "$B/models"
tar -xJf models/belief-search-20261217/native-models.tar.xz -C "$B/models"
export LD_LIBRARY_PATH="$B/engine/dist${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
BIN="$B/engine/dist/belief-search"
A="$B/models/assets"
C="$B/models/family-decks.json"
V="$B/models/outcome-v1"
"$B/engine/dist/example-match" "$B/models"
"$BIN" verify-engine
"$BIN" cases "$A" "$V"
"$BIN" verify-search "$A" "$C" "$V" "$B/shadow-example.json"
```

For a machine without a RustMage Git checkout, run `build.sh` with a fourth argument of `--prepare` on the source machine. Transfer the staged directory, the runtime and this package. Call the script on the build machine with the staged directory as both the first and third arguments. Reuse a stage only for the same patch revision. Compilation uses `target-cpu=native`. Rebuild when changing CPUs.

## Embed the player

The build stages a regular Cargo library and CLI in `$B/engine/belief-search`. Its [match example](examples/play_game.rs) is built and linked with the same code as the evaluation harness. For a Rust client in the staged workspace, depend on that package by path and use `belief_search::engine` for the exact RustMage types. Keep the native codec on the linker's library path during compilation and in `LD_LIBRARY_PATH` at runtime.

Load `Models` once, configure the two seats and create one `Table` per game. Pass the registered decks to the match host, an actor seed for sampling and a separate opaque match index for planning. `Settings::default()` remains the sampled actor for compatibility. Use `Control::load` for the promoted search player. Both seats can enable search independently. A table advances only through `step`, so the observations start at pregame and no external mutation can skip a payment or a reveal.

```rust
use belief_search::{Mode, Models, Seat, Settings, Table};
use belief_search::engine::{Config, Outcome};

fn play(models: &Models, game: Config, game_index: u64) -> belief_search::Result<Outcome> {
    let mut player = Settings { mode: Mode::Search, ..Settings::default() };
    player.search.tree_rounds = 3;
    player.search.extra_per_action = 1;
    let policy = Settings::default();
    let seats = [Seat::new(models, &player), Seat::new(models, &policy)];
    let mut table = Table::new(game, seats, 1234, game_index)?;
    while let Some(actor) = table.actor() {
        table.step(actor, table.revision(), None)?;
    }
    table.outcome().ok_or_else(|| "no outcome".to_string())
}
```

To use the [selected six-candidate settings](configs/locked/locked-search.json) in your own Rust host, deserialize the `player` member. Only the harness needs the schedule and process settings.

```rust
fn from_panel(file: &std::path::Path) -> Result<belief_search::Settings, Box<dyn std::error::Error>> {
    let panel: serde_json::Value = serde_json::from_slice(&std::fs::read(file)?)?;
    Ok(serde_json::from_value(panel["player"].clone())?)
}
```

`Table::new` validates both seats. For a single interactive table, `player.search.scoring_threads = 6` lets the six worlds run at once. Set `player.search.time_ms` for a deadline in milliseconds. A deadline can change the move by causing a fallback. The deterministic evaluation uses one thread within a game and no per-decision wall deadline. The [interactive timing comparison](../../docs/benchmarks/belief-search-2026-12-16/results.md#one-game-at-a-time) measured 30 ms median and 152 ms p95 with six threads on Raytracer. All untimed runs reproduced the same moves and automatic payments.

Supply an optional `&AtomicBool` to cancel search while keeping the original action. A stale actor or revision returns an error before consuming a policy draw. `Transition::Paid` contains the committed step count. `Transition::Played` is for the host and may include private choices. Never forward it to the other policy. Use `Table::observe(seat)` for a seat's information, `stats(seat)` for diagnostics and `controller()` for total payments. Stop a match on a live engine or policy error. The CLI additionally isolates each live game in a process to contain engine panics and stalls.

## Search effort presets

Use **Normal** for standard search. Pick **Max** for live play when six scoring
threads are available. These four presets use the December 18 100k RL models.
The same JSON files drive the CLI and the Rust player. For live play, use
`let settings = belief_search::SearchEffort::Max.settings()?;` and pass
`&settings` to `Seat::new`. `SearchEffort::default()` selects Normal.
Load the settings once per seat. Adjust clock values before creating the table.

| Preset | N · root options | M · decision depth | K · belief worlds | Scoring threads | Decision / turn |
|---|---:|---:|---:|---:|---|
| [Low](configs/low.json) | 4 | 6 | 4 | 1 | Untimed |
| [Normal](configs/normal.json) | 6 | 8 | 6 | 1 | Untimed |
| [High](configs/high.json) | 8 | 12 | 7 | 1 | Untimed |
| [Max](configs/max.json) | 8 | 64 | 12 | 6 | 30 s / 45 s |

N limits the choices compared at the root. M counts both players' strategic
decisions after the root. K counts fresh scoring worlds in addition to two
planning rounds. All four use automatic spell payment and a 0.95 policy
confidence threshold. The `strategic` gate lets the model choose targets, modes
and X while the controller funds spells in both real and simulated games.
The previous `all` gate still exposes manual payment for historical comparisons.

Max first completes a depth-8 comparison to use if the deeper pass cannot
finish. Its configurable `player.search.time_ms` is 30,000 per decision.
The cumulative `player.search.turn_time_ms` allowance is 45,000 per seat
per turn. The controller can still spend time on required actions after
search stops. The depth-8 fallback uses the same sampled worlds as the full search.
The six threads share twelve worlds, with up to six scored at a time.

The outer `deals`, `workers` and `seconds` fields apply only to the comparison
CLI. Each file specifies one deal and a 480-second game limit. Use the
experiment's schedule and worker count for a batch. Normal keeps the
6/8/6 Control budget. The archived `control.json`, model receipts and
policy-only `Settings::default()` stay unchanged.

Verify the four files from `native/belief-search/configs` with
`sha256sum -c effort-presets.sha256`. Make experimental changes in a copy.

## Play against Control

The current Control is [`belief-search-rl-100k-2026-12-18`](../../models/belief-search-rl-20261218/README.md). The [profile](configs/control.json) preserves the [sealed evaluation](../../models/belief-search-rl-20261218/evaluation-protocol.json) settings, omitting only the path to the previous opponent. It uses the deployed policy, belief reader, evaluator and frozen card embeddings. Keep all of them together. The loader still accepts the [150k release](../../models/belief-search-20261217/control/README.md) and its [original profile](configs/control-150k.json) for historical matches.

For a new head-to-head, **set `control_opponent` to the release directory**. The runner resolves the alias before starting, checks the pinned evaluation receipt, assets, value files and profile, and records the resolved path, hashes, search settings and selection mode. `opponent_changes` counts moves the opponent changed in each game. `opponent` alone accepts policy-only assets. The two options are mutually exclusive. With both options absent the opponent samples from the candidate's policy.

On Raytracer the registry is `$HOME/benchmarks/base-models`. On the laptop use `../replays/numpy/base-models` from this checkout. The installed executables target Raytracer's CPU. Rebuild for other hosts. This example uses the same actor without search as the candidate. Replace the candidate's `player` settings and model paths as needed. Use a fresh schedule seed for new experiments.

```sh
CONTROL=$(readlink -e "$HOME/benchmarks/base-models/control")
(cd "$CONTROL" && sha256sum --quiet -c SHA256SUMS && sha256sum base-model.json)
export LD_LIBRARY_PATH="$CONTROL/bin${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
"$CONTROL/bin/belief-search" verify-control "$CONTROL"
d=$(mktemp -d)
printf '{"control_opponent":"%s","player":{"mode":"policy"},"workers":4,"deals":2}\n' "$CONTROL" > "$d/check.json"
"$CONTROL/bin/belief-search" run "$CONTROL/assets" "$CONTROL/family-decks.json" "$CONTROL/outcome-v1" "$d/check.json" "$d/panel"
```

The build example above uses the historical imitation fixtures. For current Control, unpack the self-contained archive into a separate directory and use that directory for `control_opponent`. Rebuild the loader from the current source before using the new release.

```sh
M=models/belief-search-rl-20261218
(cd "$M" && sha256sum --check native-models.tar.xz.sha256)
CONTROL=$(mktemp -d "$B/control.XXXXXXXX")
tar -xJf "$M/native-models.tar.xz" -C "$CONTROL"
(cd "$CONTROL" && sha256sum --check --quiet INFERENCE.sha256)
"$BIN" verify-control "$CONTROL"
```

For a Rust host, load `let control = belief_search::Control::load(release_dir)?;` once and pass `control.seat()` as either seat in `Table::new`. The host still supplies both registrations. The opponent reads only its own observations. All real and simulated spells continue to use the atomic autotapper.

## Run a comparison

```sh
"$BIN" defaults > "$B/sampled-actor.json"
"$BIN" run "$A" "$C" "$V" native/belief-search/configs/smoke.json "$B/smoke"
"$BIN" trace "$B/smoke"
"$BIN" run "$A" "$C" "$V" native/belief-search/configs/shadow.json "$B/prefixes"
"$BIN" stability "$B/prefixes"
"$BIN" trace "$B/prefixes" 40
```

Use a new output directory for each panel. A run writes `protocol.json` with model, source, executable and catalog digests, `schedule.json` with the exact variants, seeds and seats, `games.jsonl` with a receipt per game and `result.json`. The schedule identifies games by index. Receipts arrive in completion order. The trace shows the first public spell, ability or block recorded for each line, with spells taking precedence. A later spell can replace an earlier ability label. The buckets describe what happened on a line. A difference between buckets does not establish that a specific response caused a gain. Per-world scores are paired by array index. No true hidden cards are written to these traces.

Run `compare CONTROL OTHER` to measure the second panel's score minus the first on the same four-game blocks. `parity` also requires identical real action and payment digests, controller counters, outcomes and probes of the next eight policy draws per seat. The diagnostics probe copies of each stream. To replay a traced shadow decision to a natural result, use `revisit ASSETS CATALOG VALUES SHADOW_PANEL GAME_INDEX REVISION WORLDS WORKERS NEW_OUTPUT [STEPS]`. It checks the original scores before evaluating fresh samples. The headline paired score uses only worlds where all lines finish. Per-arm outcomes and worst-case sensitivity also retain the results of individual lines. The optional step limit applies independently to each simulated line.

For any deterministic panel, `retrace ASSETS CATALOG VALUES PANEL NEW_OUTPUT GAME_INDEX [GAME_INDEX...]` reruns up to 128 specified games from the beginning. It regenerates the full schedule and checks the model, value and catalog hashes. It records up to 128 traces per game even if the panel saved none. Run `trace NEW_OUTPUT GAME_INDEX` to read them. The result reports whether the public and private actions, payments, outcome and next random draws matched. The binary can change for testing a fix. The diagnostic records both hashes, and leaves the original games and scores untouched.

The command `catalog-audit ASSETS CATALOG CONTROL_PANEL OTHER_PANEL NEW_OUTPUT` joins finished games to the two registrations for analysis only. It writes `result.json` and a compact `scores.csv` ordered by game index. Each score is W, L, D or U (unfinished). Scores for D and U are 0.5. Seats and starting players are 0-based. Exact membership compares the complete multiset of physical card names, including quantities, with the reader's main-deck catalogue. A zero can include a name outside the vocabulary. The report counts those separately. `full_catalog` covers all variants in the file, including unsampled ones. Its probability weights each family by frequency and each of its variants equally.

Read each subgroup as a paired change versus its control. For example, decks absent from the catalogue can have a different average strength, so the absolute score for that subset need not be 50% before adding search. The bootstrap keeps both starters in one block even when only one of the opposing decks meets the filter. The sampler never sees this diagnostic.

The offline `attack-audit ASSETS CATALOG VALUES PANEL NEW_OUTPUT` replays every game with a change to whether the player attacks an empty board. It requires the same transcript, controller counters, result and next random draws before rerunning the game once per change. Only that single revision keeps its original policy action. Both policies and search then resume normally with the ordinary match limits. No game state, unknown card or intervening observation is shared across games. The result is the score with the override minus the score after restoring the policy move. Resample entire deals because multiple changes can occur within the same game. Compare the measured changes with the short estimates in `pairs.jsonl`. The experiment selects positions where search already preferred a different move. It cannot measure the effect of disabling all attack overrides at once.

### Replay the fixed evaluation

The [evaluation protocol](../../docs/benchmarks/belief-search-2026-12-16/evaluation.md) explains the paired and tree budgets. Run the following after the build above. Use the same CPU for exact deterministic comparisons. Wall-clock limits and hardware-specific float arithmetic can differ across machines.

```sh
ROOT=$PWD
CONFIG="$ROOT/native/belief-search/configs/locked"
NOTES="$ROOT/docs/benchmarks/belief-search-2026-12-16"
mkdir "$B/frozen"
cp "$CONFIG"/*.json "$CONFIG/protocol.sha256" "$NOTES/evaluation.md" "$B/frozen/"
(cd "$B/frozen" && sha256sum -c protocol.sha256)
xz -dc "$NOTES/unseen/catalog.json.xz" > "$B/unseen.json"
(
  cd "$B/models"
  for arm in locked-control locked-search locked-greedy
  do
    "$BIN" run assets family-decks.json outcome-v1 "$B/frozen/$arm.json" "$B/$arm"
  done
  "$BIN" compare "$B/locked-control" "$B/locked-search"
  "$BIN" compare "$B/locked-greedy" "$B/locked-search"
  "$BIN" catalog-audit assets family-decks.json "$B/locked-control" "$B/locked-search" "$B/catalog-report"
  "$BIN" attack-audit assets family-decks.json outcome-v1 "$B/locked-search" "$B/attack-report"
)
```

The remaining JSON filenames identify the comparison arms. Use `family-decks.json` for `legacy-*`, `fixed-*` and the other `locked-*` settings. Run the historical arms from the parent of `assets30`, as in the example. For both `unseen-*` files use `"$B/unseen.json"` as the catalog in all commands.

For the existing version 7 blunder metric, use the [offline replay driver](../../scripts/search/grade/README.md). Its `export-tapes` command reads a saved deterministic panel, verifies the chosen moves and payment spans, and leaves the original run intact.

### Reading the gameplay counters

* `changes_by_kind` groups submitted overrides by the original and final action types. An attempt may decline to score a position, complete and retain the baseline, or change the move. The reasons in `fallbacks` describe the first case.
* `open_attacks` counts the first eligible empty attack declaration each turn with no opposing creature in play, both a direct attack and the option to finish available, and a nonforced move. It compares the baseline choice to the submitted choice on the **same menu**, including positions where search abstained or never ran. Starting an attack on a player, planeswalker or battle counts. An attack can still be answered or turn out poorly. The counter measures willingness to start combat, not damage. Search and control can reach different positions.
* Counts are per decision or per game as labeled. Divide changed decisions by all nonforced decisions to measure overall reach. Divide by completed searches to measure how often search chose an alternative once it had a score.

### Config

The [example files](configs/) are complete overrides of the fields they name. `defaults` shows every field. Unspecified fields inherit the defaults. Unknown keys and invalid resource budgets are rejected.

| Field | Meaning |
| --- | --- |
| `deals`, `schedule_seed` | Generate independent weighted family pairs with a uniform recorded main within each. Cross both seats and both starters on one game seed to make four games per deal. |
| `workers`, `seconds` | Parallel games and outer wall limit per game. The Linux supervisor shares read-only weights through copy-on-write and reaps stuck games. The project default is 48. We measured higher throughput at 24 on Raytracer. |
| `opponent` | Optional directory of exported weights. Omit for the same actor on both sides. The historical comparison uses `assets30`. |
| `player.mode` | `policy` samples the frozen actor. `greedy` takes its highest score. `shadow` computes search and plays the baseline. `search` can change the chosen move. Rollouts and the other seat use temperature 0.5. |
| `player.gate` | The effort presets use `strategic` for priority, combat declarations, targets, spell modes and X with automatic spell funding. The `all` gate also exposes individual payments. The legacy filters `tactical`, `combat`, `priority` and `focus` retain narrower windows and automatic funding. |
| `player.confidence_threshold` | Without a matching plan, play the highest-probability action directly when it reaches this threshold (0.5–1.0). Applies to passes and other actions equally. Set to 0.95 in new search presets and Rust defaults. A serialized player with this key absent or null keeps the old sampling behavior. |
| `player.from_turn`, `max_prior`, `max_pass_prior` | Legacy filters on the earliest turn and the sampled move's probability. New runs start on turn one and leave both upper bounds at 1. |
| `player.greedy_baseline` | Optional explicit control for search or shadow over a greedy real move. Simulated moves are still sampled. |
| `player.per_turn`, `max_attempts` | Attempt caps per turn and per game. Zero removes the corresponding cap. Unsupported positions count as attempts. |
| `player.trace`, `seed` | Number of completed traces retained per game and an independent planner seed. |
| `player.search.attack_all` | Offer one [Attack All](src/attack_all.rs) choice in search mode, including policy draws when the planner skips a decision. Enabled for new Rust defaults, self-play learners and the paired, tree, smoke and timed presets. An existing `search` object without the key keeps its original menu. |
| `player.search.shortlist_names` | [Narrow large card-name choices](src/naming.rs) in play and rollouts. Enabled for new Rust defaults, new self-play learners and the paired, tree, smoke, timed and shadow presets. A saved `search` object without this key keeps the old behavior for Control compatibility. |
| `player.search.width` | Up to this many distinct typed choices including the sampled action and pass or finish when available. Different physical copies can have different permissions or be publicly known. |
| `scoring_threads` | Threads per live decision including the caller, 1–16. Use one for multi-game panels. Linux fleet workers can [borrow spare slots for scoring](../search-fleet/dynamic-scoring.md). Only paired scoring and rechecks can run concurrently. Planning visits and floating-point reductions stay in serial order. The panel limits workers × scoring threads to 96. |
| `worlds`, `max_worlds` | Paired scoring samples. To enable adaptive draws, raise the second limit. All alternatives double together when the top two estimates are within the larger of one point or `adaptive_sigma` paired standard errors. |
| `depth`, `horizon` | `fixed` counts strategic choices from both seats after applying the root. `response` also reaches our next priority after the opponent's main. `terminal` requires a natural result. `raw` and `firstreply` reproduce early diagnostic horizons. |
| `steps`, `max_lines` | Zero (default) allows any number of engine actions per rollout. A positive `steps` sets an explicit per-line limit. `max_lines` bounds total simulations. A failed comparison never scores a subset of candidates. |
| `time_ms` | Zero selects deterministic work budgets. A positive value adds the [interactive guard](src/deadline.rs) to the player. Timed work owns only a redacted position. Expired workers cannot submit moves. New requests fall back while that worker drains. Projection and OS scheduling can add overhead to the configured wait. |
| `turn_time_ms` | Optional limit across physical decisions by the same seat on a game turn. It resets on each turn. Requires positive `time_ms`. |
| `insurance_depth` | Optional preliminary search depth between 1 and `depth - 1`. Requires positive `time_ms`. Use a completed preliminary result if the full pass fails. Cancellation still selects the original policy action. |
| `model` | `board` uses life and material, `visible` uses the root player's view, `sampled` also uses the hypothetical opponent's hand. Only the leaf scorer gets the latter input. |
| `margin`, `uncertainty` | Both default to zero. Any positive paired improvement can override the proposal. Ties retain the proposal. Historical profiles can require an absolute margin plus a multiple of the paired standard error. |
| `tree_rounds`, `extra_per_action`, `exploration` | Zero rounds selects ordinary paired rollouts. Positive rounds build information-set trees from paired planning worlds. Additional simulations select roots by PUCT. Final scoring uses fresh shared worlds with frozen trees. |
| `verify_worlds`, `uniform` | Repeat scoring independently for a stability estimate. The repeat cannot change the action. The allocation ablation uses uniform physical copies within the same sampled main, subject to knowledge and slot constraints. |

### Attack All

At the start of a declaration Servo can send every eligible attacker at the opposing player in one decision. Individual attacks, alternate defenders and finishing without attacking stay available under their usual rules. The option needs at least two attackers. Servo stages the legal player attacks on a copy, checks for further pages of suggestions, and requires a legal finish within the remaining step budget. If a group cannot be declared together, Servo leaves the ordinary choices in place. A partial declaration stays manual.

Attack All has a dedicated score. With a legacy checkpoint its initial weight is the sum of the individual attacks on the opposing player in the menu divided by 19. At the policy temperature of 0.5 this gives it 5% of the probability shared by these attacks and Attack All. Its share of the whole menu is smaller when finishing or attacking another defender has positive weight. The relative odds of the original choices stay the same.

PPO can raise or lower the score using the board representation, the mean of the attackers’ representations, the log of one plus the group size and a bias. The 66 weights start at zero and are saved as `actor.attack_all.0` after the existing checkpoint tensors. Older checkpoints and optimizer states load without conversion. The learner replays the policy proposal even when search chose a different move.

Search keeps the baseline and finish first and reserves the next available slot for Attack All. Both simulated players use the searching seat's setting. Frozen Control, policy-only, greedy and live shadow baselines keep their original menus.

After a selection, the host continues to call `Table::step` as usual. RustMage handles each attack and `FinishAttackers` at its own revision. These forced continuations use primitive steps but consume no policy draws, search attempts or strategic depth. Payments, triggers, blocks and other decisions remain separate. RustMage can request an attack tax after accepting the declaration. If payment is aborted, the retry offers individual attackers only. The training audit records the group as `AttackAll` and keeps its first dispatched action. Replay tapes retain each primitive. Per-player `attack_all` counters report offers, policy proposals, selections and creatures in selected groups.

### Deciding when to search

New self-play learners search from turn one without per-turn or per-game attempt caps. They use two tree planning rounds and six independent scoring worlds per candidate. The paired preset still uses flat rollouts. Control opponents and locked profiles keep their recorded search settings. A Rust host can call `settings.use_uncapped_search()` on an older search profile to use the new filters, zero margin and unlimited engine steps while retaining width, depth and world counts.

There is no turn or action cutoff for a live game. The process supervisor still has a wall-clock timeout. The rollout horizon counts meaningful decisions and waits for a stable evaluation boundary. Automatic payments use no decision depth. A legacy profile that enables manual funding counts those choices toward the horizon. Forced actions can advance the game without consuming decision depth.

Expanded search seats first check the [chosen tree](src/tree.rs) from their most recent successful search. Each seat follows only its own observation history, including forced steps and opposing priority passes. A continuation must match the full seat-visible observations and the legal menu. At least two different moves must have received planning scores at that node. The seat uses the highest mean among visited options, matching the rule used in frozen scoring. The independent scoring worlds never add planning visits.

A draw, reveal, shuffle, unexpected response, gap in observations, or missing comparison ends reuse. The next eligible choice goes through the usual confidence check and search. With two planning rounds and no extra visits, the first comparison splits those visits between two actions. Only one subsequent decision can therefore be reused, potentially after several forced steps. Larger trees may support longer sequences. Flat rollouts, shadow games and historical Control seats keep no live plan.

A plan takes precedence over the confidence shortcut. Training still records the sampled proposal and the actual action, with `plan_pick` in the audit. The panel and training receipts count `plan_reuses` separately from new searches, search overrides and confidence skips.

The confidence check uses the policy probabilities after temperature scaling. A high probability measures how strongly the policy prefers a move. It does not estimate the chance of winning. The actor still samples once for reproducibility. If no plan applies and the top action meets the threshold, a search seat takes it even if the draw selected another action. Shadow keeps the original draw. Training records both the proposal and the selected action. The panel and training receipts report `confidence_skips` and `confidence_by_phase` separately from attempts and overrides. Skipped decisions keep their training proposals and game outcomes. There is no search estimate for an alternative at a skipped decision.

### Face-down cards in exile

After Vulcan Mind-Meld resolves, each player may look at and play cards from the other library. [Search projection](engine_search_exile.rs) assigns each successful exile a stable marker. The public reader sees the owner and a face-down card. Only a seat with permission to look receives the object reference. A player who already knew the top card can remember its identity without gaining permission to inspect it.

Each world fills unseen exiles and the remaining library from the same inventory without replacement. The importer restores the look and play permissions on the simulated objects, including the spending rule. A card that changes zones loses its grant. Unresolved private choices and other face-down mechanics with unsupported links, counters or restrictions still fall back to the policy.

Rust integrations can inspect `SearchPosition::exiles()`. The optional C interface exposes the same list as JSON through `rm_search_exiles`. Supply one `[marker, card]` pair in `Completion.exiled` for each entry with `visible == null`. The field defaults to an empty list for older JSON callers.

The library test `vulcan_mind_meld_preserves_search_at_priority` checks both casters and both seats without model assets. The `vulcan_mind_meld` case in `cases` also checks sampled worlds, paired scores, repeat casts, permission cleanup and an unrelated private choice.

### Failed casts during resolution

Some effects, including Chandra, Torch of Defiance’s first +1, can offer the same spell again after a failed payment rolls back. In live play and rollouts, Servo skips that exact cast only when RustMage reports the matching failed attempt and the player sees the same offer again. Other cards, faces and alternative casting costs remain available, as does finishing the effect. A change in visible state, such as available mana, or finishing the offer clears the restriction. Changing only how the player would pay after selecting the same cast does not reopen it.

### Card-name choices

With `player.search.shortlist_names` enabled, the policy keeps legal names from the acting seat's registered main, opposing cards it has seen, and up to 32 predicted opponent names. Your own names remain available for every effect, including effects that can benefit you. Each possible opposing list contributes its belief probability once per name, independent of copy count. The engine's original order and name restrictions still apply. The filter runs before menu deduplication and encoding on pure name menus with at least 1,024 actions. Mixed menus and empty intersections retain the original choices.

Live search uses the deciding seat's reader. Shadow uses the shortlist only in simulations so that its real moves still match the sampled or greedy baseline. Policy and greedy seats keep the full menu. In simulations the searcher reuses its initial forecast, adding names seen in that line. The simulated opponent knows its own sampled main and forecasts from its own current observation. Each side retains its own observed names. A failed forecast leaves the known cards available. The smaller menu can change the selected move. New `rl` runs save the setting in the learner protocol. Control opponents continue to use the evaluated release settings. The resume check still rejects a changed protocol.

## Fast path and checks

* [Player](src/player.rs) and [controller](src/play.rs) capture a single baseline draw. The seat and revision must still match at dispatch. The effort presets complete automatic spell payments before the actor or planner sees a menu. Large numeric domains retain engine suggestions and add a bounded sample of legal values including interval endpoints. Policy, shadow and legacy seats keep [automatic payment](src/payment.rs).
* [Knowledge](src/knowledge.rs) consumes one viewer's observations from pregame. Only trusted multi-step payment spans can advance the revision by more than one. [Worlds](src/world.rs) combines exact facts, the registered friendly main and the joint forecast. [RustMage](engine_hypothesis.rs) receives a redacted witness, an explicit assignment and independent chance. Neither actual draw order is reused.
* Stable decisions start from the current position. For a choice during casting or resolution, the host saves the last stable redacted position and the acting seat's own commands or a public pass. Each sampled world replays that short prefix. The importer checks the resulting seat observation including the legal menu. A missing or mismatched prefix falls back to the policy. The belief reader accepts large boards, long histories and large hidden inventories while enforcing known cards, slot assignments and deck counts.
* [Batched rollouts](src/rollout.rs) pause only at model calls. The [input cache](src/policy.rs) reuses logits after full key equality. Each simulation samples independently. `audit_graphs` compares every accelerated sparse graph to the pinned encoder and cached or batched policy scores against scalar results. `reference_encoder` disables the typed acceleration. Run `profile ASSETS CATALOG GAMES typed` and then `reference` to break down the costs.
* [Tree nodes](src/tree.rs) use the planning seat's canonical [observable history](src/history.rs) and semantic menu. The opponent always acts on its own simulated observation. Frozen paths revert to the policy on an unknown history or unsupported menu. Simulated failures fall back to the live baseline, and an invalid live token forces a fresh observation.
* The supervisor starts from a single-threaded process. It uses Linux process isolation for panel runs. Call the player hook directly for a single game. Never fork an already multithreaded host with the panel supervisor.

See [the experiment notes](../../docs/benchmarks/belief-search-2026-12-16/README.md) for model provenance, reference fixtures, outcome training and measured limits.

## Auditing empty-board attacks

The optional [attack audit](src/attack_audit.rs) is separate from the match executable. The [analysis](../../docs/benchmarks/search-rl-100k-2026-12-17/attack-audit.md) uses accepted self-play games. It requires the exact live player from **before** the round, its receipt, the run protocol, the frozen Control directory and the observer's starts archive. Retain the corresponding player before the rolling training slots overwrite it. Work in a separate build directory on the same CPU. With the variables from the build instructions, prepare the audit tools and set the three paths in the second block for a retained round.

```sh
native/belief-search/build.sh "$B/audit-engine" "$B/runtime" ../../rustmage --attack-audit
export LD_LIBRARY_PATH="$B/audit-engine/audit-dist${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
export RUST_MIN_STACK=12582912
audit="$B/audit-engine/audit-dist/attack_audit"
report="$B/audit-engine/audit-dist/attack_report"
```

```sh
run=/path/to/accepted/run
player=/path/to/round-025/live
work=/path/to/new/scratch/directory
mkdir "$work" && cd "$work"
gzip -dc "$run/round-026/starts.jsonl.gz" > starts-026.jsonl
args=("$run" "$player" 26 starts-026.jsonl aggro 0 5000 3)
"$audit" "${args[@]}" evidence
"$audit" "${args[@]}" restored --restore evidence
"$audit" "${args[@]}" timing --timing
"$audit" "${args[@]}" proposals --proposals
"$report" export evidence restored timing
"$report" comparison --proposals proposals
```

The last three numeric arguments are the offset and limit in selected games and the number of diagnostic workers. Use a new output directory for each invocation. The report accepts more triples of evidence, restored and timing directories for other complete rounds. It checks the inputs, original transcripts, revisions and per-world scores. Keep each round and deal block together when resampling the outcome differences. The proposal export accepts one full directory per round and covers all proposals separately from cancellation-only results. Each row includes the number of matching worlds and the contribution of each group of tap features averaged over all six orders of introducing them. `attack-effects.json` gives the mean score changes and paired 95% intervals, weighting each decision equally. Use positions with six completed worlds and at least one match. The exporter also reports how many decisions have a positive net score under each evaluator.

* The default pass verifies the actor, model hashes, payment counts, transcript, policy randomness, game result and attack counters. For every cancellation it reconstructs the six sampled worlds, then changes one thing at a time. The actor proposes a specific attacker first. Finishing the declaration immediately means no attack. Dropping below the four-point margin restores the initial proposal unless another attack wins.
* Priority interventions substitute a legal pass on an optional response. The haste and block checks finish that declaration when legal before the specified choice. A changed declaration can affect other creatures too. The automatic mana controller still performs each payment atomically. Only the optional build records the source IDs for each payment. A funded spell requires that source and its corresponding stack item. Hidden card features come exclusively from simulated worlds.
* `--restore` replays the scheduled deal once per cancellation. Keep the actor's initial attack at exactly that revision, resume normal search on both sides, and score from the acting seat. The observer follows that seat's view. Differences include the entire later trajectory.
* [Timing probes](src/attack_time.rs) compare the original search cutoff with the first stable, empty-stack priority for the active player in four specified phases. Terminal outcomes carry through. An incomplete phase is excluded if a rollout hits a limit or cannot reach that boundary. The feature probes leave the sequence of actions unchanged.
* For a specific combat, replace `--timing` with `--boards` and use the selected game's zero-based offset and a limit of one. This additionally records the attacking player's battlefield and graveyard views at the proposal and the paired scoring boundaries. Match by object ID and zone, then check for token copies. A recorded block does not establish which creatures survive. The optional board trace never exports the contents of either hand or library.
* Some proposed attacks occur in positions that search cannot reconstruct. The audit process returns a nonzero status for these cases after it has written the individual game results. Inspect the failures. When all scheduled game transcripts verify, the proposal exporter lists the unsupported revisions and individual rollout failures in `proposal-inputs.json`. A failed game replay or an incomplete selection prevents the export. Treat unsupported positions as missing.
* `--proposals` checks postcombat inputs on every matching attack the actor proposed, including attacks that went through. The matched subset requires a tap on the attack line and an untapped version of the same permanent on the hold line. After making its tap features equal, the two model inputs may differ only in opposing life, life lost this turn and associated thresholds. These comparisons measure evaluator sensitivity. They do not establish the win rate of either action.
