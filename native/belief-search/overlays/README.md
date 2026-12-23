# Direct construction for the schema 259 player

The player pinned by this repository already calls `Game::from_hypothesis` directly. Its [engine overlay](../engine_hypothesis.rs) validates the completed world against the sample. No extra patch is needed for the regular build.

The experimental player using RustMage `ac30fb27408a64b763c8c50346ddeae5f075e4ea` first tried to replay from the opening deal for every sampled world. These patches replace that loop in `Worlds::build_measured`. Apply one to a working copy of the matching schema 259 source before building. Keep frozen evaluation sources unchanged.

| Version of `native/belief-search/src/world.rs` | Patch |
|---|---|
| Returns a game and import status | [direct-259.patch](direct-259.patch) |
| Also returns the sampled deck for card naming | [direct-259-names.patch](direct-259-names.patch) |

From the root of that source tree, use `git apply --check` and then `git apply` with the path to the chosen patch. Both variants retain the forecast, known cards, sampled hidden cards and simulation seed. RustMage checks the current observation and legal choices. `SearchReplay::check_sample` compares the synthetic hands, draws and concealed cards without replaying any moves. A failed check propagates the error. A successful import counts as `ProjectedOnly`.

## Local comparison

The two methods used the same December 18 Control model, sampled cards, seeds and rollout budgets. Each original decision used six worlds and six moves. The table sums the median search time per decision across four paired runs, alternating which method ran first. Search timing starts after the live policy proposal. The diagnostic engine included replay counters.

| Selection | Replay first | Direct | Same choice |
|---|---:|---:|---:|
| Five decisions following Jeskai Revelation | 31.44 s | 5.50 s | 5/5 |
| Two first main phase decisions on turn 31 | 12.25 s | 4.92 s | 1/2 |
| Attack involving 171 Gnomes | 5.70 s | 5.86 s | 1/1 |

In the Jeskai case every replay exhausted its budget and fell back to the same direct importer. All 180 rollout scores matched within 1e-7. The Gnome case already used direct import. Its cost came from simulating combat.

Another 26 slow decisions from the same three game prefixes were timed once per method. Across all 34 decisions, two recommendations changed, both in the same game. Assigning synthetic card IDs can reorder later choices and affect sampled play. This comparison measures local latency on selected positions and cannot establish playing strength.
