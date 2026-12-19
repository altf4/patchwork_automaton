//! Command-line entry point, also used by the standalone evaluation tool.
use crate::{
    Result, analyze, calibration, cases, collect, panel, play, profile, rank, revisit, shadow,
    value, verify,
};
use std::{env, path::Path};

const HELP: &str = r#"belief-search
  defaults
  verify-control RELEASE_DIR
  rl CONTROL HUMAN_PACK LEARNER WORK_DIR WORKERS bench|pilot|start|resume|first
  rl-charts WORK_DIR
  rl-check CONTROL NEW_DIR
  run ASSETS CATALOG VALUES CONFIG NEW_PANEL
  effort CONTROL MATRIX FIRST_ARM COUNT NEW_OUTPUT
  effort-cost CONTROL MATRIX CALIBRATION SAMPLE_SIZE NEW_OUTPUT
  compare CONTROL_PANEL OTHER_PANEL
  catalog-audit ASSETS CATALOG CONTROL_PANEL OTHER_PANEL NEW_OUTPUT
  unseen-catalog ASSETS PACK NEW_OUTPUT
  parity CONTROL_PANEL OTHER_PANEL
  trace PANEL [GAME_INDEX]
  attack-audit ASSETS CATALOG VALUES PANEL NEW_OUTPUT
  export-tapes ASSETS CATALOG VALUES PANEL NEW_OUTPUT WORKERS [FIRST_DEAL END_DEAL]
  retrace ASSETS CATALOG VALUES PANEL NEW_OUTPUT GAME_INDEX [GAME_INDEX...]
  stability PANEL
  revisit ASSETS CATALOG VALUES SHADOW_PANEL GAME_INDEX REVISION WORLDS WORKERS NEW_OUTPUT [STEPS]
  cases ASSETS VALUES
  verify-search ASSETS CATALOG VALUES NEW_TRACE.json
  verify ASSETS FIXTURES
  verify-games ASSETS FIXTURES CATALOG SCHEDULE
  verify-engine
  verify-belief ASSETS FIXTURES
  verify-worlds ASSETS CATALOG SCHEDULE GAMES
  holdout OLD_ASSETS ASSETS PACK NEW_OUTPUT WORKERS
  collect-isolated ASSETS CATALOG PREVIOUS_OR_DASH NEW_DATA DEALS WORKERS TIMEOUT_SECONDS
  fit DATA NEW_VALUES MAX_EPOCHS
  rank-strategic ASSETS CATALOG VALUES NEW_OUTPUT DEALS CONTINUATIONS WORKERS [SECONDS]
  rank-tactical ASSETS CATALOG VALUES NEW_OUTPUT DEALS CONTINUATIONS WORKERS [SECONDS]
  rank ASSETS CATALOG VALUES NEW_OUTPUT DEALS CONTINUATIONS WORKERS [SECONDS]
  profile ASSETS CATALOG GAMES typed|reference
  benchmark ASSETS CATALOG NEW_OUTPUT DEALS WORKERS
  collect ASSETS CATALOG NEW_OUTPUT DEALS WORKERS
  diagnose ASSETS CATALOG DATA GAME_INDEX
See native/belief-search/README.md for runtime pins and protocols."#;

/// Run one command from the process arguments. Panel and collection
/// commands require a single-threaded process for their Linux supervisor.
pub fn run() -> Result<()> {
    let args: Vec<String> = env::args().skip(1).collect();
    match args.as_slice() {
        [cmd, dir] if cmd == "verify-control" => {
            let control = crate::Control::load(Path::new(dir))?;
            println!("{}", control.release());
            Ok(())
        }
        #[cfg(feature = "fleet")]
        [cmd, tail @ ..] if cmd.starts_with("fleet-") => crate::fleet::command(cmd, tail),
        #[cfg(feature = "fleet")]
        [cmd, c, m, first, count, out] if matches!(cmd.as_str(), "effort" | "effort-cost") => {
            crate::effort::run(
                Path::new(c),
                Path::new(m),
                first,
                count.parse().map_err(|_| "count")?,
                Path::new(out),
                cmd == "effort-cost",
            )
        }
        [cmd, work] if cmd == "rl-charts" => crate::rl_report::chart(Path::new(work)),
        [cmd, tail @ ..] if cmd == "rl" || cmd == "rl-check" => crate::rl::command(cmd, tail),
        [cmd, a, c, n, mode]
            if cmd == "profile" && matches!(mode.as_str(), "typed" | "reference") =>
        {
            profile::run(
                Path::new(a),
                Path::new(c),
                n.parse().map_err(|_| "count")?,
                mode == "reference",
            )
        }
        [cmd, a, c, v, p, g, r, n, w, o, extra @ ..] if cmd == "revisit" && extra.len() <= 1 => {
            revisit::run(revisit::Request {
                dir: Path::new(a),
                catalog: Path::new(c),
                models: Path::new(v),
                panel: Path::new(p),
                game: g.parse().map_err(|_| "index")?,
                rev: r.parse().map_err(|_| "revision")?,
                n: n.parse().map_err(|_| "worlds")?,
                workers: w.parse().map_err(|_| "workers")?,
                out: Path::new(o),
                steps: extra
                    .first()
                    .map_or(Ok(play::LIMIT), |s| s.parse().map_err(|_| "steps"))?,
            })
        }
        [cmd, p] if cmd == "stability" => analyze::stability(Path::new(p)),
        [cmd] if matches!(cmd.as_str(), "help" | "-h" | "--help") => {
            println!("{HELP}");
            Ok(())
        }
        [cmd] if cmd == "defaults" => {
            println!(
                "{}",
                serde_json::to_string_pretty(&panel::Protocol::default()).unwrap()
            );
            Ok(())
        }
        [cmd, a, c, v, p, out, workers, range @ ..] if cmd == "export-tapes" => crate::tape::run(
            Path::new(a),
            Path::new(c),
            Path::new(v),
            Path::new(p),
            Path::new(out),
            workers.parse().map_err(|_| "bad workers")?,
            range,
        ),
        [cmd, a, c, v, p, out] if cmd == "attack-audit" => crate::combat::run(
            Path::new(a),
            Path::new(c),
            Path::new(v),
            Path::new(p),
            Path::new(out),
        ),
        [cmd, a, c, v, p, out, indices @ ..] if cmd == "retrace" => crate::retrace::run(
            Path::new(a),
            Path::new(c),
            Path::new(v),
            Path::new(p),
            Path::new(out),
            indices,
        ),
        [cmd, a, pack, out] if cmd == "unseen-catalog" => {
            crate::novel::catalog(Path::new(a), Path::new(pack), Path::new(out))
        }
        [cmd, d, c, a, b, out] if cmd == "catalog-audit" => analyze::audit(
            Path::new(d),
            Path::new(c),
            Path::new(a),
            Path::new(b),
            Path::new(out),
        ),
        [cmd, a, b] if matches!(cmd.as_str(), "compare" | "parity") => {
            analyze::compare(Path::new(a), Path::new(b), cmd == "parity")
        }
        [cmd, p] if cmd == "trace" => analyze::trace(Path::new(p), None),
        [cmd, p, n] if cmd == "trace" => analyze::trace(
            Path::new(p),
            Some(n.parse().map_err(|_| "invalid game index")?),
        ),
        [cmd, d, m] if cmd == "cases" => cases::run(Path::new(d), Path::new(m)),
        [cmd, d, c, m, p, o] if cmd == "run" => panel::run(
            Path::new(d),
            Path::new(c),
            Path::new(m),
            Path::new(p),
            Path::new(o),
        ),
        [cmd, d, c, m, o] if cmd == "verify-search" => {
            shadow::run(Path::new(d), Path::new(c), Path::new(m), Path::new(o))
        }
        [cmd, old, new, p, o, w] if cmd == "holdout" => calibration::run(
            Path::new(old),
            Path::new(new),
            Path::new(p),
            Path::new(o),
            w.parse().map_err(|_| "workers")?,
        ),
        [cmd, d, c, m, o, n, k, j, extra @ ..]
            if extra.len() <= 1
                && matches!(cmd.as_str(), "rank" | "rank-tactical" | "rank-strategic") =>
        {
            rank::run(rank::Request {
                dir: Path::new(d),
                catalog: Path::new(c),
                models: Path::new(m),
                out: Path::new(o),
                deals: n.parse().map_err(|_| "bad count")?,
                draws: k.parse().map_err(|_| "bad continuations")?,
                workers: j.parse().map_err(|_| "bad workers")?,
                mode: cmd.as_str(),
                timeout: extra
                    .first()
                    .map_or(Ok(60), |s| s.parse().map_err(|_| "timeout"))?,
            })
        }
        [cmd, d, c, f, n] if cmd == "verify-worlds" => verify::worlds(
            Path::new(d),
            Path::new(c),
            Path::new(f),
            n.parse().map_err(|_| "bad game count")?,
        ),
        [cmd, a, c, p, o, n, j, s] if cmd == "collect-isolated" => collect::complete(
            Path::new(a),
            Path::new(c),
            (p != "-").then(|| Path::new(p)),
            Path::new(o),
            n.parse().map_err(|_| "bad deals")?,
            j.parse().map_err(|_| "bad workers")?,
            s.parse().map_err(|_| "bad seconds")?,
        ),
        [cmd, d, f] if cmd == "verify-belief" => verify::belief(Path::new(d), Path::new(f)),
        [cmd] if cmd == "verify-engine" => verify::engine(),
        [cmd, a, c, d, n] if cmd == "diagnose" => collect::diagnose(
            Path::new(a),
            Path::new(c),
            Path::new(d),
            n.parse().map_err(|_| "bad game id")?,
        ),
        [cmd, d, o, n] if cmd == "fit" => value::train(
            Path::new(d),
            Path::new(o),
            n.parse().map_err(|_| "bad epochs")?,
        ),
        [cmd, a, c, d, n, j] if cmd == "collect" || cmd == "benchmark" => collect::collect(
            Path::new(a),
            Path::new(c),
            Path::new(d),
            n.parse().map_err(|_| "bad deals")?,
            j.parse().map_err(|_| "bad workers")?,
            cmd == "benchmark",
        ),
        [cmd, a, b, c, d] if cmd == "verify-games" => {
            verify::games(Path::new(a), Path::new(b), Path::new(c), Path::new(d))
        }
        [cmd, dir, fixtures] if cmd == "verify" => {
            verify::check(Path::new(dir), Path::new(fixtures))
        }
        _ => Err(HELP.into()),
    }
}
