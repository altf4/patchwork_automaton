//! Recreate action tapes from a frozen, deterministic panel for offline
//! observers. Only the harness sees both registrations. Nothing from this
//! command feeds the planner, the main panel or any learning target.
use crate::{
    Result, analyze,
    assets::{Loaded, digest},
    io,
    live::{Seat, Table, Transition},
    panel::{self, GameRow},
    player::Settings,
    retrace,
    schedule::{self, Catalog, Deal},
};
use rustmage::{Action, Outcome, Player};
use serde::Serialize;
use serde_json::{Value, json};
use std::{
    collections::{BTreeMap, hash_map::DefaultHasher},
    fs::{self, File},
    hash::Hasher,
    io::{BufWriter, Write},
    path::Path,
    sync::{Arc, atomic::AtomicBool},
    time::Instant,
};

/// One policy or guard choice, one automatic fallback primitive, or one
/// whole native autotapper call. The latter is repeated on the second
/// engine with the same settings, validating the exact revision span.
#[derive(Serialize)]
struct Frame {
    revision: u64,
    actor: Player,
    turn: u32,
    source: &'static str,
    action: Option<Action>,
    steps: u32,
    changed: bool,
}
fn record_step(
    table: &mut Table<'_>,
    actor: Player,
    v: &rustmage::Observation,
    cancel: Option<&AtomicBool>,
    hash: &mut DefaultHasher,
) -> Result<Frame> {
    let revision = v.revision;
    let payment = v
        .attempt
        .is_some()
        .then(|| table.pilot_for_replay().payment_before(actor));
    hash.write_u64(revision);
    hash.write_usize(actor.index());
    let following = table.pilot_for_replay().attacking_all();
    let (source, action, steps) = match table.step(actor, revision, cancel)? {
        Transition::Paid { steps, native } => {
            hash.write_u32(steps);
            hash.write_u8(u8::from(native));
            let a = if native {
                None
            } else {
                Some(
                    payment
                        .ok_or("missing funding state")?
                        .recorded_fallback(v)?,
                )
            };
            ("automatic", a, steps)
        }
        Transition::Played(x) => {
            hash.write(&serde_json::to_vec(&x).map_err(|e| e.to_string())?);
            // The live controller may turn a synthetic submit into a
            // cancellation. The transcript hashes the menu choice, while
            // the downstream rules engine needs the actual action.
            let forced = matches!(v.decision, "attackers" | "blockers")
                && (following
                    || table.pilot_for_replay().recovering(actor)
                    || matches!(
                        x,
                        Action::CancelAttackDeclaration | Action::CancelBlockDeclaration
                    ));
            let dispatched = if x == Action::FinishAttackers && !v.actions.contains(&x) {
                Action::CancelAttackDeclaration
            } else {
                x
            };
            (if forced { "guard" } else { "policy" }, Some(dispatched), 1)
        }
    };
    if table.revision() != revision + u64::from(steps) {
        return Err("bad tape span".into());
    }
    Ok(Frame {
        revision,
        actor,
        turn: v.turn,
        source,
        action,
        steps,
        changed: false,
    })
}
pub(crate) fn replay(
    assets: &Arc<Loaded>,
    opponent: Option<&panel::Opponent>,
    sets: &Catalog,
    d: &Deal,
    cfg: &Settings,
    original: &GameRow,
    fast: bool,
) -> Result<Vec<u8>> {
    let hero = schedule::seat(d.learner_seat);
    let (game, mains) = sets.start(d)?;
    let seats = std::array::from_fn(|i| {
        if i == hero.index() {
            Seat::configured(assets, cfg)
        } else {
            panel::opposing_seat(opponent, assets)
        }
    });
    let mut table = Table::start(game, mains.clone(), seats, d.seed, d.index as u64)?;
    let mut hash = DefaultHasher::new();
    let mut frames = Vec::with_capacity(original.actor.steps as usize);
    let changed: Vec<_> = original
        .player
        .attempts
        .iter()
        .filter(|x| x.changed)
        .map(|x| x.revision)
        .collect();
    let mut next = 0;
    let skip = AtomicBool::new(true);
    while let Some(actor) = table.actor() {
        let v = table.observe(actor);
        let revision = v.revision;
        let switched = changed.get(next) == Some(&revision);
        if switched && actor != hero {
            return Err("wrong override seat".into());
        }
        // The actor always makes its normal sample. With independent streams
        // per revision, we only need the planner where it overruled that
        // sample. A mismatched replay is retried with all searches enabled.
        // Only the measured seat has a recorded list of overrides.
        let cancel = (fast && actor == hero && !switched).then_some(&skip);
        let mut frame = record_step(&mut table, actor, &v, cancel, &mut hash)?;
        if switched && frame.source == "automatic" {
            return Err("override during payment".into());
        }
        frame.changed = switched;
        next += usize::from(switched);
        frames.push(frame);
    }
    let end = table.outcome().ok_or("no terminal outcome")?;
    let status = match end {
        Outcome::Winner(p) if p == hero => "win",
        Outcome::Winner(_) => "loss",
        Outcome::Draw => "draw",
    };
    let (probe, controller, stats) = table.finish(hero);
    let transcript = hash.finish();
    if original.transcript != transcript
        || original.future_draws != Some(probe)
        || original.actor != controller
        || original.outcome != status
        || original.reason.is_some()
        || next != changed.len()
        || stats.changed as usize != next
        || stats.changed != original.player.changed
        || !stats
            .attempts
            .iter()
            .filter(|a| a.changed)
            .map(|a| a.revision)
            .eq(changed.iter().copied())
    {
        return Err(format!("replay diverged at game {}", d.index));
    }
    // These are temporary offline inputs only. The published report
    // contains flags and counters, never the decks or the private tape.
    serde_json::to_vec(&json!({"index":d.index,"block":d.block_id,"learner_seat":d.learner_seat,
        "decks":mains,"seed":d.seed,"starting_player":d.starting_player,
        "outcome":end,"status":status,"transcript":transcript,"future_draws":probe,"controller":controller,
        "changed":changed.len(),"shortcut":fast,"frames":frames})).map_err(|e|e.to_string())
}
pub fn run(
    dir: &Path,
    catalog: &Path,
    models: &Path,
    original: &Path,
    out: &Path,
    workers: usize,
    range: &[String],
) -> Result<()> {
    let (_source, cfg, sets, schedule) = retrace::inputs(dir, catalog, models, original)?;
    let (first, last) = match range {
        [] => (0, cfg.deals),
        [a, b] => (
            a.parse().map_err(|_| "first deal")?,
            b.parse().map_err(|_| "end deal")?,
        ),
        _ => return Err("expected a half-open range of deals".into()),
    };
    if first >= last || last > cfg.deals || !(1..=96).contains(&workers) {
        return Err("invalid tape range or worker count".into());
    }
    let mut rows = Vec::new();
    let mut skipped = BTreeMap::new();
    let mut seen = vec![false; schedule.len()];
    analyze::each(original, |g| {
        if g.index >= seen.len() || std::mem::replace(&mut seen[g.index], true) {
            return Err("invalid game index".into());
        }
        if (first..last).contains(&schedule[g.index].block_id) {
            if let Some(reason) = g.reason {
                skipped.insert(g.index, reason);
            } else if matches!(g.outcome.as_str(), "win" | "loss" | "draw") {
                rows.push(g);
            } else {
                return Err("unexplained game status".into());
            }
        }
        Ok(())
    })?;
    if seen.contains(&false) || rows.len() + skipped.len() != 4 * (last - first) {
        return Err("incomplete input panel".into());
    }
    rows.sort_unstable_by_key(|g| g.index);
    let (assets, opponent) = panel::load_seats(dir, models, &cfg)?;
    #[cfg(feature = "fleet")]
    let cache = crate::fleet::review::Cache::load(original)?;
    let start = Instant::now();
    fs::create_dir(out).map_err(io)?;
    // One file per verified game keeps retries and parallel scoring bounded.
    let tapes = out.join("tapes");
    fs::create_dir(&tapes).map_err(io)?;
    let mut failures = BTreeMap::new();
    let mut completed = 0usize;
    let path = out.join("verified.jsonl");
    let mut log = BufWriter::new(File::create(&path).map_err(io)?);
    crate::memory::trim();
    crate::pool::run(
        rows.len(),
        workers,
        3600,
        &out.join("working"),
        |i| {
            let row = &rows[i];
            let trial = |fast| {
                replay(
                    &assets,
                    opponent.as_ref(),
                    &sets,
                    &schedule[row.index],
                    &cfg.player,
                    row,
                    fast,
                )
            };
            let local = || match crate::play::catch_engine(|| trial(true)) {
                Ok(data) => Ok::<_, String>((data, None)),
                Err(e) => Ok((trial(false)?, Some(e))),
            };
            #[cfg(feature = "fleet")]
            let (data, retry) = if let Some(c) = &cache {
                c.lookup(row, &schedule[row.index])?
            } else {
                local()?
            };
            #[cfg(not(feature = "fleet"))]
            let (data, retry) = local()?;
            let file = tapes.join(format!("{}.json", row.index));
            fs::write(&file, data).map_err(io)?;
            serde_json::to_vec(
                &json!({"index":row.index,"status":row.outcome,"changed":row.player.changed,
            "transcript":row.transcript,"future_draws":row.future_draws,"retry":retry}),
            )
            .map_err(|e| e.to_string())
        },
        |i, r| {
            match r {
                Ok(line) => {
                    log.write_all(&line).map_err(io)?;
                    log.write_all(b"\n").map_err(io)?;
                }
                Err(e) => {
                    failures.insert(rows[i].index, e);
                }
            }
            completed += 1;
            if completed.is_multiple_of(100) || completed == rows.len() {
                eprintln!(
                    "verified {completed}/{} failures {} elapsed {:.1}",
                    rows.len(),
                    failures.len(),
                    start.elapsed().as_secs_f64()
                );
            }
            Ok(())
        },
    )?;
    log.flush().map_err(io)?;
    let mut result = json!({"source":original,"first":first,"end":last,"scheduled":4*(last-first),
        "verified":rows.len()-failures.len(),"unavailable":failures,"incomplete":skipped,"workers":workers,
        "seconds":start.elapsed().as_secs_f64(),"binary":digest(&std::env::current_exe().map_err(io)?)?,
        "verified_rows":digest(&path)?,"protocol":digest(&original.join("protocol.json"))?,
        "schedule":digest(&original.join("schedule.json"))?,"games":digest(&original.join("games.jsonl"))?});
    #[cfg(feature = "fleet")]
    if let Some(c) = &cache {
        result["fleet_id"] = json!(c.id);
    }
    fs::write(
        out.join("result.json"),
        serde_json::to_vec_pretty(&result).map_err(|e| e.to_string())?,
    )
    .map_err(io)?;
    result["incomplete"] = Value::from(skipped.len());
    println!("{result}");
    if failures.is_empty() {
        Ok(())
    } else {
        Err("some games did not reproduce".into())
    }
}

/// Capture the v7 observer's inputs while playing the scheduled game once.
/// Frames never enter either live player or any hypothetical search.
#[cfg(feature = "fleet")]
pub(crate) fn measured(
    assets: &Arc<Loaded>,
    opponent: Option<&panel::Opponent>,
    sets: &Catalog,
    d: &Deal,
    cfg: &Settings,
) -> Result<(GameRow, Option<String>, u64)> {
    use std::sync::atomic::Ordering;
    let start = Instant::now();
    let hero = schedule::seat(d.learner_seat);
    let (game, mains) = sets.start(d)?;
    let seats = std::array::from_fn(|i| {
        if i == hero.index() {
            Seat::configured(assets, cfg)
        } else {
            panel::opposing_seat(opponent, assets)
        }
    });
    let mut table = Table::start(game, mains.clone(), seats, d.seed, d.index as u64)?;
    let mut hash = DefaultHasher::new();
    let mut frames = Vec::new();
    let calls = || assets.core.policy.fast_calls.load(Ordering::Relaxed);
    let prior = calls();
    let end = crate::play::catch_engine(|| {
        while let Some(actor) = table.actor() {
            let v = table.observe(actor);
            let mut frame = record_step(&mut table, actor, &v, None, &mut hash)?;
            frame.changed = actor == hero
                && table
                    .stats(hero)
                    .and_then(|a| a.attempts.last())
                    .is_some_and(|a| a.revision == v.revision && a.changed);
            frames.push(frame);
        }
        table.outcome().ok_or_else(|| "missing_actor".into())
    });
    let (status, reason) = match &end {
        Ok(Outcome::Winner(p)) => (if *p == hero { "win" } else { "loss" }, None),
        Ok(Outcome::Draw) => ("draw", None),
        Err(s) => ("unfinished", Some(s.clone())),
    };
    let other = table.stats(hero.other()).ok_or("missing opponent stats")?;
    let opponent_changes = Some(other.changed);
    let opponent_cpu = other.attempts.iter().filter_map(|a| a.cpu_us).sum();
    let (probe, controller, stats) = table.finish(hero);
    let transcript = hash.finish();
    let game = GameRow {
        index: d.index,
        outcome: status.to_owned(),
        reason,
        transcript,
        future_draws: Some(probe),
        actor: controller,
        player: stats,
        opponent_changes,
        us: start.elapsed().as_micros() as u64,
        peak_kib: crate::memory::peak(),
        fast_calls: calls() - prior,
    };
    let tape = if let Ok(outcome) = end {
        if frames.iter().filter(|x| x.changed).count() != game.player.changed as usize {
            return Err("tape: changed counts".into());
        }
        let raw = serde_json::to_vec(
            &json!({"index":d.index,"block":d.block_id,"learner_seat":d.learner_seat,
            "decks":mains,"seed":d.seed,"starting_player":d.starting_player,"outcome":outcome,
            "status":status,"transcript":transcript,"future_draws":probe,"controller":game.actor,
            "changed":game.player.changed,"shortcut":false,"frames":frames}),
        )
        .map_err(|e| e.to_string())?;
        Some(crate::fleet_wire::hex(&crate::fleet_wire::compress(
            &raw, 2,
        )?))
    } else {
        None
    };
    Ok((game, tape, opponent_cpu))
}
