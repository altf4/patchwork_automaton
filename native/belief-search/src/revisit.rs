//! End-to-end check on a recorded shadow decision. Replay to its live
//! revision, verify the original paired scores, then play *fresh* worlds
//! to a natural end. Never give a continuation the recorded rival hand.
use crate::{
    Result,
    actor::Scratch,
    assets::Loaded,
    assets::{self, digest},
    io,
    knowledge::Knowledge,
    net::json as read,
    panel::{GameRow, Protocol},
    planner::Search,
    play::{Event, LIMIT, Pilot},
    player::Mode,
    report::interval,
    rng::stream,
    rollout::{Budget, Flat, Line},
    schedule::{Catalog, Deal, seat},
    world::Worlds,
};
use serde_json::{Value, json};
use std::{
    collections::BTreeMap,
    fs::{self, File},
    io::{BufRead, BufReader, BufWriter, Write},
    path::Path,
    time::Instant,
};

pub struct Request<'a> {
    pub dir: &'a Path,
    pub catalog: &'a Path,
    pub models: &'a Path,
    pub panel: &'a Path,
    pub game: usize,
    pub rev: u64,
    pub n: usize,
    pub workers: usize,
    pub out: &'a Path,
    pub steps: u32,
}

pub fn run(req: Request<'_>) -> Result<()> {
    let Request {
        dir,
        catalog,
        models,
        panel,
        game,
        rev,
        n,
        workers,
        out,
        steps,
    } = req;
    if steps == 0 || !(1..=16384).contains(&n) || !(1..=96).contains(&workers) {
        return Err("invalid replay budget".into());
    }
    let protocol: Value = read(panel.join("protocol.json"))?;
    let p: Protocol =
        serde_json::from_value(protocol["config"].clone()).map_err(|e| e.to_string())?;
    let cfg = &p.player;
    cfg.validate()?;
    if cfg.mode != Mode::Shadow
        || cfg.search.time_ms != 0
        || p.opponent.is_some()
        || p.control_opponent.is_some()
        || protocol["player"] != assets::manifest(dir)?
        || protocol["schedule"] != digest(&panel.join("schedule.json"))?
        || protocol["catalog"] != digest(catalog)?
    {
        return Err("requires a matching deterministic shadow run".into());
    }
    for name in [
        "board.json",
        "sampled.json",
        "visible.json",
        "protocol.json",
    ] {
        if protocol["values"][name] != digest(&models.join(name))? {
            return Err("mismatched outcomes".into());
        }
    }
    let mut recorded = None;
    for l in BufReader::new(File::open(panel.join("games.jsonl")).map_err(io)?).lines() {
        let row: GameRow = serde_json::from_str(&l.map_err(io)?).map_err(|e| e.to_string())?;
        if row.index == game {
            recorded = row
                .player
                .attempts
                .into_iter()
                .find(|r| r.revision == rev)
                .and_then(|a| a.detail);
            break;
        }
    }
    let prev = recorded.ok_or("no trace for game/revision")?;
    let schedule: Vec<Deal> = read(panel.join("schedule.json"))?;
    let d = schedule.get(game).ok_or("game index")?;
    let mut assets = Loaded::new(dir, models)?;
    assets.core.policy.pinned = p.reference_encoder;
    let sets = Catalog::read(catalog)?;
    let hero = seat(d.learner_seat);
    let (mut live, decks) = sets.start(d)?;
    let mut history = Knowledge::new(hero).with_names(cfg.search.shortlist_names);
    let mut pilot = Pilot::new(d.seed);
    let mut scratch = Scratch::default();
    let (root, menu) = loop {
        let actor = live.actor().ok_or("terminal before revision")?;
        let own = live.observe(hero);
        if own.revision > rev {
            return Err("passed target revision".into());
        }
        history.observe(
            &own,
            live.search_shuffles(),
            &assets.belief.bank,
            live.search_exiles(own.viewer),
        );
        let other;
        let v = if actor == hero {
            &own
        } else {
            other = live.observe(actor);
            &other
        };
        match pilot.next(
            &mut live,
            v,
            &assets.core.policy,
            &mut scratch,
            actor == hero && cfg.greedy(),
            LIMIT,
        )? {
            Event::Paid(span) => history.paid(span, v.revision),
            Event::Choice(m) => {
                if v.revision == rev && actor == hero {
                    break (own, m);
                }
                if actor == hero {
                    history.own_action(v, &m.actions[m.base]);
                }
                pilot.submit(&mut live, v, &m, &m.actions[m.base])?;
            }
        }
    };
    let pos = live.search_position(hero, rev)?;
    let worlds = Worlds::new(
        &assets.belief,
        &mut history,
        &root,
        &decks[hero.index()],
        pos,
    )?;
    let controller = pilot.simulation(hero, 0);
    drop(pilot);
    drop(live);
    drop(decks);
    drop(schedule);
    drop(sets);
    let seed = stream(stream(cfg.seed, game as u64), rev);
    let report = Search {
        core: &assets.core,
        models: &assets.models,
        cfg: &cfg.search,
        seed,
        cancel: None,
        trace: true,
        reverse: false,
    }
    .run(&worlds, &controller, &menu, Instant::now())?;
    let same = |x: &crate::planner::Estimate, y: &crate::planner::Estimate| {
        x.chosen == y.chosen
            && x.best == y.best
            && x.choices.len() == y.choices.len()
            && x.choices.iter().zip(&y.choices).all(|(a, b)| {
                a.semantic == b.semantic
                    && a.scores.len() == b.scores.len()
                    && a.scores
                        .iter()
                        .zip(&b.scores)
                        .all(|(p, q)| (p - q).abs() < 1e-7)
            })
    };
    if !same(&report.estimate, &prev.estimate)
        || match (&report.recheck, &prev.recheck) {
            (Some(x), Some(y)) => !same(x, y),
            (None, None) => false,
            _ => true,
        }
    {
        return Err("trace did not reproduce".into());
    }
    let ids = crate::candidates::top(&menu, cfg.search.width);
    let check = stream(seed, 0x7465726d696e616c);
    let start = Instant::now();
    fs::create_dir(out).map_err(io)?;
    let mut log = BufWriter::new(File::create(out.join("paired.jsonl")).map_err(io)?);
    let timeout = 90;
    let width = ids.len();
    let mut all = vec![vec![None; width]; n];
    let mut failures = vec![BTreeMap::<String, usize>::new(); width];
    let mut rows: Vec<Vec<f64>> = vec![];
    let mut missing = vec![vec![None; width]; n];
    crate::memory::trim();
    // Independently supervise each arm. An engine stall on one line must
    // not hide a known loss on its sibling or bias the sensitivity bounds.
    crate::pool::run(
        n * width,
        workers,
        timeout,
        &out.join("working"),
        |job| {
            let i = job / width;
            let j = ids[job % width];
            let k = stream(check, i as u64);
            let (base, deck) = worlds.build_with_deck(stream(k, 0), cfg.search.uniform)?;
            let mut l = Line::start(
                &base,
                worlds.view(),
                &controller,
                &menu.actions[j],
                stream(k, 1),
            )?;
            l.names = worlds.line_names(deck);
            let mut scratch = Scratch::default();
            let budget = Budget {
                steps,
                ..Budget::terminal()
            };
            if let Err(reason) = l.advance(&assets.core, &mut scratch, budget, &mut Flat, false) {
                if let Some(seat) = l.game.actor() {
                    let at = l.game.observe(seat);
                    return Err(format!(
                        "{reason} turn={} {:?} {}",
                        at.turn, at.step, at.decision
                    ));
                }
                return Err(reason);
            }
            serde_json::to_vec(&l.terminal()?).map_err(|e| e.to_string())
        },
        |job, r| {
            let (i, j) = (job / width, job % width);
            match r {
                Ok(bytes) => {
                    all[i][j] =
                        Some(serde_json::from_slice::<f64>(&bytes).map_err(|e| e.to_string())?)
                }
                Err(e) => {
                    *failures[j].entry(e.clone()).or_default() += 1;
                    missing[i][j] = Some(e);
                }
            }
            if (job + 1) % 100 == 0 {
                eprintln!(
                    "arm {}/{} elapsed {:.1}s",
                    job + 1,
                    n * width,
                    start.elapsed().as_secs_f64()
                );
            }
            Ok(())
        },
    )?;
    for (i, row) in all.iter().enumerate() {
        writeln!(
            log,
            "{}",
            json!({"world":i,"score":row,"failure":missing[i]})
        )
        .map_err(io)?;
        if let Some(scores) = row.iter().copied().collect::<Option<Vec<_>>>() {
            rows.push(scores)
        }
    }
    log.flush().map_err(io)?;
    if rows.is_empty() {
        return Err("no complete paired worlds".into());
    }
    let results:Vec<_>=report.estimate.choices.iter().enumerate().map(|(i,c)|{
        let diffs=rows.iter().map(|r|r[i]-r[0]).collect::<Vec<_>>();
        let score=rows.iter().map(|r|r[i]).sum::<f64>()/rows.len() as f64;
        let bound = |u: f64| if i==0 {0.} else {
            all.iter().map(|r|r[i].unwrap_or(u)-r[0].unwrap_or(1.-u)).sum::<f64>()/n as f64
        };
        let known = all.iter().filter_map(|r|r[i]).collect::<Vec<_>>();
        let pair = all.iter().filter_map(|r|Some(r[i]?-r[0]?)).collect::<Vec<_>>();
        json!({"action":c.action,"estimated":c.mean,"score":score,"vs_baseline":interval(&diffs,42),
            "better":diffs.iter().filter(|&&d|d>0.).count(),"worse":diffs.iter().filter(|&&d|d<0.).count(),
            "observed":{"finished":known.len(),"wins":known.iter().filter(|&&s|s==1.).count(),
               "losses":known.iter().filter(|&&s|s==0.).count(),"draws":known.iter().filter(|&&s|s==0.5).count(),
               "paired_with_baseline":pair.len(),"delta":interval(&pair,42),"rejected":failures[i]},
            "sensitivity":[bound(0.),bound(1.)]})
    }).collect();
    let result = json!({"source_protocol_sha256":digest(&panel.join("protocol.json"))?,
        "schedule":protocol["schedule"],"game":game,"turn":root.turn,"revision":rev,"life":root.players.each_ref().map(|p|p.life),
        "hand_counts":root.players.each_ref().map(|p|p.hand_count),"hero":hero,"step":root.step,"trace_reproduced":true,
        "trace":report,"rollouts":{"seed":check,"requested":n,"completed":rows.len(),"rejected":n-rows.len(),"workers":workers,
            "temperature":0.5,"steps":steps,"seconds_per_arm":timeout,"policy":"sampled","seconds":start.elapsed().as_secs_f64(),"results":results}});
    fs::write(
        out.join("result.json"),
        serde_json::to_vec_pretty(&result).unwrap(),
    )
    .map_err(io)?;
    println!("{}", result["rollouts"]);
    Ok(())
}
