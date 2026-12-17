//! Offline natural outcomes. Split by deal before perturbing a trajectory.
//! The paired seat swap is redundant in self-play, so play only each starter.
use crate::{
    Result,
    actor::Scratch,
    assets::Core,
    io,
    leaf::{self, Pair},
    memory::peak,
    net::Weights,
    play::{Event, LIMIT, Pilot, Stats},
    rng::{Rng, stream},
    schedule::{Catalog, Deal},
};
use rustmage::{Action, Outcome, Player};
use serde_json::json;
use std::{
    fs::{self, File},
    io::{BufWriter, Write},
    path::Path,
    sync::{
        atomic::{AtomicUsize, Ordering},
        mpsc::sync_channel,
    },
    thread,
    time::Instant,
};

const MAX_ROWS: usize = 72;
const TRAIN_DOMAIN: u64 = 0x747261696e2a;
const PROBE_DOMAIN: u64 = 0x62656e63682a;
struct Record {
    stats: Stats,
    positions: Vec<(u64, Pair)>,
    rare: bool,
    reason: String,
    outcome: Option<Outcome>,
}

fn game(core: &Core, scratch: &mut Scratch, catalog: &Catalog, d: &Deal, trace: bool) -> Record {
    let mut pilot = Pilot::new(d.seed);
    let mut positions = Vec::new();
    let mut rare = false;
    let mut keep = Rng::seeded(stream(d.seed, 51) as u128);
    let mut explore = Rng::seeded(stream(d.seed, 52) as u128);
    let perturb =
        (d.block_id % 10 < 8 && explore.index(3) == 0).then(|| 2 + explore.index(7) as u32);
    let mut count = 0;
    let mut last = None;
    let out = crate::play::catch_engine(|| -> Result<Outcome> {
        let (mut g, _) = catalog.start(d)?;
        while let Some(actor) = g.actor() {
            let v = g.observe(actor);
            if trace {
                let actions: Vec<_> = v.actions.iter().map(|x| json!(x)["kind"].clone()).collect();
                eprintln!(
                    "{} {:?} {} {:?} {:?} {:?}",
                    v.revision,
                    actor,
                    v.decision,
                    v.attempt.as_ref().map(|t| (
                        t.stage,
                        t.locked_cost,
                        t.can_submit,
                        t.mana_window_closed
                    )),
                    v.payment_request,
                    actions
                );
            }
            let Event::Choice(menu) =
                pilot.next(&mut g, &v, &core.policy, scratch, false, LIMIT)?
            else {
                continue;
            };
            let mut selected = menu.base;
            if !rare && perturb.is_some_and(|turn| turn <= v.turn) && menu.eligible(&v) {
                let alt: Vec<_> = menu
                    .actions
                    .iter()
                    .enumerate()
                    .filter(|(i, a)| {
                        *i != menu.base
                            && !crate::payment::is_source(a)
                            && !matches!(
                                a,
                                Action::CancelAttackDeclaration | Action::CancelBlockDeclaration
                            )
                    })
                    .map(|(i, _)| i)
                    .collect();
                if !alt.is_empty() {
                    selected = alt[explore.index(alt.len())];
                    rare = true;
                }
            }
            if leaf::boundary(&v) {
                let sig = (
                    v.turn,
                    v.step,
                    v.stack.len(),
                    v.players.each_ref().map(|p| {
                        (
                            p.life,
                            p.hand_count,
                            p.lands_entered_this_turn,
                            p.spells_cast_this_turn,
                        )
                    }),
                );
                if Some(sig) != last {
                    last = Some(sig);
                    count += 1;
                    let slot = if count <= MAX_ROWS {
                        count - 1
                    } else {
                        keep.index(count)
                    };
                    if slot < MAX_ROWS {
                        let pair = (v.revision, core.projection.pair(&g, &v));
                        if slot == positions.len() {
                            positions.push(pair);
                        } else {
                            positions[slot] = pair;
                        }
                    }
                }
            }
            if trace {
                eprintln!("play {}", json!(menu.actions[selected])["kind"]);
            }
            pilot.submit(&mut g, &v, &menu, &menu.actions[selected])?;
        }
        g.outcome().ok_or_else(|| "no_actor".into())
    });
    let (reason, outcome) = match out {
        Ok(y) => ("natural".into(), Some(y)),
        Err(e) => (e, None),
    };
    Record {
        stats: pilot.stats,
        rare,
        positions,
        reason,
        outcome,
    }
}

pub fn collect(
    dir: &Path,
    catalog: &Path,
    out: &Path,
    deals: usize,
    workers: usize,
    bench: bool,
) -> Result<()> {
    if workers == 0 || deals == 0 || workers > 128 {
        return Err("invalid collection size".into());
    }
    let start = Instant::now();
    let c = Catalog::read(catalog)?;
    let seed = if bench { PROBE_DOMAIN } else { TRAIN_DOMAIN };
    let schedule: Vec<_> = c
        .sample(seed, deals)
        .into_iter()
        .filter(|d| d.learner_seat == 0)
        .collect();
    let mut w = Weights::read(dir)?;
    let core = Core::load(dir, &mut w)?;
    drop(w);
    fs::create_dir(out).map_err(io)?;
    fs::write(
        out.join("schedule.json"),
        serde_json::to_vec(&schedule).unwrap(),
    )
    .map_err(io)?;
    let mut data = BufWriter::new(File::create(out.join("positions.bin")).map_err(io)?);
    data.write_all(b"LEAF0001").map_err(io)?;
    let mut log = BufWriter::new(File::create(out.join("games.jsonl")).map_err(io)?);
    let info = json!({"mode":"policy","temperature":0.5,"seed":seed,"workers":workers,"deals":deals,"games":schedule.len(),"control":"v6-auto-native","split":"block%10 train=0..7 val=8 test=9","train_perturb":"1/3 of games, one nonbaseline strategic move from turn 2-8"});
    fs::write(out.join("protocol.json"), info.to_string()).map_err(io)?;
    let next = AtomicUsize::new(0);
    let (tx, rx) = sync_channel(2 * workers);
    let t = Instant::now();
    let (mut games, mut rows, mut trained, mut rare) = (0, 0, 0, 0);
    let (mut requests, mut taps, mut steps) = (0u64, 0u64, 0u64);
    let mut reasons = std::collections::BTreeMap::new();
    thread::scope(|scope| -> Result<()> {
        for _ in 0..workers {
            let (tx, schedule, core, c, next) = (tx.clone(), &schedule, &core, &c, &next);
            thread::Builder::new()
                .stack_size(16 << 20)
                .spawn_scoped(scope, move || {
                    let mut scratch = Scratch::default();
                    while let Some(d) = schedule.get(next.fetch_add(1, Ordering::Relaxed)) {
                        let r = game(core, &mut scratch, c, d, false);
                        if tx.send((d, r)).is_err() {
                            break;
                        }
                    }
                })
                .map_err(io)?;
        }
        drop(tx);
        for (d, r) in rx {
            games += 1;
            let y = r.outcome.map(|o| match o {
                Outcome::Winner(Player::P0) => 1f32,
                Outcome::Winner(Player::P1) => 0.,
                Outcome::Draw => 0.5,
            });
            *reasons.entry(r.reason.clone()).or_insert(0usize) += 1;
            if let Some(target) = y {
                trained += 1;
                rare += usize::from(r.rare);
                for (rev, pair) in &r.positions {
                    data.write_all(&(d.index as u32).to_le_bytes())
                        .map_err(io)?;
                    data.write_all(&rev.to_le_bytes()).map_err(io)?;
                    data.write_all(&target.to_le_bytes()).map_err(io)?;
                    for f in pair.iter().flatten() {
                        data.write_all(&f.to_le_bytes()).map_err(io)?;
                    }
                    rows += 1;
                }
            }
            writeln!(log,"{}",json!({"id":d.index,"reason":r.reason,"score0":y,"stats":r.stats,"positions":r.positions.len(),"perturbed":r.rare})).map_err(io)?;
            requests += u64::from(r.stats.decisions);
            taps += u64::from(r.stats.taps);
            steps += u64::from(r.stats.steps);
            if games % 32 == 0 {
                crate::memory::trim();
            }
            if games % 100 == 0 {
                println!(
                    "games={games} natural={trained} rows={rows} elapsed={:.1} rate={:.1}/h",
                    t.elapsed().as_secs_f64(),
                    games as f64 * 3600. / t.elapsed().as_secs_f64()
                );
                log.flush().map_err(io)?;
                data.flush().map_err(io)?;
            }
        }
        Ok(())
    })?;
    data.flush().map_err(io)?;
    log.flush().map_err(io)?;
    if games != schedule.len() {
        return Err("lost game".into());
    }
    let elapsed = t.elapsed().as_secs_f64();
    let summary = json!({"workers":workers,"games":games,"reasons":reasons,"perturbed":rare,"rows":rows,"taps":taps,"steps":steps,"decisions":requests,"peak_kib":peak(),
        "games_per_hour":games as f64*3600./elapsed,"decisions_per_second":requests as f64/elapsed,"seconds":elapsed,"total_seconds":start.elapsed().as_secs_f64()});
    fs::write(out.join("result.json"), summary.to_string()).map_err(io)?;
    println!("{summary}");
    Ok(())
}

pub fn diagnose(dir: &Path, catalog: &Path, plan: &Path, id: usize) -> Result<()> {
    let catalog = Catalog::read(catalog)?;
    let schedule: Vec<Deal> = crate::net::json(plan)?;
    let mut w = Weights::read(dir)?;
    let core = Core::load(dir, &mut w)?;
    let d = schedule
        .iter()
        .find(|d| d.index == id)
        .ok_or("invalid schedule id")?;
    let row = game(&core, &mut Scratch::default(), &catalog, d, true);
    println!("{} {}", id, row.reason);
    Ok(())
}

/// Resume only whole receipts whose entire binary payload is present.
/// Never mutate the previous run. The same path handles a fresh isolated
/// collection by passing no previous folder.
pub fn complete(
    dir: &Path,
    catalog: &Path,
    previous: Option<&Path>,
    out: &Path,
    deals: usize,
    workers: usize,
    seconds: u64,
) -> Result<()> {
    use serde_json::Value;
    use std::io::{BufRead, BufReader, Read};
    let start = Instant::now();
    let c = Catalog::read(catalog)?;
    let plan: Vec<_> = c
        .sample(TRAIN_DOMAIN, deals)
        .into_iter()
        .filter(|d| d.learner_seat == 0)
        .collect();
    let manifest = serde_json::to_vec(&plan).unwrap();
    let mut w = Weights::read(dir)?;
    let core = Core::load(dir, &mut w)?;
    drop(w);
    fs::create_dir(out).map_err(io)?;
    fs::write(out.join("schedule.json"), &manifest).map_err(io)?;
    let protocol = json!({"seed":TRAIN_DOMAIN,"workers":workers,"mode":"policy","temperature":0.5,"deals":deals,"previous":previous,"timeout_seconds":seconds,"split":"deal%10, train=0..7, validation=8, test=9","actor":"v6-auto-native","train_perturb":"1/3 of games, one nonbaseline strategic move from turn 2-8"});
    fs::write(out.join("protocol.json"), protocol.to_string()).map_err(io)?;
    let mut done = std::collections::HashSet::new();
    let mut log = BufWriter::new(File::create(out.join("games.jsonl")).map_err(io)?);
    let mut data = BufWriter::new(File::create(out.join("positions.bin")).map_err(io)?);
    data.write_all(b"LEAF0001").map_err(io)?;
    let mut reasons = std::collections::BTreeMap::new();
    let (mut rows, mut altered, mut taps, mut tap_steps, mut neural) =
        (0usize, 0usize, 0u64, 0u64, 0u64);
    let length = 16 + 8 * leaf::WIDTH;
    let mut save = |r: Value, bytes: &[u8]| -> Result<usize> {
        let id = r["id"].as_u64().ok_or("missing id")? as usize;
        let n = if r["score0"].is_null() {
            0
        } else {
            r["positions"].as_u64().ok_or("missing count")? as usize
        };
        if !id.is_multiple_of(2)
            || id / 2 >= plan.len()
            || plan[id / 2].index != id
            || bytes.len() != length * n
        {
            return Err("invalid game receipt".into());
        }
        for row in bytes.chunks_exact(length) {
            if id != u32::from_le_bytes(row[0..4].try_into().unwrap()) as usize
                || Some(f64::from(f32::from_le_bytes(
                    row[12..16].try_into().unwrap(),
                ))) != r["score0"].as_f64()
            {
                return Err("outcome receipt/data mismatch".into());
            }
        }
        *reasons
            .entry(r["reason"].as_str().ok_or("missing reason")?.to_owned())
            .or_insert(0usize) += 1;
        rows += n;
        altered += usize::from(n > 0 && r["perturbed"] == true);
        taps += r["stats"]["taps"].as_u64().unwrap_or(0);
        tap_steps += r["stats"]["tap_steps"].as_u64().unwrap_or(0);
        neural += r["stats"]["decisions"].as_u64().unwrap_or(0);
        data.write_all(bytes).map_err(io)?;
        writeln!(log, "{r}").map_err(io)?;
        Ok(id)
    };
    if let Some(old) = previous {
        if fs::read(old.join("schedule.json")).map_err(io)? != manifest {
            return Err("changed schedule".into());
        }
        let mut src = BufReader::new(File::open(old.join("positions.bin")).map_err(io)?);
        let mut magic = [0; 8];
        src.read_exact(&mut magic).map_err(io)?;
        if &magic != b"LEAF0001" {
            return Err("version changed".into());
        }
        for line in BufReader::new(File::open(old.join("games.jsonl")).map_err(io)?).split(b'\n') {
            let line = line.map_err(io)?;
            let Ok(r) = serde_json::from_slice::<Value>(&line) else {
                break;
            };
            let n = if r["score0"].is_null() {
                0
            } else {
                r["positions"].as_u64().ok_or("missing count")? as usize
            };
            if n > MAX_ROWS {
                return Err("invalid row count".into());
            }
            let mut bytes = vec![0; length * n];
            match src.read_exact(&mut bytes) {
                Ok(()) => (),
                Err(e) if e.kind() == std::io::ErrorKind::UnexpectedEof => break,
                Err(e) => return Err(io(e)),
            }
            if !done.insert(save(r, &bytes)?) {
                return Err("duplicate deal".into());
            }
        }
    }
    let missing: Vec<_> = plan.iter().filter(|d| !done.contains(&d.index)).collect();
    let recovered = done.len();
    println!("retained={recovered}, play={}", missing.len());
    crate::memory::trim();
    crate::pool::run(
        missing.len(),
        workers,
        seconds,
        &out.join("working"),
        |i| {
            let d = missing[i];
            let r = game(&core, &mut Scratch::default(), &c, d, false);
            let score = r.outcome.map(|x| match x {
                Outcome::Winner(Player::P0) => 1f32,
                Outcome::Winner(Player::P1) => 0.,
                Outcome::Draw => 0.5,
            });
            let mut bytes=serde_json::to_vec(&json!({"id":d.index,"reason":r.reason,"score0":score,"stats":r.stats,"positions":r.positions.len(),"perturbed":r.rare})).unwrap();
            bytes.push(b'\n');
            if let Some(target) = score {
                for (rev, x) in r.positions {
                    bytes.extend_from_slice(&(d.index as u32).to_le_bytes());
                    bytes.extend_from_slice(&rev.to_le_bytes());
                    bytes.extend_from_slice(&target.to_le_bytes());
                    for f in x.iter().flatten() {
                        bytes.extend_from_slice(&f.to_le_bytes());
                    }
                }
            }
            Ok(bytes)
        },
        |i, r| {
            let id = missing[i].index;
            let status = match r {
                Ok(bytes) => {
                    let pos = bytes
                        .iter()
                        .position(|c| *c == b'\n')
                        .ok_or("invalid worker receipt")?;
                    save(
                        serde_json::from_slice(&bytes[..pos]).map_err(|e| e.to_string())?,
                        &bytes[pos + 1..],
                    )?
                }
                Err(reason) => save(
                    json!({"id":id,"reason":reason,"score0":null,"positions":0}),
                    &[],
                )?,
            };
            if status != id || !done.insert(id) {
                return Err("worker order".into());
            }
            if done.len() % 100 == 0 {
                println!(
                    "games={} seconds={:.1}",
                    done.len(),
                    start.elapsed().as_secs_f64()
                );
            }
            Ok(())
        },
    )?;
    log.flush().map_err(io)?;
    data.flush().map_err(io)?;
    let result = json!({"games":done.len(),"reused":recovered,"rows":rows,"reasons":reasons,"perturbed":altered,
        "taps":taps,"tap_steps":tap_steps,"decisions":neural,"completion_seconds":start.elapsed().as_secs_f64()});
    fs::write(out.join("result.json"), result.to_string()).map_err(io)?;
    println!("{result}");
    Ok(())
}
