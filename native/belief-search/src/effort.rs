//! Matched settings share one fleet rental. Only the transport uses the
//! queue index. Game randomness always uses the original within-panel index.
use crate::{
    Decision, Result, Settings, analyze,
    assets::{Loaded, digest},
    candidates, fleet, io,
    net::json as read,
    panel::{self, GameRow, Protocol},
    play::Menu,
    rl,
    rng::stream,
    schedule::{Catalog, Deal},
    tape,
};
use rustmage::Player;
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};
use std::{
    cell::{Cell, RefCell},
    collections::{BTreeMap, BTreeSet},
    fs::{self, File},
    io::{BufWriter, Write},
    path::Path,
    sync::Arc,
};

type Arm = [usize; 4]; // N, M, initial K, maximum K
fn error(e: impl std::fmt::Display) -> String {
    e.to_string()
}
fn setting(base: &Settings, [n, m, k, l]: Arm) -> Result<Settings> {
    let mut p = base.clone();
    p.search.width = n;
    p.search.depth = m.try_into().map_err(error)?;
    p.search.worlds = k;
    p.search.max_worlds = l;
    p.validate()?;
    if n * l > p.search.max_lines {
        return Err("insufficient line limit".into());
    }
    Ok(p)
}

#[derive(Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub(crate) struct Batch {
    pub base: Settings,
    arms: Vec<Arm>,
    blocks: Vec<(usize, usize)>,
    // Only the offline timing job has revision targets.
    probes: Option<BTreeMap<usize, Vec<u64>>>,
}
fn map_index(i: usize, (arm, deal): (usize, usize)) -> (usize, usize) {
    (arm, 4 * deal + i % 4)
}
fn queued(panel: &[Deal], blocks: &[(usize, usize)]) -> Result<Vec<Deal>> {
    let mut seen = BTreeSet::new();
    let mut plan = Vec::new();
    for &(arm, block) in blocks {
        if block >= panel.len() / 4 || !seen.insert((arm, block)) {
            return Err("bad or duplicate panel block".into());
        }
        for seat in 0..4 {
            let mut d = panel[block * 4 + seat].clone();
            d.index = plan.len();
            d.block_id = d.index / 4;
            plan.push(d);
        }
    }
    Ok(plan)
}

pub fn decode(job: &Value, plan: &[Deal]) -> Result<Option<Batch>> {
    let Some(spec) = job["settings"].get("effort") else {
        return Ok(None);
    };
    let b: Batch = serde_json::from_value(spec.clone()).map_err(error)?;
    if job["kind"] != "control"
        || plan.len() != b.blocks.len() * 4
        || b.arms.is_empty()
        || b.blocks.iter().any(|&(i, _)| i >= b.arms.len())
        || b.probes.is_some() && job["dynamic_scoring"] == true
        || job["files"]["left/assets/weights.f32"] != job["files"]["right/assets/weights.f32"]
        || json!(b.base) != crate::control::identity(Path::new("right"))?["settings"]
    {
        return Err("bad effort job".into());
    }
    for &v in &b.arms {
        setting(&b.base, v)?;
    }
    Ok(Some(b))
}

// All work on a forked game child belongs to a single decision at a time.
// CLOCK_PROCESS_CPUTIME_ID accounts for user and kernel time on every lane.
pub(crate) fn cpu_us() -> u64 {
    #[repr(C)]
    struct Time {
        sec: std::ffi::c_long,
        nsec: std::ffi::c_long,
    }
    unsafe extern "C" {
        fn clock_gettime(id: i32, t: *mut Time) -> i32;
    }
    let mut t = Time { sec: 0, nsec: 0 };
    // Linux process clock. The output is an initialized native timespec.
    assert_eq!(unsafe { clock_gettime(2, &mut t) }, 0);
    t.sec as u64 * 1_000_000 + t.nsec as u64 / 1000
}

struct Probe {
    hero: Player,
    index: usize,
    wanted: BTreeSet<u64>,
    trials: Vec<Settings>,
    records: Vec<Value>,
}
thread_local! {
    static ENABLED:Cell<bool>=const{Cell::new(false)};
    static PROBE:RefCell<Option<Probe>>=const{RefCell::new(None)};
}

/// For a timing replay, score a cloned knowledge ledger at the same
/// revision in random order. The actual action is always Control's.
pub(crate) fn before(
    hero: Player,
    rev: u64,
    menu: &Menu,
    mut trial: impl FnMut(&Settings, bool) -> Result<(usize, Decision)>,
) -> Result<Option<u64>> {
    if !ENABLED.get() {
        return Ok(None);
    }
    // Nested trial calls see no probe and only start their own CPU clock.
    let probe = PROBE.with(|cell| {
        let mut p = cell.borrow_mut();
        if p.as_ref()
            .is_some_and(|p| p.hero == hero && p.wanted.contains(&rev))
        {
            p.take()
        } else {
            None
        }
    });
    if let Some(mut p) = probe {
        let size = p.trials.len();
        let mut order: Vec<_> = (0..size + 2).collect();
        let nonce = stream(stream(42, p.index as u64), rev);
        order.sort_by_key(|i| stream(nonce, *i as u64));
        let mut stats = Vec::new();
        let rank = candidates::top(menu, 16);
        for i in order {
            // Two extra Control passes measure CPU drift and choice stability
            // on independent draws. Neither supplies the real move.
            let (pick, d) = trial(&p.trials[if i < size { i } else { 0 }], i == size + 1)?;
            stats.push(json!([
                i,
                d.cpu_us,
                d.width,
                d.worlds,
                d.failure,
                rank.iter().position(|&x| x == pick),
                d.gap,
                d.se,
                d.work.as_ref().map(|q| q.steps)
            ]));
        }
        p.records
            .push(json!({"revision":rev,"available":rank.len(),"trials":stats}));
        p.wanted.remove(&rev);
        PROBE.with(|cell| cell.replace(Some(p)));
    }
    Ok(Some(cpu_us()))
}

impl Batch {
    pub fn play(
        &self,
        assets: &Arc<Loaded>,
        opponent: Option<&panel::Opponent>,
        sets: &Catalog,
        work: &Deal,
    ) -> Result<Value> {
        let (arm, idx) = map_index(work.index, self.blocks[work.block_id]);
        let mut d = work.clone();
        d.index = idx;
        d.block_id = idx / 4;
        let cfg = setting(&self.base, self.arms[arm])?;
        ENABLED.set(true);
        let start = cpu_us();
        let (mut game, extra) = if let Some(probes) = &self.probes {
            let targets = probes.get(&idx).cloned().unwrap_or_default();
            if targets.is_empty() {
                // Preserve full transport blocks. No work for an unsampled seat.
                let mut value = json!(GameRow {
                    index: work.index,
                    outcome: "unfinished".into(),
                    reason: Some("unsampled".into()),
                    ..Default::default()
                });
                value["effort"] = json!({"original":idx,"arm":arm,"cost":[]});
                return Ok(value);
            }
            let trials = self
                .arms
                .iter()
                .map(|&a| setting(&self.base, a))
                .collect::<Result<Vec<_>>>()?;
            PROBE.with(|p| {
                p.replace(Some(Probe {
                    hero: crate::schedule::seat(d.learner_seat),
                    index: idx,
                    wanted: targets.into_iter().collect(),
                    trials,
                    records: vec![],
                }))
            });
            let game = panel::game(assets, opponent, sets, &d, &cfg)?;
            let p = PROBE.take().ok_or("tape: missing calibration state")?;
            if !p.wanted.is_empty() {
                return Err("tape: unmatched calibration revision".into());
            }
            (game, json!({"original":idx,"arm":arm,"cost":p.records}))
        } else {
            let (game, tape, opp_cpu) = tape::measured(assets, opponent, sets, &d, &cfg)?;
            (
                game,
                json!({"original":idx,"arm":arm,"opponent_cpu_us":opp_cpu,"cpu_us":cpu_us()-start,"tape":tape}),
            )
        };
        game.index = work.index;
        let mut row = json!(game);
        row["effort"] = extra;
        Ok(row)
    }
}

fn decode_tape(s: &str) -> Result<Vec<u8>> {
    if s.len() > 32 << 20 || !s.len().is_multiple_of(2) || !s.is_ascii() {
        return Err("bad tape encoding".into());
    }
    (0..s.len())
        .step_by(2)
        .map(|i| u8::from_str_radix(&s[i..i + 2], 16).map_err(error))
        .collect()
}
fn priority(arms: &[Arm], n: usize) -> Vec<(usize, usize)> {
    // Spread the same deal across different parts of the queue. Each block
    // retains both seats and starters. No score or outcome affects ordering.
    let mut blocks = Vec::new();
    for arm in 0..arms.len() {
        let mut order: Vec<_> = (0..n).collect();
        order.sort_by_key(|&i| stream(stream(179, arm as u64), i as u64));
        for (j, block) in order.into_iter().enumerate() {
            blocks.push((j, stream(block as u64, arm as u64), arm, block));
        }
    }
    blocks.sort_unstable();
    blocks.into_iter().map(|(_, _, a, b)| (a, b)).collect()
}
fn sample(
    source: &Path,
    plan: &[Deal],
    count: usize,
) -> Result<(BTreeMap<usize, Vec<u64>>, Vec<(usize, usize)>, Vec<GameRow>)> {
    let mut attempts = Vec::new();
    let mut originals = Vec::new();
    analyze::each(source, |g| {
        for a in &g.player.attempts {
            attempts.push((
                stream(stream(20261219, g.index as u64), a.revision),
                g.index,
                a.revision,
                a.elapsed_us,
            ));
        }
        originals.push(g);
        Ok(())
    })?;
    originals.sort_by_key(|g| g.index);
    if originals.len() != plan.len()
        || originals.iter().enumerate().any(|(i, g)| i != g.index)
        || count > attempts.len()
    {
        return Err("wrong calibration population".into());
    }
    attempts.sort_unstable();
    let mut probes: BTreeMap<usize, Vec<u64>> = BTreeMap::new();
    let mut cost = BTreeMap::new();
    for &(_, i, rev, t) in attempts.iter().take(count) {
        probes.entry(i).or_default().push(rev);
        *cost.entry(i / 4).or_insert(0u64) += t;
    }
    let mut blocks: Vec<_> = cost.keys().map(|&b| (0, b)).collect();
    blocks.sort_by_key(|b| std::cmp::Reverse(cost[&b.1]));
    Ok((probes, blocks, originals))
}

pub fn run(
    control: &Path,
    matrix: &Path,
    first: &str,
    count: usize,
    out: &Path,
    cost: bool,
) -> Result<()> {
    let root = control.canonicalize().map_err(io)?;
    let identity = crate::control::identity(&root)?;
    let m: Value = read(matrix)?;
    let mut cfg: Protocol = serde_json::from_value(m["config"].clone()).map_err(error)?;
    let catalog = root.join("family-decks.json");
    let sets = Catalog::read(&catalog)?;
    let mut arms: Vec<Arm> = serde_json::from_value(m["arms"].clone()).map_err(error)?;
    if count == 0
        || arms.is_empty()
        || arms.len() > 100
        || arms[0] != [6, 8, 6, 6]
        || arms.iter().copied().collect::<BTreeSet<_>>().len() != arms.len()
        || identity["settings"] != json!(cfg.player)
        || cfg.control_opponent.as_deref() != Some(&root)
        || cfg.opponent.is_some()
        || cfg.reference_encoder
        || cfg.audit_graphs
        || !fleet::enabled()
    {
        return Err("expected pinned Control vs Control and a distinct arm list".into());
    }
    cfg.validate()?;
    let base = cfg.player.clone();
    for &arm in &arms {
        setting(&base, arm)?;
    }
    let mut offset = 0;
    let mut original = vec![];
    let mut probes = None;
    if cost {
        let p: Value = read(Path::new(first).join("protocol.json"))?;
        if p["opponent"] != identity
            || p["config"]["player"] != json!(base)
            || p["player"] != identity["player"]
            || p["catalog"] != digest(&catalog)?
            || std::env::var("RL_FLEET_DYNAMIC").as_deref() == Ok("1")
        {
            return Err("calibration needs identical models and single-lane scoring".into());
        }
        cfg.schedule_seed = p["config"]["schedule_seed"].as_u64().ok_or("seed")?;
        cfg.deals = p["config"]["deals"].as_u64().ok_or("deals")? as usize;
    } else {
        offset = first.parse::<usize>().map_err(error)?;
        arms = arms
            .get(offset..offset.checked_add(count).ok_or("arm overflow")?)
            .ok_or("arm range")?
            .to_vec();
    }
    let panel = sets.sample(cfg.schedule_seed, cfg.deals);
    let blocks = if cost {
        let source = Path::new(first);
        if read::<Value>(source.join("schedule.json"))? != json!(panel) {
            return Err("calibration schedule mismatch".into());
        }
        let (targets, order, rows) = sample(source, &panel, count)?;
        probes = Some(targets);
        original = rows;
        order
    } else {
        priority(&arms, cfg.deals)
    };
    let plan = queued(&panel, &blocks)?;
    if plan.len() > 10000 || plan.is_empty() {
        return Err("expected 1..10000 scheduled games per request".into());
    }
    let spec = Batch {
        base,
        arms,
        blocks,
        probes,
    };
    let settings = json!({"effort":spec});
    fs::create_dir(out).map_err(io)?;
    rl::save(
        &out.join("layout.json"),
        &json!({"offset":offset,"settings":settings,"schedule_seed":cfg.schedule_seed,
        "deals":cfg.deals,"matrix":digest(matrix)?,"cost":cost}),
    )?;
    let results = fleet::effort(
        &root,
        settings,
        &plan,
        out,
        if cost { 3600 } else { cfg.seconds },
    )?;
    let receipt: Value = read(out.join("fleet.json"))?;
    let seconds = receipt["elapsed_seconds"]
        .as_f64()
        .ok_or("missing duration")?;
    if results.len() != plan.len() {
        return Err("missing starts".into());
    }
    let mut rows: Vec<Vec<(usize, Result<Vec<u8>>)>> =
        (0..spec.arms.len()).map(|_| vec![]).collect();
    for (slot, raw) in results.into_iter().enumerate() {
        let (arm, idx) = map_index(slot, spec.blocks[slot / 4]);
        rows[arm].push((idx, raw));
    }
    let mut measured = 0;
    for (i, mut arm) in rows.into_iter().enumerate() {
        if cost && i > 0 {
            break;
        }
        let dir = out.join(format!("arm-{:02}", offset + i));
        if !cost {
            cfg.player = setting(&spec.base, spec.arms[i])?;
            panel::write_protocol(
                &root.join("assets"),
                &catalog,
                &root.join("outcome-v1"),
                &cfg,
                &sets,
                &panel,
                &dir,
            )?;
            fs::create_dir(dir.join("tapes")).map_err(io)?;
        } else {
            fs::create_dir(&dir).map_err(io)?
        }
        let mut log = BufWriter::new(File::create(dir.join("games.jsonl")).map_err(io)?);
        let mut games = Vec::new();
        arm.sort_by_key(|(idx, _)| *idx);
        for (idx, raw) in arm {
            let mut row: Value = match raw {
                Ok(b) => serde_json::from_slice(&b).map_err(error)?,
                Err(e) if cost => return Err(format!("probe {idx}: {e}")),
                Err(e) => json!(GameRow {
                    index: idx,
                    outcome: "unfinished".into(),
                    reason: Some(e),
                    ..Default::default()
                }),
            };
            if let Some(meta) = row.get("effort") {
                if meta["original"] != idx || meta["arm"] != i {
                    return Err("wrong arm or game".into());
                }
            } else if row["outcome"] != "unfinished" || cost {
                return Err("missing setting receipt".into());
            }
            row["index"] = json!(idx);
            if cost {
                let n = spec
                    .probes
                    .as_ref()
                    .and_then(|v| v.get(&idx))
                    .map_or(0, Vec::len);
                if n == 0 {
                    continue;
                }
                let old = &original[idx];
                let g: GameRow = serde_json::from_value(row.clone()).map_err(error)?;
                let trials = &row["effort"]["cost"];
                if !crate::retrace::same_game(old, &g) || trials.as_array().map(Vec::len) != Some(n)
                {
                    return Err(format!("unmatched calibration game {idx}"));
                }
                writeln!(
                    log,
                    "{}",
                    json!({"index":idx,"transcript":g.transcript,"positions":trials})
                )
                .map_err(io)?;
                measured += n;
                continue;
            }
            if let Some(s) = row["effort"]["tape"].as_str() {
                let data = decode_tape(s)?;
                fs::write(dir.join("tapes").join(format!("{idx}.json.zst")), &data).map_err(io)?;
                row["effort"]["tape"] =
                    json!(crate::fleet_wire::hex(&crate::fleet_wire::sha(&data)));
            } else if row["outcome"] != "unfinished" {
                return Err("no observer tape".into());
            }
            writeln!(log, "{row}").map_err(io)?;
            games.push(serde_json::from_value::<GameRow>(row).map_err(error)?);
        }
        log.flush().map_err(io)?;
        if !cost {
            let mut result = crate::report::summarize(&games, &panel, seconds)?;
            result["shared_fleet"] =
                json!({"id":receipt["id"],"seconds":seconds,"arms":spec.arms.len(),"arm":offset+i});
            for key in [
                "games_per_hour",
                "branches_per_second",
                "seconds_per_extra_point",
            ] {
                result.as_object_mut().unwrap().remove(key);
            }
            rl::save(&dir.join("result.json"), &result)?;
            println!(
                "arm {} {:?} {} games",
                offset + i,
                spec.arms[i],
                games.len()
            );
        }
    }
    if cost && measured != count {
        return Err("incomplete sample".into());
    }
    rl::save(
        &out.join("complete.json"),
        &json!({"id":receipt["id"],"slots":plan.len(),"positions":measured,"games":if cost{0}else{plan.len()}}),
    )
}
