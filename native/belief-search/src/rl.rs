//! Isolated, restartable collection for the four-network experiment.
//! Run GPU optimization in a separate process. This supervisor forks only
//! single-threaded CPU game workers, each with a private table and trace.
use crate::{
    Mode, Result, Seat, Settings, Table, Transition,
    assets::{Loaded, digest, manifest},
    io, leaf,
    net::{ATTACK_ALL_KEY, Checkpoint, V6_ACTOR_LEN, json as read},
    panel::{self, Opponent, Protocol},
    rng::{Rng, stream},
    schedule::{Catalog, Deal, seat},
    trace_rl::Trace,
};
use rustmage::{Outcome, Player};
use serde_json::{Value, json};
use std::{
    collections::{HashSet, hash_map::DefaultHasher},
    fs::{self, File},
    hash::Hasher,
    io::{BufWriter, Write},
    path::{Path, PathBuf},
    process::Command,
    sync::Arc,
    time::Instant,
};

pub(crate) fn save(path: &Path, v: &Value) -> Result<()> {
    let file = path.with_extension("tmp");
    let mut out = File::create(&file).map_err(io)?;
    serde_json::to_writer_pretty(&mut out, v).map_err(|e| e.to_string())?;
    out.sync_all().map_err(io)?;
    fs::rename(file, path).map_err(io)
}
pub(crate) fn load(root: &Path) -> Result<Arc<Loaded>> {
    manifest(&root.join("assets"))?;
    Ok(Arc::new(Loaded::new(
        &root.join("assets"),
        &root.join("outcome-v1"),
    )?))
}
pub(crate) fn seed(round: usize, domain: u64) -> u64 {
    stream(stream(42, 0x524c323032360000 + domain), round as u64)
}
fn learner_profile(control: &Path) -> Result<Protocol> {
    crate::control::identity(control)?;
    let mut cfg: Protocol = read(control.join("control.json"))?;
    cfg.validate()?;
    if cfg.player.mode != Mode::Search || cfg.player.greedy() {
        return Err("expected sampled Control search".into());
    }
    // The released Control uses paired rollouts only. Two planning rounds
    // let a repeated node compare alternatives before independent scoring.
    // Control opponents still use their archived settings.
    cfg.player.use_uncapped_search();
    cfg.player.search.tree_rounds = 2;
    cfg.player.search.shortlist_names = true;
    cfg.player.search.attack_all = true;
    Ok(cfg)
}

// The position tape is completely separate from the actor input. Both hand
// labels may be joined here, after observations have been formed by RustMage.
#[derive(Default)]
struct Positions {
    rows: Vec<leaf::Pair>,
    seen: usize,
    last: Option<u64>,
}
impl Positions {
    fn record(&mut self, table: &Table, pl: Player, models: &Loaded, rng: &mut Rng) {
        let v = table.observe(pl);
        if !leaf::boundary(&v) {
            return;
        }
        let mut h = DefaultHasher::new();
        h.write(
            &serde_json::to_vec(&(
                v.turn,
                &v.step,
                v.stack.len(),
                v.players.each_ref().map(|p| {
                    (
                        p.life,
                        p.hand_count,
                        p.lands_entered_this_turn,
                        p.spells_cast_this_turn,
                    )
                }),
            ))
            .unwrap(),
        );
        let key = h.finish();
        if self.last == Some(key) {
            return;
        }
        self.last = Some(key);
        self.seen += 1;
        let idx = if self.seen <= 72 {
            self.seen - 1
        } else {
            rng.index(self.seen)
        };
        if idx < 72 {
            let pair = models.core.projection.pair(table.training_game(), &v);
            if idx == self.rows.len() {
                self.rows.push(pair)
            } else {
                self.rows[idx] = pair
            }
        }
    }
    fn write(&self, path: &Path, reward: i8) -> Result<()> {
        let mut b = Vec::with_capacity(4 + self.rows.len() * leaf::WIDTH * 8);
        b.extend_from_slice(&((reward as f32 + 1.) * 0.5).to_le_bytes());
        for x in self.rows.iter().flatten().flatten() {
            b.extend_from_slice(&x.to_le_bytes());
        }
        fs::write(path, b).map_err(io)
    }
}
pub(crate) fn game(
    assets: &Arc<Loaded>,
    catalog: &Catalog,
    cfg: &Settings,
    d: &Deal,
    path: &Path,
    replay: bool,
) -> Result<Value> {
    let (g, mains) = catalog.start(d)?;
    let sampled = Settings::default();
    let seats = std::array::from_fn(|i| {
        Seat::configured(
            assets,
            if replay && i != d.learner_seat {
                &sampled
            } else {
                cfg
            },
        )
    });
    let policy_seed = if replay {
        d.seed
    } else {
        stream(d.seed, 0x706f6c)
    };
    let mut t = Table::start(g, mains, seats, policy_seed, d.index as u64)?;
    let mut hash = DefaultHasher::new();
    let mut rng = Rng::seeded(stream(d.seed, 0x1eaf) as u128);
    let mut trace = Trace::default();
    let mut positions = Positions::default();
    while let Some(player) = t.actor() {
        let revision = t.revision();
        hash.write_u64(revision);
        hash.write_usize(player.index());
        positions.record(&t, player, assets, &mut rng);
        match t.step_training(player, revision, &mut trace)? {
            Transition::Paid { steps, native } => {
                hash.write_u32(steps);
                hash.write_u8(native as u8);
            }
            Transition::Played(x) => hash.write(&serde_json::to_vec(&x).unwrap()),
        }
    }
    let reward: i8 = match t.outcome().ok_or("no natural result")? {
        Outcome::Winner(Player::P0) => 1,
        Outcome::Winner(Player::P1) => -1,
        Outcome::Draw => 0,
    };
    let mut stats = vec![];
    for s in [Player::P0, Player::P1] {
        let st = t.stats(s).ok_or("missing player stats")?;
        let mut errors = std::collections::BTreeMap::new();
        for a in st.attempts.iter().filter_map(|a| a.failure.as_ref()) {
            *errors.entry(a).or_insert(0usize) += 1;
        }
        let mut seat_stats = json!({"attempts":st.attempts.len(),"completed":st.attempts.iter().filter(|a|a.failure.is_none()).count(),"overrides":st.changed,"nonforced":st.nonforced,"errors":errors,"open_attacks":st.open_attacks});
        if st.plan_reuses != 0 {
            seat_stats["plan_reuses"] = json!(st.plan_reuses);
        }
        if st.confidence_skips != 0 {
            seat_stats["confidence_skips"] = json!(st.confidence_skips);
            seat_stats["confidence_by_phase"] = json!(st.confidence_by_phase);
        }
        if let Some(counts) = &st.attack_all {
            seat_stats["attack_all"] = json!(counts);
        }
        stats.push(seat_stats);
    }
    let (probe, controller, _) = t.finish(seat(d.learner_seat));
    trace
        .save(&path.with_extension("ppo"), reward)
        .map_err(|e| format!("tape: {e}"))?;
    trace
        .belief
        .save(&path.with_extension("belief"))
        .map_err(|e| format!("tape: {e}"))?;
    positions
        .write(&path.with_extension("leaf"), reward)
        .map_err(|e| format!("tape: {e}"))?;
    Ok(
        json!({"index":d.index,"block":d.block_id,"split":d.block_id%10,"path":path,"reward":reward,
     "decisions":trace.decisions(),"leaf_rows":positions.rows.len(),"transcript":hash.finish(),
     "controller":controller,"probe":probe,"seats":stats,"peak_kib":crate::memory::peak()}),
    )
}
fn check(control: &Path, out: &Path) -> Result<()> {
    let cfg = learner_profile(control)?;
    let a = load(control)?;
    let c = Catalog::read(&control.join("family-decks.json"))?;
    fs::create_dir(out).map_err(io)?;
    let mut rows = vec![];
    for d in c.sample(cfg.schedule_seed, 2) {
        let before = panel::game(&a, None, &c, &d, &cfg.player)?;
        let after = game(
            &a,
            &c,
            &cfg.player,
            &d,
            &out.join(d.index.to_string()),
            true,
        )?;
        let reward = after["reward"].as_i64().unwrap() * if d.learner_seat == 0 { 1 } else { -1 };
        if after["transcript"] != before.transcript
            || after["probe"] != json!(before.future_draws)
            || after["controller"] != json!(before.actor)
            || before.outcome
                != match reward {
                    1 => "win",
                    0 => "draw",
                    _ => "loss",
                }
        {
            return Err(format!("recorder parity failed on {}", d.index));
        }
        rows.push(after);
        save(&out.join("parity.json"), &json!(rows))?;
        println!("recording parity {}/8", rows.len());
    }
    Ok(())
}

struct Run {
    control: PathBuf,
    initial_reader: PathBuf,
    learner: PathBuf,
    root: PathBuf,
    workers: usize,
    pilot: bool,
}
fn read_num(v: &Value, k: &str) -> u64 {
    v[k].as_u64().unwrap_or(0)
}
fn mkdir(p: &Path) -> Result<()> {
    fs::create_dir_all(p).map_err(io)
}
fn independent(path: &Path) -> Result<()> {
    if path.exists() {
        let old = path.with_file_name(format!(
            "{}.partial-{}",
            path.file_name().unwrap().to_string_lossy(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .unwrap()
                .as_millis()
        ));
        fs::rename(path, old).map_err(io)?;
    }
    Ok(())
}
pub(crate) fn batch_summary(rows: &[Value], elapsed: f64) -> Value {
    let mut seats = [0u64; 2];
    let mut decisions = 0;
    let mut complete = 0;
    let mut changes = 0;
    let mut peak = 0;
    let mut bytes = 0;
    let mut reasons = std::collections::BTreeMap::new();
    let mut natural = 0;
    let mut steps = 0;
    for g in rows {
        if let Some(reason) = g["error"].as_str() {
            *reasons.entry(reason).or_insert(0u64) += 1;
            continue;
        }
        natural += 1;
        peak = peak.max(read_num(g, "peak_kib"));
        decisions += read_num(g, "decisions");
        steps += read_num(&g["controller"], "steps");
        bytes += read_num(g, "bytes");
        for (i, n) in seats.iter_mut().enumerate() {
            let s = &g["seats"][i];
            *n += read_num(s, "attempts");
            complete += read_num(s, "completed");
            changes += read_num(s, "overrides");
        }
    }
    json!({"seconds":elapsed,"attempts":seats.iter().sum::<u64>(),"per_seat":seats,"completed":complete,"overrides":changes,"decisions":decisions,"starts":rows.len(),"finished":natural,
      "reasons":reasons,"steps":steps,"peak_worker_kib":peak,"bytes":bytes,"games_per_minute":natural as f64*60./elapsed.max(0.001)})
}
pub(crate) fn starts(c: &Catalog, r: usize, count: usize, domain: u64) -> Vec<Deal> {
    let mut d: Vec<_> = c
        .sample(seed(r, domain), count.div_ceil(2))
        .into_iter()
        .filter(|x| x.learner_seat == 0)
        .collect();
    for (i, item) in d.iter_mut().enumerate() {
        item.index = i;
    }
    d
}
pub(crate) fn validate_tapes(g: &Value) -> Result<()> {
    if g.get("error").is_some() {
        return Ok(());
    }
    let path = Path::new(g["path"].as_str().ok_or("missing tape path")?);
    for ext in ["ppo", "belief", "leaf"] {
        let p = path.with_extension(ext);
        if g["sizes"][ext] != fs::metadata(&p).map_err(io)?.len() {
            return Err(format!("tape length mismatch {}", p.display()));
        }
    }
    Ok(())
}
fn collect(
    assets: &Arc<Loaded>,
    c: &Catalog,
    cfg: &Settings,
    schedule: &[Deal],
    target: usize,
    work: &Path,
    workers: usize,
    replace: bool,
) -> Result<(Vec<Value>, Value)> {
    mkdir(work)?;
    let mut rows = vec![];
    let mut count = 0;
    let timer = Instant::now();
    let mut offset = 0;
    // Queue only as many new games as the remaining target. Acceptance
    // always follows schedule order, independent of completion speed.
    while count < target {
        let end = offset + target - count;
        if end > schedule.len() {
            return Err("training reserve exhausted".into());
        }
        let mut missing = vec![];
        for (i, d) in schedule.iter().enumerate().take(end).skip(offset) {
            let f = work.join(format!("{i}.json"));
            if !f.exists() {
                missing.push(i)
            } else {
                let g: Value = read(&f)?;
                if g["index"] != i || g["seed"] != d.seed {
                    return Err("stale collector receipt".into());
                }
                validate_tapes(&g)?;
            }
        }
        if !missing.is_empty() {
            let tmp = work.join(format!("jobs-{}-{offset}", std::process::id()));
            independent(&tmp)?;
            let mut done = 0;
            crate::memory::trim();
            crate::pool::run(
                missing.len(),
                workers,
                480,
                &tmp,
                |j| {
                    let i = missing[j];
                    let path = work.join(i.to_string());
                    let mut row = game(assets, c, cfg, &schedule[i], &path, false)?;
                    let mut n = 0;
                    for ext in ["ppo", "belief", "leaf"] {
                        let len = fs::metadata(path.with_extension(ext)).map_err(io)?.len();
                        row["sizes"][ext] = json!(len);
                        n += len;
                    }
                    row["bytes"] = json!(n);
                    serde_json::to_vec(&row).map_err(|e| e.to_string())
                },
                |j, result| {
                    let i = missing[j];
                    let d = &schedule[i];
                    let mut g: Value = match result {
                        Ok(v) => serde_json::from_slice(&v).map_err(|e| e.to_string())?,
                        Err(e)
                            if e.starts_with("tape:")
                                || e.contains("training proposal")
                                || e.contains("unrecorded") =>
                        {
                            return Err(e);
                        }
                        Err(e) => json!({"index":i,"error":e}),
                    };
                    g["seed"] = json!(d.seed);
                    g["decks"] = json!(d.deck_variants);
                    validate_tapes(&g)?;
                    save(&work.join(format!("{i}.json")), &g)?;
                    done += 1;
                    if done % 25 == 0 || done == missing.len() {
                        println!(
                            "collection {done}/{} new, {offset} previous, {:.1}s",
                            missing.len(),
                            timer.elapsed().as_secs_f64()
                        );
                    }
                    Ok(())
                },
            )?;
        }
        for i in offset..end {
            let g: Value = read(work.join(format!("{i}.json")))?;
            if g.get("error").is_none() {
                count += 1;
            }
            rows.push(g);
        }
        offset = end;
        let summary = batch_summary(&rows, timer.elapsed().as_secs_f64());
        save(&work.join("summary.json"), &summary)?;
        if !replace {
            break;
        }
        if (target >= 800 && offset - count > target / 10) || count == 0 {
            return Err(format!("high failure rate: {summary}"));
        }
    }
    let summary = batch_summary(&rows, timer.elapsed().as_secs_f64());
    if summary["per_seat"]
        .as_array()
        .unwrap()
        .iter()
        .any(|n| n == 0)
    {
        return Err("seat never searched".into());
    }
    let games: Vec<_> = rows
        .into_iter()
        .filter(|g| g.get("error").is_none())
        .collect();
    Ok((games, summary))
}

const ASSET_FILES: [&str; 3] = ["bank.json", "semantics.json", "encoder.json"];
const VALUES: [&str; 4] = [
    "protocol.json",
    "board.json",
    "visible.json",
    "sampled.json",
];
fn clone_file(src: &Path, dst: &Path) -> Result<()> {
    if dst.exists() {
        return Err(format!("unexpected existing file {}", dst.display()));
    }
    fs::copy(src, dst).map_err(io)?;
    Ok(())
}
fn staged(control: &Path, actor: &Path, values: &Path, out: &Path) -> Result<()> {
    let assets = out.join("assets");
    mkdir(&assets)?;
    mkdir(&out.join("outcome-v1"))?;
    for key in ASSET_FILES {
        clone_file(&control.join("assets").join(key), &assets.join(key))?;
    }
    for key in VALUES {
        clone_file(
            &values.join("outcome-v1").join(key),
            &out.join("outcome-v1").join(key),
        )?;
    }
    for key in ["tables.json", "weights.f32"] {
        clone_file(&actor.join("assets").join(key), &assets.join(key))?;
    }
    // Offsets are verified against the immutable parent index during admission.
    let raw = fs::read(control.join("assets/weights.f32")).map_err(io)?;
    fs::write(
        assets.join("leaf-identity.f32"),
        &raw[4 * 1407873..4 * 1700097],
    )
    .map_err(io)
}
fn seal(control: &Path, out: &Path, round: usize) -> Result<()> {
    let a = out.join("assets");
    let mut meta: Value = read(control.join("assets/manifest.json"))?;
    meta["rl"] = json!({"version":1,"parent":"belief-search-150k-2026-12-17","round":round});
    for file in ["tables.json", "weights.f32", "leaf-identity.f32"] {
        meta["files"][file] = json!(digest(&a.join(file))?);
    }
    save(&a.join("manifest.json"), &meta)?;
    load(out)?;
    Ok(())
}
fn player(
    control: &Path,
    actor: &Path,
    reader: &Path,
    values: &Path,
    out: &Path,
    round: usize,
) -> Result<()> {
    staged(control, actor, values, out)?;
    // Keep the actor prefix and optional tail together. Only the reader
    // between them is swapped, even if just one input has the new head.
    if actor != reader {
        let assets = out.join("assets");
        let mut a = Checkpoint::read(&assets)?;
        let mut r = Checkpoint::read(&reader.join("assets"))?;
        a.tables.remove(ATTACK_ALL_KEY);
        r.tables.remove(ATTACK_ALL_KEY);
        let start = 4 * V6_ACTOR_LEN;
        if a.tables != r.tables || a.base_bytes != r.base_bytes || start > a.base_bytes {
            return Err("actor and reader layout mismatch".into());
        }
        a.weights[start..a.base_bytes].copy_from_slice(&r.weights[start..r.base_bytes]);
        fs::write(assets.join("weights.f32"), a.weights).map_err(io)?;
    }
    seal(control, out, round)
}
fn bundle(root: &Path) -> Result<Value> {
    let mut h = json!({});
    for dir in ["", "assets", "outcome-v1"] {
        for f in fs::read_dir(root.join(dir)).map_err(io)? {
            let f = f.map_err(io)?;
            if f.file_type().map_err(io)?.is_file() {
                let rel = f
                    .path()
                    .strip_prefix(root)
                    .unwrap()
                    .to_str()
                    .unwrap()
                    .to_string();
                h[rel] = json!(digest(&f.path())?);
            }
        }
    }
    Ok(h)
}
// The preceding committed checkpoint stays untouched until this slot is
// reloaded, verified and its receipt is durably published.
fn persist(src: &Path, dst: &Path) -> Result<Value> {
    let hashes = bundle(src)?;
    for key in hashes.as_object().unwrap().keys() {
        let target = dst.join(key);
        mkdir(target.parent().unwrap())?;
        let mut input = File::open(src.join(key)).map_err(io)?;
        let mut output = fs::OpenOptions::new()
            .create(true)
            .truncate(false)
            .write(true)
            .open(&target)
            .map_err(io)?;
        let len = std::io::copy(&mut input, &mut output).map_err(io)?;
        output.set_len(len).map_err(io)?;
        output.sync_all().map_err(io)?;
    }
    if bundle(dst)? != hashes {
        return Err("snapshot verification failed".into());
    }
    load(dst)?;
    Ok(hashes)
}
fn swap(
    c: &Catalog,
    _catalog: &Path,
    inc: &Path,
    alt: &Path,
    settings: &Settings,
    r: usize,
    out: &Path,
    workers: usize,
) -> Result<Value> {
    let a = load(alt)?;
    let opp = Opponent::Child(load(inc)?, Box::new(settings.clone()));
    let schedule = c.sample(seed(r, 4), 250);
    independent(out)?;
    mkdir(out)?;
    save(
        &out.join("protocol.json"),
        &json!({"candidate":bundle(alt)?,"active":bundle(inc)?,"settings":settings,"schedule_seed":seed(r,4),"games":1000}),
    )?;
    save(&out.join("schedule.json"), &json!(schedule))?;
    let mut games = Vec::new();
    let mut log = BufWriter::new(File::create(out.join("games.jsonl")).map_err(io)?);
    let clock = Instant::now();
    crate::memory::trim();
    let imported = None;
    #[cfg(feature = "fleet")]
    let imported = if crate::fleet::enabled() {
        Some(crate::fleet::panel(
            "swap",
            alt,
            Some(inc),
            _catalog,
            settings,
            &schedule,
            out,
            480,
        )?)
    } else {
        imported
    };
    crate::pool::run_or_import(
        imported,
        schedule.len(),
        workers,
        480,
        &out.join("working"),
        |i| {
            let row = panel::game(&a, Some(&opp), c, &schedule[i], settings)?;
            serde_json::to_vec(&row).map_err(|e| e.to_string())
        },
        |i, res| {
            let row: panel::GameRow = match res {
                Ok(bytes) => serde_json::from_slice(&bytes).map_err(|e| e.to_string())?,
                Err(e) => panel::GameRow {
                    index: i,
                    outcome: "unfinished".into(),
                    reason: Some(e),
                    ..Default::default()
                },
            };
            writeln!(log, "{}", json!(row)).map_err(io)?;
            games.push(row);
            Ok(())
        },
    )?;
    log.flush().map_err(io)?;
    games.sort_unstable_by_key(|g| g.index);
    let mut result = crate::report::summarize(&games, &schedule, clock.elapsed().as_secs_f64())?;
    // Require evidence of actual search on both sides, even if half credit
    // for unfinished starts would leave the upper confidence bound at 50%.
    let other_changed = games
        .iter()
        .any(|g| g.outcome != "unfinished" && g.opponent_changes.unwrap_or(0) > 0);
    let healthy = crate::rl_health::eligible(&result, other_changed);
    result["healthy"] = json!(healthy);
    save(&out.join("result.json"), &result)?;
    if !healthy {
        return Err("invalid component panel: inspect completions and search activity".into());
    }
    Ok(result)
}
fn paths(games: &[Value], ext: &str) -> Vec<(PathBuf, u8)> {
    games
        .iter()
        .map(|g| {
            (
                Path::new(g["path"].as_str().unwrap()).with_extension(ext),
                read_num(g, "split") as u8,
            )
        })
        .collect()
}
fn disk(path: &Path, min_gib: f64) -> Result<()> {
    let df = Command::new("df")
        .args(["-B1", "--output=avail"])
        .arg(path)
        .output()
        .map_err(io)?;
    let available = String::from_utf8_lossy(&df.stdout)
        .lines()
        .last()
        .unwrap_or("")
        .trim()
        .parse::<u64>()
        .map_err(|_| "could not verify space")? as f64
        / 1073741824.;
    if available < min_gib {
        return Err(format!(
            "pause: {} has {available:.2} GiB available (require {min_gib:.2})",
            path.display()
        ));
    }
    Ok(())
}
fn safe_space() -> Result<()> {
    if Path::new("/mnt/c").exists() {
        disk(Path::new("/mnt/c"), 6.)?
    }
    Ok(())
}
impl Run {
    fn round(&self, n: usize) -> PathBuf {
        self.root.join(format!("round-{n:03}"))
    }
    fn scratch(&self) -> PathBuf {
        std::env::var_os("RL_SCRATCH")
            .map(PathBuf::from)
            .unwrap_or_else(|| self.root.join("scratch"))
    }
    fn slot(&self, n: usize, kind: &str) -> PathBuf {
        if n == 0 {
            return self.control.clone();
        }
        if n == 125 {
            return self.round(n).join(kind);
        }
        self.root.join(format!("slot-{}", n % 2)).join(kind)
    }
    fn arena(&self, deploy: &Path, r: usize, raw: bool) -> Result<Value> {
        let folder = self.round(r);
        let mut cfg = learner_profile(&self.control)?;
        cfg.schedule_seed = seed(r, if raw { 6 } else { 5 });
        cfg.workers = self.workers;
        let tag = if raw { "actor-only" } else { "control" };
        if raw {
            cfg.deals = 1250;
            cfg.player.mode = Mode::Policy;
            cfg.opponent = Some(self.control.join("assets"));
        } else {
            cfg.deals = if r == 125 { 2500 } else { 250 };
            cfg.control_opponent = Some(self.control.clone());
        }
        let file = folder.join(format!("{tag}.json"));
        save(&file, &json!(cfg))?;
        let out = folder.join(tag);
        independent(&out)?;
        panel::run(
            &deploy.join("assets"),
            &self.control.join("family-decks.json"),
            &deploy.join("outcome-v1"),
            &file,
            &out,
        )?;
        let protocol: Value = read(out.join("protocol.json"))?;
        if !raw && (protocol["opponent_selection"] != "search" || protocol["selection"] != "search")
        {
            return Err("search disabled in test".into());
        }
        read(out.join("result.json"))
    }

    fn smoke(&self, c: &Catalog, cfg: &Settings) -> Result<()> {
        let work = self.root.join("throughput");
        mkdir(&work)?;
        let a = load(&self.control)?;
        let schedule = starts(c, 0, 96, 2);
        let mut results = vec![];
        for workers in [48, 24] {
            let dir = work.join(workers.to_string());
            let scratch = self.scratch().join(format!("bench-{workers}"));
            mkdir(&dir)?;
            let result = dir.join("timing.json");
            if !result.exists() {
                let (rows, summary) = collect(&a, c, cfg, &schedule, 96, &scratch, workers, false)?;
                if rows.len() < 80 {
                    return Err("too few finished games in throughput check".into());
                }
                let ids: Vec<_> = rows
                    .iter()
                    .map(|x| json!([x["index"], x["transcript"], x["probe"], x["controller"]]))
                    .collect();
                save(&dir.join("parity.json"), &json!(ids))?;
                println!("benchmark {workers}: {summary}");
                save(&result, &summary)?;
                // Only temporary tapes created under this run's private scratch.
                fs::remove_dir_all(&scratch).map_err(io)?;
            }
            results.push(read::<Value>(&result)?);
        }
        if digest(&work.join("48/parity.json"))? != digest(&work.join("24/parity.json"))? {
            return Err("worker-count replay mismatch".into());
        }
        let rate = |i: usize| results[i]["games_per_minute"].as_f64().unwrap();
        let best = if rate(0) >= rate(1) { 48 } else { 24 };
        save(
            &work.join("selected.json"),
            &json!({"workers":best,"runs":results}),
        )
    }
    fn update(&self, root: &Path, parent: &Path, batch: &Path, round: usize) -> Result<Value> {
        // Regenerate an interrupted update from immutable inputs and RNG.
        if root.exists() {
            fs::remove_dir_all(root).map_err(io)?
        }
        staged(&self.control, parent, parent, root)?;
        let t = Instant::now();
        let result = Command::new(&self.learner)
            .args([&self.control, parent, &self.initial_reader, root, batch])
            .status()
            .map_err(io)?;
        if !result.success() {
            return Err(format!("learner stopped at round {round}: {result}"));
        }
        let mut log: Value = read(root.join("learn.json"))?;
        log["elapsed_seconds"] = json!(t.elapsed().as_secs_f64());
        fs::remove_file(root.join("learn.json")).map_err(io)?;
        Ok(log)
    }
    fn cycle(&self, r: usize, c: &Catalog, cfg: &Settings) -> Result<()> {
        let folder = self.round(r);
        mkdir(&folder)?;
        safe_space()?;
        let target = if self.pilot { 40 } else { 800 };
        let temp = self.scratch().join(format!("round-{r}"));
        mkdir(&temp)?;
        let training = starts(c, r, target + target / 2, if self.pilot { 1 } else { 0 });
        let path = folder.join("schedule.json");
        save(&path, &json!(training))?;
        let active = self.slot(r - 1, "live");
        let parent = self.slot(r - 1, "candidate");
        let a = load(&active)?;
        println!(
            "round {r} collecting {target} completed games using {} workers",
            self.workers
        );
        let tapes = temp.join("games");
        let collected = None;
        #[cfg(feature = "fleet")]
        let collected = if !self.pilot && crate::fleet::enabled() {
            Some(crate::fleet::train(
                &active,
                &self.control.join("family-decks.json"),
                cfg,
                &training,
                target,
                &folder,
                &tapes,
            )?)
        } else {
            collected
        };
        let (rows, collection) = match collected {
            Some(rows) => rows,
            None => collect(&a, c, cfg, &training, target, &tapes, self.workers, true)?,
        };
        drop(a);
        if rows.len() != target {
            return Err("incomplete training round".into());
        }
        if self.pilot && r == 1 {
            // Exercise resume with one missing job and retained successful games.
            let i = rows[0]["index"].as_u64().unwrap();
            fs::remove_file(tapes.join(format!("{i}.json"))).map_err(io)?;
            let (repeat, _) = collect(
                &load(&active)?,
                c,
                cfg,
                &training,
                target,
                &tapes,
                self.workers,
                true,
            )?;
            if rows
                .iter()
                .zip(&repeat)
                .any(|(a, b)| a["transcript"] != b["transcript"] || a["probe"] != b["probe"])
            {
                return Err("inconsistent partial collection".into());
            }
        }
        let batch = temp.join("batch.json");
        save(&batch, &json!({"games":rows,"round":r}))?;
        println!("round {r} collection {collection}");
        let candidate = temp.join("candidate");
        let learn = self.update(&candidate, &parent, &batch, r)?;
        if learn["ppo"]["games"] != target || learn["ppo"]["decisions"] != collection["decisions"] {
            return Err("learner data count mismatch".into());
        }
        if self.pilot && r == 1 {
            let repeat = temp.join("repeat");
            self.update(&repeat, &parent, &batch, r)?;
            if bundle(&repeat)? != bundle(&candidate)? {
                return Err("non-reproducible GPU update".into());
            }
            fs::remove_dir_all(repeat).map_err(io)?;
        }
        let leaf = crate::value::update(
            &parent.join("outcome-v1"),
            &active.join("outcome-v1"),
            &candidate.join("outcome-v1"),
            r as u64,
            &paths(&rows, "leaf"),
        )?;
        seal(&self.control, &candidate, r)?;
        let mut receipt = json!({"round":r,"training_games":target,"total":r*target,"collection":collection,"learn":learn,"value":leaf,"schedule":digest(&path)?,"reader_adopted":false,"value_adopted":false});
        let mut reader = &active;
        let mut values = &active;
        let test_belief = matches!(r, 5 | 50 | 100);
        if !self.pilot && (test_belief || matches!(r, 25 | 75)) {
            let base = temp.join("baseline");
            let arm = temp.join("variant");
            for p in [&base, &arm] {
                if p.exists() {
                    fs::remove_dir_all(p).map_err(io)?
                }
            }
            player(&self.control, &candidate, &active, &active, &base, r)?;
            let validated = if test_belief {
                player(&self.control, &candidate, &candidate, &active, &arm, r)?;
                receipt["reader_test"] = crate::belief_rl::compare(
                    &base.join("assets"),
                    &arm.join("assets"),
                    &paths(&rows, "belief"),
                    r as u64,
                )?;
                receipt["reader_test"]["admit"] == true
            } else {
                player(&self.control, &candidate, &active, &candidate, &arm, r)?;
                let rank = folder.join("ranking");
                independent(&rank)?;
                receipt["rank"] = crate::rank::rl_compare(
                    &base.join("assets"),
                    &self.control.join("family-decks.json"),
                    &base.join("outcome-v1"),
                    &arm.join("outcome-v1"),
                    &rank,
                    r as u64,
                    self.workers,
                )?;
                receipt["rank"]["admit"] == true
                    && leaf["validation"]["combined"]["brier"]
                        .as_f64()
                        .ok_or("value score")?
                        < leaf["current"]["combined"]["brier"]
                            .as_f64()
                            .ok_or("active score")?
            };
            let result = swap(
                c,
                &self.control.join("family-decks.json"),
                &base,
                &arm,
                cfg,
                r,
                &folder.join("swap"),
                self.workers,
            )?;
            if validated
                && result["score_and_95pct"][2]
                    .as_f64()
                    .ok_or("component interval")?
                    >= 0.5
            {
                if test_belief {
                    reader = &candidate;
                    receipt["reader_adopted"] = json!(true);
                } else {
                    values = &candidate;
                    receipt["value_adopted"] = json!(true);
                }
            }
            receipt["swap"] = result;
        }
        let live = temp.join("live");
        if live.exists() {
            fs::remove_dir_all(&live).map_err(io)?
        }
        player(&self.control, &candidate, reader, values, &live, r)?;
        safe_space()?;
        let checkpoint = self.slot(r, "live");
        receipt["live"] = persist(&live, &checkpoint)?;
        receipt["candidate"] = persist(&candidate, &self.slot(r, "candidate"))?;
        // Write the final player's active bundle before its panel so the
        // archived gameplay tapes can be reloaded by the offline v7 grader.
        if !self.pilot && matches!(r, 5 | 25 | 50 | 75 | 100 | 125) {
            receipt["control"] = self.arena(&checkpoint, r, false)?;
            if r == 125 {
                receipt["actor_only"] = self.arena(&checkpoint, r, true)?;
            }
        }
        save(&folder.join("receipt.json"), &receipt)?;
        println!(
            "round {r} accepted, {} training games, {} seat decisions",
            r * target,
            collection["decisions"]
        );
        fs::remove_dir_all(temp).map_err(io)?;
        crate::rl_report::chart(&self.root)?;
        Ok(())
    }

    fn run(&self, mode: &str) -> Result<()> {
        let cfg = learner_profile(&self.control)?;
        let cat = self.control.join("family-decks.json");
        let c = Catalog::read(&cat)?;
        let initial_reader = digest(&self.initial_reader)?;
        if initial_reader != "c51568f2de8876ed29d9c6232643df0e5c200229cde68984dbc21f9de74da44a"
            || digest(&cat)? != "e18ddcbc2ec63ff9f393b26ec3afdfee970ae8a2e1eee1b8a6a398edd3b828c4"
            || digest(&self.control.join("assets/weights.f32"))?
                != "5e794ea467552d3301e7facc0f13336fe5c3332a2b7156a7b97d4d4e942bc5bb"
        {
            return Err("wrong training parent or catalog".into());
        }
        let protocol = json!({"format":1,"experiment":"belief-search-rl-v7","schema":227,"seed":42,"workers":self.workers,"pilot":self.pilot,
            "control":self.control,"base_model":digest(&self.control.join("base-model.json"))?,"catalog":digest(&cat)?,
            "player":cfg.player,"real_seats":"both search","autotap":"policy","temperature":0.5,"selection":"sampled",
            "engine":digest(&std::env::current_exe().map_err(io)?)?,"learner":digest(&self.learner)?,
            "initial_reader":initial_reader,"reader_data":"self_play",
            "rounds":if self.pilot{2}else{125},"completed_per_round":if self.pilot{40}else{800},
            "monitor":[5,25,50,75,100],"reader_gates":[5,50,100],"evaluator_gates":[25,75],
            "actor_only":5000,"final":10000,"max_hours_per_round":Value::Null,
            "checkpoint_retention":"two rotating slots plus final","sources":include_str!("sources.sha256")});
        #[cfg(feature = "fleet")]
        let protocol = if !self.pilot && crate::fleet::enabled() {
            let mut p = protocol;
            p["rollout_transport"] = json!({"version":1,"source":"Verda Spot","index":"global","max_vcpus":512,"workers":"recorded per lease","learner":"Raytracer"});
            p
        } else {
            protocol
        };
        let spec = self.root.join("protocol.json");
        if spec.exists() {
            if mode == "start" || mode == "first" {
                return Err("run exists, use resume".into());
            }
            let saved: Value = read(&spec)?;
            if saved != protocol {
                return Err("run inputs changed, refusing to resume".into());
            }
        } else {
            if mode == "resume" {
                return Err("no run receipt".into());
            }
            let mut seen = HashSet::new();
            for (schedule_seed, n) in [
                (cfg.schedule_seed, cfg.deals),
                (seed(125, 5), 2500),
                (seed(125, 6), 1250),
            ] {
                for d in c.sample(schedule_seed, n).into_iter().step_by(4) {
                    if !seen.insert(d.seed) {
                        return Err("duplicate evaluation deal".into());
                    }
                }
            }
            for r in 1..=125 {
                for domain in [0, 1, 4, 5] {
                    if domain >= 4 && !matches!(r, 5 | 25 | 50 | 75 | 100) {
                        continue;
                    }
                    for d in c
                        .sample(seed(r, domain), if domain == 0 { 600 } else { 250 })
                        .into_iter()
                        .step_by(4)
                    {
                        if !seen.insert(d.seed) {
                            return Err("overlapping schedules".into());
                        }
                    }
                }
            }
            save(&spec, &protocol)?;
        }
        if mode == "bench" {
            return self.smoke(&c, &cfg.player);
        }
        let mut last = 0;
        while self.round(last + 1).join("receipt.json").exists() {
            last += 1;
        }
        if last > 0 {
            let record: Value = read(self.round(last).join("receipt.json"))?;
            for kind in ["candidate", "live"] {
                if record[kind] != bundle(&self.slot(last, kind))? {
                    return Err(format!("checkpoint hash mismatch: {kind}"));
                }
            }
        }
        let stop = if self.pilot {
            2
        } else if mode == "first" {
            1
        } else {
            125
        };
        for r in last + 1..=stop {
            if self.root.join("PAUSE").exists() {
                println!("paused before round {r}");
                return Ok(());
            }
            self.cycle(r, &c, &cfg.player)?;
        }
        crate::rl_report::chart(&self.root)?;
        if stop == 125 {
            if let Some(script) = std::env::var_os("RL_AUDIT") {
                let status = Command::new(script).arg(&self.root).status().map_err(io)?;
                if !status.success() {
                    return Err(format!("training complete, audit returned {status}"));
                }
            }
        }
        Ok(())
    }
}
pub fn command(cmd: &str, args: &[String]) -> Result<()> {
    if let ("rl-check", [control, out]) = (cmd, args) {
        return check(Path::new(control), Path::new(out));
    }
    let [control, initial_reader, learner, root, workers, mode] = args else {
        return Err(
            "rl CONTROL INITIAL_READER LEARNER WORK_DIR WORKERS bench|pilot|start|first|resume"
                .into(),
        );
    };
    if !matches!(
        mode.as_str(),
        "bench" | "pilot" | "start" | "first" | "resume"
    ) {
        return Err("bad RL mode".into());
    }
    let workers: usize = workers.parse().map_err(|_| "workers")?;
    if ![24, 48].contains(&workers) {
        return Err("expected 24 or 48 workers".into());
    }
    let root = Path::new(root);
    mkdir(root)?;
    let lock = File::create(root.join("run.lock")).map_err(io)?;
    lock.try_lock()
        .map_err(|_| "another learner holds this run")?;
    let run = Run {
        control: fs::canonicalize(control).map_err(io)?,
        learner: fs::canonicalize(learner).map_err(io)?,
        initial_reader: fs::canonicalize(initial_reader).map_err(io)?,
        root: root.canonicalize().map_err(io)?,
        workers,
        pilot: mode == "pilot" || mode == "bench",
    };
    mkdir(&run.scratch())?;
    run.run(mode)
}
