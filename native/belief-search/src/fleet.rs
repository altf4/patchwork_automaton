//! Distributed collection, isolated from both the search inputs and learning.
//! A trusted process freezes a finite ordered job. Workers receive only
//! inference files. The receiver never unpacks remote paths or executables.
use crate::{
    Result, Settings,
    assets::digest,
    fleet_wire::{self as wire, Frame},
    io,
    net::json as read,
    panel::{self, Opponent},
    pool::Lease,
    rl,
    schedule::{Catalog, Deal},
};
use serde_json::{Value, json};
use std::{
    collections::{BTreeMap, HashSet, VecDeque},
    env,
    fs::{self, File},
    io::{BufRead, Read, Write},
    path::{Path, PathBuf},
    thread,
    time::{Duration, Instant},
};

#[path = "fleet_review.rs"]
pub(crate) mod review;

fn err(e: impl std::fmt::Display) -> String {
    e.to_string()
}
fn string(v: &Value) -> Result<&str> {
    v.as_str().ok_or_else(|| "missing string".to_string())
}
fn number(v: &Value) -> Result<usize> {
    v.as_u64()
        .map(|n| n as usize)
        .ok_or_else(|| "missing integer".to_string())
}
fn mailbox() -> Result<PathBuf> {
    env::var_os("RL_FLEET")
        .map(PathBuf::from)
        .ok_or_else(|| "RL_FLEET not set".to_string())
}
pub fn enabled() -> bool {
    env::var_os("RL_FLEET").is_some()
}
fn key(job: &Value) -> String {
    wire::hex(&wire::sha(&serde_json::to_vec(job).unwrap()))
}
fn mkdir(p: &Path) -> Result<()> {
    fs::create_dir_all(p).map_err(io)
}
const LIB: &str = "libpatchwork_replay_converter.so";
const FILES: [&str; 10] = [
    "assets/bank.json",
    "assets/encoder.json",
    "assets/manifest.json",
    "assets/semantics.json",
    "assets/tables.json",
    "assets/weights.f32",
    "outcome-v1/protocol.json",
    "outcome-v1/board.json",
    "outcome-v1/sampled.json",
    "outcome-v1/visible.json",
];

pub(crate) fn effort(
    root: &Path,
    settings: Value,
    plan: &[Deal],
    out: &Path,
    timeout: u64,
) -> Result<Vec<Result<Vec<u8>>>> {
    Request {
        kind: "control",
        left: root,
        right: Some(root),
        catalog: &root.join("family-decks.json"),
        settings,
        plan,
        target: plan.len(),
        timeout,
        out,
        dest: mailbox()?.join("result-control"),
    }
    .results()
}

struct Request<'a> {
    kind: &'a str,
    left: &'a Path,
    right: Option<&'a Path>,
    catalog: &'a Path,
    settings: Value,
    plan: &'a [Deal],
    target: usize,
    timeout: u64,
    out: &'a Path,
    dest: PathBuf,
}
impl Request<'_> {
    fn begin(&self) -> Result<Value> {
        let t = Instant::now();
        let root = mailbox()?;
        mkdir(&root)?;
        mkdir(&self.dest)?;
        if self.target == 0 || self.target > self.plan.len() {
            return Err("bad request size".into());
        }
        let mut files = BTreeMap::new();
        let mut paths = BTreeMap::new();
        let mut add = |name: &str, p: &Path| -> Result<()> {
            let sha = digest(p)?;
            paths.insert(sha.clone(), p.canonicalize().map_err(io)?);
            files.insert(name.to_owned(), sha);
            Ok(())
        };
        let exe = env::current_exe().map_err(io)?;
        add("bin/belief-search", &exe)?;
        add(&format!("bin/{LIB}"), &exe.parent().unwrap().join(LIB))?;
        add("catalog.json", self.catalog)?;
        if review::kind(self.kind) {
            add("reference.jsonl", &self.out.join("reference.jsonl"))?;
        }
        for (tag, dir) in [("left", Some(self.left)), ("right", self.right)] {
            let Some(dir) = dir else { continue };
            if self.kind == "ranking" && tag == "right" {
                add("candidate.json", &dir.join("sampled.json"))?;
                continue;
            }
            for f in FILES {
                add(&format!("{tag}/{f}"), &dir.join(f))?;
            }
            let identity = dir.join("assets/leaf-identity.f32");
            if identity.exists() {
                add(&format!("{tag}/assets/leaf-identity.f32"), &identity)?
            }
            if tag == "right" && (self.kind == "control" || review::kind(self.kind)) {
                for f in ["control.json", "evaluation-protocol.json"] {
                    add(&format!("right/{f}"), &dir.join(f))?
                }
            }
        }
        let mut job = json!({"version":1,"kind":self.kind,"files":files,"settings":self.settings,"timeout":self.timeout,
            "target":self.target,"schedule":self.plan,"tag":self.out.file_name().ok_or("missing job label")?.to_string_lossy()});
        if matches!(self.kind, "train" | "probe" | "control" | "swap")
            && env::var_os("RL_FLEET_DYNAMIC").as_deref() == Some(std::ffi::OsStr::new("1"))
        {
            // Keep the scheduling choice in the job digest. Never reuse
            // results from a job with another CPU allocation policy.
            job["dynamic_scoring"] = json!(true);
        }
        let id = key(&job);
        let pending = root.join("pending.json");
        let completion = root.join(format!("{id}.done"));
        let active = File::create(root.join("request.lock")).map_err(io)?;
        active.try_lock().map_err(|_| "another request is active")?;
        let data =
            json!({"job":job,"id":id,"files":paths,"dest":self.dest.canonicalize().map_err(io)?});
        if pending.exists() && read::<Value>(&pending)? != data {
            return Err("outstanding job differs".into());
        }
        if !completion.exists() {
            rl::save(&pending, &data)?;
        }
        println!(
            "fleet {} waiting for {} results job {id}",
            self.kind, self.target
        );
        while !completion.exists() {
            if root.join("ABORT").exists() {
                return Err("fleet transfer stopped by operator".into());
            }
            thread::sleep(Duration::from_millis(100));
        }
        let mut receipt: Value = read(&completion)?;
        if receipt["id"] != id || receipt["finished"] != self.target {
            return Err("incomplete fleet transfer".into());
        }
        receipt["elapsed_seconds"] = json!(t.elapsed().as_secs_f64());
        receipt["files"] = json!(files);
        receipt["kind"] = json!(self.kind);
        if job["dynamic_scoring"] == true {
            receipt["dynamic_scoring"] = json!(true);
        }
        receipt["timeout"] = json!(self.timeout);
        if pending.exists() {
            fs::remove_file(&pending).map_err(io)?;
        }
        rl::save(&self.out.join("fleet.json"), &receipt)?;
        Ok(receipt)
    }
    fn results(&self) -> Result<Vec<Result<Vec<u8>>>> {
        self.begin()?;
        let mut results = vec![];
        for (i, d) in self.plan.iter().enumerate() {
            let row: Value = read(self.dest.join(format!("{i}.json")))?;
            if row["index"] != i || row["seed"] != d.seed {
                return Err("incorrect returned game".into());
            }
            if let Some(e) = row["error"].as_str() {
                results.push(Err(e.to_string()))
            } else {
                results.push(serde_json::to_vec(&row["result"]).map_err(err))
            }
        }
        fs::remove_dir_all(&self.dest).map_err(io)?;
        Ok(results)
    }
}
pub fn train(
    left: &Path,
    catalog: &Path,
    cfg: &Settings,
    plan: &[Deal],
    target: usize,
    out: &Path,
    tapes: &Path,
) -> Result<(Vec<Value>, Value)> {
    let t = Instant::now();
    let receipt = Request {
        kind: "train",
        left,
        right: None,
        catalog,
        settings: json!(cfg),
        plan,
        target,
        timeout: 480,
        out,
        dest: tapes.to_owned(),
    }
    .begin()?;
    let count = number(&receipt["starts"])?;
    if count < target || count > target + target / 10 || count > plan.len() {
        return Err("invalid training count".into());
    }
    let mut rows = vec![];
    for (i, d) in plan.iter().enumerate().take(count) {
        let row: Value = read(tapes.join(format!("{i}.json")))?;
        if row["index"] != i || row["seed"] != d.seed || row["decks"] != json!(d.deck_variants) {
            return Err("training id mismatch".into());
        }
        if row.get("error").is_none() && row["path"] != json!(tapes.join(i.to_string())) {
            return Err("unexpected tape path".into());
        }
        rl::validate_tapes(&row)?;
        rows.push(row);
    }
    let summary = rl::batch_summary(&rows, t.elapsed().as_secs_f64());
    if summary["finished"] != target
        || rows.last().unwrap().get("error").is_some()
        || summary["per_seat"]
            .as_array()
            .unwrap()
            .iter()
            .any(|n| n == 0)
    {
        return Err("invalid remote collection".into());
    }
    rl::save(&tapes.join("summary.json"), &summary)?;
    rows.retain(|r| r.get("error").is_none());
    Ok((rows, summary))
}
pub fn panel(
    kind: &str,
    left: &Path,
    right: Option<&Path>,
    catalog: &Path,
    cfg: &Settings,
    plan: &[Deal],
    out: &Path,
    timeout: u64,
) -> Result<Vec<Result<Vec<u8>>>> {
    Request {
        kind,
        left,
        right,
        catalog,
        settings: json!(cfg),
        plan,
        target: plan.len(),
        timeout,
        out,
        dest: mailbox()?.join(format!("result-{kind}")),
    }
    .results()
}
pub fn ranking(
    left: &Path,
    right: &Path,
    catalog: &Path,
    plan: &[Deal],
    out: &Path,
    seed: u64,
    timeout: u64,
) -> Result<Vec<Result<Vec<u8>>>> {
    Request {
        kind: "ranking",
        left,
        right: Some(right),
        catalog,
        settings: json!({"seed":seed}),
        plan,
        target: plan.len(),
        timeout,
        out,
        dest: mailbox()?.join("result-ranking"),
    }
    .results()
}

// Consume fixed-size little-endian global queue offsets. No reader thread
// may exist while the process pool forks.
fn source(limit: usize) -> Result<impl FnMut() -> Result<Lease>> {
    unsafe extern "C" {
        fn fcntl(fd: i32, cmd: i32, ...) -> i32;
    }
    let flags = unsafe { fcntl(0, 3) }; // Linux F_GETFL, F_SETFL, O_NONBLOCK
    if flags < 0 || unsafe { fcntl(0, 4, flags | 0o4000) } < 0 {
        return Err("nonblocking stdin".into());
    }
    let mut pending = VecDeque::new();
    let mut seen = HashSet::new();
    Ok(move || {
        while pending.len() < 4 {
            let mut buf = [0u8; 4096];
            match std::io::stdin().read(&mut buf) {
                Ok(0) => return Err("coordinator disconnected".into()),
                Ok(n) => pending.extend(&buf[..n]),
                Err(e) if e.kind() == std::io::ErrorKind::WouldBlock => return Ok(Lease::Pending),
                Err(e) if e.kind() == std::io::ErrorKind::Interrupted => continue,
                Err(e) => return Err(io(e)),
            }
        }
        let n = u32::from_le_bytes(std::array::from_fn(|_| pending.pop_front().unwrap()));
        if n == u32::MAX {
            return Ok(Lease::End);
        }
        let i = n as usize;
        if i >= limit || !seen.insert(i) {
            return Err("duplicate or out-of-range lease".into());
        }
        Ok(Lease::Game(i))
    })
}
fn critical(e: &str) -> bool {
    e.starts_with("tape:")
        || e.contains("training proposal")
        || e.contains("unrecorded")
        || e.starts_with("feature mismatch")
        || e.starts_with("worker_signal_9")
        || e.starts_with("worker_signal_4")
}
fn worker(id: &str, n: usize) -> Result<()> {
    let job: Value = read("job.json")?;
    if key(&job) != id
        || job["version"] != 1
        || n > thread::available_parallelism().map_err(io)?.get()
        || n == 0
        || n > 360
    {
        return Err("worker admission".into());
    }
    for (name, hash) in job["files"].as_object().ok_or("no files")? {
        if hash != &json!(digest(Path::new(name))?) {
            return Err(format!("worker hash mismatch {name}"));
        }
    }
    if job["files"]["bin/belief-search"] != digest(&env::current_exe().map_err(io)?)? {
        return Err("worker binary mismatch".into());
    }
    let kind = string(&job["kind"])?;
    let training = matches!(kind, "train" | "probe");
    let plan: Vec<Deal> = serde_json::from_value(job["schedule"].clone()).map_err(err)?;
    let effort = crate::effort::decode(&job, &plan)?;
    let settings: Settings = if let Some(x) = &effort {
        x.base.clone()
    } else if kind == "ranking" {
        Settings::default()
    } else {
        serde_json::from_value(job["settings"].clone()).map_err(err)?
    };
    settings.validate()?;
    if settings.search.scoring_threads != 1 || settings.search.time_ms != 0 {
        return Err("fleet requires a one-thread base and no decision deadline".into());
    }
    let dynamic = match job.get("dynamic_scoring") {
        None => false,
        Some(Value::Bool(true)) if matches!(kind, "train" | "probe" | "control" | "swap") => true,
        _ => return Err("unsupported dynamic scoring request".into()),
    };
    let sets = Catalog::read(Path::new("catalog.json"))?;
    let a = rl::load(Path::new("left"))?;
    let right = Path::new("right");
    let opponent = match kind {
        "control" | "tapes" | "interventions" => {
            Some(Opponent::Control(Box::new(crate::Control::load(right)?)))
        }
        "swap" => Some(Opponent::Child(
            rl::load(right)?,
            Box::new(settings.clone()),
        )),
        "actor-only" => {
            let assets = right.join("assets");
            crate::assets::manifest(&assets)?;
            Some(Opponent::Sampled(Box::new(crate::policy::Policy::load(
                &assets,
                &mut crate::net::Weights::read(&assets)?,
            )?)))
        }
        "train" | "probe" | "ranking" => None,
        _ => return Err("unknown rollout".into()),
    };
    let rank = if kind == "ranking" {
        Some(crate::value::ValueNet::load(Path::new("candidate.json"))?)
    } else {
        None
    };
    let timeout = number(&job["timeout"])? as u64;
    if !(1..=3600).contains(&timeout) {
        return Err("bad timeout".into());
    }
    let originals = if review::kind(kind) {
        Some(review::read_references(&plan)?)
    } else {
        None
    };
    let take = source(plan.len())?;
    let scratch = Path::new("records");
    fs::create_dir(scratch).map_err(io)?;
    crate::memory::trim();
    println!("READY {id} {n}");
    let mut stdout = std::io::stdout().lock();
    crate::pool::leased(
        n,
        timeout,
        Path::new("pool"),
        dynamic,
        take,
        |i| {
            let d = &plan[i];
            let row = if let Some(x) = &effort {
                x.play(&a, opponent.as_ref(), &sets, d)?
            } else if training {
                let mut row =
                    rl::game(&a, &sets, &settings, d, &scratch.join(i.to_string()), false)?;
                row.as_object_mut().unwrap().remove("path");
                row
            } else if let Some(rows) = &originals {
                review::play(kind, &a, opponent.as_ref(), &sets, d, &settings, &rows[i])?
            } else if let Some(v) = &rank {
                crate::rank::remote_point(
                    &a,
                    v,
                    d,
                    &sets,
                    job["settings"]["seed"].as_u64().ok_or("bad ranking seed")?,
                )?
            } else {
                json!(panel::game(&a, opponent.as_ref(), &sets, d, &settings)?)
            };
            serde_json::to_vec(&row).map_err(err)
        },
        |i, result| {
            let d = &plan[i];
            let mut tapes = vec![];
            let mut row = match result {
                Err(e) if critical(&e) => return Err(e),
                Err(e) => json!({"error":e}),
                Ok(bytes) => {
                    let mut r: Value = serde_json::from_slice(&bytes).map_err(err)?;
                    if training {
                        let mut total = 0;
                        for ext in ["ppo", "belief", "leaf"] {
                            let f = scratch.join(format!("{i}.{ext}"));
                            let data = fs::read(&f).map_err(io)?;
                            fs::remove_file(f).map_err(io)?;
                            r["sizes"][ext] = json!(data.len());
                            total += data.len();
                            tapes.push(data);
                        }
                        r["bytes"] = json!(total);
                        r
                    } else {
                        json!({"result":r})
                    }
                }
            };
            row["index"] = json!(i);
            row["seed"] = json!(d.seed);
            row["decks"] = json!(d.deck_variants);
            Frame::pack(&json!({"index":i,"job":id,"game":row}), &tapes)?.send(&mut stdout)
        },
    )
}

// The trainer owns the schedule, file allowlist and output names. The
// relay can request missing digests but never a path on the trainer.
fn link(seconds: u64) -> Result<()> {
    let root = mailbox()?;
    let guard = File::create(root.join("transfer.lock")).map_err(io)?;
    guard.try_lock().map_err(|_| "another transfer is active")?;
    let start = Instant::now();
    let path = root.join("pending.json");
    let msg: Value = loop {
        if path.exists() {
            let m: Value = read(&path)?;
            if !root.join(format!("{}.done", string(&m["id"])?)).exists() {
                break m;
            }
        }
        if start.elapsed() >= Duration::from_secs(seconds) {
            return Err("no pending trainer request".into());
        }
        thread::sleep(Duration::from_millis(200));
    };
    let job = &msg["job"];
    let id = string(&msg["id"])?;
    if key(job) != id {
        return Err("bad trainer request".into());
    }
    let dest = Path::new(string(&msg["dest"])?);
    let mut stdin = std::io::stdin().lock();
    let mut stdout = std::io::stdout().lock();
    writeln!(stdout, "{}", job).map_err(io)?;
    stdout.flush().map_err(io)?;
    let mut line = String::new();
    stdin.read_line(&mut line).map_err(io)?;
    let missing: Vec<String> = serde_json::from_str(&line).map_err(err)?;
    for sha in missing {
        let data = fs::read(string(&msg["files"][&sha])?).map_err(io)?;
        if wire::hex(&wire::sha(&data)) != sha {
            return Err("pinned file changed during transfer".into());
        }
        let bytes = wire::compress(&data, 2)?;
        for n in [data.len(), bytes.len()] {
            stdout.write_all(&(n as u32).to_le_bytes()).map_err(io)?
        }
        stdout.write_all(&bytes).map_err(io)?;
    }
    stdout.flush().map_err(io)?;
    let plan = job["schedule"].as_array().ok_or("missing schedule")?;
    let target = number(&job["target"])?;
    let kind = string(&job["kind"])?;
    let mut hashes = BTreeMap::new();
    let (mut natural, mut rejected) = (0, 0);
    let mut accepted_last = None;
    loop {
        let mut command = [0];
        stdin.read_exact(&mut command).map_err(io)?;
        if command == [b'D'] {
            break;
        }
        if command != [b'F'] {
            return Err("invalid transfer".into());
        }
        let frame = Frame::read(&mut stdin)?;
        let (i, mut row, tapes) = frame.unpack(id)?;
        let d = plan.get(i).ok_or("out-of-range game")?;
        if hashes.insert(i, wire::hex(&frame.hash)).is_some()
            || row["seed"] != d["seed"]
            || row["decks"] != d["deck_variants"]
        {
            return Err("duplicate or mismatched receipt".into());
        }
        if let Some(reason) = row["error"].as_str() {
            if reason.is_empty()
                || critical(reason)
                || !tapes.is_empty()
                || row.get("result").is_some()
            {
                return Err("fatal rollout error".into());
            }
            if kind == "train" {
                rejected += 1;
            } else {
                natural += 1;
            }
        } else {
            natural += 1;
            if matches!(kind, "train" | "probe") {
                if tapes.len() != 3
                    || row["block"] != d["block_id"]
                    || row["split"] != number(&d["block_id"])? % 10
                    || row["seats"].as_array().map(Vec::len) != Some(2)
                    || !row["transcript"].is_u64()
                    || !row["probe"].is_u64()
                    || row.get("result").is_some()
                {
                    return Err("invalid trace receipt".into());
                }
                let base = dest.join(i.to_string());
                row["path"] = json!(base);
                for (ext, bytes) in ["ppo", "belief", "leaf"].iter().zip(&tapes) {
                    fs::write(base.with_extension(ext), bytes).map_err(io)?;
                }
                rl::validate_tapes(&row)?;
                accepted_last = Some(accepted_last.map_or(i, |n: usize| n.max(i)));
            } else if review::kind(kind) {
                if row["result"]["index"] != d["index"] || !tapes.is_empty() {
                    return Err("wrong replay id".into());
                }
            } else if kind == "ranking" {
                if row["result"]["id"] != d["block_id"] {
                    return Err("ranking id mismatch".into());
                }
            } else {
                let g: panel::GameRow =
                    serde_json::from_value(row["result"].clone()).map_err(err)?;
                if g.index != number(&d["index"])?
                    || !matches!(g.outcome.as_str(), "win" | "loss" | "draw" | "unfinished")
                    || (g.outcome == "unfinished") != g.reason.is_some()
                    || g.reason.as_deref().is_some_and(critical)
                    || (g.outcome != "unfinished"
                        && kind != "actor-only"
                        && g.opponent_changes.is_none())
                {
                    return Err("invalid panel result".into());
                }
            }
        }
        if natural > target || rejected > target / 10 {
            return Err("rollout limits exceeded".into());
        }
        if review::kind(kind) {
            if kind == "tapes" && row["error"].is_string() {
                return Err(format!(
                    "verification failed at {}: {}",
                    d["index"], row["error"]
                ));
            }
            let file = dest.join(format!("{}.frame", number(&d["index"])?));
            let tmp = file.with_extension("tmp");
            frame.send(File::create(&tmp).map_err(io)?)?;
            fs::rename(tmp, file).map_err(io)?;
        } else {
            rl::save(&dest.join(format!("{i}.json")), &row)?;
        }
    }
    line.clear();
    stdin.read_line(&mut line).map_err(io)?;
    let ledger: Value = serde_json::from_str(&line).map_err(err)?;
    let count = hashes.len();
    if natural != target
        || hashes.keys().copied().ne(0..count)
        || ledger["id"] != id
        || (kind == "train" && accepted_last != count.checked_sub(1))
    {
        return Err("unsealed or incomplete collection".into());
    }
    let done = root.join(format!("{id}.done"));
    if read::<Value>(&path)? != msg || done.exists() {
        return Err("stale transfer".into());
    }
    rl::save(
        &done,
        &json!({"id":id,"starts":count,"finished":natural,"hashes":hashes,"leases":ledger}),
    )?;
    writeln!(stdout, "ACCEPT {id} {count}").map_err(io)?;
    stdout.flush().map_err(io)
}

// Replay historical examples only. Never pass these tapes to the learner.
fn probe(left: &Path, control: &Path, reference: &Path, out: &Path) -> Result<()> {
    mkdir(out)?;
    let catalog = control.join("family-decks.json");
    let c = Catalog::read(&catalog)?;
    let cfg: panel::Protocol = read(control.join("control.json"))?;
    let original: Vec<Value> = read(reference)?;
    let mut template = rl::starts(&c, 51, 1200, 0);
    let indices = [0, 1, 4, 8, 112, 285, 413, 524];
    let plan: Vec<_> = indices.iter().map(|i| template[*i].clone()).collect();
    template.clear();
    let dest = out.join("games");
    let receipt = Request {
        kind: "probe",
        left,
        right: None,
        catalog: &catalog,
        settings: json!(cfg.player),
        plan: &plan,
        target: plan.len(),
        timeout: 480,
        out,
        dest: dest.clone(),
    }
    .begin()?;
    let mut completed = 0;
    for (i, d) in plan.iter().enumerate() {
        let mut g: Value = read(dest.join(format!("{i}.json")))?;
        let mut before = original
            .iter()
            .find(|x| x["index"] == d.index)
            .ok_or("missing reference")?
            .clone();
        g["index"] = json!(d.index);
        if g.get("reward").is_some() {
            for ext in ["ppo", "belief", "leaf"] {
                let h = digest(&dest.join(format!("{i}.{ext}")))?;
                if before["hashes"][ext] != h {
                    return Err(format!("round 51 game {} changed {ext}", d.index));
                }
            }
            completed += 1;
        }
        for r in [&mut before, &mut g] {
            for key in ["path", "hashes", "peak_kib"] {
                r.as_object_mut().unwrap().remove(key);
            }
        }
        if before != g {
            return Err(format!(
                "round 51 game {} changed {:?}",
                d.index,
                g.as_object()
                    .unwrap()
                    .keys()
                    .filter(|k| g[*k] != before[*k])
                    .collect::<Vec<_>>()
            ));
        }
    }
    if completed != 7 {
        return Err("expected seven complete and one rejected probe".into());
    }
    rl::save(
        &out.join("verified.json"),
        &json!({"id":receipt["id"],"indices":indices,"exact_tapes":3*completed,"matches":plan.len()}),
    )?;
    println!(
        "verified all {} historical games, {} byte-identical tapes",
        plan.len(),
        3 * completed
    );
    Ok(())
}

pub fn command(cmd: &str, args: &[String]) -> Result<()> {
    match (cmd,args){
        ("fleet-tapes",[dir,catalog,models,original,out])=>review::tapes(Path::new(dir),Path::new(catalog),Path::new(models),Path::new(original),Path::new(out)),
        ("fleet-worker",[id,n])=>worker(id,n.parse().map_err(err)?),
        ("fleet-link",[seconds])=>link(seconds.parse().map_err(err)?),
        ("fleet-probe",[left,control,reference,out])=>probe(Path::new(left),Path::new(control),Path::new(reference),Path::new(out)),
        _=>Err("fleet-worker ID CPUS | fleet-link WAIT_SECONDS | fleet-probe LEFT CONTROL REFERENCE OUT".into())
    }
}
