//! Local paired timing and exact replay check for the real fleet-worker.
//! No trainer, provider, scheduler or network access. Input is a trusted,
//! immutable training bundle with original.json and the named inference files.
//! For profiling, replay a pinned dynamic request.json once without
//! constructing a serial variant or altering the job identity.
#[allow(dead_code)]
#[path = "../../belief-search/src/fleet_wire.rs"]
mod wire;

use anyhow::{Context, Result, bail, ensure};
use serde_json::{Value, json};
use std::{
    collections::{BTreeMap, BTreeSet},
    env,
    fs::{self, File},
    io::{BufRead, BufReader, Write},
    os::unix::fs::symlink,
    path::{Component, Path},
    process::{Child, Command, Stdio},
    time::Instant,
};

fn sha(bytes: &[u8]) -> String {
    wire::hex(&wire::sha(bytes))
}
fn save(path: &Path, value: &Value) -> Result<()> {
    serde_json::to_writer_pretty(File::create_new(path)?, value)?;
    Ok(())
}
struct Run(Child);
impl Drop for Run {
    fn drop(&mut self) {
        let _ = self.0.kill();
        let _ = self.0.wait();
    }
}
struct Match<'a> {
    bundle: &'a Path,
    original: Value,
    cpus: usize,
    ids: Vec<usize>,
}
type Games = BTreeMap<usize, Value>;
impl Match<'_> {
    fn play(&self, dir: &Path, exe: &Path, dynamic: bool) -> Result<(Games, Value)> {
        fs::create_dir(dir)?;
        let exe = exe.canonicalize()?;
        let mut job = self.original.clone();
        let binary = sha(&fs::read(&exe)?);
        job["files"]["bin/belief-search"] = json!(binary);
        if dynamic {
            job["dynamic_scoring"] = json!(true);
        }
        for (name, h) in job["files"].as_object().context("file manifest")? {
            ensure!(
                Path::new(name)
                    .components()
                    .all(|c| matches!(c, Component::Normal(_))),
                "bad asset path"
            );
            let to = dir.join(name);
            let src = if name == "bin/belief-search" {
                exe.clone()
            } else {
                self.bundle.join(name)
            };
            ensure!(sha(&fs::read(&src)?) == *h, "asset hash mismatch {name}");
            fs::create_dir_all(to.parent().unwrap())?;
            symlink(src, to)?;
        }
        let digest = sha(&serde_json::to_vec(&job)?);
        save(&dir.join("job.json"), &job)?;
        let log = dir.join("worker.log");
        let wall = Instant::now();
        let mut worker = Run(Command::new(&exe)
            .args(["fleet-worker", &digest, &self.cpus.to_string()])
            .current_dir(dir)
            .env("LD_LIBRARY_PATH", self.bundle.join("bin"))
            .env("OMP_NUM_THREADS", "1")
            .env("OPENBLAS_NUM_THREADS", "1")
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .stderr(File::create_new(&log)?)
            .spawn()?);
        let mut r = BufReader::new(worker.0.stdout.take().unwrap());
        let mut greeting = String::new();
        r.read_line(&mut greeting)?;
        ensure!(
            greeting.trim() == format!("READY {digest} {}", self.cpus),
            "worker setup failed, see {}",
            log.display()
        );
        let start = Instant::now();
        let mut w = worker.0.stdin.take().unwrap();
        let mut pending: BTreeSet<_> = self.ids.iter().copied().collect();
        // Use the same fixed queue for every pass. Prefill a small pipe so
        // game completion order never affects the roster. No replacements.
        let mut queue = Vec::new();
        for &i in &self.ids {
            queue.extend_from_slice(&(i as u32).to_le_bytes());
        }
        queue.extend_from_slice(&u32::MAX.to_le_bytes());
        w.write_all(&queue)?;
        let mut games = Games::new();
        let mut arrivals = Vec::new();
        let mut finishes = 0;
        let mut decisions = 0;
        let mut taps = 0;
        let mut overrides = 0;
        let mut peak = 0;
        let mut times = Vec::new();
        while !pending.is_empty() {
            let f = wire::Frame::read(&mut r)
                .map_err(anyhow::Error::msg)
                .with_context(|| format!("see {}", log.display()))?;
            let elapsed = start.elapsed().as_secs_f64();
            let (i, mut row, tapes) = f.unpack(&digest).map_err(anyhow::Error::msg)?;
            ensure!(pending.remove(&i), "unexpected index {i}");
            let deal = &job["schedule"][i];
            ensure!(
                row["seed"] == deal["seed"] && row["decks"] == deal["deck_variants"],
                "wrong deal"
            );
            if row.get("error").is_some() {
                ensure!(
                    tapes.is_empty() && row["error"].is_string(),
                    "malformed rejection"
                );
            } else {
                ensure!(
                    tapes.len() == 3 && row["transcript"].is_u64() && row["probe"].is_u64(),
                    "incomplete game"
                );
                finishes += 1;
                decisions += row["decisions"].as_u64().context("missing decisions")?;
                taps += row["controller"]["taps"]
                    .as_u64()
                    .context("missing payments")?;
                for seat in row["seats"].as_array().context("missing seats")? {
                    overrides += seat["overrides"].as_u64().context("missing overrides")?;
                }
                peak = peak.max(row["peak_kib"].as_u64().context("missing peak")?);
                row.as_object_mut().unwrap().remove("peak_kib");
                row["sha256"] =
                    json!({"ppo":sha(&tapes[0]),"belief":sha(&tapes[1]),"leaf":sha(&tapes[2])});
            }
            games.insert(i, row);
            arrivals.push(json!([i, elapsed]));
            times.push(elapsed);
            if games.len().is_multiple_of(8) || pending.len() < 3 {
                eprintln!(
                    "{} {}/{} in {:.2}s, remaining {}",
                    dir.display(),
                    games.len(),
                    self.ids.len(),
                    elapsed,
                    pending.len()
                );
            }
        }
        ensure!(
            r.fill_buf()?.is_empty() && worker.0.wait()?.success(),
            "extra output or unsuccessful worker"
        );
        let total = wall.elapsed().as_secs_f64();
        let elapsed = *times.last().unwrap();
        let hist = fs::read_to_string(log)?.lines().find_map(|s| {
            s.strip_prefix("scoring_passes_by_lanes=")
                .and_then(|s| serde_json::from_str::<Vec<u64>>(s).ok())
        });
        if dynamic {
            ensure!(
                hist.as_ref().is_some_and(|h| h.len() == 6),
                "missing dynamic lane counters"
            );
        }
        let result = json!({"dynamic":dynamic,"binary":binary,"job":digest,"cpus":self.cpus,
            "seconds":elapsed,"incl_setup_seconds":total,"starts":games.len(),"finished":finishes,
            "decisions":decisions,"auto_payments":taps,"overrides":overrides,"max_child_kib":peak,
            "last_game_seconds":elapsed-times.get(times.len().wrapping_sub(2)).copied().unwrap_or(0.),
            "after_90pct_seconds":elapsed-times[(times.len()*9).div_ceil(10)-1],"passes_by_lanes":hist,
            "evidence":sha(&serde_json::to_vec(&games)?)});
        save(&dir.join("evidence.json"), &json!(games))?;
        save(&dir.join("arrivals.json"), &json!(arrivals))?;
        save(&dir.join("result.json"), &result)?;
        println!("{result}");
        Ok((games, result))
    }
}
fn main() -> Result<()> {
    let args = env::args().skip(1).collect::<Vec<_>>();
    let replay = args.first().is_some_and(|s| s == "replay");
    let (bundle, path, n, indices) = match args.as_slice() {
        [_, bundle, _, path, n, indices @ ..] if replay => (bundle, path, n, indices),
        [bundle, _, _, path, n, _, indices @ ..] if !replay => (bundle, path, n, indices),
        _ => bail!(
            "score_bench BUNDLE SERIAL_BIN DYNAMIC_BIN NEW_OUT CPUS AB|BA|ABBA INDEX ...\nscore_bench replay BUNDLE JOB_SHA256 NEW_OUT CPUS INDEX ..."
        ),
    };
    let dir = Path::new(path);
    let bundle = Path::new(bundle).canonicalize()?;
    let input = if replay {
        "request.json"
    } else {
        "original.json"
    };
    let original: Value = serde_json::from_slice(&fs::read(bundle.join(input))?)?;
    ensure!(
        original["kind"] == "train"
            && original["settings"]["search"]["time_ms"] == 0
            && original["settings"]["search"]["scoring_threads"] == 1,
        "expected fixed-budget training snapshot"
    );
    if replay {
        ensure!(
            original["dynamic_scoring"] == true
                && sha(&serde_json::to_vec(&original)?) == args[2]
                && sha(&fs::read(bundle.join("bin/belief-search"))?)
                    == original["files"]["bin/belief-search"],
            "unexpected job or executable"
        );
    } else {
        ensure!(
            original.get("dynamic_scoring").is_none()
                && matches!(args[5].as_str(), "AB" | "BA" | "ABBA" | "BAAB"),
            "expected serial snapshot and paired order"
        );
    }
    let cpus = n.parse::<usize>()?;
    ensure!(
        (1..=std::thread::available_parallelism()?.get()).contains(&cpus),
        "invalid CPU budget"
    );
    let ids = indices
        .iter()
        .map(|s| s.parse::<usize>())
        .collect::<Result<Vec<_>, _>>()?;
    ensure!(
        (1..=1000).contains(&ids.len())
            && ids.iter().copied().collect::<BTreeSet<_>>().len() == ids.len()
            && ids
                .iter()
                .all(|&i| original["schedule"].get(i).is_some_and(|d| d["index"] == i)),
        "invalid indices"
    );
    let m = Match {
        bundle: &bundle,
        cpus,
        original,
        ids,
    };
    fs::create_dir(dir)?;
    save(&dir.join("indices.json"), &json!(m.ids))?;
    if replay {
        let (_, metric) = m.play(&dir.join("replay"), &bundle.join("bin/belief-search"), true)?;
        ensure!(metric["job"] == args[2], "unexpected replay identity");
        return Ok(());
    }
    let (serial, dynamic, order) = (&args[1], &args[2], &args[5]);
    let mut passes = Vec::new();
    let mut reference: Option<Games> = None;
    for (k, c) in order.chars().enumerate() {
        let is_dynamic = c == 'B';
        let (data, metric) = m.play(
            &dir.join(format!("{k}-{c}")),
            Path::new(if is_dynamic { dynamic } else { serial }),
            is_dynamic,
        )?;
        if let Some(expected) = &reference {
            let mismatches: Vec<_> = m
                .ids
                .iter()
                .filter(|i| data[i] != expected[i])
                .copied()
                .collect();
            ensure!(
                mismatches.is_empty(),
                "game or tape mismatch: {mismatches:?}"
            );
        } else {
            reference = Some(data)
        }
        passes.push(metric);
    }
    let sum = |flag| {
        passes
            .iter()
            .filter(|p| p["dynamic"] == flag)
            .map(|p| p["seconds"].as_f64().unwrap())
            .sum::<f64>()
    };
    let result = json!({"speedup":sum(false)/sum(true),"all_match":true,"passes":passes,"round":m.original["tag"],"snapshot":m.original["files"]["left/assets/weights.f32"]});
    save(&dir.join("report.json"), &result)?;
    println!(
        "all game receipts and file digests match, speedup {:.3}x",
        result["speedup"].as_f64().unwrap()
    );
    Ok(())
}
