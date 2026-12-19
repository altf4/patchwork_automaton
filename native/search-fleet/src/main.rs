//! Foreground, bounded relay for one experiment. Run on the laptop.
//! The learner generates each request after verifying its previous update.
mod assets;
mod priority;
mod queue;
mod ray;
mod transfer;
mod trash;
mod verda;
#[allow(dead_code)] // The relay only receives and forwards existing frames.
#[path = "../../belief-search/src/fleet_wire.rs"]
mod wire;
mod worker;
use anyhow::{Context, Result, bail, ensure};
use serde_json::{Value, json};
use std::{
    env,
    fs::{self, File},
    io::Write,
    path::{Path, PathBuf},
    process::Command,
    sync::{
        atomic::{AtomicBool, Ordering},
        mpsc,
    },
    thread,
    time::{Duration, Instant, SystemTime, UNIX_EPOCH},
};
static CANCEL: AtomicBool = AtomicBool::new(false);
fn stop() {
    CANCEL.store(true, Ordering::Relaxed)
}
fn cancelled() -> bool {
    CANCEL.load(Ordering::Relaxed)
}
extern "C" fn interrupt(_: libc::c_int) {
    stop()
}
fn now() -> f64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap()
        .as_secs_f64()
}
fn save(path: &Path, value: &Value) -> Result<()> {
    let tmp = path.with_extension("tmp");
    let mut f = File::create(&tmp)?;
    serde_json::to_writer(&mut f, value)?;
    f.write_all(b"\n")?;
    f.sync_all()?;
    fs::rename(tmp, path)?;
    File::open(path.parent().unwrap())?.sync_all()?;
    Ok(())
}
fn wrap<T>(r: std::result::Result<T, String>) -> Result<T> {
    r.map_err(anyhow::Error::msg)
}
fn numeric(v: &Value) -> Result<usize> {
    Ok(v.as_u64().context("expected integer")? as usize)
}
fn check_space(base: &Path) -> Result<()> {
    let df = Command::new("df")
        .args(["-B1", "--output=avail"])
        .arg(base)
        .output()?;
    ensure!(
        df.status.success()
            && String::from_utf8(df.stdout)?
                .lines()
                .last()
                .context("df")?
                .trim()
                .parse::<u64>()?
                > 3 << 30,
        "less than 3 GiB free on relay"
    );
    Ok(())
}
fn zero(dir: &Path) -> Result<()> {
    for i in 0..9 {
        let s = verda::status()?;
        save(&dir.join("after.json"), &s)?;
        if verda::idle(&s) {
            eprintln!(
                "Verified zero active instances, zero volumes, zero burn. Balance {}.",
                s["financials"]["balance"]
            );
            return Ok(());
        }
        if i < 8 {
            thread::sleep(Duration::from_secs(3))
        }
    }
    bail!("Verda not idle after per-instance cleanup. Inspect the journals.")
}
// Restarting a nearly complete batch must not reserve an entire fleet.
// Keep the requested layout for fresh work and shrink only the last VM.
fn fit_recovery(layout: &[usize], mut remaining: usize) -> Vec<usize> {
    let mut result = vec![];
    for &n in layout {
        if remaining == 0 {
            break;
        }
        let chosen = if n <= remaining {
            n
        } else {
            [4, 8, 16, 32, 64, 96, 120, 180, 360]
                .into_iter()
                .find(|x| *x >= remaining)
                .unwrap_or(n)
                .min(n)
        };
        result.push(chosen);
        remaining = remaining.saturating_sub(chosen);
    }
    result
}

// Add on-premises slots only if the paid layout leaves enough work.
// Spot quotas, prices, host indices, and cleanup stay entirely separate.
fn mixed_layout(shapes: &[usize], pending: usize, requested: usize) -> Vec<usize> {
    let mut slots = shapes.to_vec();
    if requested > 0 && pending.saturating_sub(shapes.iter().sum()) >= requested {
        slots.push(requested);
    }
    slots
}

// The final audit permits 3600s for an individual replay. Stop ordering
// work long before the lease deadline if the queue empties.
fn lease_limit(target: usize, tag: &str) -> u64 {
    if tag == "tapes" {
        4500
    } else if target >= 2500 || tag == "interventions" {
        3600
    } else {
        1800
    }
}

fn batch(base: &Path, paid: bool, shapes: &[usize], expected: &str, seconds: u32) -> Result<()> {
    check_space(base)?;
    let ray = if paid {
        ray::Local::configured()?
    } else {
        None
    };
    let review = expected == "review";
    let mut trainer = transfer::Trainer::next(base, seconds, review)?;
    let tag = trainer.job["kind"]
        .as_str()
        .context("missing kind")?
        .to_owned();
    let target = numeric(&trainer.job["target"])?;
    ensure!(
        tag == expected
            || review && matches!(tag.as_str(), "tapes" | "interventions")
            || expected == "experiment"
                && matches!(
                    tag.as_str(),
                    "train" | "ranking" | "control" | "swap" | "actor-only"
                ),
        "unexpected pending job"
    );
    ensure!(
        !shapes.is_empty() && (review || shapes.iter().sum::<usize>() <= target),
        "requested more CPUs than work"
    );
    ensure!(
        paid || target <= 16 && shapes.iter().sum::<usize>() <= 8,
        "rehearsal is limited to small fixture tests"
    );
    let start = Instant::now();
    let dir = base.join(format!(
        "{}-{tag}-{}",
        (now() * 1000.) as u64,
        &trainer.id[..12]
    ));
    fs::create_dir(&dir)?;
    save(&dir.join("request.json"), &trainer.job)?;
    let id = trainer.id.clone();
    let (package, hash) = trainer.package(base, &dir)?;
    let mut batch = queue::Batch::prepare(&mut trainer, base, &dir)?;
    let shapes = if paid {
        fit_recovery(shapes, batch.remaining())
    } else {
        shapes.to_vec()
    };
    let slots = mixed_layout(
        &shapes,
        batch.remaining(),
        ray.as_ref().map_or(0, |r| r.cpus),
    );
    let local = ray.filter(|_| slots.len() > shapes.len());
    if let Some(r) = &local {
        save(
            &dir.join("raytracer.json"),
            &json!({
                "job":id,"id":shapes.len(),"cpus":r.cpus,"helper":r.hash,"review":review
            }),
        )?;
        eprintln!(
            "Adding Raytracer with {} CPU slots to {} Spot vCPUs",
            r.cpus,
            shapes.iter().sum::<usize>()
        );
    }
    batch.layout(&slots, local.as_ref().map(|_| shapes.len()));
    if batch.complete() {
        batch.commit()?;
    } else {
        let plans = if paid {
            verda::preflight(&dir, &shapes, lease_limit(target, &tag))?
        } else {
            vec![]
        };
        ensure!(!cancelled(), "cancelled before launch");
        let (tx, rx) = mpsc::channel();
        let mut workers = vec![];
        for (index, &cpus) in slots.iter().enumerate() {
            let w = worker::Setup {
                cpus,
                index,
                plan: plans.get(index).cloned(),
                local: local.clone().filter(|_| index == shapes.len()),
                review,
                lease_limit: lease_limit(target, &tag),
                dir: dir.clone(),
                id: id.clone(),
                package: package.clone(),
                hash: hash.clone(),
                tx: tx.clone(),
            };
            workers.push(thread::spawn(move || w.run()));
        }
        drop(tx);
        let result = batch.run(&rx).and_then(|()| batch.commit());
        batch.disconnect();
        drop(rx);
        if result.is_err() {
            stop();
        }
        let mut clean = true;
        for handle in workers {
            match handle.join() {
                Ok(Ok(())) => {}
                Ok(Err(e)) => {
                    clean = false;
                    eprintln!("lease: {e}")
                }
                Err(_) => {
                    clean = false;
                    eprintln!("worker thread panicked")
                }
            }
        }
        if paid {
            zero(&dir)?;
            trash::reclaim(&dir)?;
        }
        ensure!(clean, "verify cleanup journals");
        result?;
    }
    fs::remove_file(package)?;
    // Retain only reusable, content-addressed inputs. Remove superseded
    // snapshots after the trainer has acknowledged the new one.
    let files = trainer.job["files"].as_object().unwrap();
    for entry in fs::read_dir(base.join("cache"))? {
        let e = entry?;
        let name = e.file_name();
        let name = name.to_string_lossy();
        if name.len() == 64
            && name.bytes().all(|b| b.is_ascii_hexdigit())
            && !files.values().any(|v| v == name.as_ref())
        {
            fs::remove_file(e.path())?;
        }
    }
    let elapsed = start.elapsed().as_secs_f64();
    save(
        &dir.join("complete.json"),
        &json!({"id":id,"time":now(),"paid":paid,"seconds_after_download":elapsed,"shapes":shapes,"raytracer_cpus":local.map_or(0,|r|r.cpus),"package":hash}),
    )?;
    eprintln!("Finished {tag} in {elapsed:.1}s after download (including cleanup).");
    Ok(())
}
fn main() -> Result<()> {
    unsafe {
        libc::umask(0o077);
        for sig in [libc::SIGINT, libc::SIGTERM, libc::SIGHUP] {
            libc::signal(sig, interrupt as *const () as libc::sighandler_t);
        }
    }
    let args: Vec<_> = env::args().skip(1).collect();
    match args.as_slice() {
        [cmd, path] if cmd == "reclaim" => trash::reclaim(Path::new(path)),
        [cmd, path] if cmd == "cleanup" => verda::reconcile(Path::new(path)),
        [cmd, path, kind, layout, n] if matches!(cmd.as_str(), "spot" | "rehearse") => {
            let base = PathBuf::from(path);
            fs::create_dir_all(&base)?;
            let guard = File::create(base.join("coordinator.lock"))?;
            guard
                .try_lock()
                .map_err(|_| anyhow::anyhow!("another relay is active"))?;
            let shapes: Vec<usize> = layout
                .split(',')
                .map(|x| x.parse())
                .collect::<std::result::Result<_, _>>()?;
            let count: usize = n.parse()?;
            ensure!(
                (1..=80).contains(&count)
                    && shapes.len() <= 8
                    && shapes.iter().all(|n| (1..=360).contains(n)),
                "invalid job count or layout"
            );
            for j in 1..=count {
                ensure!(!cancelled(), "cancelled");
                if base.join("PAUSE").exists() {
                    eprintln!("Paused at a batch boundary with no leases.");
                    break;
                }
                eprintln!("Request {j} of {count}");
                batch(
                    &base,
                    cmd == "spot",
                    &shapes,
                    kind,
                    if j == 1 { 120 } else { 480 },
                )?;
            }
            Ok(())
        }
        _ => bail!(
            "search-fleet rehearse|spot DIR probe|train|swap|control|actor-only|ranking|experiment|review CPUS[,CPUS...] JOB_COUNT | cleanup LEASE.json | reclaim JOB_DIRECTORY"
        ),
    }
}
#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn mixed_slots_respect_retries_and_keep_all_paid_ids() {
        let mut m = vec![64; 8];
        assert_eq!(mixed_layout(&m, 800, 0), m);
        assert_eq!(mixed_layout(&m, 518, 16), m);
        let layout = mixed_layout(&m, 800, 16);
        m.push(16);
        assert_eq!(layout, m);
        assert_eq!(mixed_layout(&[4], 1, 16), [4]);
        assert!(mixed_layout(&[], 0, 16).is_empty());
    }
    #[test]
    fn recovering_uses_only_remaining_work() {
        assert_eq!(fit_recovery(&[64; 8], 0), Vec::<usize>::new());
        assert_eq!(fit_recovery(&[64; 8], 1), [4]);
        assert_eq!(fit_recovery(&[64; 8], 96), [64, 32]);
        assert_eq!(fit_recovery(&[64; 8], 227), [64; 4]);
        assert_eq!(fit_recovery(&[64; 8], 800), [64; 8]);
    }
}
