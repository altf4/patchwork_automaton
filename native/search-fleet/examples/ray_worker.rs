//! Inference-only companion for the trusted Raytracer host. Start this in
//! a transient, memory-limited user unit. The sole input over the wire is
//! the normal fleet-worker stream of global schedule indices.
#[path = "../src/assets.rs"]
mod assets;
#[allow(dead_code)]
#[path = "../../belief-search/src/fleet_wire.rs"]
mod wire;

use anyhow::{Context, Result, bail, ensure};
use serde_json::Value;
use std::{
    env, fs,
    os::unix::fs::symlink,
    path::{Path, PathBuf},
    process::{Command, Stdio},
    thread,
};

const ROOT: &str = "/dev/shm/search-rl-100k-20261217/verda-v4";
const GIB: u64 = 1 << 30;

fn hash(bytes: &[u8]) -> String {
    wire::hex(&wire::sha(bytes))
}

fn capacity(n: usize, cores: usize, available_kib: u64, limit: u64, swap: u64) -> Result<()> {
    ensure!((1..=24).contains(&n) && n <= cores, "CPU admission");
    ensure!(available_kib >= 8 << 20, "less than 8 GiB available");
    ensure!(limit == 6 * GIB && swap == 0, "missing memory isolation");
    Ok(())
}

fn admit(n: usize) -> Result<PathBuf> {
    let text = fs::read_to_string("/proc/meminfo")?;
    let available = text
        .lines()
        .find_map(|l| l.strip_prefix("MemAvailable:"))
        .and_then(|l| l.split_whitespace().next())
        .context("MemAvailable")?
        .parse()?;
    let group = fs::read_to_string("/proc/self/cgroup")?;
    let name = group.trim().strip_prefix("0::/").context("cgroup v2")?;
    let cg = Path::new("/sys/fs/cgroup").join(name);
    let read = |name| -> Result<u64> { Ok(fs::read_to_string(cg.join(name))?.trim().parse()?) };
    let cores = thread::available_parallelism()?.get();
    capacity(
        n,
        cores,
        available,
        read("memory.max")?,
        read("memory.swap.max")?,
    )?;
    ensure!(read("memory.oom.group")? == 1, "missing group protection");
    eprintln!("raytracer_available_kib={available} slots={n} logical_cpus={cores}");
    Ok(cg)
}

fn main() -> Result<()> {
    let args: Vec<_> = env::args().skip(1).collect();
    let [mode, id, cpus] = args.as_slice() else {
        bail!("expected exchange|offline|fixture ID CPUS");
    };
    let cg = admit(cpus.parse()?)?;
    let dir = PathBuf::from(env::var_os("RUNTIME_DIRECTORY").context("missing private scratch")?);
    ensure!(
        dir.is_absolute()
            && dir.file_name().and_then(|v| v.to_str()) == Some(&format!("search-{id}"))
            && fs::read_dir(&dir)?.next().is_none(),
        "expected new empty runtime directory"
    );
    let root = env::current_dir()?;
    let (manifest, dist) = match mode.as_str() {
        "exchange" => (
            Path::new(ROOT).join("exchange/pending.json"),
            root.join("dist"),
        ),
        "offline" => (
            Path::new(ROOT).join("offline/pending.json"),
            root.join("offline/dist"),
        ),
        "fixture" => (
            root.join("check/ray-fixture/pending.json"),
            root.join("dist"),
        ),
        _ => bail!("invalid input source"),
    };
    let request: Value = serde_json::from_slice(&fs::read(manifest)?)?;
    let job = &request["job"];
    let bytes = serde_json::to_vec(job)?;
    ensure!(
        request["id"] == id.as_str() && hash(&bytes) == *id,
        "stale or incorrect job"
    );
    let review = matches!(job["kind"].as_str(), Some("tapes" | "interventions"));
    ensure!(review == (mode == "offline"), "wrong exchange");
    for (name, sha) in job["files"].as_object().context("files")? {
        ensure!(
            assets::safe_path(name) && (review || name != "reference.jsonl"),
            "invalid asset {name}"
        );
        let src = if let Some(file) = name.strip_prefix("bin/") {
            // Never execute a binary selected by a manifest path.
            dist.join(file)
        } else {
            PathBuf::from(
                request["files"][sha.as_str().context("digest")?]
                    .as_str()
                    .context("source")?,
            )
        };
        ensure!(
            src.is_absolute() && hash(&fs::read(&src)?) == *sha,
            "asset mismatch: {name}"
        );
        let dest = dir.join(name);
        fs::create_dir_all(dest.parent().unwrap())?;
        symlink(src, dest)?;
    }
    fs::write(dir.join("job.json"), bytes)?;
    let worker = || {
        let mut c = Command::new(dist.join("belief-search"));
        c.current_dir(&dir)
            .env("LD_LIBRARY_PATH", &dist)
            .env("OMP_NUM_THREADS", "1")
            .env("OPENBLAS_NUM_THREADS", "1");
        c
    };
    ensure!(
        worker()
            .arg("verify-engine")
            .stdin(Stdio::null())
            .stdout(Stdio::null())
            .status()?
            .success(),
        "engine fixture"
    );
    let status = worker().args(["fleet-worker", id, cpus]).status()?;
    eprintln!(
        "raytracer_peak_bytes={}",
        fs::read_to_string(cg.join("memory.peak"))?.trim()
    );
    ensure!(status.success(), "fleet-worker exited with {status}");
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn rejects_low_memory_unbounded_or_oversubscribed_workers() {
        let limit = 6 * GIB;
        assert!(capacity(16, 24, 8 << 20, limit, 0).is_ok());
        for (n, cores, available, max, swap) in [
            (0, 24, 8 << 20, limit, 0),
            (25, 32, 8 << 20, limit, 0),
            (16, 12, 8 << 20, limit, 0),
            (16, 24, (8 << 20) - 1, limit, 0),
            (16, 24, 8 << 20, limit + 1, 0),
            (16, 24, 8 << 20, limit, 1),
        ] {
            assert!(capacity(n, cores, available, max, swap).is_err());
        }
    }
}
