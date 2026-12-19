//! Read-only, offline audit of completed relay requests. Only aggregates
//! go to stdout. Authorization, VM identities and game records stay local.
use anyhow::{Context, Result, ensure};
use serde_json::Value;
use std::{env, fs, path::Path};

fn read(path: &Path) -> Result<Value> {
    serde_json::from_slice(&fs::read(path)?).with_context(|| format!("invalid {}", path.display()))
}
fn count(x: &Value) -> Result<usize> {
    Ok(x.as_u64().context("expected count")? as usize)
}
fn num(x: &Value) -> Result<f64> {
    x.as_f64()
        .filter(|t| t.is_finite())
        .context("expected finite number")
}
#[derive(Default)]
struct Meter {
    hosts: usize,
    cpus: usize,
    hours: f64,
    cost: f64,
    saved: f64,
}
impl Meter {
    fn add(&mut self, l: &Value, last: f64) -> Result<()> {
        ensure!(l["verified"].is_number(), "missing lease verification");
        if l["bound"].is_null() {
            ensure!(
                l["vm"].is_null() && l["disk"].is_null() && l["gameplay"].is_null(),
                "unconfirmed lease"
            );
            return Ok(());
        }
        let cores = count(&l["cpus"])?;
        let order = num(&l["order"])?;
        let ready = num(&l["bound"])?;
        let finished = num(&l["finished"])?;
        let verified = num(&l["verified"])?;
        // Use the zero-state check if the provider evicted a worker.
        let end = if l["deleted"].is_null() {
            verified
        } else {
            num(&l["deleted"])?
        };
        ensure!(
            order <= ready && ready <= finished && finished <= end && end <= verified,
            "invalid lease order"
        );
        self.hosts += 1;
        self.cpus += cores;
        let hours = (end - order) / 3600.;
        self.hours += hours * cores as f64;
        self.cost += hours * num(&l["rate"])?;
        // Conservative comparison with keeping that exact same machine
        // until final delivery. Already-paid shutdown time is not credited.
        self.saved += (last - end).max(0.) * cores as f64 / 3600.;
        Ok(())
    }
}
fn tail(folder: &Path, n: usize, resumed: usize, last: f64) -> Result<String> {
    let path = folder.join("arrivals.tsv");
    if !path.exists() || resumed != 0 || n < 100 {
        return Ok(String::new());
    }
    let mut times = vec![];
    let mut seen = vec![false; n];
    for ln in fs::read_to_string(path)?.lines() {
        let mut fields = ln.split('\t');
        let i = fields.next().context("index")?.parse::<usize>()?;
        ensure!(
            i < n && !std::mem::replace(&mut seen[i], true),
            "repeated game"
        );
        let t = fields.nth(1).context("arrival")?.parse::<f64>()?;
        ensure!(t.is_finite() && t <= last, "invalid arrival");
        times.push(t);
    }
    ensure!(
        times.len() == n && times.windows(2).all(|t| t[0] <= t[1]),
        "inconsistent timeline"
    );
    Ok(format!(
        "{:.2}",
        times[n - 1] - times[(99 * n).div_ceil(100) - 1]
    ))
}
/// These are per-pass thread counts, not estimates of CPU time.
/// A missing worker log is distinguishable from a measured zero.
fn scheduling(dir: &Path, job: &Value) -> Result<String> {
    let dynamic = job["dynamic_scoring"] == true;
    let plan = dir.join("priority.json");
    let trained = if plan.is_file() {
        let plan = read(&plan)?;
        let rounds = plan["history"].as_array().context("prediction sources")?;
        ensure!(
            rounds
                .iter()
                .all(|h| h["round"].as_u64() < plan["round"].as_u64()),
            "future timing source"
        );
        if plan["enabled"] == true {
            rounds.len()
        } else {
            0
        }
    } else {
        0
    };
    let mut lanes = [0usize; 6];
    let mut logs = 0;
    let mut min_mem = None;
    for i in 0..=8 {
        let mem = dir.join(format!("host-{i}.memory.json"));
        if mem.exists() {
            let m = read(&mem)?;
            let kib = count(&m["available_kib"])?;
            ensure!(kib <= count(&m["total_kib"])?, "bad memory report");
            min_mem = Some(min_mem.map_or(kib, |old: usize| old.min(kib)));
        }
        if !dynamic {
            continue;
        }
        let file = dir.join(format!("worker-{i}.log"));
        if !file.is_file() {
            continue;
        }
        let buf = fs::read(&file)?;
        let log = String::from_utf8_lossy(&buf);
        let mut found = log
            .lines()
            .filter_map(|line| line.strip_prefix("scoring_passes_by_lanes="));
        if let Some(line) = found.next() {
            ensure!(found.next().is_none(), "ambiguous scoring counters");
            logs += 1;
            let hist: [usize; 6] = serde_json::from_str(line)?;
            for (k, c) in hist.iter().enumerate() {
                lanes[k] += c;
            }
        }
    }
    let avail = min_mem
        .map(|k| format!("{:.2}", k as f64 / 1048576.))
        .unwrap_or_default();
    let counts = if logs > 0 {
        lanes.map(|n| n.to_string()).join(",")
    } else {
        ",,,,,".to_string()
    };
    Ok(format!(
        "{},{trained},{avail},{logs},{counts}",
        u8::from(dynamic)
    ))
}
// Paid capacity and disk accounting remain lease-only. Count local work
// from the same delivery ledger that the trainer acknowledged.
// Count successful training games separately from starts and from
// evaluations, where the denominator includes unresolved games.
fn local_training(
    rows: &str,
    k: usize,
    games: usize,
    first: Option<f64>,
) -> Result<(usize, usize)> {
    let mut seen = std::collections::BTreeSet::new();
    let mut finished = 0;
    let mut headstart = 0;
    for line in rows.lines() {
        let fields: Vec<_> = line.split('\t').collect();
        ensure!(fields.len() == 5, "missing completion status");
        if fields[1].parse::<usize>()? != k {
            continue;
        }
        ensure!(
            seen.insert(fields[0].parse::<usize>()?),
            "duplicate Raytracer index"
        );
        let at = fields[2].parse::<f64>()?;
        ensure!(
            at.is_finite() && matches!(fields[4], "0" | "1"),
            "invalid arrival"
        );
        finished += usize::from(fields[4] == "0");
        headstart += usize::from(first.is_some_and(|t| at < t));
    }
    ensure!(seen.len() == games, "Raytracer starts disagree");
    Ok((finished, headstart))
}
// A retry can run entirely on Spot even though Raytracer produced part
// of the restored prefix. Credit those games to the original attempt
// only if its journal and the retry account for every index exactly once.
fn restored_split(
    old: &str,
    new: &str,
    ledger: &Value,
    progress: &Value,
    slot: usize,
) -> Result<(usize, usize)> {
    let n = count(&ledger["starts"])?;
    let mut indices = std::collections::BTreeSet::new();
    let mut games = 0;
    let mut bytes = 0usize;
    let mut rejected = 0;
    ensure!(
        old.lines().count() == count(&ledger["resumed"])? && progress["remaining"] == 0,
        "missing restoration evidence"
    );
    for (original, rows) in [(true, old), (false, new)] {
        for row in rows.lines() {
            let fields: Vec<_> = row.split('\t').collect();
            ensure!(fields.len() == 5, "missing arrival fields");
            let i: usize = fields[0].parse()?;
            ensure!(i < n && indices.insert(i), "overlapping retry results");
            games += usize::from(original && fields[1].parse::<usize>()? == slot);
            bytes = bytes
                .checked_add(fields[3].parse()?)
                .context("byte count")?;
            ensure!(matches!(fields[4], "0" | "1"), "invalid retry status");
            rejected += usize::from(fields[4] == "1");
        }
    }
    ensure!(
        indices.len() == n
            && bytes == count(&ledger["bytes"])?
            && rejected == count(&progress["failed"])?,
        "retry totals disagree"
    );
    let (finished, _) = local_training(old, slot, games, None)?;
    Ok((games, finished))
}
fn raytracer(dir: &Path, train: bool, next: Option<&Path>) -> Result<String> {
    const NONE: &str = "0,0,,,,,,,";
    let p = dir.join("raytracer.json");
    if !p.exists() {
        return Ok(NONE.to_owned());
    }
    let plan = read(&p)?;
    if !dir.join("complete.json").exists() {
        let Some(retry) = next.filter(|d| train && d.join("complete.json").is_file()) else {
            return Ok(NONE.to_owned());
        };
        let ledger = read(&retry.join("delivery.json"))?;
        if ledger["id"] != plan["job"] || ledger["resumed"] == 0 {
            return Ok(NONE.to_owned());
        }
        let cpus = count(&plan["cpus"])?;
        let k = count(&plan["id"])?;
        ensure!(
            (1..=24).contains(&cpus)
                && !dir.join(format!("lease-{k}.json")).exists()
                && read(&dir.join("request.json"))? == read(&retry.join("request.json"))?,
            "inconsistent restored job"
        );
        let (games, finished) = restored_split(
            &fs::read_to_string(dir.join("arrivals.tsv"))?,
            &fs::read_to_string(retry.join("arrivals.tsv"))?,
            &ledger,
            &read(&retry.join("progress.json"))?,
            k,
        )?;
        // No acknowledged worker report for the first attempt. Leave
        // exit status, duration, peak memory and readiness fields empty.
        return Ok(format!("{cpus},{games},,,,,,{finished},"));
    }
    let ledger = read(&dir.join("delivery.json"))?;
    let k = count(&plan["id"])?;
    let pool = ledger["workers"].as_array().context("workers")?;
    let w = pool.get(k).context("missing local worker")?;
    let cpus = count(&plan["cpus"])?;
    ensure!(
        ledger["id"] == plan["job"]
            && w["host"] == "raytracer"
            && w["id"] == k
            && w["cpus"] == cpus
            && (1..=24).contains(&cpus)
            && k + 1 == pool.len()
            && !dir.join(format!("lease-{k}.json")).exists(),
        "mixed worker ledger"
    );
    let games = count(&w["games"])?;
    let first = pool[..k]
        .iter()
        .filter_map(|v| v["started"].as_f64())
        .min_by(f64::total_cmp);
    let counts = if train {
        let (finished, pre) = local_training(
            &fs::read_to_string(dir.join("arrivals.tsv"))?,
            k,
            games,
            first,
        )?;
        format!(
            "{finished},{}",
            if first.is_some() {
                pre.to_string()
            } else {
                String::new()
            }
        )
    } else {
        ",".to_owned()
    };
    if w["clean"] != true {
        return Ok(format!("{cpus},{games},0,,,,,{counts}"));
    }
    let start = num(&w["started"])?;
    let secs = num(&w["finished"])? - start;
    let lead = first
        .map(|t| format!("{:.2}", t - start))
        .unwrap_or_default();
    let other_end = pool[..k]
        .iter()
        .filter_map(|v| v["finished"].as_f64())
        .max_by(f64::total_cmp);
    let extra = other_end
        .map(|t| format!("{:.2}", (start + secs - t).max(0.)))
        .unwrap_or_default();
    let log = fs::read_to_string(dir.join(format!("worker-{k}.log")))?;
    let peak = log
        .lines()
        .find_map(|l| l.strip_prefix("raytracer_peak_bytes="))
        .context("missing Raytracer peak")?
        .parse::<u64>()?;
    ensure!(secs >= 0. && peak > 0, "invalid local timing");
    Ok(format!(
        "{cpus},{games},1,{lead},{secs:.2},{extra},{:.1},{counts}",
        peak as f64 / 1048576.
    ))
}
fn main() -> Result<()> {
    let base = env::args_os().nth(1).context("timing LIVE_DIR")?;
    let mut jobs = fs::read_dir(base)?
        .map(|x| x.map(|e| e.path()))
        .collect::<std::io::Result<Vec<_>>>()?;
    jobs.sort();
    jobs.retain(|dir| dir.join("request.json").is_file());
    println!(
        "job,round,kind,requested,delivered,restored,hosts,vcpus,transfer_mib,last_one_percent_s,vcpu_hours,early_release_vcpu_hours,estimate_usd,disks_checked,dynamic_scoring,prior_rounds,min_available_gib,lane_logs,passes_1,passes_2,passes_3,passes_4,passes_5,passes_6,ray_slots,ray_starts,ray_clean,ray_headstart_s,ray_play_s,ray_tail_s,ray_peak_mib,ray_training_finishes,ray_starts_before_spot"
    );
    let mut round = 0;
    let mut no = 0;
    for (index, dir) in jobs.iter().enumerate() {
        if !dir.join("after.json").exists() || !dir.join("disks.json").exists() {
            eprintln!("Pending cleanup or incomplete job in {}", dir.display());
            continue;
        }
        let job = read(&dir.join("request.json"))?;
        let tag = job["kind"].as_str().context("kind")?;
        ensure!(
            tag.bytes().all(|b| b.is_ascii_lowercase() || b == b'-'),
            "unsafe kind"
        );
        if tag == "train" {
            let r = job["tag"]
                .as_str()
                .and_then(|t| t.strip_prefix("round-"))
                .context("training round")?
                .parse::<usize>()?;
            ensure!(r >= round, "reversed order");
            round = r;
        }
        let after = read(&dir.join("after.json"))?;
        ensure!(
            after["instances"]["total"] == 0
                && after["volumes"]["total"] == 0
                && num(&after["financials"]["burn_rate_hourly"])? == 0.,
            "resources remaining"
        );
        let disk = read(&dir.join("disks.json"))?;
        let (n, resumed, mib, last) = if dir.join("complete.json").is_file() {
            let summary = read(&dir.join("complete.json"))?;
            let data = read(&dir.join("delivery.json"))?;
            let progress = read(&dir.join("progress.json"))?;
            ensure!(
                data["id"] == summary["id"]
                    && summary["paid"] == true
                    && progress["remaining"] == 0
                    && data["starts"] == progress["starts"],
                "inconsistent receipt"
            );
            let n = count(&data["starts"])?;
            let expected = count(&job["target"])?
                + if tag == "train" {
                    count(&progress["failed"])?
                } else {
                    0
                };
            ensure!(n == expected, "bad schedule coverage");
            (
                n,
                count(&data["resumed"])?,
                num(&data["bytes"])? / 1048576.,
                num(&data["latest_result"])?,
            )
        } else {
            eprintln!(
                "Including charges for an interrupted attempt in {}",
                dir.display()
            );
            (0, 0, 0., 0.)
        };
        let mut meter = Meter::default();
        for i in 0..8 {
            let lease = dir.join(format!("lease-{i}.json"));
            if lease.is_file() {
                meter.add(&read(&lease)?, last)?;
            }
        }
        ensure!(
            meter.cpus <= 512
                && meter.hosts == count(&disk["checked"])?
                && disk["verified"].is_number(),
            "capacity or disk receipt mismatch"
        );
        no += 1;
        println!(
            "{no},{round},{tag},{},{n},{resumed},{},{},{mib:.2},{},{:.4},{:.4},{:.6},{},{},{}",
            count(&job["target"])?,
            meter.hosts,
            meter.cpus,
            tail(dir, n, resumed, last)?,
            meter.hours,
            meter.saved,
            meter.cost,
            meter.hosts,
            scheduling(dir, &job)?,
            raytracer(
                dir,
                tag == "train",
                jobs.get(index + 1).map(|p| p.as_path())
            )?
        );
    }
    Ok(())
}
#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;
    #[test]
    fn one_rejection_and_one_finish_before_paid_start() {
        let rows =
            "0\t8\t1.1\t71234\t0\n3\t8\t1.5\t221\t1\n2\t2\t2.3\t34533\t0\n1\t8\t4.5\t53345\t0";
        assert_eq!(local_training(rows, 8, 3, Some(2.)).unwrap(), (2, 2));
        assert!(local_training(rows, 8, 4, None).is_err());
        assert!(local_training(&rows.replace("3\t8", "0\t8"), 8, 3, Some(2.)).is_err());
    }
    #[test]
    fn count_only_unique_restored_local_finishes() {
        let original = "2\t8\t1.2\t120\t1\n0\t8\t1.5\t100\t0\n3\t0\t1.6\t180\t0";
        let retry = "1\t0\t2.0\t200\t0";
        let ledger = json!({"starts":4,"resumed":3,"bytes":600});
        let progress = json!({"remaining":0,"failed":1});
        assert_eq!(
            restored_split(original, retry, &ledger, &progress, 8).unwrap(),
            (2, 1)
        );
        for invalid in [
            "",
            "0\t0\t2.0\t200\t0",
            "1\t0\t2.0\t201\t0",
            "1\t0\t2.0\t200\t1",
        ] {
            assert!(restored_split(original, invalid, &ledger, &progress, 8).is_err());
        }
    }
    #[test]
    fn independent_release_costs() {
        let mut m = Meter::default();
        let mut paid = json!({"cpus":64,"order":0.,"bound":1.,"finished":3300.,"deleted":3600.,"verified":3601.,"rate":0.32});
        m.add(&paid, 5400.).unwrap();
        m.add(&json!({"verified":42.}), 5400.).unwrap();
        assert_eq!(
            (m.hosts, m.cpus, m.hours, m.saved, m.cost),
            (1, 64, 64., 32., 0.32)
        );
        paid["deleted"] = json!(2.);
        assert!(m.add(&paid, 5400.).is_err());
    }
}
