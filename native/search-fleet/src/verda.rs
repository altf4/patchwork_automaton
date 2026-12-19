//! The paid boundary. Only Spot CPU instances named in the per-run journal
//! can be released. No credentials, user-data scripts or other disks travel.
use crate::{cancelled, now, save, stop};
use anyhow::{Context, Result, bail, ensure};
use serde_json::{Value, json};
use std::{
    fs,
    net::Ipv4Addr,
    path::{Path, PathBuf},
    process::Command,
    thread,
    time::{Duration, Instant},
};

const REGION: &str = "us-southwest-1";
const IMAGE: &str = "24.04.base";
fn sku(n: usize) -> String {
    format!("CPU-TURIN.{n}V.{}G", 4 * n)
}
fn string(v: &Value) -> Result<&str> {
    v.as_str().context("missing provider field")
}
fn rows(v: &Value) -> Result<&Vec<Value>> {
    v.as_array().context("expected Verda list")
}
fn id(s: &str) -> bool {
    !s.is_empty()
        && s.len() < 100
        && s.bytes()
            .all(|x| x.is_ascii_alphanumeric() || x == b'-' || x == b'_')
}
fn rate(v: &Value) -> Option<f64> {
    v.as_f64().or_else(|| v.as_str()?.parse().ok())
}
fn cli(args: &[&str]) -> Result<Value> {
    let exe = std::env::var_os("VERDA").unwrap_or_else(|| ".local/verda-cli/verda".into());
    let out = Command::new("timeout")
        .args([
            "--kill-after=5s",
            if args.contains(&"--wait") {
                "150"
            } else {
                "48"
            },
        ])
        .arg(exe)
        .arg("--agent")
        .args(args)
        .output()?;
    if !out.status.success() {
        // CLI responses can include unrelated account metadata. Log only
        // the provider error type and short, bounded messages.
        let text = if out.stderr.is_empty() {
            &out.stdout
        } else {
            &out.stderr
        };
        let body: Value = serde_json::from_slice(text).unwrap_or_default();
        let reason = body["error"]["message"]
            .as_str()
            .or(body["message"].as_str())
            .unwrap_or("CLI returned an error");
        bail!(
            "Verda {} {} ({}) {}",
            args[0],
            args.get(1).unwrap_or(&""),
            out.status,
            reason.chars().take(220).collect::<String>()
        )
    }
    if args.contains(&"delete") {
        return Ok(Value::Null);
    }
    serde_json::from_slice(&out.stdout).context("Verda response was not JSON")
}
fn read(args: &[&str]) -> Result<Value> {
    for i in 0..3 {
        match cli(args) {
            Ok(v) => return Ok(v),
            Err(e) if i == 2 => return Err(e),
            Err(_) => thread::sleep(Duration::from_secs(1 + i)),
        }
    }
    unreachable!()
}
pub fn status() -> Result<Value> {
    read(&["status"])
}
pub fn idle(s: &Value) -> bool {
    s["instances"]["total"] == 0
        && s["volumes"]["total"] == 0
        && rate(&s["financials"]["burn_rate_hourly"]) == Some(0.)
}
fn key() -> Result<String> {
    let pubkey = fs::read_to_string(
        Path::new(&std::env::var_os("HOME").context("HOME")?).join(".ssh/id_ed25519.pub"),
    )?;
    let blob = pubkey
        .split_whitespace()
        .nth(1)
        .context("missing public key")?;
    let list = read(&["ssh-key", "list"])?;
    let hits: Vec<_> = rows(&list)?
        .iter()
        .filter(|row| {
            row["key"]
                .as_str()
                .is_some_and(|s| s.split_whitespace().any(|word| word == blob))
        })
        .collect();
    ensure!(
        hits.len() == 1,
        "expected exactly one registered laptop public key"
    );
    let v = string(&hits[0]["id"])?;
    ensure!(id(v), "key id");
    Ok(v.into())
}
fn price(n: usize) -> Result<f64> {
    let typ = sku(n);
    let quote = read(&[
        "cost",
        "estimate",
        "--type",
        &typ,
        "--spot",
        "--os-volume",
        "50",
    ])?;
    let hourly = rate(&quote["total"]["hourly"]).context("missing price")?;
    ensure!(
        quote["instance_type"] == typ
            && quote["spot"] == true
            && hourly > 0.
            && hourly <= 0.0048 * n as f64 + 0.0138,
        "out-of-band price for {typ}: {hourly}"
    );
    let image = read(&["images", "--type", &typ])?;
    ensure!(
        rows(&image)?.iter().any(|v| v["image_type"] == IMAGE),
        "Ubuntu 24.04 unavailable"
    );
    Ok(hourly)
}

#[derive(Clone)]
pub struct Plan {
    pub cpus: usize,
    pub hourly: f64,
    key: String,
}
pub fn preflight(dir: &Path, shapes: &[usize], limit: u64) -> Result<Vec<Plan>> {
    ensure!(
        !shapes.is_empty() && shapes.len() <= 8 && shapes.iter().sum::<usize>() <= 512,
        "CPU budget exceeded"
    );
    let s = status()?;
    save(&dir.join("before.json"), &s)?;
    ensure!(
        idle(&s),
        "another workload is active, check quota before launch"
    );
    let balance = rate(&s["financials"]["balance"]).context("missing balance")?;
    ensure!(
        s["financials"]["currency"] == "usd",
        "unexpected billing unit"
    );
    let a = read(&["availability", "--spot", "--location", REGION])?;
    let stock = rows(&a)?
        .iter()
        .find(|x| x["location_code"] == REGION)
        .context("no US Southwest stock")?;
    let key = key()?;
    let mut quotes = std::collections::BTreeMap::new();
    for &n in shapes {
        ensure!(
            [4, 8, 16, 32, 64, 96, 120, 180, 360].contains(&n)
                && rows(&stock["instance_types"])?.iter().any(|v| *v == sku(n)),
            "{} not available on Spot",
            sku(n)
        );
        quotes.entry(n).or_insert(0.);
    }
    thread::scope(|s| -> Result<()> {
        let workers: Vec<_> = quotes
            .keys()
            .map(|&n| (n, s.spawn(move || price(n))))
            .collect();
        for (n, h) in workers {
            quotes.insert(n, h.join().unwrap()?);
        }
        Ok(())
    })?;
    let hourly: f64 = shapes.iter().map(|n| quotes[n]).sum();
    ensure!(
        hourly < 2.58 && balance > hourly * (limit as f64 / 3600.0) + 0.10,
        "insufficient balance margin or high rate: {hourly}/h, {balance} available"
    );
    save(
        &dir.join("quote.json"),
        &json!({"shapes":shapes,"per_shape":quotes,"hourly":hourly,"balance":balance,"region":REGION,"spot":true,"time":now()}),
    )?;
    eprintln!(
        "Verda {:?} @ {hourly:.4} USD/h including disks. Available {balance:.3}.",
        shapes
    );
    Ok(shapes
        .iter()
        .map(|n| Plan {
            cpus: *n,
            hourly: quotes[n],
            key: key.clone(),
        })
        .collect())
}
fn owns(vm: &Value, host: &str, vm_id: &str, disk: &str) -> bool {
    let extras = &vm["volume_ids"];
    id(vm_id)
        && id(disk)
        && vm["id"] == vm_id
        && vm["hostname"] == host
        && vm["is_spot"] == true
        && vm["os_volume_id"] == disk
        && (extras.is_null()
            || extras
                .as_array()
                .is_some_and(|xs| xs.iter().all(|d| d == disk)))
}
fn detached(v: &Value, name: &str, disk: &str) -> bool {
    id(disk)
        && v["id"] == disk
        && v["name"] == name
        && v["status"]
            .as_str()
            .is_some_and(|s| s.eq_ignore_ascii_case("detached"))
        && [
            "instance_id",
            "instance_ids",
            "instances",
            "attached_to",
            "attachments",
        ]
        .iter()
        .all(|&k| v[k].is_null() || v[k] == "" || v[k] == json!([]))
}
pub struct Rental {
    path: PathBuf,
    record: Value,
    open: bool,
}
impl Rental {
    pub fn host(&self) -> &str {
        self.record["host"].as_str().unwrap()
    }
    pub fn new(dir: &Path, p: &Plan, idx: usize) -> Result<Self> {
        let uuid = fs::read_to_string("/proc/sys/kernel/random/uuid")?;
        let host = format!("rl-{}-{}-{idx}", &uuid[..12], p.cpus);
        let path = dir.join(format!("lease-{idx}.json"));
        ensure!(!path.exists(), "lease journal already present");
        let record = json!({"host":host,"name":format!("{host}-os"),"type":sku(p.cpus),"cpus":p.cpus,"rate":p.hourly,"region":REGION,"planned":now()});
        save(&path, &record)?;
        Ok(Self {
            path,
            record,
            open: false,
        })
    }
    fn mark(&mut self, field: &str) -> Result<()> {
        self.record[field] = json!(now());
        save(&self.path, &self.record)
    }
    fn bind(&mut self, v: &Value) -> Result<()> {
        let vm = string(&v["id"])?;
        let disk = string(&v["os_volume_id"])?;
        ensure!(
            id(vm) && id(disk) && v["hostname"] == self.host() && v["is_spot"] == true,
            "unexpected create result"
        );
        self.record["vm"] = json!(vm);
        self.record["disk"] = json!(disk);
        self.mark("bound")
    }
    pub fn order(&mut self, p: &Plan) -> Result<Ipv4Addr> {
        ensure!(!cancelled(), "cancelled before order");
        self.open = true;
        self.mark("order")?;
        eprintln!("{} requesting {} Spot CPUs", self.host(), p.cpus);
        // Never retry a create. Reconcile the unique name on ambiguity.
        let v = cli(&[
            "vm",
            "create",
            "--kind",
            "cpu",
            "--instance-type",
            &sku(p.cpus),
            "--location",
            REGION,
            "--os",
            IMAGE,
            "--hostname",
            self.host(),
            "--contract",
            "spot",
            "--is-spot",
            "--os-volume-size",
            "50",
            "--os-volume-name",
            string(&self.record["name"])?,
            "--os-volume-on-spot-discontinue",
            "delete_permanently",
            "--ssh-key",
            &p.key,
            "--wait=false",
        ])?;
        self.bind(&v)?;
        let start = Instant::now();
        while start.elapsed() < Duration::from_secs(175) && !cancelled() {
            let vm = string(&self.record["vm"])?;
            let d = read(&["vm", "describe", vm])?;
            ensure!(
                owns(&d, self.host(), vm, string(&self.record["disk"])?),
                "unexpected attachments"
            );
            let typ = if d["instance_type"].is_string() {
                &d["instance_type"]
            } else {
                &d["instance_type"]["name"]
            };
            ensure!(
                *typ == self.record["type"],
                "unexpected instance type {:?}",
                typ
            );
            if let Some(v) = rate(&d["price_per_hour"]) {
                ensure!(v <= p.hourly + 0.0001, "unexpected rate {v}");
            }
            if d["status"]
                .as_str()
                .is_some_and(|s| s.eq_ignore_ascii_case("running"))
                && let Some(addr) = d["ip"].as_str()
            {
                let ip = addr.parse::<Ipv4Addr>()?;
                ensure!(
                    !ip.is_loopback()
                        && !ip.is_unspecified()
                        && !ip.is_private()
                        && !ip.is_link_local()
                        && !ip.is_multicast(),
                    "invalid worker IP"
                );
                self.mark("running")?;
                return Ok(ip);
            }
            thread::sleep(Duration::from_secs(2));
        }
        bail!("VM did not become ready")
    }
    pub fn started(&mut self) -> Result<()> {
        self.mark("gameplay")
    }
    fn attempt(&mut self, first: bool) -> Result<bool> {
        // On a normal completion we know the exact ID. Go straight to
        // a fresh identity/attachments check before deleting the VM.
        // Reconcile both lists after deletion or on an ambiguous order.
        let candidate = if first && self.record["vm"].is_string() {
            self.record["vm"].as_str().map(str::to_owned)
        } else {
            let vms = read(&["vm", "list"])?;
            let mut hits = rows(&vms)?.iter().filter(|x| {
                x["hostname"] == self.host()
                    || (!self.record["vm"].is_null() && x["id"] == self.record["vm"])
            });
            let hit = hits
                .next()
                .map(|v| string(&v["id"]))
                .transpose()?
                .map(str::to_owned);
            ensure!(hits.next().is_none(), "ambiguous hostname");
            hit
        };
        if let Some(vm) = candidate {
            ensure!(id(&vm), "bad instance id");
            let d = read(&["vm", "describe", &vm])?;
            if self.record["vm"].is_null() {
                self.bind(&d)?;
            }
            ensure!(
                owns(
                    &d,
                    self.host(),
                    string(&self.record["vm"])?,
                    string(&self.record["disk"])?
                ),
                "refusing deletion: identity or attachment changed"
            );
            self.mark("deletion_requested")?;
            cli(&[
                "vm",
                "delete",
                &vm,
                "--with-volumes",
                "--yes",
                "--wait",
                "--wait-timeout",
                "2m",
            ])?;
            self.mark("deleted")?;
            return Ok(false);
        }
        let vols = read(&["volume", "list"])?;
        let disks: Vec<_> = rows(&vols)?
            .iter()
            .filter(|v| {
                v["name"] == self.record["name"]
                    || (!self.record["disk"].is_null() && v["id"] == self.record["disk"])
            })
            .collect();
        ensure!(disks.len() <= 1, "ambiguous disk");
        if let Some(v) = disks.first() {
            let disk = string(&v["id"])?.to_owned();
            if self.record["disk"].is_null() {
                ensure!(
                    v["name"] == self.record["name"] && self.record["vm"].is_null(),
                    "wrong disk"
                );
                self.record["disk"] = json!(disk);
                self.mark("orphan_identified")?;
            }
            if !detached(
                v,
                string(&self.record["name"])?,
                string(&self.record["disk"])?,
            ) {
                return Ok(false);
            }
            cli(&["volume", "delete", &disk, "--yes"])?;
            return Ok(false);
        }
        // Wait for late admission when creation failed before returning IDs.
        if self.record["vm"].is_null() && now() - rate(&self.record["order"]).unwrap_or(0.) < 40. {
            return Ok(false);
        }
        Ok(true)
    }
    pub fn release(&mut self) -> Result<()> {
        if !self.open {
            return Ok(());
        }
        let _ = self.mark("finished");
        eprintln!("{} releasing compute and boot disk", self.host());
        for i in 0..10 {
            match self.attempt(i == 0) {
                Ok(true) => {
                    self.mark("verified")?;
                    self.open = false;
                    eprintln!("{} cleanup verified", self.host());
                    return Ok(());
                }
                Err(e) => eprintln!("{} cleanup check: {e}", self.host()),
                Ok(false) => {}
            }
            thread::sleep(Duration::from_secs((i + 1).min(6)));
        }
        stop();
        bail!("{} requires reconciliation", self.host())
    }
}
impl Drop for Rental {
    fn drop(&mut self) {
        if self.open {
            let _ = self.release();
        }
    }
}
pub fn reconcile(path: &Path) -> Result<()> {
    let record: Value = serde_json::from_slice(&fs::read(path)?)?;
    ensure!(
        string(&record["host"])?.starts_with("rl-")
            && record["name"] == format!("{}-os", string(&record["host"])?)
            && record["region"] == REGION,
        "not a rollout journal"
    );
    if record.get("order").is_none() || record.get("verified").is_some() {
        return Ok(());
    }
    Rental {
        path: path.to_owned(),
        record,
        open: true,
    }
    .release()
}
#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn exact_disposable_resources_only() {
        let mut vm =
            json!({"id":"v","hostname":"h","os_volume_id":"d","is_spot":true,"volume_ids":["d"]});
        assert!(owns(&vm, "h", "v", "d"));
        assert!(!owns(&vm, "h", "v", "other"));
        assert!(!owns(&vm, "other", "v", "d"));
        vm["volume_ids"] = json!(["d", "other"]);
        assert!(!owns(&vm, "h", "v", "d"));
        vm["volume_ids"] = Value::Null;
        vm["is_spot"] = json!(false);
        assert!(!owns(&vm, "h", "v", "d"));
        let mut d = json!({"id":"d","name":"h-os","status":"detached"});
        assert!(detached(&d, "h-os", "d"));
        d["instance_id"] = json!("x");
        assert!(!detached(&d, "h-os", "d"));
    }
}
