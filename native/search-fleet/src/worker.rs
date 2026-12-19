//! One attached SSH session per lease, no inbound port or shared keys.
//! The relay holds stdin for flow control. Dropping it kills all forks.
use crate::{
    cancelled,
    transfer::ray,
    verda::{Plan, Rental},
    wire::Frame,
    wrap,
};
use anyhow::{Context, Result, bail, ensure};
use std::{
    fs::File,
    io::{BufRead, BufReader},
    net::Ipv4Addr,
    path::PathBuf,
    process::{Child, ChildStdin, Command, Stdio},
    sync::mpsc::Sender,
    thread,
    time::{Duration, Instant},
};
pub enum Event {
    Ready(usize, ChildStdin),
    Game(usize, Frame),
    Offline(usize, String),
}
struct Process(Child);
impl Drop for Process {
    fn drop(&mut self) {
        let _ = self.0.kill();
        let _ = self.0.wait();
    }
}
struct Host {
    ip: Ipv4Addr,
    known: PathBuf,
}
impl Host {
    fn ssh(&self, seconds: &str, new: bool) -> Command {
        let mut c = Command::new("timeout");
        c.args([
            "--kill-after=5s",
            seconds,
            "ssh",
            "-F",
            "/dev/null",
            "-o",
            "ForwardAgent=no",
            "-o",
            "ClearAllForwardings=yes",
            "-o",
            "IdentitiesOnly=yes",
            "-o",
            "BatchMode=yes",
            "-o",
            "ConnectionAttempts=1",
            "-o",
            "ConnectTimeout=5",
            "-o",
            "ServerAliveInterval=10",
            "-o",
            "ServerAliveCountMax=3",
            "-o",
            if new {
                "StrictHostKeyChecking=accept-new"
            } else {
                "StrictHostKeyChecking=yes"
            },
        ])
        .arg("-o")
        .arg(format!("UserKnownHostsFile={}", self.known.display()))
        .arg(format!("root@{}", self.ip));
        c
    }
    fn ready(&self, name: &str, n: usize) -> Result<()> {
        let start = Instant::now();
        while start.elapsed() < Duration::from_secs(105) && !cancelled() {
            let info = self
                .ssh("10", true)
                .arg("hostname -s; nproc; getconf GNU_LIBC_VERSION; uname -m; awk '/^MemTotal:|^MemAvailable:/{print $2}' /proc/meminfo")
                .output()?;
            if info.status.success() {
                let text = String::from_utf8(info.stdout)?;
                let lines: Vec<_> = text.lines().collect();
                ensure!(
                    lines.len() == 6
                        && lines[0] == name
                        && lines[1] == n.to_string()
                        && lines[2].starts_with("glibc ")
                        && lines[3] == "x86_64",
                    "unexpected host metadata: {:?}",
                    lines
                );
                let total = lines[4].parse::<usize>()?;
                let available = lines[5].parse::<usize>()?;
                ensure!(
                    available > n * (2 << 20) && total >= available,
                    "insufficient available memory for {n} CPU slots"
                );
                crate::save(
                    &self.known.with_extension("memory.json"),
                    &serde_json::json!({"cpus":n,"total_kib":total,"available_kib":available}),
                )?;
                return Ok(());
            }
            thread::sleep(Duration::from_secs(2))
        }
        bail!("SSH did not become ready")
    }
}

pub struct Setup {
    pub cpus: usize,
    pub index: usize,
    pub plan: Option<Plan>,
    pub local: Option<crate::ray::Local>,
    pub review: bool,
    pub lease_limit: u64,
    pub dir: PathBuf,
    pub id: String,
    pub package: PathBuf,
    pub hash: String,
    pub tx: Sender<Event>,
}
impl Setup {
    pub fn run(self) -> Result<()> {
        let mut lease = None;
        let result = self.play(&mut lease);
        let _ = self.tx.send(Event::Offline(
            self.index,
            result.err().map(|e| format!("{e:#}")).unwrap_or_default(),
        ));
        match lease {
            Some(mut l) => l.release(),
            None => Ok(()),
        }
    }
    fn play(&self, lease: &mut Option<Rental>) -> Result<()> {
        let n = self.cpus;
        let k = self.index;
        let dir = &self.dir;
        let name = format!("work-{}-{k}", &self.id[..16]);
        let host = if let Some(plan) = &self.plan {
            let l = lease.insert(Rental::new(dir, plan, k)?);
            let h = Host {
                ip: l.order(plan)?,
                known: dir.join(format!("host-{k}")),
            };
            h.ready(l.host(), n)?;
            Some(h)
        } else {
            None
        };
        ensure!(!cancelled(), "cancelled during startup");
        let mut ssh = if let Some(ray) = &self.local {
            ensure!(host.is_none() && n == ray.cpus, "ambiguous pool membership");
            let mode = if self.review { "offline" } else { "exchange" };
            ray.command(mode, &self.id, self.lease_limit)?
        } else {
            self.install(host.as_ref(), &name)?
        };
        self.stream(&mut ssh, lease)?;
        if self.local.is_none() && host.is_none() {
            // Disposable copies used only by the historical rehearsal.
            ensure!(
                name.starts_with("work-") && self.id.bytes().all(|b| b.is_ascii_hexdigit()),
                "bad job id"
            );
            ensure!(
                ray(&format!("cd check && rm -r -- {name}"))
                    .status()?
                    .success(),
                "temporary rehearsal cleanup"
            );
        }
        Ok(())
    }
    fn install(&self, host: Option<&Host>, name: &str) -> Result<Command> {
        let n = self.cpus;
        let file = File::open(&self.package)?;
        let upload = format!(
            "set -eu; umask 077; mkdir {name}; cd {name}; cat >player.tgz; echo '{}  player.tgz' | sha256sum --check --status; tar -xzf player.tgz; chmod 700 bin/belief-search; ulimit -c 0; ulimit -s 65536; LD_LIBRARY_PATH=\"$PWD/bin\" bin/belief-search verify-engine > fixtures.log",
            self.hash
        );
        let mut put = match host {
            Some(h) => {
                let mut c = h.ssh("145", false);
                c.arg(&upload);
                c
            }
            None => ray(&format!("cd check && {}", upload.replace('\'', "\""))),
        };
        let status = put
            .stdin(Stdio::from(file))
            .stdout(Stdio::null())
            .status()?;
        ensure!(
            status.success(),
            "inference package or engine fixture failure: {status}"
        );
        ensure!(!cancelled(), "cancelled before play");
        let command = format!(
            "set -eu; umask 077; cd {name}; ulimit -c 0; ulimit -s 65536; export LD_LIBRARY_PATH=\"$PWD/bin\" OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1; exec bin/belief-search fleet-worker {} {n}",
            self.id
        );
        Ok(match host {
            Some(h) => {
                let mut c = h.ssh(&self.lease_limit.to_string(), false);
                c.arg(&command);
                c
            }
            None => ray(&format!("cd check && {command}")),
        })
    }
    fn stream(&self, ssh: &mut Command, lease: &mut Option<Rental>) -> Result<()> {
        let k = self.index;
        let n = self.cpus;
        let log = self.dir.join(format!("worker-{k}.log"));
        let mut p = Process(
            ssh.stdin(Stdio::piped())
                .stdout(Stdio::piped())
                .stderr(Stdio::from(File::create(&log)?))
                .spawn()?,
        );
        let writer = p.0.stdin.take().unwrap();
        let mut reader = BufReader::new(p.0.stdout.take().unwrap());
        let mut greet = String::new();
        reader.read_line(&mut greet)?;
        ensure!(
            greet.trim() == format!("READY {} {}", self.id, n),
            "worker rejected package (see {})",
            log.display()
        );
        if let Some(l) = lease.as_mut() {
            l.started()?;
        }
        self.tx
            .send(Event::Ready(k, writer))
            .map_err(|_| anyhow::anyhow!("controller closed"))?;
        loop {
            if reader.fill_buf()?.is_empty() {
                break;
            }
            let f = wrap(Frame::read(&mut reader)).context("game stream interrupted")?;
            self.tx
                .send(Event::Game(k, f))
                .map_err(|_| anyhow::anyhow!("controller closed"))?;
        }
        let status = p.0.wait()?;
        ensure!(
            status.success(),
            "worker returned {status} (see {})",
            log.display()
        );
        Ok(())
    }
}
