//! Fetch a content-addressed inference package from the trusted trainer.
//! Return only checked game frames. Cloud hosts never see the trainer.
use crate::{
    assets::safe_path,
    numeric, save,
    wire::{self, Frame},
    wrap,
};
use anyhow::{Context, Result, bail, ensure};
use serde_json::Value;
use std::{
    collections::BTreeSet,
    fs::{self, File},
    io::{BufRead, BufReader, Read, Write},
    path::{Path, PathBuf},
    process::{Child, ChildStdin, ChildStdout, Command, Stdio},
    thread,
    time::{Duration, Instant},
};

pub struct Trainer {
    child: Child,
    reader: BufReader<ChildStdout>,
    writer: Option<ChildStdin>,
    pub job: Value,
    pub id: String,
}
fn exact(raw: &[u8], sha: &str) -> bool {
    wire::hex(&wire::sha(raw)) == sha
}
fn verify_training_deal(plan: &[Value], i: usize) -> Result<()> {
    let d = &plan[i];
    let pair = &plan[i / 2 * 2];
    ensure!(
        d["block_id"] == i / 2
            && d["seed"] == pair["seed"]
            && d["learner_seat"] == 0
            && d["starting_player"] == ["P0", "P1"][i % 2]
            && d["deck_variants"] == pair["deck_variants"]
            && d["decks"] == pair["decks"],
        "unmatched training deal"
    );
    Ok(())
}
fn verify_replay_deal(plan: &[Value], i: usize) -> Result<()> {
    let d = &plan[i];
    let j = numeric(&d["index"])?;
    ensure!(
        j < 10000
            && (i == 0 || numeric(&plan[i - 1]["index"])? < j)
            && d["block_id"] == j / 4
            && d["learner_seat"] == j % 2,
        "invalid replay schedule"
    );
    Ok(())
}
fn sha_ok(sha: &str) -> bool {
    sha.len() == 64 && sha.bytes().all(|b| b.is_ascii_hexdigit())
}
fn u32_len(r: &mut impl Read) -> Result<usize> {
    let mut b = [0; 4];
    r.read_exact(&mut b)?;
    let n = u32::from_le_bytes(b) as usize;
    ensure!(
        (1..=128 << 20).contains(&n),
        "implausible input asset length"
    );
    Ok(n)
}
const ROOT: &str = "benchmarks/search-rl-100k-20261217/verda-v4";
pub fn ray(cmd: &str) -> Command {
    let mut c = Command::new("ssh");
    c.args([
        "-o",
        "BatchMode=yes",
        "-o",
        "ForwardAgent=no",
        "-o",
        "ServerAliveInterval=10",
        "-o",
        "ServerAliveCountMax=3",
        "-o",
        "ConnectTimeout=10",
        "raytracer",
    ])
    .arg(format!("bash -lc 'cd \"$HOME/{ROOT}\" && {cmd}'"));
    c
}
impl Trainer {
    pub fn next(base: &Path, wait: u32, review: bool) -> Result<Self> {
        let path = if review {
            "offline/scripts/search/verda/offline.sh"
        } else {
            "scripts/search/verda/raytracer.sh"
        };
        let mut child = ray(&format!("exec {path} link {wait}"))
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .spawn()?;
        let mut s = Self {
            reader: BufReader::new(child.stdout.take().unwrap()),
            writer: child.stdin.take(),
            child,
            job: Value::Null,
            id: String::new(),
        };
        let mut line = String::new();
        s.reader.read_line(&mut line)?;
        ensure!(!line.is_empty(), "trainer has no open request");
        s.job = serde_json::from_str(&line).context("trainer request")?;
        let v = &s.job;
        s.id = wire::hex(&wire::sha(&serde_json::to_vec(v)?));
        let kind = v["kind"].as_str().context("kind")?;
        let target = numeric(&v["target"])?;
        let plan = v["schedule"].as_array().context("schedule")?;
        ensure!(
            v["version"] == 1
                && !plan.is_empty()
                && target > 0
                && target <= plan.len()
                && plan.len() <= 10000,
            "invalid job dimensions"
        );
        match kind {
            "probe" => ensure!(target == 8, "probe size"),
            "train" => ensure!(target == 800 && plan.len() == 1200, "training protocol"),
            "ranking" => ensure!(target == 1024, "ranking protocol"),
            "tapes" | "interventions" => ensure!(
                review && target == plan.len() && v["files"]["reference.jsonl"].is_string(),
                "unexpected replay job"
            ),
            "swap" | "control" | "actor-only" => {
                ensure!(target == plan.len() && target % 4 == 0, "partial panel")
            }
            _ => bail!("unsupported job kind"),
        }
        for (i, d) in plan.iter().enumerate() {
            if matches!(kind, "tapes" | "interventions") {
                verify_replay_deal(plan, i)?;
            } else if !matches!(kind, "probe" | "ranking") {
                ensure!(d["index"] == i, "non-global game index")
            }
            if kind == "train" {
                verify_training_deal(plan, i)?;
            }
            if matches!(kind, "swap" | "control" | "actor-only") {
                ensure!(
                    d["block_id"] == i / 4
                        && d["seed"] == plan[i / 4 * 4]["seed"]
                        && d["learner_seat"] == i % 2,
                    "unmatched four-game block"
                );
            }
        }
        eprintln!(
            "{} {} requested {} ({}).",
            v["tag"],
            kind,
            target,
            &s.id[..12]
        );
        let cache = base.join("cache");
        fs::create_dir_all(&cache)?;
        let mut need = BTreeSet::new();
        for (name, h) in v["files"].as_object().context("asset map")? {
            let sha = h.as_str().context("digest")?;
            ensure!(
                safe_path(name) && (review || name != "reference.jsonl") && sha_ok(sha),
                "unexpected asset {name}"
            );
            let p = cache.join(sha);
            if !p.exists() {
                need.insert(sha.to_owned());
            } else {
                ensure!(
                    p.is_file() && !p.is_symlink() && exact(&fs::read(&p)?, sha),
                    "cache content changed: {name}"
                )
            }
        }
        writeln!(
            s.writer.as_mut().unwrap(),
            "{}",
            serde_json::to_string(&need)?
        )?;
        let mut n = 0;
        for sha in need {
            let len = u32_len(&mut s.reader)?;
            let size = u32_len(&mut s.reader)?;
            let mut b = vec![0; size];
            s.reader.read_exact(&mut b)?;
            let raw = wrap(wire::decompress(&b, len))?;
            ensure!(exact(&raw, &sha), "asset transfer failed");
            let tmp = cache.join(format!("{sha}.part"));
            fs::write(&tmp, raw)?;
            fs::rename(tmp, cache.join(&sha))?;
            n += size;
        }
        eprintln!(
            "Downloaded {:.2} MiB of changed inputs.",
            n as f64 / 1048576.
        );
        Ok(s)
    }
    pub fn package(&self, base: &Path, dir: &Path) -> Result<(PathBuf, String)> {
        let stage = dir.join("bundle");
        fs::create_dir(&stage)?;
        let cache = base.join("cache");
        for (name, hash) in self.job["files"].as_object().unwrap() {
            let target = stage.join(name);
            fs::create_dir_all(target.parent().unwrap())?;
            fs::hard_link(cache.join(hash.as_str().unwrap()), target)?;
        }
        save(&stage.join("job.json"), &self.job)?;
        let path = dir.join("player.tar.gz");
        let status = Command::new("tar")
            .args([
                "--owner=0",
                "--group=0",
                "--numeric-owner",
                "--sort=name",
                "--mtime=@0",
                "-I",
                "gzip -1",
                "-cf",
            ])
            .arg(&path)
            .arg("-C")
            .arg(&stage)
            .arg(".")
            .status()?;
        ensure!(status.success(), "packaging failed");
        fs::remove_dir_all(stage)?;
        let bytes = fs::read(&path)?;
        let digest = wire::hex(&wire::sha(&bytes));
        eprintln!(
            "Prepared {:.1} MiB inference bundle.",
            bytes.len() as f64 / 1048576.
        );
        Ok((path, digest))
    }
    pub fn send(&mut self, frame: &Frame) -> Result<()> {
        let w = self.writer.as_mut().unwrap();
        w.write_all(b"F")?;
        wrap(frame.send(w))
    }
    pub fn finish(&mut self, ledger: &Value, n: usize) -> Result<()> {
        writeln!(self.writer.take().unwrap(), "D{ledger}")?;
        let mut line = String::new();
        self.reader.read_line(&mut line)?;
        ensure!(
            line.trim() == format!("ACCEPT {} {n}", self.id),
            "trainer rejected {} frames",
            n
        );
        ensure!(
            self.child.wait()?.success(),
            "link failed after acknowledgement"
        );
        Ok(())
    }
}
impl Drop for Trainer {
    fn drop(&mut self) {
        // On an incomplete batch the receiver is blocked on the next frame.
        // Let ssh deliver EOF and release transfer.lock before retrying. An
        // immediate SIGKILL can leave that reader alive on the trainer.
        self.writer.take();
        finish_link(&mut self.child, Duration::from_secs(4));
    }
}
fn finish_link(child: &mut Child, grace: Duration) {
    let start = Instant::now();
    loop {
        match child.try_wait() {
            Ok(Some(_)) => return,
            Ok(None) if start.elapsed() < grace => thread::sleep(Duration::from_millis(25)),
            _ => {
                let _ = child.kill();
                let _ = child.wait();
                return;
            }
        }
    }
}
pub fn read_frame(path: &Path) -> Result<Frame> {
    let mut f = File::open(path)?;
    let frame = wrap(Frame::read(&mut f))?;
    ensure!(
        f.metadata()?.len() == 40 + frame.data.len() as u64,
        "trailing cached data"
    );
    Ok(frame)
}
#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn incomplete_transfer_signals_eof_and_reaps_the_receiver() {
        let mut child = Command::new("sh")
            .args(["-c", "read -r line || exit 42"])
            .stdin(Stdio::piped())
            .spawn()
            .unwrap();
        drop(child.stdin.take());
        finish_link(&mut child, Duration::from_secs(2));
        assert_eq!(child.try_wait().unwrap().unwrap().code(), Some(42));
    }
    #[test]
    fn unresponsive_link_is_reaped_after_deadline() {
        let mut child = Command::new("sleep").arg("30").spawn().unwrap();
        finish_link(&mut child, Duration::ZERO);
        assert!(!child.try_wait().unwrap().unwrap().success());
    }
    #[test]
    fn matched_training_starters_only() {
        use serde_json::json;
        let p = json!({"seed":9,"block_id":0,"learner_seat":0,"starting_player":"P0","deck_variants":["a","b"],"decks":["a","b"]});
        let mut pair = vec![p.clone(), p];
        assert!(verify_training_deal(&pair, 1).is_err());
        pair[1]["starting_player"] = json!("P1");
        assert!(verify_training_deal(&pair, 0).is_ok() && verify_training_deal(&pair, 1).is_ok());
        pair[1]["seed"] = json!(10);
        assert!(verify_training_deal(&pair, 1).is_err());
    }
    #[test]
    fn replay_preserves_original_indices() {
        use serde_json::json;
        let mut plan = vec![
            json!({"index":1,"block_id":0,"learner_seat":1}),
            json!({"index":15,"block_id":3,"learner_seat":1}),
        ];
        assert!(verify_replay_deal(&plan, 0).is_ok() && verify_replay_deal(&plan, 1).is_ok());
        plan[1]["block_id"] = json!(0);
        assert!(verify_replay_deal(&plan, 1).is_err());
        plan[1] = plan[0].clone();
        assert!(verify_replay_deal(&plan, 1).is_err());
    }
    #[test]
    fn allowlist() {
        assert!(safe_path("left/assets/manifest.json"));
        for bad in [
            "../foo",
            "/root/a",
            "right/../weights.f32",
            "left/assets/optimizer.bin",
            "private",
            "bin/.ssh/id_ed25519",
        ] {
            assert!(!safe_path(bad))
        }
    }
}
