//! Optional extra CPU pool on the trusted trainer. The user service has
//! dedicated memory limits and a private scratch directory removed on exit.
//! It receives the same indices, never a lease or cloud credentials.
use crate::transfer::ray;
use anyhow::{Context, Result, ensure};
use std::{env, process::Command};

fn digest(s: &str) -> bool {
    s.len() == 64 && s.bytes().all(|c| c.is_ascii_hexdigit())
}
#[derive(Clone)]
pub struct Local {
    pub cpus: usize,
    pub hash: String,
}
impl Local {
    pub fn configured() -> Result<Option<Self>> {
        let cpus = env::var("RL_FLEET_RAY_CPUS").map_or(Ok(0), |v| v.parse::<usize>())?;
        if cpus == 0 {
            return Ok(None);
        }
        let hash = env::var("RL_FLEET_RAY_HELPER").context("expected a pinned helper digest")?;
        ensure!(cpus <= 24 && digest(&hash), "invalid Raytracer settings");
        Ok(Some(Self { cpus, hash }))
    }
    pub fn command(&self, mode: &str, id: &str, limit: u64) -> Result<Command> {
        let n = self.cpus;
        let sha = &self.hash;
        ensure!(
            digest(id)
                && digest(sha)
                && (1..=24).contains(&n)
                && matches!(mode, "exchange" | "offline" | "fixture"),
            "invalid worker arguments"
        );
        Ok(ray(&format!(
            "set -eu; helper=\"$PWD/check/ray-{sha}\"; echo \"{sha}  $helper\" | sha256sum --check --status; \
             exec systemd-run --user --wait --pipe --quiet --collect --unit=search-{id} \
             -p RuntimeMaxSec={limit}s -p TimeoutStopSec=5s -p WorkingDirectory=\"$PWD\" \
             -p RuntimeDirectory=search-{id} -p RuntimeDirectoryMode=0700 -p UMask=0077 \
             -p MemoryHigh=5G -p MemoryMax=6G -p MemorySwapMax=0 -p OOMPolicy=kill \
             -p Nice=5 -p LimitCORE=0 -p LimitSTACK=64M -- \"$helper\" {mode} {id} {n}"
        )))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{wire, wrap};
    use serde_json::json;
    use std::{
        collections::BTreeMap,
        io::{BufRead, BufReader, Write},
        process::Stdio,
        time::Instant,
    };
    #[test]
    fn arguments_are_constrained() {
        let hash = "a".repeat(64);
        let p = Local {
            cpus: 16,
            hash: hash.clone(),
        };
        assert!(p.command("exchange", &hash, 1800).is_ok());
        assert!(p.command("offline", &hash, 4500).is_ok());
        assert!(p.command("exchange", "a;", 1).is_err());
        assert!(p.command("other", &hash, 1).is_err());
        assert!(
            Local {
                cpus: 25,
                hash: hash.clone()
            }
            .command("exchange", &hash, 1800)
            .is_err()
        );
    }

    /// A fixed real training prefix on the dedicated historical fixture.
    /// No active mailbox access, cloud calls, or trainer submission.
    #[test]
    #[ignore = "requires the frozen round 62 fixture on Raytracer"]
    fn historical_queue() -> Result<()> {
        const ID: &str = "eef38bd30247cc890307e2092de2193a23d8d2e49e98607142d3718493792f14";
        const EVIDENCE: &str = "660dce732b24d0cc0adafa3379a13d5d35acb1abbaa42aac122dc13445c8935e";
        let p = Local::configured()?.context("provide helper and CPU count")?;
        let began = Instant::now();
        let mut child = p
            .command("fixture", ID, 300)?
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .spawn()?;
        let mut reader = BufReader::new(child.stdout.take().unwrap());
        let mut line = String::new();
        reader.read_line(&mut line)?;
        ensure!(
            line.trim() == format!("READY {ID} {}", p.cpus),
            "worker did not accept fixture"
        );
        eprintln!("ready after {:.3}s", began.elapsed().as_secs_f64());
        let playing = Instant::now();
        let mut w = child.stdin.take().unwrap();
        let mut games = BTreeMap::new();
        let mut next = 0;
        let hash = |data: &[u8]| wire::hex(&wire::sha(data));
        let mut closed = false;
        while games.len() < 32 {
            while next < 32 && next < games.len() + p.cpus {
                w.write_all(&(next as u32).to_le_bytes())?;
                next += 1;
            }
            if next == 32 && !closed {
                w.write_all(&u32::MAX.to_le_bytes())?;
                closed = true;
            }
            let frame = wrap(wire::Frame::read(&mut reader))?;
            let (i, mut row, tapes) = wrap(frame.unpack(ID))?;
            ensure!(
                i < next && tapes.len() == 3,
                "unexpected index or game failure"
            );
            row.as_object_mut().unwrap().remove("peak_kib");
            row["sha256"] =
                json!({"ppo":hash(&tapes[0]),"belief":hash(&tapes[1]),"leaf":hash(&tapes[2])});
            ensure!(games.insert(i, row).is_none(), "duplicate index");
        }
        let secs = playing.elapsed().as_secs_f64();
        ensure!(
            reader.fill_buf()?.is_empty() && child.wait()?.success(),
            "unclean worker shutdown"
        );
        let proof = hash(&serde_json::to_vec(&games)?);
        ensure!(proof == EVIDENCE, "mismatched tapes or decisions: {proof}");
        eprintln!(
            "32 exact games, 96 tapes, evidence {proof}, {secs:.3}s play, {:.3}s total",
            began.elapsed().as_secs_f64()
        );
        Ok(())
    }
}
