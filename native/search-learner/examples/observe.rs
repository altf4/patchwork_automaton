//! Optional companion for the pinned supervisor. Archive small per-game receipts
//! before training tapes expire. A failed swap check uses the supervisor's
//! PAUSE flag before the following (full Control) panel finishes.
use flate2::{Compression, write::GzEncoder};
use serde_json::Value;
use std::{
    env,
    fs::{self, File},
    io::{BufRead, BufReader, Write},
    path::Path,
    time::Duration,
};

type Result<T> = std::result::Result<T, Box<dyn std::error::Error>>;
fn read(p: &Path) -> Result<Value> {
    Ok(serde_json::from_slice(&fs::read(p)?)?)
}

fn archive(tapes: &Path, folder: &Path, summary: &Value) -> Result<()> {
    let count = summary["starts"].as_u64().ok_or("missing start count")?;
    let schedule = read(&folder.join("schedule.json"))?;
    let temp = folder.join("starts.partial");
    let mut writer = GzEncoder::new(File::create(&temp)?, Compression::fast());
    let mut complete = 0;
    for i in 0..count as usize {
        let mut g = read(&tapes.join(format!("{i}.json")))?;
        if g["index"] != i
            || g["seed"] != schedule[i]["seed"]
            || g["decks"] != schedule[i]["deck_variants"]
        {
            return Err("game receipt does not match schedule".into());
        }
        complete += usize::from(g["reward"].is_number());
        g.as_object_mut().ok_or("malformed receipt")?.remove("path");
        serde_json::to_writer(&mut writer, &g)?;
        writer.write_all(b"\n")?;
    }
    if summary["finished"] != complete {
        return Err("game count mismatch".into());
    }
    writer.finish()?.sync_all()?;
    fs::rename(temp, folder.join("starts.jsonl.gz"))?;
    println!(
        "{} archived {count} starts, {complete} completed",
        folder.display()
    );
    Ok(())
}

#[path = "../../belief-search/src/rl_health.rs"]
mod rl_health;
use rl_health::eligible;

fn check_swap(dir: &Path) -> Result<()> {
    let result = read(&dir.join("result.json"))?;
    // The pinned panel records the opponent's changes, but its full search
    // trace is private. A real override proves search ran on that seat.
    let mut other_changed = false;
    for line in BufReader::new(File::open(dir.join("games.jsonl"))?).lines() {
        let g: Value = serde_json::from_str(&line?)?;
        if g["outcome"] != "unfinished" && g["opponent_changes"].as_u64().unwrap_or(0) > 0 {
            other_changed = true;
            break;
        }
    }
    if !eligible(&result, other_changed) {
        return Err("invalid component panel: inspect completions and search activity".into());
    }
    println!("{} passed completion and search checks", dir.display());
    Ok(())
}

fn main() -> Result<()> {
    let paths: Vec<_> = env::args_os()
        .skip(1)
        .map(std::path::PathBuf::from)
        .collect();
    let [work, scratch] = paths.as_slice() else {
        return Err("observe WORK_DIR RL_SCRATCH".into());
    };
    let guard = File::create(work.join("observe.lock"))?;
    guard.try_lock()?;
    let spec = read(&work.join("protocol.json"))?;
    let target = spec["completed_per_round"]
        .as_u64()
        .ok_or("missing target")?;
    let lock = File::open(work.join("run.lock"))?;
    for r in 1..=spec["rounds"].as_u64().ok_or("missing rounds")? {
        let folder = work.join(format!("round-{r:03}"));
        let tapes = scratch.join(format!("round-{r}/games"));
        let summary = tapes.join("summary.json");
        let swap = folder.join("swap");
        let mut checked = false;
        loop {
            let done = folder.join("receipt.json").exists();
            if !done && !folder.join("starts.jsonl.gz").exists() && summary.exists() {
                let stats = read(&summary)?;
                if stats["finished"] == target {
                    archive(&tapes, &folder, &stats)?;
                }
            }
            if !checked && swap.join("result.json").exists() {
                if let Err(e) = check_swap(&swap) {
                    if let Ok(mut out) = File::create_new(work.join("PAUSE")) {
                        writeln!(out, "round {r}: {e}")?;
                    }
                    return Err(e);
                }
                checked = true;
            }
            if done {
                break;
            }
            if lock.try_lock().is_ok() {
                return Ok(());
            }
            std::thread::sleep(Duration::from_secs(3));
        }
    }
    Ok(())
}
