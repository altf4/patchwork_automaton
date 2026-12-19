//! Validate the live observer records and unpack a single effort arm for v7.
//! No extra gameplay or search is run here.
#[allow(dead_code)]
#[path = "../../belief-search/src/fleet_wire.rs"]
mod wire;
use anyhow::{Context, Result, ensure};
use serde_json::{Value, json};
use std::{
    fs::{self, File},
    io::{BufRead, BufReader, BufWriter, Write},
    path::Path,
};

#[link(name = "libzstd.so.1", kind = "dylib", modifiers = "+verbatim")]
unsafe extern "C" {
    fn ZSTD_getFrameContentSize(data: *const u8, n: usize) -> u64;
}
fn sha(data: &[u8]) -> String {
    wire::hex(&wire::sha(data))
}
fn unpack(data: &[u8]) -> Result<Vec<u8>> {
    // The compressed buffer and length refer to the same live slice.
    let len = unsafe { ZSTD_getFrameContentSize(data.as_ptr(), data.len()) };
    ensure!(
        (1..=32 << 20).contains(&len),
        "invalid or missing frame length"
    );
    wire::decompress(data, len as usize).map_err(anyhow::Error::msg)
}
fn export(panel: &Path, staging: &Path) -> Result<()> {
    let protocol = fs::read(panel.join("protocol.json"))?;
    let schedule = fs::read(panel.join("schedule.json"))?;
    let header: Value = serde_json::from_slice(&protocol)?;
    let deals: Vec<Value> = serde_json::from_slice(&schedule)?;
    ensure!(
        header["schedule"] == sha(&schedule)
            && header["control"]["autotap"] == "atomic"
            && header["opponent_selection"] == "search"
            && header["selection"] == "search"
            && !deals.is_empty()
            && deals.len().is_multiple_of(4),
        "unmatched schedule or settings"
    );
    fs::create_dir(staging)?;
    fs::create_dir(staging.join("tapes"))?;
    let verified = staging.join("verified.jsonl");
    let mut w = BufWriter::new(File::create_new(&verified)?);
    let log = panel.join("games.jsonl");
    let mut count = 0;
    let mut missing = serde_json::Map::new();
    for (i, line) in BufReader::new(File::open(&log)?).lines().enumerate() {
        let g: Value = serde_json::from_str(&line?)?;
        let deal = deals.get(i).context("extra game")?;
        ensure!(
            g["index"] == i
                && deal["index"] == i
                && deal["learner_seat"] == i % 2
                && deal["block_id"] == i / 4,
            "wrong game index"
        );
        if g["outcome"] == "unfinished" {
            ensure!(
                g["reason"].is_string() && g["effort"]["tape"].is_null(),
                "unfinished record"
            );
            missing.insert(i.to_string(), g["reason"].clone());
            continue;
        }
        let bytes = fs::read(panel.join("tapes").join(format!("{i}.json.zst")))?;
        ensure!(sha(&bytes) == g["effort"]["tape"], "changed tape digest");
        let raw = unpack(&bytes)?;
        let tape: Value = serde_json::from_slice(&raw)?;
        ensure!(
            ["index", "seed", "starting_player", "learner_seat"]
                .iter()
                .all(|k| tape[k] == deal[k])
                && tape["block"] == i / 4
                && tape["changed"] == g["player"]["changed"]
                && tape["controller"] == g["actor"]
                && tape["status"] == g["outcome"]
                && tape["transcript"] == g["transcript"]
                && tape["future_draws"] == g["future_draws"],
            "wrong observer record at {i}"
        );
        fs::write(staging.join("tapes").join(format!("{i}.json")), raw)?;
        writeln!(
            w,
            "{}",
            json!({"index":i,"status":g["outcome"],"changed":g["player"]["changed"],
              "transcript":g["transcript"],"future_draws":g["future_draws"],"retry":null})
        )?;
        count += 1;
    }
    ensure!(count + missing.len() == deals.len(), "incomplete panel");
    w.flush()?;
    let meta = json!({"source":panel.file_name().context("arm name")?.to_string_lossy(),"first":0,"end":deals.len()/4,"scheduled":deals.len(),
            "verified":count,"incomplete":missing,"unavailable":{},"verified_rows":sha(&fs::read(verified)?),
            "binary":header["binary"],"protocol":sha(&protocol),"schedule":sha(&schedule),"games":sha(&fs::read(log)?),
            "capture":"atomic live controller events, independently graded offline"});
    fs::write(
        staging.join("result.json"),
        serde_json::to_vec_pretty(&meta)?,
    )?;
    println!(
        "{} verified observer inputs, {} unfinished",
        count,
        missing.len()
    );
    Ok(())
}
fn main() -> Result<()> {
    let args: Vec<_> = std::env::args_os().skip(1).collect();
    ensure!(args.len() == 2, "usage: effort_tapes PANEL NEW_STAGING_DIR");
    export(Path::new(&args[0]), Path::new(&args[1]))
}
#[test]
fn tape_rejects_unrecognized_data() {
    assert!(unpack(&[]).is_err());
    assert!(unpack(b"unfinished").is_err());
    let raw = b"sample record";
    let compressed = wire::compress(raw, 2).unwrap();
    assert_eq!(unpack(&compressed).unwrap(), raw);
    assert!(unpack(&compressed[..compressed.len() - 1]).is_err());
}
