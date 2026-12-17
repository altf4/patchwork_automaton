//! Verify the frozen observation boundary before using the archived
//! summary function. Keep game-level counts for paired deal bootstrap.
use super::{Result, records};
use pyo3::{prelude::*, types::PyList};
use serde_json::{Value, json};
use std::{
    collections::{BTreeMap, BTreeSet},
    fs::{self, File},
    io::{BufWriter, Write},
    path::Path,
};

fn number(data: &Value) -> Result<usize> {
    Ok(usize::try_from(
        data.as_u64().ok_or("expected unsigned integer")?,
    )?)
}
pub(super) fn decode(row: &Value) -> Result<()> {
    let i = number(&row["index"])?;
    let hero = number(&row["learner_seat"])?;
    let changed = row["overrides"]
        .as_array()
        .ok_or("missing search decisions")?;
    let evidence = &row["blunders"];
    if i / 4 != number(&row["block"])?
        || i % 2 != hero
        || changed.len() != number(&row["changed"])?
        || evidence["native_combat"] != true
        || evidence["version"] != 7
        || !row["blunder_error"].is_null()
        || !matches!(row["status"].as_str(), Some("win" | "loss" | "draw"))
    {
        return Err(format!("invalid v7 evidence for game {i}").into());
    }
    let mut seen = BTreeSet::new();
    for e in evidence["events"].as_array().ok_or("no event list")? {
        let seq = number(&e["seq"])?;
        let seat = e["seat"].as_str().ok_or("no event seat")?;
        if !matches!(seat, "P0" | "P1")
            || !seen.insert((seat, seq))
            || e["kind"].as_str().is_none_or(str::is_empty)
            || seq >= number(&row["steps"])?
        {
            return Err("invalid event or duplicate attribution".into());
        }
    }
    for (idx, name) in ["P0", "P1"].into_iter().enumerate() {
        let c = &evidence["cast_coverage"][name];
        if number(&c["policy_casts"])? < number(&c["supported_casts"])?
            || number(&row["policy_actions"][idx])? > number(&row["steps"])?
        {
            return Err("invalid cast or action counters".into());
        }
    }
    Ok(())
}

fn read_shards(d: &Path) -> Result<BTreeMap<usize, Value>> {
    let mut scored = BTreeMap::new();
    for entry in fs::read_dir(d.join("score"))? {
        let path = entry?.path();
        if path.extension().and_then(|x| x.to_str()) != Some("jsonl") {
            continue;
        }
        for r in records(&path)? {
            decode(&r)?;
            if scored.insert(number(&r["index"])?, r).is_some() {
                return Err("duplicate observation".into());
            }
        }
    }
    let mut games = BTreeMap::new();
    for x in records(&d.join("verified.jsonl"))? {
        let id = number(&x["index"])?;
        let row = scored
            .remove(&id)
            .ok_or("verified game lacks an observation")?;
        for k in ["index", "future_draws", "status", "changed", "transcript"] {
            if row[k] != x[k] {
                return Err(format!("scoring changed {k} at game {id}").into());
            }
        }
        games.insert(id, row);
    }
    if !scored.is_empty() {
        return Err("unverified scores".into());
    }
    Ok(games)
}

pub(super) fn combine(out: &Path, dirs: &[String]) -> Result<()> {
    let mut rows = vec![];
    let mut inputs = vec![];
    let mut completed = 0;
    let mut identity = None;
    for name in dirs {
        let d = Path::new(name);
        let meta: Value = serde_json::from_slice(&fs::read(d.join("result.json"))?)?;
        let panel = json!({"source":meta["source"],"protocol":meta["protocol"],"games":meta["games"],"schedule":meta["schedule"]});
        if panel
            .as_object()
            .unwrap()
            .values()
            .any(|v| v.as_str().is_none_or(str::is_empty))
            || identity.replace(panel.clone()).is_some_and(|x| x != panel)
        {
            return Err("incompatible source panel".into());
        }
        let first = number(&meta["first"])?;
        let end = number(&meta["end"])?;
        if first * 4 != rows.len()
            || end <= first
            || number(&meta["scheduled"])? != 4 * (end - first)
            || meta["unavailable"] != json!({})
        {
            return Err("incomplete or noncontiguous tape batches".into());
        }
        let mut games = read_shards(d)?;
        let mut missing = meta["incomplete"]
            .as_object()
            .ok_or("missing outcome list")?
            .clone();
        if number(&meta["verified"])? != games.len() {
            return Err("receipt count mismatch".into());
        }
        completed += games.len();
        for i in 4 * first..4 * end {
            if let Some(r) = games.remove(&i) {
                rows.push(r);
            } else {
                let reason = missing
                    .remove(&i.to_string())
                    .ok_or("no recorded result for this index")?;
                rows.push(json!({"index":i,"learner_seat":i%2,"block":i/4,"reason":reason,"status":"unfinished"}))
            }
        }
        if !games.is_empty() || !missing.is_empty() {
            return Err("unmatched score or outcome".into());
        }
        inputs.push(meta);
    }
    let metrics = summary(&rows)?;
    if metrics["version"] != 7
        || number(&metrics["native_combat_games"])? != completed
        || number(&metrics["coverage"]["scored_games"])? != completed
        || completed == 0
        || metrics["coverage"]["unavailable_games"] != 0
        || metrics["learner"]["cast_coverage"]["games"] != completed
    {
        return Err("scorer excluded a verified game".into());
    }
    let mut role = json!({});
    for (key, other) in [("learner", false), ("opponent", true)] {
        let (mut actions, mut turns, mut changed, mut directly_flagged, mut events) =
            (0, 0, 0, 0, 0);
        let mut by_kind = BTreeMap::new();
        for row in &rows {
            if row["status"] == "unfinished" {
                continue;
            }
            let j = number(&row["learner_seat"])? ^ usize::from(other);
            actions += number(&row["policy_actions"][j])?;
            turns += number(&row["turns"])?;
            if !other {
                changed += number(&row["changed"])?;
            }
            for e in row["blunders"]["events"].as_array().unwrap() {
                if e["seat"] != ["P0", "P1"][j] {
                    continue;
                }
                events += 1usize;
                if !other && row["overrides"].as_array().unwrap().contains(&e["seq"]) {
                    directly_flagged += 1usize;
                    *by_kind.entry(e["kind"].as_str().unwrap()).or_insert(0usize) += 1;
                }
            }
        }
        if number(&metrics[key]["total"])? != events {
            return Err("event attribution disagreeing with v7".into());
        }
        role[key] = json!({"policy_actions":actions,"turn_sum":turns,"per_1000_policy_actions":1000.*events as f64/actions as f64,
            "changed":changed,"flags_at_changed_decisions":directly_flagged,"changed_by_kind":by_kind});
    }
    let report = json!({"metric_revision":"490810e1e5cd7c49913dd0cb2a61b4e22b57ef90","panel":identity,
        "metrics":metrics,"exposure":role});
    fs::create_dir(out)?;
    let mut log = BufWriter::new(File::create_new(out.join("evidence.jsonl"))?);
    for row in &rows {
        writeln!(log, "{row}")?
    }
    log.flush()?;
    fs::write(out.join("inputs.json"), serde_json::to_vec_pretty(&inputs)?)?;
    fs::write(out.join("result.json"), serde_json::to_vec_pretty(&report)?)?;
    println!("{report}");
    Ok(())
}

// Call the reference aggregator itself. It omits unfinished games, includes
// all complete games with zero events, and checks the metric version.
fn summary(rows: &[Value]) -> Result<Value> {
    Python::with_gil(|py| -> Result<Value> {
        let json = py.import("json")?;
        let input = PyList::empty(py);
        for part in rows.chunks(512) {
            let data = json.call_method1("loads", (serde_json::to_string(part)?,))?;
            input.call_method1("extend", (data,))?;
        }
        let r = py
            .import("patchwork_automaton.replay.blunder_metrics")?
            .call_method1("summarize_blunders", (input,))?;
        Ok(serde_json::from_str(
            &json.call_method1("dumps", (r,))?.extract::<String>()?,
        )?)
    })
}
