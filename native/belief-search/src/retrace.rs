//! Reproduce individual scheduled games from their initial registrations.
//! The original schedule and model digests are mandatory. Allow a different
//! binary to diagnose a regression, and report any trajectory differences.
//! Replays are diagnostics only, never substitutions in a finished panel.
use crate::{
    Result, analyze,
    assets::{digest, manifest},
    io,
    net::json as read,
    panel::{self, GameRow, Protocol},
    schedule::Catalog,
};
use serde_json::{Value, json};
use std::{
    collections::BTreeMap,
    fs::{self, File},
    io::{BufWriter, Write},
    path::Path,
};

fn panics(row: &GameRow) -> Vec<u64> {
    row.player
        .attempts
        .iter()
        .filter(|d| d.failure.as_deref() == Some("engine_panic"))
        .map(|d| d.revision)
        .collect()
}

pub(crate) fn inputs(
    dir: &Path,
    catalog: &Path,
    models: &Path,
    original: &Path,
) -> Result<(Value, Protocol, Catalog, Vec<crate::schedule::Deal>)> {
    let source: Value = read(original.join("protocol.json"))?;
    let cfg: Protocol =
        serde_json::from_value(source["config"].clone()).map_err(|e| e.to_string())?;
    cfg.validate()?;
    if cfg.player.search.time_ms != 0 {
        return Err("timed play cannot be deterministically retraced".into());
    }
    let sets = Catalog::read(catalog)?;
    let schedule = sets.sample(cfg.schedule_seed, cfg.deals);
    let schedule_file = original.join("schedule.json");
    if source["catalog"] != digest(catalog)?
        || source["schedule"] != digest(&schedule_file)?
        || fs::read(schedule_file).map_err(io)? != serde_json::to_vec(&schedule).unwrap()
        || source["player"] != manifest(dir)?
        || source["opponent"] != manifest(cfg.opponent.as_deref().unwrap_or(dir))?
        || source["values"] != json!(panel::value_hashes(models)?)
        || source["temperature"] != 0.5
        || source["schema"] != 227
    {
        return Err("cannot reproduce the source inputs".into());
    }
    Ok((source, cfg, sets, schedule))
}

pub(crate) fn same_game(old: &GameRow, new: &GameRow) -> bool {
    old.transcript == new.transcript
        && old.future_draws == new.future_draws
        && old.actor == new.actor
        && old.outcome == new.outcome
        && old.reason == new.reason
}

pub fn run(
    dir: &Path,
    catalog: &Path,
    models: &Path,
    original: &Path,
    out: &Path,
    indices: &[String],
) -> Result<()> {
    let (source, mut cfg, sets, schedule) = inputs(dir, catalog, models, original)?;
    if indices.is_empty() || indices.len() > 128 {
        return Err("select 1 to 128 games by index".into());
    }
    let mut lookup = BTreeMap::new();
    for key in indices {
        let i = key.parse::<usize>().map_err(|_| "bad index")?;
        if i >= schedule.len() || lookup.insert(i, None).is_some() {
            return Err("index repeated or out of range".into());
        }
    }
    analyze::each(original, |g| {
        if let Some(slot) = lookup.get_mut(&g.index)
            && slot.replace(g).is_some()
        {
            return Err("duplicate original game".into());
        }
        Ok(())
    })?;
    let rows = lookup
        .into_values()
        .collect::<Option<Vec<_>>>()
        .ok_or("missing original game")?;
    let binary = digest(&std::env::current_exe().map_err(io)?)?;
    let (assets, opponent) = panel::load_seats(dir, models, &cfg)?;
    fs::create_dir(out).map_err(io)?;
    let mut log = BufWriter::new(File::create(out.join("games.jsonl")).map_err(io)?);
    let mut summary = BTreeMap::new();
    cfg.player.trace = 128;
    crate::memory::trim();
    crate::pool::run(
        rows.len(),
        cfg.workers.min(4),
        cfg.seconds,
        &out.join("working"),
        |i| {
            let row = panel::game(
                &assets,
                opponent.as_ref(),
                &sets,
                &schedule[rows[i].index],
                &cfg.player,
            )?;
            serde_json::to_vec(&row).map_err(|e| e.to_string())
        },
        |i, receipt| {
            let old = &rows[i];
            let index = old.index;
            let bytes = match receipt {
                Ok(bytes) => bytes,
                Err(e) => {
                    summary.insert(index, json!({"error":e}));
                    return Ok(());
                }
            };
            let new: GameRow = serde_json::from_slice(&bytes).map_err(|e| e.to_string())?;
            if new.index != index {
                return Err("wrong replay index".into());
            }
            log.write_all(&bytes).map_err(io)?;
            log.write_all(b"\n").map_err(io)?;
            let same = same_game(old, &new);
            summary.insert(index,json!({
                "same_game":same, "prior_search_panics":panics(old), "current_search_panics":panics(&new),
                "prior_reason":old.reason,"current_reason":new.reason,
                "prior_changes":old.player.changed, "current_changes":new.player.changed
            }));
            Ok(())
        },
    )?;
    log.flush().map_err(io)?;
    let result = json!({"panel":original,"binary":binary,"original_binary":source["binary"],
        "protocol":digest(&original.join("protocol.json"))?,"games":summary});
    fs::write(
        out.join("result.json"),
        serde_json::to_vec_pretty(&result).unwrap(),
    )
    .map_err(io)?;
    println!("{result}");
    Ok(())
}
