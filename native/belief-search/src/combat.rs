//! Offline paired test of actual attack overrides. Require the original
//! real game to reproduce before suppressing just one override. Each test
//! starts from the scheduled registrations; no live state is handed to search.
use crate::{
    Result, analyze, assets::digest, io, panel, player::Mode, report::resolved_interval, retrace,
};
use serde::{Deserialize, Serialize};
use serde_json::json;
use std::{
    collections::BTreeMap,
    fs::{self, File},
    io::{BufWriter, Write},
    path::Path,
    time::Instant,
};

#[derive(Serialize, Deserialize)]
struct Pair {
    game: usize,
    block: usize,
    turn: u32,
    revision: u64,
    aggro: bool,
    started: bool,
    short_gain: f64,
    baseline_prior: f64,
    search: f64,
    restored: f64,
    search_failure: Option<String>,
    restored_failure: Option<String>,
}

fn summary(rows: &[&Pair]) -> serde_json::Value {
    let mut by_deal = BTreeMap::<usize, (f64, usize)>::new();
    let mut natural = BTreeMap::<usize, (f64, usize)>::new();
    let mut bounds = [0.0; 2];
    let mut same = [0usize; 3];
    let mut prediction = 0.0;
    let mut censored = [0usize; 2];
    for p in rows {
        let diff = p.search - p.restored;
        prediction += p.short_gain;
        same[if diff > 0. {
            0
        } else if diff == 0. {
            1
        } else {
            2
        }] += 1;
        let b = by_deal.entry(p.block).or_default();
        b.0 += diff;
        b.1 += 1;
        if p.search_failure.is_none() && p.restored_failure.is_none() {
            let b = natural.entry(p.block).or_default();
            b.0 += diff;
            b.1 += 1;
        }
        censored[0] += usize::from(p.search_failure.is_some());
        censored[1] += usize::from(p.restored_failure.is_some());
        for (i, z) in bounds.iter_mut().enumerate() {
            let a = if p.search_failure.is_some() {
                i as f64
            } else {
                p.search
            };
            let b = if p.restored_failure.is_some() {
                1.0 - i as f64
            } else {
                p.restored
            };
            *z += a - b;
        }
    }
    let n = rows.len() as f64;
    json!({
        "overrides":rows.len(),"deals":by_deal.len(),
        "estimated_gain":prediction/n,
        "benefit":same[0],"same_score":same[1],"cost":same[2],
        "unfinished_search":censored[0],"unfinished_restored":censored[1],
        "change_and_95pct":resolved_interval(&by_deal.into_values().collect::<Vec<_>>()),
        "sensitivity":bounds.map(|z|z/n),
        "both_finished":natural.values().map(|x|x.1).sum::<usize>(),
        "both_finished_change_and_95pct":resolved_interval(&natural.into_values().collect::<Vec<_>>())
    })
}

pub(crate) fn paired(
    assets: &std::sync::Arc<crate::assets::Loaded>,
    opponent: Option<&panel::Opponent>,
    sets: &crate::schedule::Catalog,
    d: &crate::schedule::Deal,
    settings: &crate::Settings,
    original: &panel::GameRow,
) -> Result<Vec<u8>> {
    let play = |rev| panel::play_game(assets, opponent, sets, d, settings, rev);
    let first = play(None)?;
    let actual = &first.player.open_attacks;
    let expected = &original.player.open_attacks;
    if !retrace::same_game(original, &first)
        || actual.started != expected.started
        || actual.stopped != expected.stopped
        || actual.switches.len() != (actual.started + actual.stopped) as usize
    {
        return Err("original trajectory changed".into());
    }
    let mut pairs = vec![];
    for &(revision, started) in &actual.switches {
        let pick = first
            .player
            .attempts
            .iter()
            .find(|a| a.revision == revision && a.changed)
            .ok_or("missing recorded override")?;
        let second = play(Some(revision))?;
        let observed = second
            .player
            .attempts
            .iter()
            .find(|a| a.revision == revision)
            .ok_or("missed intervention")?;
        if observed.changed
            || !observed.recommended
            || pick.gap != observed.gap
            || pick.baseline_prior != observed.baseline_prior
            || pick.phase != "attackers"
        {
            return Err("override did not reproduce at intervention".into());
        }
        pairs.push(Pair {
            game: d.index,
            block: d.block_id,
            turn: pick.turn,
            revision,
            aggro: d.decks[d.learner_seat].starts_with("Aggro / "),
            started,
            short_gain: pick.gap,
            baseline_prior: pick.baseline_prior,
            search: first.score(),
            restored: second.score(),
            search_failure: first.reason.clone(),
            restored_failure: second.reason,
        });
    }
    serde_json::to_vec(&pairs).map_err(|e| e.to_string())
}

pub fn run(dir: &Path, catalog: &Path, models: &Path, original: &Path, out: &Path) -> Result<()> {
    let (source, cfg, sets, schedule) = retrace::inputs(dir, catalog, models, original)?;
    if cfg.player.mode != Mode::Search {
        return Err("requires a search panel".into());
    }
    let mut visited = vec![false; schedule.len()];
    let mut selected = vec![];
    let mut changes = 0;
    analyze::each(original, |row| {
        if row.index >= visited.len() || std::mem::replace(&mut visited[row.index], true) {
            return Err("duplicate or out-of-range game".into());
        }
        let stats = &row.player.open_attacks;
        let n = stats.started + stats.stopped;
        if n > 0 {
            changes += n;
            selected.push(row);
        }
        Ok(())
    })?;
    if selected.is_empty() || visited.iter().any(|&x| !x) {
        return Err("no open attack overrides or incomplete panel".into());
    }
    selected.sort_unstable_by_key(|row| row.index);
    let binary = digest(&std::env::current_exe().map_err(io)?)?;
    let (assets, opponent) = panel::load_seats(dir, models, &cfg)?;
    let mut rows = Vec::<Pair>::with_capacity(changes as usize);
    let mut rejected = BTreeMap::new();
    fs::create_dir(out).map_err(io)?;
    let start = Instant::now();
    let timeout = (cfg.seconds * 3).min(3600);
    crate::memory::trim();
    let mut completed = 0usize;
    let imported = None;
    #[cfg(feature = "fleet")]
    let imported = if crate::fleet::enabled() {
        Some(crate::fleet::review::interventions(
            dir,
            catalog,
            original,
            &cfg,
            &schedule,
            &mut selected,
            out,
            timeout,
        )?)
    } else {
        imported
    };
    crate::pool::run_or_import(
        imported,
        selected.len(),
        cfg.workers,
        timeout,
        &out.join("working"),
        |i| {
            let original = &selected[i];
            let d = &schedule[original.index];
            paired(&assets, opponent.as_ref(), &sets, d, &cfg.player, original)
        },
        |i, r| {
            match r {
                Err(reason) => {
                    rejected.insert(selected[i].index, reason);
                }
                Ok(buf) => rows
                    .extend(serde_json::from_slice::<Vec<Pair>>(&buf).map_err(|e| e.to_string())?),
            }
            completed += 1;
            if completed.is_multiple_of(25) {
                eprintln!(
                    "games {completed}/{} elapsed {:.1}",
                    selected.len(),
                    start.elapsed().as_secs_f64()
                );
            }
            Ok(())
        },
    )?;
    rows.sort_unstable_by_key(|p| (p.game, p.revision));
    let path = out.join("pairs.jsonl");
    let mut log = BufWriter::new(File::create(&path).map_err(io)?);
    let mut groups = BTreeMap::<&str, Vec<_>>::new();
    for p in &rows {
        writeln!(log, "{}", serde_json::to_string(p).unwrap()).map_err(io)?;
        groups.entry("all").or_default().push(p);
        groups
            .entry(if p.started { "started" } else { "stopped" })
            .or_default()
            .push(p);
        if p.aggro {
            groups
                .entry(if p.started {
                    "aggro_started"
                } else {
                    "aggro_stopped"
                })
                .or_default()
                .push(p);
        }
    }
    log.flush().map_err(io)?;
    let groups: BTreeMap<_, _> = groups.into_iter().map(|(k, v)| (k, summary(&v))).collect();
    let result = json!({
        "panel":original,"protocol":digest(&original.join("protocol.json"))?,
        "binary":binary,"original_binary":source["binary"],"pairs":digest(&path)?,
        "analysis":"actual search score minus restoring one sampled action with search resumed, bootstrap deals",
        "expected_overrides":changes,"tested":rows.len(),"games":selected.len(),"excluded":rejected,
        "seconds":start.elapsed().as_secs_f64(),"seconds_per_job":timeout,"groups":groups
    });
    fs::write(
        out.join("result.json"),
        serde_json::to_vec_pretty(&result).unwrap(),
    )
    .map_err(io)?;
    println!("{result}");
    if rows.is_empty() {
        return Err("no qualifying replays completed".into());
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn repeated_decisions_resample_whole_deals_and_keep_unfinished() {
        let make = |game, search, restored, missing| Pair {
            game,
            block: game / 4,
            turn: 5,
            revision: 50,
            aggro: false,
            started: false,
            short_gain: 0.1,
            baseline_prior: 0.94,
            search,
            restored,
            search_failure: None,
            restored_failure: missing,
        };
        let a = make(1, 1., 0., None);
        let b = make(3, 0., 0.5, Some("turn_limit".to_owned()));
        let c = make(7, 0., 1., None);
        let result = summary(&[&a, &b, &c]);
        assert_eq!(result["deals"], 2);
        assert_eq!(result["overrides"], 3);
        assert_eq!(result["both_finished"], 2);
        assert_eq!(result["change_and_95pct"], json!([-0.5 / 3., -1., 0.25]));
        assert_eq!(
            result["both_finished_change_and_95pct"],
            json!([0., -1., 1.])
        );
        assert_eq!(result["sensitivity"], json!([-1. / 3., 0.]));
    }
}
