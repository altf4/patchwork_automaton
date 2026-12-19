//! Read-only reports. Enforce the same complete paired schedule on both
//! sides of a comparison. Keep one small summary per game, even for traces.
use crate::{
    Result, assets::digest, io, net::json as read, panel::GameRow, planner::Estimate, play::Stats,
    report::interval, schedule::Deal,
};
use serde_json::{Value, json};
use std::{
    fs::File,
    io::{BufRead, BufReader},
    path::Path,
};

pub(crate) fn each(path: &Path, mut callback: impl FnMut(GameRow) -> Result<()>) -> Result<()> {
    let log = File::open(path.join("games.jsonl")).map_err(io)?;
    for line in BufReader::new(log).lines() {
        callback(serde_json::from_str(&line.map_err(io)?).map_err(|e| e.to_string())?)?;
    }
    Ok(())
}
struct Game {
    completed_searches: usize,
    changes: u32,
    score: f64,
    reason: Option<String>,
    transcript: u64,
    rng: Option<u64>,
    actor: Stats,
}
struct Panel {
    summary: Value,
    protocol: Value,
    games: Vec<Game>,
}
fn panel(path: &Path) -> Result<Panel> {
    let summary: Value = read(path.join("result.json"))?;
    let protocol: Value = read(path.join("protocol.json"))?;
    let schedule: Vec<Deal> = read(path.join("schedule.json"))?;
    let n = schedule.len();
    if n == 0
        || !n.is_multiple_of(4)
        || protocol["schedule"] != digest(&path.join("schedule.json"))?
        || summary["results"]["games"] != n
        || schedule.iter().enumerate().any(|(i, d)| {
            let first = &schedule[i / 4 * 4];
            i != d.index
                || i / 4 != d.block_id
                || d.learner_seat != i % 2
                || d.starting_player.index() != i / 2 % 2
                || d.seed != first.seed
                || d.decks != first.decks
                || d.deck_variants != first.deck_variants
        })
    {
        return Err("invalid block schedule".into());
    }
    let mut games: Vec<_> = (0..n).map(|_| None).collect();
    each(path, |g| {
        if g.index >= n
            || games[g.index].is_some()
            || !matches!(g.outcome.as_str(), "win" | "loss" | "draw" | "unfinished")
            || (g.outcome == "unfinished") != g.reason.is_some()
        {
            return Err("invalid panel row".into());
        }
        games[g.index] = Some(Game {
            completed_searches: g
                .player
                .attempts
                .iter()
                .filter(|d| d.failure.is_none())
                .count(),
            changes: g.player.changed,
            score: g.score(),
            reason: g.reason,
            transcript: g.transcript,
            rng: g.future_draws,
            actor: g.actor,
        });
        Ok(())
    })?;
    Ok(Panel {
        summary,
        protocol,
        games: games
            .into_iter()
            .collect::<Option<_>>()
            .ok_or("missing game")?,
    })
}

fn compatible(a: &Panel, b: &Panel) -> Result<()> {
    for field in [
        "schedule",
        "catalog",
        "temperature",
        "rules",
        "schema",
        "control",
        "opponent",
        "opponent_selection",
        "player",
    ] {
        if a.protocol[field] != b.protocol[field] {
            return Err(format!("incompatible {field}"));
        }
    }
    Ok(())
}

pub fn compare(control: &Path, arm: &Path, require_parity: bool) -> Result<()> {
    let a = panel(control)?;
    let b = panel(arm)?;
    compatible(&a, &b)?;
    let mut replayed = 0;
    let mut draws = 0;
    let mut won = 0;
    let mut lost = 0;
    let mut pairs = 0;
    let mut delta = vec![];
    let mut completed = vec![];
    let mut resolved = vec![];
    let mut low = vec![];
    let mut high = vec![];
    let (mut only_control, mut only_arm, mut neither) = (0, 0, 0);
    for (first, second) in a
        .games
        .as_chunks::<4>()
        .0
        .iter()
        .zip(b.games.as_chunks::<4>().0)
    {
        let mut s = 0.;
        let (mut both, mut observed, mut missing) = (0, 0., 0);
        let mut finished = true;
        for (x, y) in first.iter().zip(second) {
            replayed += usize::from(
                x.transcript != 0
                    && x.transcript == y.transcript
                    && x.actor == y.actor
                    && x.reason == y.reason
                    && x.score == y.score,
            );
            draws += usize::from(x.rng.is_some() && x.rng == y.rng);
            won += usize::from(y.score > x.score);
            lost += usize::from(y.score < x.score);
            let done = x.reason.is_none() && y.reason.is_none();
            pairs += usize::from(done);
            match (x.reason.is_none(), y.reason.is_none()) {
                (false, false) => neither += 1,
                (true, false) => only_control += 1,
                (false, true) => only_arm += 1,
                (true, true) => {
                    both += 1;
                    observed += y.score - x.score;
                }
            }
            missing += usize::from(x.reason.is_some()) + usize::from(y.reason.is_some());
            finished &= done;
            s += y.score - x.score;
        }
        delta.push(s / 4.);
        resolved.push((observed, both));
        low.push((s - 0.5 * missing as f64) / 4.);
        high.push((s + 0.5 * missing as f64) / 4.);
        if finished {
            completed.push(s / 4.);
        }
    }
    let n = a.games.len();
    let seconds = |p: &Panel| p.summary["elapsed_seconds"].as_f64().unwrap();
    let more = seconds(&b) - seconds(&a);
    let gain = interval(&delta, 42);
    println!(
        "{}",
        json!({
            "control":control, "arm":arm, "games":n,"blocks":delta.len(),"both_finished":pairs,
            "same_actions_payments_and_outcomes":replayed,"same_next_8_draws_each_seat":draws,
            "higher":won,"lower":lost,"score_delta_and_95pct":gain,
            "only_control_finished":only_control,"only_arm_finished":only_arm,"neither_finished":neither,
            "both_finished_delta_and_95pct":crate::report::resolved_interval(&resolved),
            "worst_delta_and_95pct":interval(&low,42),"best_delta_and_95pct":interval(&high,42),"complete_blocks":completed.len(),
            "complete_delta_and_95pct":if completed.is_empty(){None}else{Some(interval(&completed,42))},
            "wall_seconds_delta":more,"incremental_seconds_per_extra_point":if gain[0]>0.{Some(more/(gain[0]*n as f64))}else{None},
        })
    );
    if require_parity && (replayed != n || draws != n) {
        return Err("gameplay parity failed".into());
    }
    Ok(())
}

fn show(name: &str, e: &Estimate) {
    println!("  {name}, {} paired worlds", e.worlds);
    for (j, c) in e.choices.iter().enumerate() {
        let marker = if j == 0 {
            "baseline"
        } else if e.chosen == j {
            "chosen"
        } else {
            "alternative"
        };
        println!(
            "    {marker:11} {:34} prior {:6.2}%  score {:6.2}%  delta {:+6.2} pp  SE {:.2} pp  visits {}",
            c.action,
            c.prior * 100.,
            c.mean * 100.,
            c.delta * 100.,
            c.paired_se * 100.,
            c.planning_visits
        );
        for (what, r) in &c.responses {
            println!(
                "      {:>3}/{}  {what:39}  score {:5.1}%  paired delta {:+6.2} pp",
                r.count,
                e.worlds,
                r.mean * 100.,
                r.paired_delta * 100.
            );
        }
    }
    println!("    Selected {}", e.choices[e.chosen].action);
}
pub fn trace(path: &Path, index: Option<usize>) -> Result<()> {
    let mut displayed = false;
    each(path, |g| {
        if index.is_some_and(|i| i != g.index) || index.is_none() && displayed {
            return Ok(());
        }
        for d in g.player.attempts {
            if index.is_none() && !d.recommended {
                continue;
            }
            if let Some(r) = d.detail {
                println!(
                    "Game {} turn {} revision {} {}  observed {}  omitted {:.2}%  {:.1} ms  changed {}",
                    g.index,
                    d.turn,
                    d.revision,
                    d.phase,
                    d.evidence,
                    100. * r.omitted_mass,
                    d.elapsed_us as f64 / 1000.,
                    d.changed
                );
                show("Comparison", &r.estimate);
                if let Some(x) = &r.recheck {
                    show("Fresh draws", x);
                }
                displayed = true;
                if index.is_none() {
                    break;
                }
            }
        }
        Ok(())
    })?;
    if !displayed {
        return Err("no matching recorded trace".into());
    }
    Ok(())
}

/// Replay paired prefixes against a held-back, independent set of 32
/// worlds. Unchanged weak decisions count too. This measures stability
/// of the estimator, not whether the recommendation wins a real game.
pub fn stability(path: &Path) -> Result<()> {
    use crate::planner::{Config, decide};
    use std::collections::BTreeMap;
    let data = panel(path)?;
    let cfg: Config = serde_json::from_value(data.protocol["config"]["player"]["search"].clone())
        .map_err(|e| e.to_string())?;
    if data.protocol["selection"] != "shadow"
        || cfg.worlds != 32
        || cfg.max_worlds != 32
        || cfg.verify_worlds != 32
    {
        return Err("expected shadow panel with 32+32 worlds".into());
    }
    #[derive(Default)]
    struct Totals {
        n: usize,
        worlds: usize,
        changed: usize,
        retained: usize,
        different: usize,
        different_top: usize,
        harmful: usize,
        gain: f64,
        held: f64,
        loss: f64,
        by_size: BTreeMap<usize, usize>,
    }
    let mut totals = BTreeMap::<&str, Totals>::new();
    each(path, |g| {
        for d in g.player.attempts {
            if d.failure.is_some() {
                continue;
            }
            let r = d.detail.ok_or("need traces for all completed attempts")?;
            let e = &r.estimate;
            let other = r.recheck.as_ref().ok_or("missing independent recheck")?;
            if e.choices.len() != other.choices.len()
                || e.choices.iter().zip(&other.choices).any(|(a, b)| {
                    a.semantic != b.semantic
                        || a.prior != b.prior
                        || a.scores.len() != 32
                        || b.scores.len() != 32
                })
            {
                return Err("inconsistent recheck".into());
            }
            let prior: Vec<_> = e.choices.iter().map(|x| x.prior).collect();
            let scores: Vec<_> = e.choices.iter().map(|x| x.scores.as_slice()).collect();
            for (kind, initial, max) in [
                ("8", 8, 8),
                ("16", 16, 16),
                ("32", 32, 32),
                ("adaptive", 8, 32),
            ] {
                let mut n = initial;
                let verdict = loop {
                    let result = decide(&cfg, &prior, &scores, n)?;
                    if !result.close || n == max {
                        break result;
                    }
                    n = (2 * n).min(max);
                };
                if n == 32 && (verdict.best != e.best || verdict.chosen != e.chosen) {
                    return Err("scoring drift".into());
                }
                let t = totals.entry(kind).or_default();
                let i = verdict.chosen;
                t.n += 1;
                t.worlds += n;
                *t.by_size.entry(n).or_default() += 1;
                t.changed += usize::from(i != 0);
                t.retained += usize::from(i != 0 && i == other.chosen);
                t.different += usize::from(i != other.chosen);
                t.different_top += usize::from(verdict.best != other.best);
                t.harmful += usize::from(other.choices[i].delta < 0.);
                t.gain += verdict.q[i] - verdict.q[0];
                t.held += other.choices[i].delta;
                t.loss += other.choices[other.best].mean - other.choices[i].mean;
            }
        }
        Ok(())
    })?;
    let results=totals.into_iter().map(|(name,t)| {
        let n=t.n as f64;
        (name,json!({"n":t.n,"mean_worlds":t.worlds as f64/n,"usage":t.by_size,
            "different_best":t.different_top,"different_selection":t.different,"reversal_rate":t.different as f64/n,
            "changes":t.changed,"changes_confirmed":t.retained,"changes_with_negative_recheck_delta":t.harmful,
            "in_sample_gain":t.gain/n,"fresh_gain":t.held/n,"fresh_best_minus_pick":t.loss/n}))
    }).collect::<BTreeMap<_,_>>();
    if results.is_empty() {
        return Err("no completed comparisons".into());
    }
    println!(
        "{}",
        json!({"schedule":data.protocol["schedule"],"settings":cfg,"budget":results})
    );
    Ok(())
}

/// Read the two *finished* panels before opening any registrations. This
/// diagnostic never supplies the hidden lists to a live decision or sampler.
/// A membership test uses the multiset of physical front-face vocabulary IDs.
pub fn audit(dir: &Path, catalog: &Path, control: &Path, arm: &Path, out: &Path) -> Result<()> {
    use crate::{assets, bank::Bank, report::resolved_interval, schedule::Catalog};
    use std::{
        collections::{BTreeMap, HashSet},
        fs,
        io::{BufWriter, Write},
    };

    let a = panel(control)?;
    let b = panel(arm)?;
    compatible(&a, &b)?;
    if a.protocol["catalog"] != digest(catalog)? || a.protocol["player"] != assets::manifest(dir)? {
        return Err("catalogue or player mismatch".into());
    }
    let deals: Vec<Deal> = read(control.join("schedule.json"))?;
    let sets = Catalog::read(catalog)?;
    let bank = Bank::load(dir)?;
    let lists: HashSet<Vec<_>> = bank
        .decks
        .iter()
        .map(|d| {
            let mut names = Vec::new();
            for &(id, n) in &d.items {
                names.extend(std::iter::repeat_n(id, usize::from(n)));
            }
            names.sort_unstable();
            names
        })
        .collect();
    let full_catalog = sets.coverage(&bank, &lists)?;
    let identify = |d: &Deal, i: usize| -> Result<_> {
        let main = sets.deck(&d.decks[i], &d.deck_variants[i])?;
        let mut ids = main
            .into_iter()
            .map(|c| bank.physical(c))
            .collect::<Vec<_>>();
        ids.sort_unstable();
        Ok((lists.contains(&ids), ids.iter().any(|&id| id < 4)))
    };
    let code = |g: &Game| {
        if g.reason.is_some() {
            'U'
        } else if g.score == 1. {
            'W'
        } else if g.score == 0. {
            'L'
        } else {
            'D'
        }
    };
    #[derive(Default)]
    struct Group {
        control: f64,
        arm: f64,
        unresolved: [usize; 2],
        // Values are sums and counts within each original deal. A deal
        // where only one opponent qualifies still contributes two games.
        paired: BTreeMap<usize, (f64, usize)>,
        observed: BTreeMap<usize, (f64, usize)>,
    }
    impl Group {
        fn record(&mut self, id: usize, a: &Game, b: &Game) {
            self.control += a.score;
            self.arm += b.score;
            self.unresolved[0] += usize::from(a.reason.is_some());
            self.unresolved[1] += usize::from(b.reason.is_some());
            let x = self.paired.entry(id).or_default();
            x.0 += b.score - a.score;
            x.1 += 1;
            let y = self.observed.entry(id).or_default();
            if a.reason.is_none() && b.reason.is_none() {
                y.0 += b.score - a.score;
                y.1 += 1;
            }
        }
        fn result(self) -> Value {
            let n = self.paired.values().map(|r| r.1).sum::<usize>();
            let resolved = self.observed.values().map(|r| r.1).sum::<usize>();
            json!({"deals":self.paired.len(),"games":n,
                "control_score":self.control/n as f64, "arm_score":self.arm/n as f64,
                "control_unfinished":self.unresolved[0],"arm_unfinished":self.unresolved[1],
                "delta_and_95pct":resolved_interval(&self.paired.into_values().collect::<Vec<_>>()),
                "both_finished":resolved,
                "both_finished_delta_and_95pct":resolved_interval(&self.observed.into_values().collect::<Vec<_>>())})
        }
    }
    fs::create_dir(out).map_err(io)?;
    let csv = out.join("scores.csv");
    let mut log = BufWriter::new(File::create(&csv).map_err(io)?);
    writeln!(log,"index,block,seat,starter,own_in_bank,opponent_in_bank,same_family,control,arm,searches,changes").map_err(io)?;
    let mut groups = BTreeMap::<&str, Group>::new();
    let mut families = BTreeMap::new();
    let mut variants = HashSet::new();
    let mut missing_names = 0;
    for four in deals.as_chunks::<4>().0 {
        let d = &four[0];
        let known = [identify(d, 0)?, identify(d, 1)?];
        let mirror = d.decks[0] == d.decks[1];
        for (i, (_, unknown)) in known.iter().enumerate() {
            *families.entry(&d.decks[i]).or_insert(0usize) += 1;
            variants.insert((&d.decks[i], &d.deck_variants[i]));
            missing_names += usize::from(*unknown);
        }
        for d in four {
            let i = d.learner_seat;
            let me = known[i].0;
            let foe = known[1 - i].0;
            let x = &a.games[d.index];
            let y = &b.games[d.index];
            for tag in [
                "all",
                if foe {
                    "opponent_in_bank"
                } else {
                    "opponent_absent"
                },
                if mirror {
                    "same_family"
                } else {
                    "different_families"
                },
                match (me, foe) {
                    (true, true) => "both_in_bank",
                    (false, false) => "both_absent",
                    _ => "one_in_bank",
                },
            ] {
                groups.entry(tag).or_default().record(d.block_id, x, y);
            }
            writeln!(
                log,
                "{},{},{},{},{},{},{},{},{},{},{}",
                d.index,
                d.block_id,
                i,
                d.starting_player.index(),
                u8::from(me),
                u8::from(foe),
                u8::from(mirror),
                code(x),
                code(y),
                y.completed_searches,
                y.changes
            )
            .map_err(io)?;
        }
    }
    log.flush().map_err(io)?;
    let mut frequencies = families.into_values().collect::<Vec<_>>();
    frequencies.sort_unstable_by(|a, b| b.cmp(a));
    let stats: BTreeMap<_, _> = groups.into_iter().map(|(k, g)| (k, g.result())).collect();
    let result = json!({
        "control":control, "arm":arm, "schedule":a.protocol["schedule"],
        "control_protocol":digest(&control.join("protocol.json"))?,
        "arm_protocol":digest(&arm.join("protocol.json"))?,
        "scores_sha256":digest(&csv)?, "bank_mains":lists.len(), "full_catalog":full_catalog,
        "family_count":frequencies.len(), "variant_count":variants.len(),
        "registrations":deals.len()/2, "registrations_with_unsupported_names":missing_names,
        "ten_most_common_counts":frequencies.into_iter().take(10).collect::<Vec<_>>(),
        "groups":stats
    });
    fs::write(
        out.join("result.json"),
        serde_json::to_vec_pretty(&result).unwrap(),
    )
    .map_err(io)?;
    println!("{}", result["groups"]["all"]);
    Ok(())
}
