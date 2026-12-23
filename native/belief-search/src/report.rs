//! Aggregate only after the panel closes. Confidence intervals resample
//! complete paired deals, not games or decision rows.
use crate::{Result, panel::GameRow, player::Decision, rng::Rng, schedule::Deal};
use serde_json::{Value, json};
use std::collections::BTreeMap;

/// Resample independent deal means with replacement.
pub fn interval(v: &[f64], seed: u64) -> [f64; 3] {
    if v.is_empty() {
        return [0.; 3];
    }
    let mut r = Rng::seeded(seed.into());
    let mut b = Vec::with_capacity(5000);
    for _ in 0..5000 {
        b.push((0..v.len()).map(|_| v[r.index(v.len())]).sum::<f64>() / v.len() as f64);
    }
    b.sort_unstable_by(f64::total_cmp);
    [v.iter().sum::<f64>() / v.len() as f64, b[125], b[4874]]
}

/// A cluster bootstrap for means with varying numbers of resolved
/// games per deal. Resample the numerator and denominator together.
pub fn resolved_interval(deals: &[(f64, usize)]) -> Option<[f64; 3]> {
    let n = deals.len();
    let count = deals.iter().map(|x| x.1).sum::<usize>();
    if count == 0 {
        return None;
    }
    let score = deals.iter().map(|x| x.0).sum::<f64>() / count as f64;
    let mut rng = crate::rng::Rng::seeded(42);
    let mut reps = Vec::with_capacity(5000);
    for _ in 0..5000 {
        let (mut s, mut k) = (0., 0);
        for _ in 0..n {
            let (y, c) = deals[rng.index(n)];
            s += y;
            k += c;
        }
        if k > 0 {
            reps.push(s / k as f64);
        }
    }
    if reps.is_empty() {
        return None;
    }
    reps.sort_unstable_by(f64::total_cmp);
    Some([
        score,
        reps[reps.len() / 40],
        reps[reps.len() - 1 - reps.len() / 40],
    ])
}

fn percentile(mut v: Vec<u64>) -> Value {
    if v.is_empty() {
        return Value::Null;
    }
    v.sort_unstable();
    let n = v.len() - 1;
    json!({"n":n+1,"median":v[n/2],"p95":v[n*95/100],"p99":v[n*99/100],"max":v[n],
           "mean":v.iter().map(|&x|x as f64).sum::<f64>()/(n+1)as f64})
}

fn activity(rows: &[&Decision]) -> Value {
    let mut fallback = BTreeMap::<&str, usize>::new();
    let mut completed = vec![];
    let (mut changed, mut proposed, mut trials, mut reversals) = (0, 0, 0, 0);
    let mut omitted = 0.;
    for r in rows {
        if let Some(f) = &r.failure {
            *fallback.entry(f).or_default() += 1;
            continue;
        }
        completed.push(r.elapsed_us);
        changed += usize::from(r.changed);
        proposed += usize::from(r.recommended);
        omitted += r.omitted;
        if let Some(reversed) = r.reversed {
            trials += 1;
            reversals += usize::from(reversed);
        }
    }
    json!({"attempts":rows.len(),"completed":completed.len(),"changed":changed,"proposed":proposed,
        "rechecked":trials,"reversals":reversals,"fallbacks":fallback,"mean_omitted":omitted/completed.len().max(1)as f64,
        "completed_us":percentile(completed)})
}

fn tally(rows: &[&GameRow]) -> Value {
    let counts = |k: &str| rows.iter().filter(|g| g.outcome == k).count();
    let w = counts("win");
    let l = counts("loss");
    let d = counts("draw");
    let u = counts("unfinished");
    let n = rows.len().max(1) as f64;
    let score = w as f64 + d as f64 * 0.5;
    let natural = if w + l + d > 0 {
        Some(score / (w + l + d) as f64)
    } else {
        None
    };
    json!({"games":rows.len(),"wins":w,"losses":l,"draws":d,"unfinished":u,"score":(score+0.5*u as f64)/n,
        "natural_score":natural,"sensitivity":[score/n,(score+u as f64)/n]})
}

pub fn summarize(games: &[GameRow], deals: &[Deal], seconds: f64) -> Result<Value> {
    if games.is_empty()
        || games.len() != deals.len()
        || !games.len().is_multiple_of(4)
        || games
            .iter()
            .enumerate()
            .any(|(i, g)| g.index != i || deals[i].index != i || deals[i].block_id != i / 4)
    {
        return Err("incomplete or unpaired panel".into());
    }
    let mut outcomes = BTreeMap::<&str, usize>::new();
    let mut attempts = vec![];
    let mut totals = BTreeMap::<&str, u64>::new();
    let mut strata = BTreeMap::<String, Vec<&Decision>>::new();
    let mut counts = BTreeMap::<String, Vec<&GameRow>>::new();
    let mut open = crate::OpenAttacks::default();
    let mut changes_by_kind = BTreeMap::<&str, u64>::new();
    let mut games_changed = 0;
    let mut nonforced = 0;
    let mut eligible = 0;
    let mut qualifying = 0;
    let mut confidence_skips = 0;
    let mut confidence_by_phase = BTreeMap::<&str, u64>::new();
    let mut peak = 0;
    for (g, d) in games.iter().zip(deals) {
        if let Some(e) = &g.reason {
            *outcomes.entry(e).or_default() += 1;
        }
        games_changed += usize::from(g.player.changed > 0);
        let s = &g.player.open_attacks;
        open.opportunities += s.opportunities;
        open.searched += s.searched;
        open.baseline_attacks += s.baseline_attacks;
        open.submitted_attacks += s.submitted_attacks;
        open.started += s.started;
        open.stopped += s.stopped;
        for (key, count) in &g.player.changes_by_kind {
            *changes_by_kind.entry(key).or_default() += u64::from(*count);
        }
        nonforced += g.player.nonforced;
        eligible += g.player.eligible;
        qualifying += g.player.qualifying;
        confidence_skips += g.player.confidence_skips;
        for (phase, count) in &g.player.confidence_by_phase {
            *confidence_by_phase.entry(phase).or_default() += u64::from(*count);
        }
        peak = peak.max(g.peak_kib);
        for k in [
            format!("seat_{}", d.learner_seat),
            if d.learner_seat == d.starting_player.index() {
                "play".into()
            } else {
                "draw".into()
            },
        ] {
            counts.entry(k).or_default().push(g);
        }
        for r in &g.player.attempts {
            attempts.push(r);
            let turn = match r.turn {
                0..=3 => "1_3",
                4..=7 => "4_7",
                _ => "8_plus",
            };
            for key in [
                format!("phase_{}", r.phase),
                format!("known_{}", r.evidence),
                format!("turns_{turn}"),
            ] {
                strata.entry(key).or_default().push(r);
            }
            *totals.entry("elapsed_us").or_default() += r.elapsed_us;
            *totals.entry("setup_us").or_default() += r.setup_us;
            if let Some(w) = &r.work {
                macro_rules! sum{($($k:ident),*)=>{$(*totals.entry(stringify!($k)).or_default()+=u64::from(w.$k);)*}}
                sum!(
                    builds,
                    lines,
                    terminal,
                    decisions,
                    steps,
                    payments,
                    payment_steps,
                    payment_fallback,
                    nodes,
                    tree_hits,
                    tree_queries,
                    requests,
                    evaluated,
                    batches,
                    leaf_batches,
                    valued,
                    import_us,
                    rollout_us,
                    score_us,
                    codec_us,
                    actor_us
                );
            }
        }
    }
    let all = activity(&attempts);
    let by = strata
        .into_iter()
        .map(|(k, v)| (k, activity(&v)))
        .collect::<BTreeMap<_, _>>();
    let sides = counts
        .into_iter()
        .map(|(k, v)| (k, tally(&v)))
        .collect::<BTreeMap<_, _>>();
    let blocks = games.as_chunks::<4>().0;
    let block = |g: &[GameRow; 4]| g.iter().map(GameRow::score).sum::<f64>() * 0.25;
    let means = blocks.iter().map(block).collect::<Vec<_>>();
    let complete = blocks
        .iter()
        .filter(|g| g.iter().all(|x| x.reason.is_none()))
        .map(block)
        .collect::<Vec<_>>();
    let ci = interval(&means, 42);
    let resolved = blocks
        .iter()
        .map(|block| {
            let mut sum = 0.;
            let mut count = 0;
            for g in block {
                if g.reason.is_none() {
                    sum += g.score();
                    count += 1;
                }
            }
            (sum, count)
        })
        .collect::<Vec<_>>();
    let pessimistic = resolved
        .iter()
        .map(|(score, _)| score * 0.25)
        .collect::<Vec<_>>();
    let optimistic = resolved
        .iter()
        .map(|(score, n)| (score + (4 - n) as f64) * 0.25)
        .collect::<Vec<_>>();
    let total = |k: &str| totals.get(k).copied().unwrap_or(0) as f64;
    let frac = |k: &str| all[k].as_u64().unwrap_or(0) as f64 / nonforced.max(1) as f64;
    let n = games.len() as f64;
    let calls = games.iter().map(|g| g.fast_calls).sum::<u64>();
    Ok(json!({
        "results":tally(&games.iter().collect::<Vec<_>>()),"unfinished":outcomes,
        "seat_and_starter":sides,"score_and_95pct":ci,"deals":means.len(),
        "natural_score_and_95pct":resolved_interval(&resolved),
        "unfinished_as_losses_and_95pct":interval(&pessimistic,42),
        "unfinished_as_wins_and_95pct":interval(&optimistic,42),
        "all_natural_deals":complete.len(),"all_natural_block_score_and_95pct":if complete.is_empty(){Value::Null}else{json!(interval(&complete,42))},
        "open_attacks":open,"changes_by_kind":changes_by_kind,
        "changed_games":games_changed,"nonforced":nonforced,"eligible":eligible,"qualifying":qualifying,
        "plan_reuses":games.iter().map(|g| u64::from(g.player.plan_reuses)).sum::<u64>(),
        "confidence_skips":confidence_skips,"confidence_by_phase":confidence_by_phase,
        "coverage":frac("completed"),"fraction_changed":frac("changed"),"search":all,
        "strata":by,"work_completed":totals,"elapsed_seconds":seconds,
        "games_per_hour":n*3600./seconds,"branches_per_second":total("lines")/seconds,
        "mean_actor_batch":total("evaluated")/total("batches").max(1.),
        "mean_leaf_batch":total("valued")/total("leaf_batches").max(1.),
        "latency_us":percentile(attempts.iter().map(|r|r.elapsed_us).collect()),
        "game_us":percentile(games.iter().filter_map(|g|(g.us>0).then_some(g.us)).collect()),
        "fast_graph_calls":calls,"peak_kib_max_child":peak,
        "autotap_dispatches":games.iter().map(|g|g.actor.taps as u64).sum::<u64>(),
        "autotap_primitives":games.iter().map(|g|g.actor.tap_steps as u64).sum::<u64>(),
        "seconds_per_extra_point":if ci[0]>0.5{Some(seconds/((ci[0]-0.5)*n))}else{None},
    }))
}
