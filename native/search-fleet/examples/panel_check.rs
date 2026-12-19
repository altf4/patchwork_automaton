//! Independent recount of a completed four-game panel and optional v7 evidence.
//! Reads public result records only. No model, training, provider or engine calls.
//! Usage: panel_check panel PANEL [V7_DIR], swap SWAP, flags V7_DIR, or first-attack PANEL ATTACKS
//! Compare matched schedules with: panel_check opponent-policy BOTH_SEARCH OPPONENT_SAMPLED
#[allow(dead_code)]
#[path = "../../belief-search/src/rng.rs"]
mod rng;
#[allow(dead_code)]
#[path = "../../belief-search/src/fleet_wire.rs"]
mod wire;
use anyhow::{Context, Result as Check, bail, ensure};
use serde_json::{Value, json};
use std::{
    collections::{BTreeMap, BTreeSet},
    env, fs,
    io::{BufRead, BufReader},
    path::Path,
};

type Result<T> = std::result::Result<T, String>;
fn read(file: &Path) -> Check<Value> {
    Ok(serde_json::from_slice(&fs::read(file)?)?)
}
fn digest(file: &Path) -> Check<String> {
    Ok(wire::hex(&wire::sha(&fs::read(file)?)))
}
fn clean_count(v: &Value) -> Check<u64> {
    v.as_u64().context("missing count")
}
fn number(v: &Value) -> Check<f64> {
    v.as_f64().context("missing statistic")
}
fn add<const N: usize>(a: &mut [u64; N], b: &[u64; N]) {
    for (x, y) in a.iter_mut().zip(b) {
        *x += y
    }
}
// Bootstrap numerator and denominator together, including blocks without
// a natural game. Only undefined replicates are dropped for a given rate.
fn intervals<const N: usize, const M: usize>(
    deals: &[[u64; N]],
    stats: fn([u64; N]) -> [f64; M],
) -> Check<[[f64; 3]; M]> {
    ensure!(!deals.is_empty(), "empty panel");
    let mut total = [0; N];
    for x in deals {
        add(&mut total, x);
    }
    let point = stats(total);
    ensure!(
        point.iter().all(|x| x.is_finite()),
        "undefined point estimate"
    );
    let mut draws: [Vec<f64>; M] = std::array::from_fn(|_| Vec::with_capacity(5000));
    let mut rng = rng::Rng::seeded(42);
    for _ in 0..5000 {
        let mut b = [0; N];
        for _ in deals {
            add(&mut b, &deals[rng.index(deals.len())])
        }
        for (v, x) in draws.iter_mut().zip(stats(b)) {
            if x.is_finite() {
                v.push(x)
            }
        }
    }
    let mut ci = [[0.; 3]; M];
    for (i, x) in draws.iter_mut().enumerate() {
        x.sort_unstable_by(f64::total_cmp);
        let n = x.len();
        ensure!(n > 0, "no finite replicates");
        ci[i] = [point[i], x[n / 40], x[n - 1 - n / 40]];
    }
    Ok(ci)
}

#[derive(Default)]
struct Evidence {
    // Game result, transcript, future draws and learner changes only.
    rows: BTreeMap<usize, (String, Value, Value, Value)>,
    hashes: Value,
    // Optional for older panels. The first-attack analysis requires both counts.
    attacks: BTreeMap<usize, [u64; 2]>,
    opponent_changes: u64,
}
fn score_stats([w, l, d, u]: [u64; 4]) -> [f64; 4] {
    let n = (w + l + d + u) as f64;
    let twice = (2 * w + d) as f64;
    let lost = twice / (2. * n);
    let won = (twice + 2. * u as f64) / (2. * n);
    [
        (twice + u as f64) / (2. * n),
        twice / (2. * (w + l + d) as f64),
        lost,
        won,
    ]
}
fn panel(dir: &Path, swap: bool) -> Check<(Value, Evidence)> {
    let protocol = read(&dir.join("protocol.json"))?;
    let summary = read(&dir.join("result.json"))?;
    let roster = read(&dir.join("schedule.json"))?;
    let schedule = roster.as_array().context("schedule")?;
    let mut e = Evidence::default();
    for (k, name) in [
        ("games", "games.jsonl"),
        ("schedule", "schedule.json"),
        ("protocol", "protocol.json"),
    ] {
        e.hashes[k] = json!(digest(&dir.join(name))?);
    }
    let n = schedule.len();
    ensure!(
        n > 0 && n.is_multiple_of(4) && summary["deals"] == n / 4,
        "incomplete or changed schedule"
    );
    // A swap records a schedule seed, not the panel schedule hash. Require
    // its parent receipt and confirm that only the intended component changed.
    let mut different = Vec::new();
    if swap {
        let receipt = read(&dir.join("../receipt.json"))?;
        let candidate = protocol["candidate"]
            .as_object()
            .context("candidate files")?;
        let active = protocol["active"].as_object().context("active files")?;
        ensure!(
            n == 1000
                && protocol["games"] == n
                && protocol["settings"]["mode"] == "search"
                && protocol["schedule_seed"].is_u64()
                && receipt["swap"] == summary
                && active.keys().eq(candidate.keys()),
            "unsealed swap"
        );
        different = active
            .keys()
            .filter(|k| candidate[*k] != active[*k])
            .cloned()
            .collect();
        let valid = match clean_count(&receipt["round"])? {
            5 | 50 | 100 => different == ["assets/manifest.json", "assets/weights.f32"],
            25 | 75 => different == ["outcome-v1/sampled.json"],
            _ => false,
        };
        ensure!(valid, "unexpected swap files: {different:?}");
    } else {
        ensure!(
            protocol["schedule"] == e.hashes["schedule"],
            "changed schedule"
        );
    }
    let mut seeds = BTreeSet::new();
    let mut totals = [0; 4];
    let mut blocks = vec![[0; 4]; n / 4];
    let mut reasons = BTreeMap::<String, u64>::new();
    // Single-host archives keep completion order, the fleet emits schedule order.
    for line in BufReader::new(fs::File::open(dir.join("games.jsonl"))?).lines() {
        let row: Value = serde_json::from_str(&line?)?;
        let i = usize::try_from(clean_count(&row["index"])?)?;
        let d = schedule.get(i).context("extra result")?;
        let first = &schedule[i / 4 * 4];
        ensure!(
            row["index"] == i
                && d["index"] == i
                && d["block_id"] == i / 4
                && d["learner_seat"] == i % 2
                && d["starting_player"] == ["P0", "P1"][i / 2 % 2]
                && ["seed", "deck_variants", "decks"]
                    .iter()
                    .all(|&s| d[s] == first[s] && !first[s].is_null()),
            "bad deal {i}"
        );
        if i % 4 == 0 {
            ensure!(
                seeds.insert(clean_count(&d["seed"])?),
                "duplicate deal seed"
            );
        }
        let result = row["outcome"].as_str().context("missing outcome")?;
        let k = match result {
            "win" => 0,
            "loss" => 1,
            "draw" => 2,
            "unfinished" => {
                *reasons
                    .entry(
                        row["reason"]
                            .as_str()
                            .context("unexplained unfinished game")?
                            .to_owned(),
                    )
                    .or_default() += 1;
                3
            }
            _ => bail!("bad outcome"),
        };
        totals[k] += 1;
        blocks[i / 4][k] += 1;
        if let Some(v) = row.get("opponent_changes").filter(|v| !v.is_null()) {
            e.opponent_changes += clean_count(v)?;
        }
        let open = &row["player"]["open_attacks"];
        if let (Some(n), Some(m)) = (open["stopped"].as_u64(), open["started"].as_u64()) {
            e.attacks.insert(i, [n, m]);
        }
        ensure!(
            e.rows
                .insert(
                    i,
                    (
                        result.to_owned(),
                        row["transcript"].clone(),
                        row["future_draws"].clone(),
                        row["player"]["changed"].clone(),
                    )
                )
                .is_none(),
            "duplicate game {i}"
        );
    }
    ensure!(
        e.rows.len() == n
            && summary["results"]["games"] == n
            && summary["unfinished"] == json!(reasons),
        "wrong coverage"
    );
    let mut output = json!({"games":n,"deals":seeds.len(),"sha256":e.hashes,"selection":protocol["selection"],
        "opponent_selection":protocol["opponent_selection"],"reasons":reasons,"replicates":5000,"seed":42});
    for (name, q) in ["wins", "losses", "draws", "unfinished"]
        .into_iter()
        .zip(totals)
    {
        ensure!(summary["results"][name] == q, "wrong {name}");
        output[name] = json!(q);
    }
    let ci = intervals(&blocks, score_stats)?;
    for (name, v) in [
        "score",
        "natural_score",
        "unfinished_as_losses",
        "unfinished_as_wins",
    ]
    .into_iter()
    .zip(ci)
    {
        let published = &summary[format!("{name}_and_95pct")];
        for (i, x) in v.iter().enumerate() {
            ensure!(
                (number(&published[i])? - x).abs() < 1e-12,
                "interval mismatch {name} {i}"
            );
        }
        output[name] = json!(v);
    }
    if swap {
        output["swap_files"] = json!(different);
        output["schedule_seed"] = protocol["schedule_seed"].clone();
        output["selection"] = json!("search");
        output["opponent_selection"] = json!("search");
    } else {
        output["clear_gain"] = json!(ci[0][1] > 0.5 && ci[2][0] > 0.5);
    }
    Ok((output, e))
}

// Reuse the complete four-start deals across both evaluations. The scores
// share decks and seeds, so two independent intervals would lose the pairing.
fn check_opponents(mut base: Value, sampled: &Value) -> Check<()> {
    ensure!(
        base["selection"] == "search"
            && base["opponent_selection"] == "search"
            && base["config"]["player"]["mode"] == "search"
            && base["opponent"]["player"]["files"]["weights.f32"].is_string()
            && base["config"]["opponent"].is_null(),
        "expected two search players"
    );
    let path = base["config"]["control_opponent"]
        .as_str()
        .context("control release")?;
    base["config"]["opponent"] = json!(format!("{path}/assets"));
    // Protocol skips an absent control_opponent when serializing.
    base["config"]
        .as_object_mut()
        .context("panel config")?
        .remove("control_opponent");
    base["opponent_selection"] = json!("sampled");
    base["opponent"] = base["opponent"]["player"].take();
    ensure!(&base == sampled, "mismatched protocols or opponent weights");
    Ok(())
}

fn game_points(result: &str) -> Check<u64> {
    Ok(match result {
        "win" => 2,
        "loss" => 0,
        "draw" | "unfinished" => 1,
        _ => bail!("unknown game result"),
    })
}

fn compare_opponents(base: &Evidence, sampled: &Evidence) -> Check<Value> {
    let n = base.rows.len();
    ensure!(
        n == sampled.rows.len()
            && n.is_multiple_of(4)
            && base.hashes["schedule"].is_string()
            && base.hashes["schedule"] == sampled.hashes["schedule"]
            && sampled.opponent_changes == 0,
        "different schedules or opponent searched"
    );
    let mut deals = vec![[0; 8]; n / 4];
    let mut common = 0;
    let mut changes = 0;
    for i in 0..n {
        let a = &base.rows.get(&i).context("missing base game")?.0;
        let b = sampled.rows.get(&i).context("missing second game")?;
        let old = game_points(a)?;
        let new = game_points(&b.0)?;
        let played = u64::from(b.0 != "unfinished");
        let both = played * u64::from(a != "unfinished");
        common += both;
        changes += clean_count(&b.3)?;
        add(
            &mut deals[i / 4],
            &[
                2,
                old,
                new,
                2 * both,
                old * both,
                new * both,
                played,
                u64::from(b.0 == "win"),
            ],
        );
    }
    let ci = intervals(&deals, |[n, a, b, m, x, y, finished, won]| {
        [
            a as f64 / n as f64,
            b as f64 / n as f64,
            (b as f64 - a as f64) / n as f64,
            (y as f64 - x as f64) / m as f64,
            won as f64 / finished as f64,
        ]
    })?;
    Ok(
        json!({"both_search_sha256":base.hashes,"opponent_sampled_sha256":sampled.hashes,
        "games":n,"deals":n/4,"replicates":5000,"seed":42,
        "both_search":ci[0],"opponent_sampled":ci[1],"sampled_minus_both_search":ci[2],
        "finished_in_both":common,"difference_finished_in_both":ci[3],
        "wins_per_finished_game":ci[4],"learner_changes":changes,
        "opponent_changes":sampled.opponent_changes}),
    )
}

fn flag_stats([n, a, b, events_a, events_b]: [u64; 5]) -> [f64; 6] {
    let [a, b] = [a, b].map(|v| v as f64);
    let n = n as f64;
    let ar = 1000. * a / events_a as f64;
    let br = 1000. * b / events_b as f64;
    [a / n, b / n, (b - a) / n, ar, br, br - ar]
}
fn flags(dir: &Path, panel: Option<&Evidence>) -> Check<Value> {
    let report = read(&dir.join("result.json"))?;
    let m = &report["metrics"];
    let n = usize::try_from(clean_count(&m["coverage"]["scheduled_games"])?)?;
    ensure!(
        m["version"] == 7 && m["coverage"]["unavailable_games"] == 0 && n.is_multiple_of(4),
        "incomplete v7 evidence"
    );
    if let Some(p) = panel {
        ensure!(
            p.rows.len() == n
                && ["protocol", "schedule", "games"]
                    .iter()
                    .all(|&k| p.hashes[k] == report["panel"][k]),
            "different source panel"
        );
    }
    let mut blocks = vec![[0; 5]; n / 4];
    let mut totals = [0; 5];
    let mut kinds = [BTreeMap::<String, u64>::new(), BTreeMap::new()];
    let mut clean = [0; 2];
    let mut seen = 0;
    let mut counts = [0; 3];
    for (i, line) in BufReader::new(fs::File::open(dir.join("evidence.jsonl"))?)
        .lines()
        .enumerate()
    {
        let r: Value = serde_json::from_str(&line?)?;
        ensure!(
            i < n && r["index"] == i && r["block"] == i / 4 && r["learner_seat"] == i % 2,
            "wrong evidence index {i}"
        );
        seen += 1;
        if let Some(p) = panel {
            let (status, log, future, changed) = &p.rows[&i];
            ensure!(
                r["status"] == *status
                    && (status == "unfinished"
                        || (r["transcript"] == *log
                            && r["future_draws"] == *future
                            && r["changed"] == *changed)),
                "replay mismatch {i}"
            );
        }
        if r["status"] == "unfinished" {
            continue;
        }
        ensure!(
            matches!(r["status"].as_str(), Some("win" | "loss" | "draw"))
                && r["blunders"]["version"] == 7
                && r["blunders"]["native_combat"] == true
                && r["blunder_error"].is_null(),
            "unverified game {i}"
        );
        let mut x = [1, 0, 0, 0, 0];
        let mut steps = BTreeSet::new();
        for e in r["blunders"]["events"]
            .as_array()
            .context("missing event list")?
        {
            let seat = match e["seat"].as_str() {
                Some("P0") => 0,
                Some("P1") => 1,
                _ => bail!("unknown seat"),
            };
            let role = usize::from(seat == i % 2);
            let s = clean_count(&e["seq"])?;
            ensure!(
                steps.insert((seat, s)) && s < clean_count(&r["steps"])?,
                "duplicate or invalid flag"
            );
            x[1 + role] += 1;
            *kinds[role]
                .entry(e["kind"].as_str().context("event kind")?.to_owned())
                .or_default() += 1;
        }
        for (k, seat) in [1 - i % 2, i % 2].into_iter().enumerate() {
            clean[k] += u64::from(x[1 + k] == 0);
            x[3 + k] = clean_count(&r["policy_actions"][seat])?;
        }
        counts[match x[2].cmp(&x[1]) {
            std::cmp::Ordering::Less => 0,
            std::cmp::Ordering::Equal => 1,
            std::cmp::Ordering::Greater => 2,
        }] += 1;
        add(&mut totals, &x);
        add(&mut blocks[i / 4], &x);
    }
    ensure!(
        seen == n
            && m["coverage"]["scored_games"] == totals[0]
            && m["coverage"]["incomplete_games"] == n as u64 - totals[0],
        "missing games"
    );
    let ci = intervals(&blocks, flag_stats)?;
    let mut result = json!({"games":totals[0],"scheduled":n,"deals":n/4,"seed":42,"replicates":5000,
        "fewer_equal_more":counts,"change_per_game":ci[2],"change_per_1000":ci[5],
        "difference":"learner minus opponent","evidence_sha256":digest(&dir.join("evidence.jsonl"))?});
    for (k, key) in ["opponent", "learner"].into_iter().enumerate() {
        let orig = &m[key];
        let exposure = &report["exposure"][key];
        ensure!(
            orig["total"] == totals[k + 1]
                && orig["zero_blunder_games"] == clean[k]
                && orig["by_kind"] == json!(kinds[k])
                && exposure["policy_actions"] == totals[k + 3]
                && (number(&exposure["per_1000_policy_actions"])? - ci[k + 3][0]).abs() < 1e-10,
            "v7 recount mismatch for {key}"
        );
        result[key] = json!({"flags":totals[k+1],"clean":clean[k],"actions":totals[k+3],"by_kind":kinds[k],
            "per_game":ci[k],"per_1000":ci[3+k]});
    }
    Ok(result)
}
fn half_points(row: &Value, field: &str) -> Check<u64> {
    let x = number(&row[field])?;
    ensure!([0., 0.5, 1.].contains(&x), "invalid game score");
    let failure = row
        .get(format!("{field}_failure"))
        .context("missing failure field")?;
    ensure!(
        failure.is_null() || (failure.is_string() && x == 0.5),
        "invalid censoring"
    );
    Ok((x * 2.) as u64)
}

// A game can contribute multiple one-action branches. Only the first omitted
// attack is reachable under a rule that suppresses one cancellation per game.
// Later choices must follow the simulated continuation of that branch.
fn first_attack(panel: &Evidence, pairs: impl BufRead) -> Check<Value> {
    let n = panel.rows.len();
    ensure!(
        panel.attacks.len() == n && n.is_multiple_of(4),
        "missing attack counts"
    );
    let mut seen = BTreeSet::new();
    let mut counts = BTreeMap::<usize, [u64; 2]>::new();
    let mut earliest = BTreeMap::<usize, (u64, u64)>::new();
    let original = |i| game_points(&panel.rows.get(&i).context("game absent")?.0);
    for line in pairs.lines() {
        let p: Value = serde_json::from_str(&line?)?;
        let i = usize::try_from(clean_count(&p["game"])?)?;
        let revision = clean_count(&p["revision"])?;
        let started = p["started"].as_bool().context("missing direction")?;
        let restored = half_points(&p, "restored")?;
        ensure!(
            p["block"] == i / 4
                && seen.insert((i, revision))
                && half_points(&p, "search")? == original(i)?
                && p["search_failure"].is_string() == (panel.rows[&i].0 == "unfinished"),
            "inconsistent attack replay {i}"
        );
        counts.entry(i).or_default()[usize::from(started)] += 1;
        if !started && earliest.get(&i).is_none_or(|&(r, _)| revision < r) {
            earliest.insert(i, (revision, restored));
        }
    }
    let mut blocks = vec![[0; 3]; n / 4];
    let mut changes = [0; 3];
    for i in 0..n {
        ensure!(
            counts.get(&i).copied().unwrap_or_default() == panel.attacks[&i],
            "incomplete replay set at game {i}"
        );
        let base = original(i)?;
        let after = if let Some(&(_, score)) = earliest.get(&i) {
            changes[match score.cmp(&base) {
                std::cmp::Ordering::Greater => 0,
                std::cmp::Ordering::Equal => 1,
                std::cmp::Ordering::Less => 2,
            }] += 1;
            score
        } else {
            base
        };
        add(&mut blocks[i / 4], &[2, base, after]);
    }
    let ci = intervals(&blocks, |[max, before, after]| {
        let a = before as f64 / max as f64;
        let b = after as f64 / max as f64;
        [a, b, (after as f64 - before as f64) / max as f64]
    })?;
    Ok(
        json!({"rule":"Restore the first attack search would cancel against no creatures, then resume normal search.",
        "exploratory":true,"panel_sha256":panel.hashes,"games":n,"deals":n/4,"replicates":5000,"seed":42,
        "checked_replays":seen.len(),"triggered_games":earliest.len(),"better_equal_worse":changes,
        "original":ci[0],"first_attack_restored":ci[1],"restored_minus_original":ci[2]}),
    )
}

fn main() -> Check<()> {
    let args: Vec<_> = env::args().skip(1).collect();
    let mut output = json!({});
    match args.as_slice() {
        [mode, a, b] if mode == "opponent-policy" => {
            let (a, b) = (Path::new(a), Path::new(b));
            check_opponents(
                read(&a.join("protocol.json"))?,
                &read(&b.join("protocol.json"))?,
            )?;
            let (base, e) = panel(a, false)?;
            let (sampled, f) = panel(b, false)?;
            let paired = compare_opponents(&e, &f)?;
            ensure!(
                paired["both_search"] == base["score"]
                    && paired["opponent_sampled"] == sampled["score"],
                "inconsistent paired results"
            );
            output = json!({"panel":sampled, "paired":paired});
        }
        [mode, dir, replay] if mode == "first-attack" => {
            let (summary, e) = panel(Path::new(dir), false)?;
            let root = Path::new(replay);
            let result = read(&root.join("result.json"))?;
            let path = root.join("pairs.jsonl");
            ensure!(
                summary["selection"] == "search"
                    && summary["opponent_selection"] == "search"
                    && result["protocol"] == e.hashes["protocol"]
                    && result["pairs"] == digest(&path)?
                    && result["excluded"] == json!({}),
                "unverified attack audit"
            );
            output = first_attack(&e, BufReader::new(fs::File::open(path)?))?;
            ensure!(
                output["original"] == summary["score"]
                    && output["checked_replays"] == result["tested"]
                    && result["tested"] == result["expected_overrides"],
                "totals disagree"
            );
            output["pairs_sha256"] = result["pairs"].clone();
        }
        [mode, dir] if mode == "flags" => output["v7"] = flags(Path::new(dir), None)?,
        [mode, dir] if mode == "swap" => output["panel"] = panel(Path::new(dir), true)?.0,
        [mode, dir, more @ ..] if mode == "panel" && more.len() <= 1 => {
            let (score, evidence) = panel(Path::new(dir), false)?;
            output["panel"] = score;
            if let Some(d) = more.first() {
                output["v7"] = flags(Path::new(d), Some(&evidence))?;
            }
        }
        _ => bail!(
            "expected panel PANEL [V7_DIR], swap SWAP, flags V7_DIR, first-attack PANEL ATTACKS or opponent-policy BOTH_SEARCH OPPONENT_SAMPLED"
        ),
    }
    println!("{}", serde_json::to_string_pretty(&output)?);
    Ok(())
}
#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn same_actor_and_only_opponent_selection_changes() {
        let a = json!({"selection":"search","opponent_selection":"search",
            "config":{"player":{"mode":"search"},"control_opponent":"release","opponent":null},
            "opponent":{"player":{"files":{"weights.f32":"a"}}},"schedule":"seed"});
        let mut b = json!({"selection":"search","opponent_selection":"sampled",
            "config":{"player":{"mode":"search"},"opponent":"release/assets"},
            "opponent":{"files":{"weights.f32":"a"}},"schedule":"seed"});
        check_opponents(a.clone(), &b).unwrap();
        let mut conflicting = b.clone();
        conflicting["config"]["control_opponent"] = json!("release");
        assert!(check_opponents(a.clone(), &conflicting).is_err());
        b["schedule"] = json!("different");
        assert!(check_opponents(a.clone(), &b).is_err());
        b["schedule"] = json!("seed");
        b["opponent"]["files"]["weights.f32"] = json!("b");
        assert!(check_opponents(a, &b).is_err());
    }
    #[test]
    fn paired_scores_distinguish_draws_from_unfinished() {
        let make = |outcomes: [&str; 4]| {
            let mut e = Evidence {
                hashes: json!({"schedule":"abc"}),
                ..Default::default()
            };
            for (i, x) in outcomes.into_iter().enumerate() {
                e.rows
                    .insert(i, (x.to_owned(), Value::Null, Value::Null, json!(1)));
            }
            e
        };
        let a = make(["loss", "loss", "unfinished", "draw"]);
        let mut b = make(["win", "unfinished", "win", "draw"]);
        let s = compare_opponents(&a, &b).unwrap();
        assert_eq!(s["sampled_minus_both_search"], json!([0.5, 0.5, 0.5]));
        assert_eq!(s["finished_in_both"], 2);
        assert_eq!(s["difference_finished_in_both"][0], 0.5);
        assert_eq!(s["wins_per_finished_game"][0], 2. / 3.);
        b.opponent_changes = 1;
        assert!(compare_opponents(&a, &b).is_err());
    }
    #[test]
    fn one_early_intervention_per_game_including_unaffected_games() {
        let mut e = Evidence::default();
        for i in 0..4 {
            e.rows
                .insert(i, ("loss".into(), Value::Null, Value::Null, Value::Null));
            e.attacks.insert(i, if i == 0 { [2, 1] } else { [0, 0] });
        }
        let branch = |revision, started, score| {
            json!({"game":0,"block":0,"revision":revision,"started":started,
            "search":0,"restored":score,"search_failure":null,"restored_failure":null})
            .to_string()
        };
        let rows = [
            branch(12, false, 0),
            branch(3, true, 0),
            branch(7, false, 1),
        ]
        .join("\n");
        let v = first_attack(&e, rows.as_bytes()).unwrap();
        assert_eq!(v["triggered_games"], 1);
        assert_eq!(v["restored_minus_original"], json!([0.25, 0.25, 0.25]));
        assert!(first_attack(&e, format!("{rows}\n{rows}").as_bytes()).is_err());
        assert!(first_attack(&e, branch(7, false, 1).as_bytes()).is_err());
    }
    #[test]
    fn draws_and_unfinished_are_distinct() {
        let r = intervals(&[[1, 1, 1, 1]], score_stats).unwrap();
        assert_eq!(r, [[0.5; 3], [0.5; 3], [0.375; 3], [0.625; 3]]);
        assert!(intervals(&[[0, 0, 0, 4]], score_stats).is_err());
    }
    #[test]
    fn flagged_games_and_actions_are_jointly_resampled() {
        let ci = intervals(&[[4, 2, 1, 200, 400], [0; 5]], flag_stats).unwrap();
        assert_eq!(ci[2], [-0.25; 3]);
        assert_eq!(ci[5], [-7.5; 3]);
    }
}
