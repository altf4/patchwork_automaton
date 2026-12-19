//! Offline reports for the paired search-effort screen. No engine or cloud access.
//! effort_report INPUT_DIR MATRIX_JSON NEW_OUTPUT_DIR [NUMBER_OF_ARMS]
//! Keys, settings and schedule must agree before any contrast is computed.
#[allow(dead_code)]
#[path = "../../../belief-search/src/rng.rs"]
mod rng;
#[allow(dead_code)]
#[path = "../../../belief-search/src/fleet_wire.rs"]
mod wire;

use anyhow::{Context, Result as Check, ensure};
use serde_json::{Value as V, json};
use std::{
    collections::{BTreeMap, BTreeSet},
    env, fs,
    io::{BufRead, BufReader, BufWriter, Write},
    path::Path,
};

type Result<T> = std::result::Result<T, String>;
type Arm = [usize; 4];
const REPS: usize = 5000;
const SCALE: f64 = 50.; // points per half-win
const N: usize = 1000;
const BLOCKS: usize = N / 4;
type Scores = [i16; N];

fn read(p: &Path) -> Check<V> {
    Ok(serde_json::from_slice(
        &fs::read(p).with_context(|| p.display().to_string())?,
    )?)
}
fn hash(p: &Path) -> Check<String> {
    Ok(wire::hex(&wire::sha(&fs::read(p)?)))
}
fn num(v: &V) -> Check<u64> {
    v.as_u64().context("expected count")
}
fn array(v: &V) -> Check<&[V]> {
    Ok(v.as_array().context("expected array")?)
}
fn string(v: &V) -> Check<&str> {
    v.as_str().context("expected text")
}
fn save(p: &Path, v: &V) -> Check<()> {
    let mut f = BufWriter::new(fs::File::create(p)?);
    serde_json::to_writer_pretty(&mut f, v)?;
    writeln!(f)?;
    Ok(f.flush()?)
}

mod effects;
mod tables;
mod timing;
struct Bootstrap(Vec<Vec<usize>>);
impl Bootstrap {
    fn new(n: usize) -> Self {
        let mut r = rng::Rng::seeded(42);
        Self(
            (0..REPS)
                .map(|_| (0..n).map(|_| r.index(n)).collect())
                .collect(),
        )
    }
    fn means(&self, v: &[f64]) -> Vec<f64> {
        self.0
            .iter()
            .map(|ix| ix.iter().map(|&j| v[j]).sum::<f64>() / ix.len() as f64)
            .collect()
    }
    fn score(&self, v: &Scores) -> (Vec<f64>, f64) {
        let d: Vec<_> = v
            .as_chunks::<4>()
            .0
            .iter()
            .map(|x| SCALE * f64::from(x.iter().sum::<i16>()) / 4.)
            .collect();
        (
            self.means(&d),
            SCALE * f64::from(v.iter().sum::<i16>()) / N as f64,
        )
    }
}
fn ci(center: f64, samples: &[f64]) -> [f64; 3] {
    let mut x = samples.to_vec();
    x.sort_unstable_by(f64::total_cmp);
    let tail = x.len() / 40;
    [center, x[tail], x[x.len() - 1 - tail]]
}

struct Panel {
    score: Scores,
    finished: [bool; N],
    transcript: Vec<u64>,
    attacks: Vec<[u64; 2]>,
    timeouts: Vec<usize>,
    stats: V,
}

fn phase(s: &str) -> &'static str {
    match s {
        "response" => "response",
        "attackers" | "blockers" | "Attackers" | "Blockers" | "BeginCombat" | "CombatDamage"
        | "EndCombat" => "combat",
        "Main1" | "Main2" => "main",
        _ => "other",
    }
}
fn stage(t: u64) -> &'static str {
    match t {
        0..=3 => "turn_1_3",
        4..=7 => "turn_4_7",
        _ => "turn_8_plus",
    }
}
fn panel(d: &Path, i: usize, arm: Arm, schedule: &V, control: &V, matrix: &V) -> Check<Panel> {
    let r = read(&d.join("result.json"))?;
    let p = read(&d.join("protocol.json"))?;
    let mut cfg = matrix["config"].clone();
    for (k, v) in ["width", "depth", "worlds", "max_worlds"]
        .into_iter()
        .zip(arm)
    {
        cfg["player"]["search"][k] = json!(v);
    }
    let mut expected = control.clone();
    expected["config"] = cfg;
    ensure!(
        p == expected
            && read(&d.join("schedule.json"))? == *schedule
            && r["shared_fleet"]["arm"] == i,
        "protocol drift for arm {i}"
    );
    let mut score = [0; N];
    let mut finished = [false; N];
    let mut transcript = Vec::with_capacity(N);
    let mut attacks = vec![[0u64; 2]; BLOCKS];
    let mut timeouts = Vec::new();
    let (mut cpu, mut opp, mut game, mut measured) = (0, 0, 0, 0);
    let mut worlds = BTreeMap::new();
    let mut strata = BTreeMap::new();
    let mut count = 0;
    for line in BufReader::new(fs::File::open(d.join("games.jsonl"))?).lines() {
        let row: V = serde_json::from_str(&line?)?;
        ensure!(count < N && row["index"] == count);
        let out = string(&row["outcome"])?;
        finished[count] = out != "unfinished";
        if row["reason"] == "worker_timeout" {
            ensure!(!finished[count]);
            timeouts.push(count);
        }
        transcript.push(num(&row["transcript"])?);
        let open = &row["player"]["open_attacks"];
        attacks[count / 4][0] += num(&open["stopped"])?;
        attacks[count / 4][1] += num(&open["baseline_attacks"])?;
        score[count] = match out {
            "win" => 2,
            "loss" => 0,
            "draw" | "unfinished" => 1,
            _ => anyhow::bail!("bad outcome"),
        };
        let e = &row["effort"];
        if !e.is_null() {
            ensure!(e["arm"] == i % 8 && e["original"] == count);
            opp += num(&e["opponent_cpu_us"])?;
            game += num(&e["cpu_us"])?;
            measured += 1;
        } else {
            ensure!(!finished[count]);
        }
        for a in array(&row["player"]["attempts"])? {
            let t = num(&a["cpu_us"])?;
            cpu += t;
            let ok = a["failure"].is_null();
            if ok {
                *worlds.entry(num(&a["worlds"])?).or_insert(0u64) += 1;
            }
            for group in [phase(string(&a["phase"])?), stage(num(&a["turn"])?)] {
                let entry = strata.entry(group).or_insert([0u64; 4]);
                entry[0] += 1;
                entry[1] += u64::from(ok);
                entry[2] += u64::from(a["changed"] == true);
                entry[3] += t;
            }
        }
        count += 1;
    }
    ensure!(count == N && worlds.values().sum::<u64>() == num(&r["search"]["completed"])?);
    let mut stats = json!({"id":i,"settings":arm,"cpu_us":cpu,"opponent_cpu_us":opp,"game_cpu_us":game,
        "cpu_rows":measured,"worlds":worlds,"phase_stats":strata,"games_sha256":hash(&d.join("games.jsonl"))?,
        "protocol_sha256":hash(&d.join("protocol.json"))?,"result_sha256":hash(&d.join("result.json"))?});
    for key in [
        "results",
        "unfinished",
        "seat_and_starter",
        "latency_us",
        "open_attacks",
        "search",
        "work_completed",
        "peak_kib_max_child",
        "autotap_dispatches",
        "autotap_primitives",
        "score_and_95pct",
    ] {
        stats[key] = r[key].clone();
    }
    if d.join("v7/result.json").exists() {
        let grades = read(&d.join("v7/result.json"))?;
        ensure!(
            grades["panel"]["games"] == stats["games_sha256"]
                && grades["metrics"]["coverage"]["unavailable_games"] == 0
                && grades["metrics"]["coverage"]["scored_games"]
                    == finished.iter().filter(|x| **x).count()
        );
        stats["v7"] = grades;
        stats["evidence_sha256"] = json!(hash(&d.join("v7/evidence.jsonl"))?);
    }
    Ok(Panel {
        score,
        finished,
        transcript,
        attacks,
        timeouts,
        stats,
    })
}

fn matched(out: &Path, panels: &mut [Panel], schedule: &V, b: &Bootstrap) -> Check<()> {
    let results: Vec<_> = panels.iter().map(|p| b.score(&p.score)).collect();
    let mut comparisons = BufWriter::new(fs::File::create(out.join("paired.csv"))?);
    writeln!(
        comparisons,
        "a,b,a_minus_b_pp,lo95,hi95,joint_games,joint_diff_pp,missing_lower_pp,missing_upper_pp,deal_sd_pp"
    )?;
    let mut max_error = vec![0f64; REPS];
    let mut all_pairs_error = vec![0f64; REPS];
    for (i, (draws, center)) in results.iter().enumerate() {
        let direct = ci(*center, draws);
        for (k, stat) in direct.iter().enumerate() {
            ensure!(
                (stat
                    - 100.
                        * panels[i].stats["score_and_95pct"][k]
                            .as_f64()
                            .context("score")?)
                .abs()
                    < 1e-9,
                "direct score interval mismatch"
            );
        }
        for (j, (base, zero)) in results.iter().take(i).enumerate() {
            let paired: Vec<_> = draws.iter().zip(base).map(|(a, b)| a - b).collect();
            let [estimate, lo, hi] = ci(center - zero, &paired);
            let (a, c) = (&panels[i], &panels[j]);
            let (mut joint, mut joint_gain, mut missing) = (0, 0., 0);
            let mut ss = 0.;
            for block in 0..BLOCKS {
                let mut sum = 0.;
                for k in 4 * block..4 * block + 4 {
                    let delta = SCALE * f64::from(a.score[k] - c.score[k]);
                    if a.finished[k] && c.finished[k] {
                        joint += 1;
                        joint_gain += delta;
                    }
                    missing += usize::from(!a.finished[k]) + usize::from(!c.finished[k]);
                    sum += delta;
                }
                ss += (sum / 4. - estimate).powi(2);
            }
            let shift = SCALE * missing as f64 / N as f64;
            let sd = (ss / (BLOCKS - 1) as f64).sqrt();
            ensure!(joint > 0);
            let joint_diff = joint_gain / f64::from(joint);
            writeln!(
                comparisons,
                "{i},{j},{estimate:.4},{lo:.4},{hi:.4},{joint},{joint_diff:.4},{:.4},{:.4},{sd:.4}",
                estimate - shift,
                estimate + shift
            )?;
            for (draw, x) in paired.iter().enumerate() {
                let error = (x - estimate).abs();
                all_pairs_error[draw] = all_pairs_error[draw].max(error);
                if j == 0 {
                    max_error[draw] = max_error[draw].max(error);
                }
            }
            if j == 0 {
                panels[i].stats["paired"] = json!([estimate, lo, hi]);
                panels[i].stats["joint"] = json!([joint, joint_diff]);
                panels[i].stats["sensitivity"] = json!([estimate - shift, estimate + shift]);
            }
        }
    }
    comparisons.flush()?;
    max_error.sort_unstable_by(f64::total_cmp);
    all_pairs_error.sort_unstable_by(f64::total_cmp);
    let threshold = max_error[REPS * 95 / 100 - 1];
    let all_pairs_threshold = all_pairs_error[REPS * 95 / 100 - 1];
    ensure!(all_pairs_threshold >= threshold);
    save(
        &out.join("simultaneous.json"),
        &json!({
            "draws": REPS, "confidence": 0.95,
            "mirror_contrasts": panels.len() - 1,
            "mirror_half_width_pp":threshold,
            "all_contrasts": panels.len() * (panels.len() - 1) / 2,
            "all_pairs_half_width_pp":all_pairs_threshold
        }),
    )?;
    for p in panels.iter_mut().skip(1) {
        p.stats["simultaneous_half_width_pp"] = json!(threshold);
    }
    let mut groups = BTreeMap::new();
    for (i, d) in array(schedule)?.iter().enumerate() {
        let s = num(&d["learner_seat"])? as usize;
        let family = |j: usize| -> Check<&str> {
            string(&d["decks"][j])?
                .split(" / ")
                .next()
                .context("missing family")
        };
        let us = family(s)?;
        let them = family(1 - s)?;
        for key in [
            format!("our {us}"),
            format!("vs {them}"),
            format!("{us} vs {them}"),
            if d["starting_player"] == format!("P{s}") {
                "play".to_string()
            } else {
                "draw".to_string()
            },
            format!("seat {s}"),
        ] {
            groups.entry(key).or_insert_with(Vec::new).push(i);
        }
    }
    let mut f = BufWriter::new(fs::File::create(out.join("breakdown.csv"))?);
    writeln!(
        f,
        "id,group,games,unfinished,score_pct,paired_pp,other_games_paired_pp"
    )?;
    for (i, p) in panels.iter().enumerate() {
        let delta = results[i].1 - results[0].1;
        for (name, idx) in &groups {
            let n = idx.len() as f64;
            let score = |a: &Panel| {
                idx.iter()
                    .map(|&j| SCALE * f64::from(a.score[j]))
                    .sum::<f64>()
                    / n
            };
            let unresolved = idx.iter().filter(|&&j| !p.finished[j]).count();
            let diff = score(p) - score(&panels[0]);
            let without = (N as f64 * delta - diff * n) / (N as f64 - n);
            writeln!(
                f,
                "{i},\"{}\",{n},{unresolved},{:.4},{diff:.4},{without:.4}",
                name.replace('"', "\"\""),
                score(p)
            )?;
        }
    }
    Ok(f.flush()?)
}

fn run(root: &Path, matrix_path: &Path, out: &Path, n: usize) -> Check<()> {
    let matrix = read(matrix_path)?;
    let matrix_sha = hash(matrix_path)?;
    let arms: Vec<Arm> = serde_json::from_value(matrix["arms"].clone())?;
    ensure!(
        arms.first() == Some(&[6, 8, 6, 6])
            && arms.len() == 40
            && arms.iter().collect::<BTreeSet<_>>().len() == 40
            && n > 0
            && n <= arms.len()
            && n.is_multiple_of(8)
    );
    let schedule = read(&root.join("panel-0/arm-00/schedule.json"))?;
    let control = read(&root.join("panel-0/arm-00/protocol.json"))?;
    let reference = read(&root.join("calibration/protocol.json"))?;
    ensure!(
        array(&schedule)?.len() == N
            && control["config"] == matrix["config"]
            && reference["player"] == control["player"]
            && reference["opponent"] == control["opponent"]
            && reference["config"]["schedule_seed"] != matrix["config"]["schedule_seed"]
            && control["player"] == control["opponent"]["player"]
            && control["config"]["player"] == control["opponent"]["settings"]
    );
    let old = read(&root.join("calibration/schedule.json"))?;
    let mut seeds = BTreeSet::new();
    for s in [&old, &schedule] {
        for deal in array(s)?.as_chunks::<4>().0 {
            ensure!(
                seeds.insert(num(&deal[0]["seed"])?),
                "shared seed across schedules"
            );
        }
    }
    let mut calibration = control.clone();
    for key in ["binary", "source", "schedule"] {
        calibration[key] = reference[key].clone();
    }
    calibration["config"]["schedule_seed"] = reference["config"]["schedule_seed"].clone();
    ensure!(
        calibration == reference
            && control["selection"] == "search"
            && control["opponent_selection"] == "search"
            && control["schedule"] == hash(&root.join("panel-0/arm-00/schedule.json"))?
            && reference["schedule"] == hash(&root.join("calibration/schedule.json"))?
    );
    let mut files = read(&root.join("calibration/fleet.json"))?["files"].take();
    ensure!(files["bin/belief-search"] == reference["binary"]);
    files["bin/belief-search"] = control["binary"].clone();
    for (key, value) in files.as_object().context("files")? {
        if let Some(s) = key.strip_prefix("left/") {
            ensure!(files[format!("right/{s}")] == *value, "unmatched asset {s}");
        }
    }
    let mut panels = Vec::new();
    for first in (0..n).step_by(8) {
        let batch = root.join(format!("panel-{first}"));
        let layout = read(&batch.join("layout.json"))?;
        let done = read(&batch.join("complete.json"))?;
        let receipt = read(&batch.join("fleet.json"))?;
        effects::check_blocks(&layout["settings"]["effort"]["blocks"])?;
        ensure!(
            done["games"] == 8000
                && receipt["id"] == done["id"]
                && receipt["dynamic_scoring"] == true
                && receipt["files"] == files
                && receipt["timeout"] == 480
                && receipt["starts"] == 8000
                && receipt["finished"] == 8000
                && receipt["hashes"]
                    .as_object()
                    .is_some_and(|x| x.len() == 8000)
                && layout["schedule_seed"] == matrix["config"]["schedule_seed"]
                && layout["settings"]["effort"]["base"] == control["config"]["player"]
                && layout["settings"]["effort"]["probes"].is_null()
                && layout["matrix"] == matrix_sha
                && layout["offset"] == first
                && layout["cost"] == false
                && layout["settings"]["effort"]["arms"] == json!(&arms[first..first + 8]),
            "incomplete or misconfigured batch"
        );
        for (i, &arm) in arms.iter().enumerate().skip(first).take(8) {
            let d = batch.join(format!("arm-{i:02}"));
            let p = panel(&d, i, arm, &schedule, &control, &matrix)
                .with_context(|| format!("setting {i}"))?;
            println!(
                "{i:02} {arm:?}  {:.2}%  {} unfinished   CPU {:.3}s/game",
                p.stats["results"]["score"].as_f64().unwrap() * 100.,
                p.stats["results"]["unfinished"],
                num(&p.stats["cpu_us"])? as f64 / (N as f64 * 1e6)
            );
            panels.push(p);
        }
    }
    let b = Bootstrap::new(BLOCKS);
    fs::create_dir(out)?;
    matched(out, &mut panels, &schedule, &b)?;
    effects::behavior(out, &panels, &b)?;
    effects::watchdog(out, &panels, &schedule)?;
    if n >= 32 {
        effects::factorial(out, &panels, &arms, &b)?;
    }
    if root.join("cost/complete.json").is_file() {
        ensure!(read(&root.join("cost/fleet.json"))?["files"] == files);
        timing::report(root, out, &arms, &matrix_sha, &control["binary"])?;
        tables::frontier(out, &panels, &b)?;
    }
    tables::export(out, &panels)?;
    save(
        &out.join("summary.json"),
        &json!({
            "schedule":control["schedule"],"calibration":reference["schedule"],
            "matrix":matrix_sha,"binary":control["binary"],"settings":panels.into_iter().map(|p|p.stats).collect::<Vec<_>>()
        }),
    )
}

fn main() -> Check<()> {
    let args: Vec<_> = env::args().collect();
    ensure!(
        (4..=5).contains(&args.len()),
        "effort_report INPUT_DIR MATRIX_JSON NEW_OUTPUT_DIR [NUMBER_OF_ARMS]"
    );
    run(
        Path::new(&args[1]),
        Path::new(&args[2]),
        Path::new(&args[3]),
        if args.len() == 5 {
            args[4].parse()?
        } else {
            40
        },
    )
}
