//! Recount the matched, single-lane calibration replays. Keep failed attempts
//! in all cost denominators and condition move comparisons on joint success.
use super::*;

struct Trial {
    cpu: u64,
    ok: bool,
    pick: u64,
    worlds: u64,
    steps: u64,
}

fn replay_sample(dir: &Path) -> Check<BTreeMap<(usize, u64), (u64, V)>> {
    let mut samples = Vec::new();
    for (i, line) in BufReader::new(fs::File::open(dir.join("games.jsonl"))?)
        .lines()
        .enumerate()
    {
        let mut g: V = serde_json::from_str(&line?)?;
        ensure!(g["index"] == i);
        let hash = g["transcript"].as_u64().unwrap_or_default();
        for a in g["player"]["attempts"]
            .as_array_mut()
            .context("missing attempts")?
        {
            let rev = num(&a["revision"])?;
            samples.push((
                rng::stream(rng::stream(20261219, i as u64), rev),
                i,
                rev,
                hash,
                a.take(),
            ));
        }
    }
    samples.sort_unstable_by_key(|t| (t.0, t.1, t.2));
    let population = samples
        .into_iter()
        .take(2048)
        .map(|(_, i, rev, h, a)| ((i, rev), (h, a)))
        .collect::<BTreeMap<_, _>>();
    ensure!(population.len() == 2048);
    Ok(population)
}

fn parse_trials(raw: &V, arms: &[Arm], base: &V, i: usize, rev: u64) -> Check<Vec<Trial>> {
    let m = arms.len();
    let seed = rng::stream(rng::stream(42, i as u64), rev);
    let mut order: Vec<_> = (0..m + 2).collect();
    order.sort_by_key(|j| rng::stream(seed, *j as u64));
    let mut rows = array(raw)?.iter().collect::<Vec<_>>();
    ensure!(
        rows.len() == m + 2 && order.iter().zip(&rows).all(|(&j, row)| row[0] == j),
        "bad trial order"
    );
    rows.sort_by_key(|r| r[0].as_u64().unwrap());
    ensure!(
        rows[0][4] == base["failure"]
            && rows[0][2] == base["width"]
            && rows[0][3] == base["worlds"]
            && rows[0][8] == base["work"]["steps"]
            && (rows[0][5] != 0) == (base["changed"] == true),
        "original attempt mismatch {i}/{rev}"
    );
    ensure!(
        (2..9).all(|k| rows[0][k] == rows[m][k]),
        "inconsistent repeated Control at {i}/{rev}"
    );
    let mut trials = vec![];
    for (j, r) in rows.iter().enumerate() {
        let a = arms[if j >= m { 0 } else { j }];
        let t = Trial {
            cpu: num(&r[1])?,
            ok: r[4].is_null(),
            pick: num(&r[5])?,
            worlds: num(&r[3])?,
            steps: r[8].as_u64().unwrap_or_default(),
        };
        ensure!(t.pick < a[0] as u64);
        // The clock exports whole microseconds. An immediate refusal can
        // finish in the same tick. Retain that sample with its measured 0.
        if t.cpu == 0 {
            ensure!(
                r[4].is_string() && r[2] == 0 && t.worlds == 0 && t.pick == 0 && r[8].is_null(),
                "zero CPU on nonempty trial {i}/{rev}/{j}"
            );
        }
        if t.ok {
            ensure!((a[2] as u64..=a[3] as u64).contains(&t.worlds) && t.pick < num(&r[2])?);
        }
        trials.push(t);
    }
    Ok(trials)
}

#[derive(Default)]
struct Detail {
    count: usize,
    elapsed: u64,
    steps: u64,
    complete: usize,
    changed: usize,
    joint: usize,
    swapped: usize,
    outside_six: usize,
    qualify: usize,
    override_lost: usize,
    added: usize,
    replaced: usize,
}
impl Detail {
    fn observe(&mut self, t: &Trial, other: &Trial) {
        self.count += 1;
        self.elapsed += t.cpu;
        self.steps += t.steps;
        if !t.ok {
            return;
        }
        self.complete += 1;
        self.changed += usize::from(t.pick > 0);
        self.outside_six += usize::from(t.pick >= 6);
        if !other.ok {
            return;
        }
        self.joint += 1;
        self.swapped += usize::from(t.pick != other.pick);
        self.qualify += usize::from(other.pick > 0);
        self.override_lost += usize::from(other.pick > 0 && t.pick == 0);
        self.added += usize::from(other.pick == 0 && t.pick > 0);
        self.replaced += usize::from(other.pick > 0 && t.pick > 0 && t.pick != other.pick);
    }
    fn report(&self) -> V {
        json!({"attempts":self.count,"cpu_us":self.elapsed,"steps":self.steps,"complete":self.complete,"changed":self.changed,
        "picked_below_sixth":self.outside_six,"joint":self.joint,"different":self.swapped,"other_overrides":self.qualify,
        "override_lost":self.override_lost,"override_added":self.added,"override_replaced":self.replaced})
    }
}

// Some matches contain unusually expensive board states. Drop a complete
// four-start deal from both sides of the ratio to measure its influence.
fn leave_one_out(t: &[u64], base: &[u64]) -> Check<(f64, f64, f64)> {
    ensure!(t.len() == base.len() && t.len() >= 2);
    let total: u64 = t.iter().sum();
    let reference: u64 = base.iter().sum();
    ensure!(total > 0 && base.iter().all(|&b| b < reference));
    let mut low = f64::INFINITY;
    let mut high = 0.0_f64;
    let mut largest = 0u64;
    for (&x, &b) in t.iter().zip(base) {
        let ratio = (total - x) as f64 / (reference - b) as f64;
        low = low.min(ratio);
        high = high.max(ratio);
        largest = largest.max(x);
    }
    Ok((low, high, 100. * largest as f64 / total as f64))
}

pub(super) fn report(root: &Path, out: &Path, arms: &[Arm], matrix: &str, binary: &V) -> Check<()> {
    let cost = root.join("cost");
    let done = read(&cost.join("complete.json"))?;
    let layout = read(&cost.join("layout.json"))?;
    let receipt = read(&cost.join("fleet.json"))?;
    ensure!(
        done["games"] == 0
            && done["positions"] == 2048
            && done["id"] == receipt["id"]
            && receipt["dynamic_scoring"] != true
            && receipt["files"]["bin/belief-search"] == *binary
            && layout["matrix"] == matrix
            && layout["cost"] == true
            && layout["settings"]["effort"]["arms"] == json!(arms),
        "incomplete timing request"
    );
    let mut sample = replay_sample(&root.join("calibration"))?;
    let mut detail: BTreeMap<(usize, usize, &str), Detail> = BTreeMap::new();
    let mut counts = BTreeMap::new();
    let mut unique = BTreeSet::new();
    let m = arms.len();
    let mut cpu = vec![[0u64; BLOCKS]; m + 2];
    let mut games = BTreeSet::new();
    let games_path = cost.join("arm-00/games.jsonl");
    for line in BufReader::new(fs::File::open(&games_path)?).lines() {
        let r: V = serde_json::from_str(&line?)?;
        let i = num(&r["index"])? as usize;
        ensure!(i < N && games.insert(i));
        unique.insert(i / 4);
        for p in array(&r["positions"])? {
            let rev = num(&p["revision"])?;
            let (transcript, a) = sample
                .remove(&(i, rev))
                .context("duplicate or unexpected sample")?;
            ensure!(r["transcript"] == transcript);
            let trials = parse_trials(&p["trials"], arms, &a, i, rev)?;
            let avail = num(&p["available"])?;
            *counts.entry(avail).or_insert(0usize) += 1;
            let kind = phase(string(&a["phase"])?);
            let when = stage(num(&a["turn"])?);
            for (j, t) in trials.iter().enumerate() {
                ensure!(t.pick < avail);
                cpu[j][i / 4] += t.cpu;
                for key in ["all", kind, when] {
                    detail
                        .entry((j, 0, key))
                        .or_default()
                        .observe(t, &trials[0]);
                }
                if j >= m {
                    continue;
                }
                let [n, d, k, max] = arms[j];
                if max > k {
                    let fixed = arms
                        .iter()
                        .position(|&arm| arm == [n, d, k, k])
                        .context("paired initial K")?;
                    detail
                        .entry((j, fixed, "all"))
                        .or_default()
                        .observe(t, &trials[fixed]);
                    if t.ok && t.worlds > k as u64 {
                        detail
                            .entry((j, fixed, "extended"))
                            .or_default()
                            .observe(t, &trials[fixed]);
                    }
                }
            }
        }
    }
    ensure!(sample.is_empty(), "missing timing roots");
    let bootstrap = Bootstrap::new(BLOCKS);
    let seconds = |j: usize| cpu[j].iter().map(|&x| x as f64 / 1e6).collect::<Vec<_>>();
    let base = seconds(0);
    let denom = bootstrap.means(&base);
    let mut totals = vec![];
    let repeat = seconds(m).iter().sum::<f64>();
    let mut sensitivity = BufWriter::new(fs::File::create(out.join("cost-sensitivity.csv"))?);
    writeln!(
        sensitivity,
        "id,cost_x,using_repeat_control_x,leave_one_deal_low_x,leave_one_deal_high_x,largest_deal_share_pct"
    )?;
    for j in 0..m + 2 {
        let t = seconds(j);
        let sec = t.iter().sum::<f64>();
        let ratio = sec / base.iter().sum::<f64>();
        let (low, high, share) = leave_one_out(&cpu[j], &cpu[0])?;
        writeln!(
            sensitivity,
            "{j},{ratio:.6},{:.6},{low:.6},{high:.6},{share:.5}",
            sec / repeat
        )?;
        let draws: Vec<_> = bootstrap
            .means(&t)
            .iter()
            .zip(&denom)
            .map(|(a, b)| a / b)
            .collect();
        totals.push(json!({"id":j,"seconds":sec,"cost":ci(ratio,&draws),"decisions":detail[&(j,0,"all")].report()}));
    }
    sensitivity.flush()?;
    let mut f = BufWriter::new(fs::File::create(out.join("probes.csv"))?);
    writeln!(
        f,
        "id,reference,group,attempts,cpu_us,simulated_steps,complete,overrides,rank_above_six,joint,changed_pick,reference_overrides,lost,added,replaced"
    )?;
    for ((id, other, key), s) in detail {
        writeln!(
            f,
            "{id},{other},{key},{},{},{},{},{},{},{},{},{},{},{},{}",
            s.count,
            s.elapsed,
            s.steps,
            s.complete,
            s.changed,
            s.outside_six,
            s.joint,
            s.swapped,
            s.qualify,
            s.override_lost,
            s.added,
            s.replaced
        )?;
    }
    f.flush()?;
    save(
        &out.join("cost.json"),
        &json!({"timings_sha256":hash(&games_path)?,"games":games.len(),"deals":unique.len(),
        "positions":2048,"slots_through_16":counts,"repeated_control":m,"independent_control":m+1,"timings":totals}),
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn influence_removes_the_same_deal_from_both_timings() {
        let (lo, hi, share) = leave_one_out(&[6, 4, 0], &[3, 4, 0]).unwrap();
        assert_eq!((lo, hi, share), (1., 2., 60.));
        assert!(leave_one_out(&[2, 3], &[0, 5]).is_err());
    }

    #[test]
    fn zero_microseconds_requires_an_immediate_fallback() {
        let arms = [[6, 8, 6, 6]];
        let seed = rng::stream(rng::stream(42, 9), 15);
        let mut rows = [0, 1, 2];
        rows.sort_by_key(|j| rng::stream(seed, *j));
        let mut probes =
            json!(rows.map(|j| json!([j, 0, 0, 0, "unrepresented_zone", 0, 0, 0, null])));
        let base = json!({"width":0,"worlds":0,"failure":"unrepresented_zone","changed":false});
        let run = |r: &V| parse_trials(r, &arms, &base, 9, 15);
        assert!(run(&probes).is_ok());
        probes[rows.iter().position(|&x| x == 2).unwrap()] =
            json!([2, 0, 3, 6, null, 0, 0, 0, 133]);
        assert!(run(&probes).is_err());
    }

    #[test]
    fn repeat_preserves_decision_and_accepts_different_clocks() {
        let arms = [[6, 8, 6, 6]];
        let seed = rng::stream(rng::stream(42, 9), 15);
        let mut rows = [0, 1, 2];
        rows.sort_by_key(|j| rng::stream(seed, *j));
        let mut probes = json!(rows.map(|j| json!([j, 25 + j, 3, 6, null, 1, 0.15, 0.02, 152])));
        let base = json!({"width":3,"worlds":6,"work":{"steps":152},"changed":true});
        let run = |r: &V| parse_trials(r, &arms, &base, 9, 15);
        assert!(run(&probes).is_ok());
        probes[rows.iter().position(|&x| x == 1).unwrap()][5] = json!(0);
        assert!(run(&probes).is_err());
    }

    #[test]
    fn charge_failed_attempts_but_compare_only_joint_successes() {
        let proposal = Trial {
            cpu: 5,
            ok: true,
            pick: 0,
            worlds: 3,
            steps: 240,
        };
        let alternative = Trial {
            cpu: 19,
            ok: true,
            pick: 1,
            worlds: 12,
            steps: 360,
        };
        let failure = Trial {
            cpu: 7,
            ok: false,
            pick: 0,
            worlds: 0,
            steps: 0,
        };
        let mut summary = Detail::default();
        summary.observe(&failure, &alternative);
        summary.observe(&alternative, &proposal);
        summary.observe(&proposal, &alternative);
        summary.observe(&alternative, &failure);
        assert_eq!(
            (summary.elapsed, summary.count, summary.complete),
            (50, 4, 3)
        );
        assert_eq!(
            (
                summary.joint,
                summary.swapped,
                summary.added,
                summary.override_lost
            ),
            (2, 2, 1, 1)
        );
    }
}
