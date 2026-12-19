//! Each replicate draws mirrored four-game deals. A failed game is
//! unavailable for the blunder metric and cannot contribute a zero.
use super::{Result, records};
#[allow(dead_code)]
#[path = "../../../../native/belief-search/src/rng.rs"]
mod rng;
use serde_json::{Value, json};
use std::{collections::BTreeMap, fs, ops::AddAssign, path::Path};

#[derive(Clone, Copy, Default)]
struct Group {
    games: u64,
    flags: [u64; 2],
    clean: [u64; 2],
    actions: [u64; 2],
}
impl AddAssign for Group {
    fn add_assign(&mut self, rhs: Self) {
        self.games += rhs.games;
        for k in 0..2 {
            self.flags[k] += rhs.flags[k];
            self.clean[k] += rhs.clean[k];
            self.actions[k] += rhs.actions[k];
        }
    }
}
impl Group {
    fn stats(self) -> [f64; 6] {
        let n = self.games as f64;
        let [a, b] = self.flags.map(|k| k as f64 / n);
        [
            a,
            b,
            b - a,
            1. - b / a,
            (self.clean[1] as f64 - self.clean[0] as f64) / n,
            1000.
                * (self.flags[1] as f64 / self.actions[1] as f64
                    - self.flags[0] as f64 / self.actions[0] as f64),
        ]
    }
}
fn intervals(blocks: &[Group]) -> Result<Value> {
    let mut rng = rng::Rng::seeded(42);
    let mut total = Group::default();
    for &b in blocks {
        total += b
    }
    if total.games == 0 {
        return Err("no scored pairs".into());
    }
    let mut samples: [Vec<f64>; 6] = std::array::from_fn(|_| Vec::with_capacity(5000));
    for _ in 0..5000 {
        let mut d = Group::default();
        for _ in 0..blocks.len() {
            d += blocks[rng.index(blocks.len())]
        }
        for (v, x) in samples.iter_mut().zip(d.stats()) {
            if x.is_finite() {
                v.push(x);
            }
        }
    }
    let point = total.stats();
    let ci: Vec<_> = samples
        .iter_mut()
        .enumerate()
        .map(|(i, v)| {
            v.sort_unstable_by(f64::total_cmp);
            if v.is_empty() {
                Value::Null
            } else {
                json!([point[i], v[v.len() / 40], v[v.len() - 1 - v.len() / 40]])
            }
        })
        .collect();
    Ok(
        json!({"games":total.games,"flags":total.flags,"clean":total.clean,"base_rate":ci[0],"search_rate":ci[1],
            "change":ci[2],"relative_reduction":ci[3],"zero_game_change":ci[4],"actions":total.actions,
            "per_1000_action_change":ci[5]}),
    )
}
fn matched(control: &[Value], arm: &[Value], other: bool) -> Result<Value> {
    let mut totals = vec![Group::default(); arm.len() / 4];
    let mut types = BTreeMap::new();
    let (mut better, mut worse, mut unchanged) = (0, 0, 0);
    for (i, b) in arm.iter().enumerate() {
        let a = if other { b } else { &control[i] };
        if a["status"] == "unfinished" || b["status"] == "unfinished" {
            continue;
        }
        let mut pair = Group {
            games: 1,
            ..Group::default()
        };
        for (k, row) in [a, b].into_iter().enumerate() {
            let seat = (i % 2) ^ usize::from(k == 0 && other);
            for e in row["blunders"]["events"]
                .as_array()
                .ok_or("missing events")?
            {
                if e["seat"] != ["P0", "P1"][seat] {
                    continue;
                }
                let name = e["kind"].as_str().ok_or("missing type")?;
                types.entry(name).or_insert([0u64; 2])[k] += 1;
                pair.flags[k] += 1;
            }
            pair.clean[k] = u64::from(pair.flags[k] == 0);
            pair.actions[k] = row["policy_actions"][seat].as_u64().ok_or("actions")?;
        }
        match pair.flags[1].cmp(&pair.flags[0]) {
            std::cmp::Ordering::Less => better += 1,
            std::cmp::Ordering::Greater => worse += 1,
            _ => unchanged += 1,
        }
        totals[i / 4] += pair;
    }
    let mut out = intervals(&totals)?;
    out["by_kind"] = json!(types);
    out["fewer_same_more"] = json!([better, unchanged, worse]);
    out["deals_with_evidence"] = json!(totals.iter().filter(|b| b.games > 0).count());
    Ok(out)
}
pub(super) fn compare(control: &Path, arm: &Path, out: &Path) -> Result<()> {
    let mut streams = vec![];
    let mut hash = None;
    for dir in [control, arm] {
        let meta: Value = serde_json::from_slice(&fs::read(dir.join("result.json"))?)?;
        let panel = &meta["panel"];
        let checks = panel["schedule"].as_str().ok_or("schedule")?;
        if hash
            .replace(checks.to_string())
            .is_some_and(|h| h != checks)
            || meta["metrics"]["version"] != 7
            || meta["metrics"]["coverage"]["unavailable_games"] != 0
        {
            return Err("incompatible schedules or incomplete v7 evidence".into());
        }
        let rows = records(&dir.join("evidence.jsonl"))?;
        if rows.len() % 4 != 0 || meta["metrics"]["coverage"]["scheduled_games"] != rows.len() {
            return Err("incomplete deal".into());
        }
        for (i, row) in rows.iter().enumerate() {
            if row["index"] != i || row["block"] != i / 4 || row["learner_seat"] != i % 2 {
                return Err("out of order".into());
            }
            if row["status"] != "unfinished" {
                super::audit::decode(row)?;
            }
        }
        streams.push(rows);
    }
    let (a, b) = (&streams[0], &streams[1]);
    if a.len() != b.len() {
        return Err("different number of scheduled games".into());
    }
    let mut mirror = 0u32;
    for p in a.as_chunks::<2>().0 {
        if p.iter().any(|r| r["status"] == "unfinished") {
            continue;
        }
        if ["blunders", "policy_actions", "transcript", "future_draws"]
            .iter()
            .any(|k| p[0][*k] != p[1][*k])
            || p.iter().any(|r| r["changed"] != 0)
        {
            return Err("control does not reproduce on swapping learner seats".into());
        }
        mirror += 1;
    }
    let result = json!({"scheduled":a.len(),"deals":a.len()/4,"schedule":hash,"control_mirrors_checked":mirror,
        "order":"reference, search. Change = search minus reference.","replicates":5000,"seed":42,
        "same_seat":matched(a,b,false)?,"opposing_seat_in_search_game":matched(a,b,true)?});
    let mut file = fs::File::create_new(out)?;
    serde_json::to_writer_pretty(&mut file, &result)?;
    println!("{result}");
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn skip_unfinished_keep_clean_and_group_seats() {
        fn row(i: usize, count: usize) -> Value {
            json!({"status":"win","blunders":{"events":vec![json!({"seat":(["P0","P1"][i%2]),"kind":"test"});count]},"policy_actions":[10,10]})
        }
        let mut a: Vec<_> = (0..4).map(|i| row(i, 1)).collect();
        let b: Vec<_> = (0..4).map(|i| row(i, usize::from(i == 1))).collect();
        a[3]["status"] = json!("unfinished");
        let delta = matched(&a, &b, false).unwrap();
        assert_eq!(delta["games"], 3);
        assert_eq!(delta["flags"], json!([3, 1]));
        assert_eq!(delta["clean"], json!([0, 2]));
        assert_eq!(delta["change"][0], delta["change"][1]);
        assert_eq!(delta["change"][0], delta["change"][2]);
        let same = matched(&a, &b, true).unwrap();
        assert_eq!(same["flags"], json!([0, 1]));
        assert_eq!(same["games"], 4);
        assert!(same["relative_reduction"].is_null());
    }
}
