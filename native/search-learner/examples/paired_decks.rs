//! Compare players piloting the same lists in a completed four-way Control panel.
//! A matchup can contribute to two families. Mirrors stay in one bootstrap unit.
use serde::Deserialize;
use std::{
    collections::BTreeMap,
    env, fs,
    io::{BufRead, BufReader},
    path::Path,
};
type Result<T> = std::result::Result<T, Box<dyn std::error::Error>>;
#[allow(dead_code)]
#[path = "../../belief-search/src/rng.rs"]
mod rng;

#[derive(Clone, Deserialize)]
struct Deal {
    index: usize,
    block_id: usize,
    learner_seat: usize,
    starting_player: String,
    decks: [String; 2],
    deck_variants: [String; 2],
    seed: u64,
}

#[derive(Deserialize)]
struct Game {
    index: usize,
    outcome: String,
}

#[derive(Default, Copy, Clone, Debug)]
struct Pair {
    n: [usize; 2],
    points: [f64; 2],
    unfinished: [usize; 2],
}
impl Pair {
    fn add(&mut self, other: Self) {
        for i in 0..2 {
            self.n[i] += other.n[i];
            self.points[i] += other.points[i];
            self.unfinished[i] += other.unfinished[i];
        }
    }
    fn gap(&self) -> f64 {
        (self.points[0] - self.points[1]) / self.n[0] as f64
    }
}

fn block(deals: &[Deal], games: &[Game], base: usize) -> Result<BTreeMap<String, Pair>> {
    let mut sums = BTreeMap::<String, Pair>::new();
    let mut seen = [[false; 2]; 2];
    if deals.len() != 4 || games.len() != 4 {
        return Err("incomplete block".into());
    }
    for (i, (d, g)) in deals.iter().zip(games).enumerate() {
        let first = match d.starting_player.as_str() {
            "P0" => 0,
            "P1" => 1,
            _ => return Err("unknown starting seat".into()),
        };
        if d.index != base + i
            || d.index != g.index
            || d.block_id != base / 4
            || d.seed != deals[0].seed
            || d.deck_variants != deals[0].deck_variants
            || d.decks != deals[0].decks
            || d.learner_seat > 1
            || std::mem::replace(&mut seen[d.learner_seat][first], true)
        {
            return Err(format!("unmatched deal at {}", base + i).into());
        }
        let score = match g.outcome.as_str() {
            "win" => 1.,
            "loss" => 0.,
            "draw" | "unfinished" => 0.5,
            _ => return Err("unknown game outcome".into()),
        };
        for (arm, points) in [score, 1. - score].into_iter().enumerate() {
            let family = d.decks[d.learner_seat ^ arm]
                .split_once(" / ")
                .ok_or("missing deck family")?
                .0;
            if family.is_empty() || family == "All" || family.contains([',', '\n', '\r']) {
                return Err("invalid deck family".into());
            }
            for name in ["All", family] {
                let pair = sums.entry(name.into()).or_default();
                pair.n[arm] += 1;
                pair.points[arm] += points;
                pair.unfinished[arm] += usize::from(g.outcome == "unfinished");
            }
        }
    }
    Ok(sums)
}

fn summarize(pairs: &[Pair]) -> Result<(Pair, [f64; 2])> {
    if pairs.is_empty() || pairs.iter().any(|p| p.n[0] == 0 || p.n[0] != p.n[1]) {
        return Err("unbalanced sample".into());
    }
    let mut total = Pair::default();
    for pair in pairs {
        total.add(*pair);
    }
    let mut rng = rng::Rng::seeded(42);
    let mut reps = Vec::with_capacity(5000);
    for _ in 0..5000 {
        let mut drawn = Pair::default();
        for _ in pairs {
            drawn.add(pairs[rng.index(pairs.len())]);
        }
        reps.push(drawn.gap());
    }
    reps.sort_unstable_by(f64::total_cmp);
    Ok((total, [reps[125], reps[4874]]))
}

fn report(root: &Path) -> Result<String> {
    use std::fmt::Write;
    let mut csv = String::from(
        "round,games,family,deals,games_per_player,trained,control,gap,gap_low,gap_high,trained_unfinished,control_unfinished\n",
    );
    for round in [5, 25, 50, 75, 100, 125] {
        let dir = root.join(format!("round-{round:03}"));
        if !dir.join("receipt.json").try_exists()? {
            break;
        }
        let rec: serde_json::Value = serde_json::from_slice(&fs::read(dir.join("receipt.json"))?)?;
        let panel = dir.join("control");
        let deals: Vec<Deal> = serde_json::from_slice(&fs::read(panel.join("schedule.json"))?)?;
        let mut rows = Vec::<Game>::new();
        for line in BufReader::new(fs::File::open(panel.join("games.jsonl"))?).lines() {
            rows.push(serde_json::from_str(&line?)?);
        }
        rows.sort_unstable_by_key(|x| x.index);
        if rec["round"] != round
            || rec["total"] != round * 800
            || rec["control"]["results"]["games"] != rows.len()
            || rows.len() != deals.len()
            || rows.is_empty()
            || !rows.len().is_multiple_of(4)
        {
            return Err("receipt disagrees with game counts".into());
        }
        let mut groups = BTreeMap::<String, Vec<Pair>>::new();
        for (j, (d, g)) in deals.chunks_exact(4).zip(rows.chunks_exact(4)).enumerate() {
            for (name, pair) in block(d, g, j * 4)? {
                groups.entry(name).or_default().push(pair);
            }
        }
        for (name, pairs) in groups {
            let (t, [lo, hi]) = summarize(&pairs)?;
            let n = t.n[0];
            if name == "All" {
                let trusted = &rec["control"]["score_and_95pct"];
                for (i, d) in [t.gap(), lo, hi].into_iter().enumerate() {
                    if ((1. + d) * 0.5 - trusted[i].as_f64().ok_or("missing interval")?).abs()
                        > 1e-9
                    {
                        return Err("cannot reproduce overall interval".into());
                    }
                }
            }
            writeln!(
                csv,
                "{round},{},{name},{},{n},{:.8},{:.8},{:.8},{lo:.8},{hi:.8},{},{}",
                round * 800,
                pairs.len(),
                t.points[0] / n as f64,
                t.points[1] / n as f64,
                t.gap(),
                t.unfinished[0],
                t.unfinished[1]
            )?;
        }
    }
    Ok(csv)
}

fn main() -> Result<()> {
    let root = env::args_os()
        .nth(1)
        .ok_or("usage: paired_decks RUN_DIRECTORY")?;
    print!("{}", report(Path::new(&root))?);
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn mirrors_keep_full_deal_weight_and_unfinished_scores() {
        let mut d: Vec<_> = (0..4)
            .map(|i| Deal {
                index: i,
                block_id: 0,
                learner_seat: i % 2,
                starting_player: format!("P{}", i / 2),
                seed: 9,
                deck_variants: ["a".into(), "b".into()],
                decks: ["Aggro / A".into(), "Control / B".into()],
            })
            .collect();
        let g: Vec<_> = ["win", "loss", "win", "unfinished"]
            .into_iter()
            .enumerate()
            .map(|(index, r)| Game {
                index,
                outcome: r.into(),
            })
            .collect();
        let split = block(&d, &g, 0).unwrap();
        assert_eq!(split["Aggro"].points, [2., 1.5]);
        assert_eq!(split["Control"].points, [0.5, 0.]);
        assert_eq!(split["Control"].unfinished, [1, 0]);
        for row in &mut d {
            row.decks[1] = "Aggro / B".into();
        }
        let mirror = block(&d, &g, 0).unwrap();
        assert_eq!(mirror.len(), 2);
        assert_eq!(mirror["Aggro"].n, [4, 4]);
        assert_eq!(summarize(&[mirror["Aggro"]]).unwrap().1, [0.25; 2]);
        d[2].starting_player = "P0".into();
        assert!(block(&d, &g, 0).is_err());
    }
}
