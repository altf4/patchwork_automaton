//! Export same-menu combat counters from accepted self-play rounds only.
//! Read the observer's compressed starts without loading models or replays.
use flate2::read::MultiGzDecoder;
use serde::Deserialize;
use std::{
    env,
    fs::{self, File},
    io::{BufRead, BufReader},
    path::Path,
};

type Result<T> = std::result::Result<T, Box<dyn std::error::Error>>;

#[derive(Deserialize)]
struct Deal {
    index: usize,
    seed: u64,
    decks: [String; 2],
    deck_variants: [String; 2],
}

#[derive(Deserialize)]
struct Start {
    index: usize,
    seed: u64,
    decks: [String; 2],
    error: Option<String>,
    reward: Option<i8>,
    seats: Option<[Seat; 2]>,
    controller: Option<Controller>,
}

#[derive(Deserialize)]
struct Controller {
    taps: u64,
    turns: u64,
}

#[derive(Deserialize)]
struct Seat {
    open_attacks: Attacks,
}

#[derive(Default, Deserialize)]
struct Attacks {
    opportunities: u64,
    searched: u64,
    baseline_attacks: u64,
    submitted_attacks: u64,
    stopped: u64,
    started: u64,
}

impl Attacks {
    fn add(&mut self, a: &Self) -> Result<()> {
        if a.baseline_attacks > a.opportunities
            || a.searched > a.opportunities
            || a.stopped > a.baseline_attacks
            || a.started > a.opportunities - a.baseline_attacks
            || a.submitted_attacks != a.baseline_attacks - a.stopped + a.started
        {
            return Err("inconsistent attack counts".into());
        }
        self.opportunities += a.opportunities;
        self.searched += a.searched;
        self.baseline_attacks += a.baseline_attacks;
        self.submitted_attacks += a.submitted_attacks;
        self.stopped += a.stopped;
        self.started += a.started;
        Ok(())
    }
}

#[derive(Default)]
struct Totals {
    starts: usize,
    finished: usize,
    taps: u64,
    turns: u64,
    all: Attacks,
    aggro: Attacks,
}

fn summarize(input: impl BufRead, schedule: &[Deal]) -> Result<Totals> {
    let mut counts = Totals::default();
    for (i, line) in input.lines().enumerate() {
        let g: Start = serde_json::from_str(&line?)?;
        let d = schedule.get(i).ok_or("missing deal")?;
        if i != g.index || i != d.index || d.seed != g.seed || d.deck_variants != g.decks {
            return Err(format!("wrong deal for start {i}").into());
        }
        counts.starts += 1;
        match (g.error, g.reward) {
            (Some(_), None) => continue,
            (None, Some(-1..=1)) => (),
            _ => return Err(format!("invalid outcome for start {i}").into()),
        }
        let controller = g.controller.ok_or("missing controller")?;
        counts.taps += controller.taps;
        counts.turns += controller.turns;
        counts.finished += 1;
        for (seat, name) in g.seats.ok_or("missing seats")?.iter().zip(&d.decks) {
            counts.all.add(&seat.open_attacks)?;
            if name.starts_with("Aggro / ") {
                counts.aggro.add(&seat.open_attacks)?;
            }
        }
    }
    Ok(counts)
}

fn export(root: &Path) -> Result<String> {
    use std::fmt::Write;
    let mut out = String::from(
        "round,games,finished,starts,turns,autotap_dispatches,group,menus,searched,proposed,submitted,canceled,added\n",
    );
    let mut total = 0;
    for round in 1usize.. {
        let dir = root.join(format!("round-{round:03}"));
        let receipt = dir.join("receipt.json");
        if !receipt.try_exists()? {
            if total == 0 {
                return Err("no accepted rounds".into());
            }
            break;
        }
        let r: serde_json::Value = serde_json::from_slice(&fs::read(receipt)?)?;
        let schedule: Vec<Deal> = serde_json::from_slice(&fs::read(dir.join("schedule.json"))?)?;
        let raw = File::open(dir.join("starts.jsonl.gz"))?;
        let c = summarize(BufReader::new(MultiGzDecoder::new(raw)), &schedule)?;
        total += c.finished;
        if r["round"] != round
            || r["total"] != total
            || r["collection"]["finished"] != c.finished
            || r["collection"]["starts"] != c.starts
        {
            return Err(format!("round {round} disagrees with the receipt").into());
        }
        for (label, a) in [("all", c.all), ("aggro", c.aggro)] {
            writeln!(
                out,
                "{round},{total},{},{},{},{},{label},{},{},{},{},{},{}",
                c.finished,
                c.starts,
                c.turns,
                c.taps,
                a.opportunities,
                a.searched,
                a.baseline_attacks,
                a.submitted_attacks,
                a.stopped,
                a.started
            )?;
        }
    }
    Ok(out)
}

fn main() -> Result<()> {
    let args = env::args_os().skip(1).collect::<Vec<_>>();
    let [dir] = &args[..] else {
        return Err("usage: behavior RUN_DIRECTORY".into());
    };
    print!("{}", export(Path::new(dir))?);
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    #[test]
    fn uses_both_seats_and_skips_rejected_starts() {
        let schedule: Vec<_> = (0..2)
            .map(|index| Deal {
                index,
                seed: 3,
                decks: ["Midrange / A".into(), "Aggro / B".into()],
                deck_variants: ["a".into(), "b".into()],
            })
            .collect();
        let g = json!({"index":0,"seed":3,"decks":["a","b"],"reward":0,
        "controller":{"taps":4,"turns":9},
        "seats":[
            {"open_attacks":{"opportunities":1,"searched":1,"baseline_attacks":0,"submitted_attacks":1,"started":1,"stopped":0}},
            {"open_attacks":{"opportunities":3,"searched":2,"baseline_attacks":3,"submitted_attacks":2,"started":0,"stopped":1}}
        ]});
        let bad = json!({"index":1,"seed":3,"decks":["a","b"],"error":"timeout"});
        let records = format!("{g}\n{bad}\n");
        let c = summarize(records.as_bytes(), &schedule).unwrap();
        assert_eq!((c.finished, c.starts, c.turns, c.taps), (1, 2, 9, 4));
        assert_eq!(
            (c.all.opportunities, c.all.submitted_attacks, c.all.started),
            (4, 3, 1)
        );
        assert_eq!(
            (c.aggro.opportunities, c.aggro.stopped, c.aggro.started),
            (3, 1, 0)
        );
        assert!(summarize(records.as_bytes(), &schedule[1..]).is_err());
    }

    #[test]
    fn rejects_impossible_switches() {
        let mut tally = Attacks::default();
        let mut a = Attacks {
            opportunities: 1,
            baseline_attacks: 1,
            ..Default::default()
        };
        assert!(tally.add(&a).is_err());
        a.stopped = 1;
        assert!(tally.add(&a).is_ok());
        a.started = 1;
        a.submitted_attacks = 1;
        assert!(tally.add(&a).is_err());
    }
}
