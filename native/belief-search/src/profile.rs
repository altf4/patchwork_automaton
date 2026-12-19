//! Low-volume profiling on the same deterministic stream as the smoke
//! test. There is no instrumentation or clock call in the ordinary actor.
use crate::{
    Result,
    actor::Scratch,
    encoder::Record,
    net::Weights,
    play::{Event, LIMIT, Pilot, catch_engine},
    policy::Policy,
    schedule::Catalog,
};
use serde::Serialize;
use std::{collections::BTreeMap, path::Path, time::Instant};

#[derive(Default, Serialize)]
struct Bin {
    calls: u64,
    options: u64,
    input_ns: u64,
    inference_ns: u64,
}
#[derive(Default, Serialize)]
struct Timings {
    observed: u64,
    observe_ns: u64,
    prepare_ns: u64,
    payments: u64,
    primitives: u64,
    payment_ns: u64,
    submit_ns: u64,
    by_input: BTreeMap<String, Bin>,
    status: BTreeMap<String, usize>,
    seconds: f64,
}
pub fn run(dir: &Path, catalog: &Path, n: usize, pinned: bool) -> Result<()> {
    if !(1..=500).contains(&n) {
        return Err("profile game count".into());
    }
    let mut model = Policy::load(dir, &mut Weights::read(dir)?)?;
    model.pinned = pinned;
    let sets = Catalog::read(catalog)?;
    let mut scratch = Scratch::default();
    let mut stats = Timings::default();
    let start = Instant::now();
    for deal in sets.sample(0x736d6f6b6531, n).iter().step_by(4) {
        let (mut g, _) = sets.start(deal)?;
        let mut pilot = Pilot::new(deal.seed);
        let status = catch_engine(|| {
            while let Some(actor) = g.actor() {
                let t = Instant::now();
                let v = g.observe(actor);
                stats.observe_ns += t.elapsed().as_nanos() as u64;
                stats.observed += 1;
                let t = Instant::now();
                let mut m = match pilot.prepare(
                    &mut g,
                    &v,
                    &model,
                    &mut scratch,
                    false,
                    LIMIT.saturating_sub(pilot.stats.steps),
                )? {
                    Event::Paid(span) => {
                        stats.payment_ns += t.elapsed().as_nanos() as u64;
                        stats.payments += 1;
                        stats.primitives += u64::from(span.steps);
                        continue;
                    }
                    Event::Choice(m) => m,
                };
                stats.prepare_ns += t.elapsed().as_nanos() as u64;
                if m.needs_scores() {
                    let t = Instant::now();
                    let r = model.record(&v, &[], &m.actions)?;
                    let input = t.elapsed().as_nanos() as u64;
                    let tag = if matches!(r, Record::Direct(_)) {
                        "typed"
                    } else {
                        "reference"
                    };
                    let t = Instant::now();
                    let scores = model.actor.forward(&r, &mut scratch);
                    let inference = t.elapsed().as_nanos() as u64;
                    let bin = stats
                        .by_input
                        .entry(format!("{tag}_{}", v.decision))
                        .or_default();
                    bin.input_ns += input;
                    bin.inference_ns += inference;
                    bin.calls += 1;
                    bin.options += m.actions.len() as u64;
                    pilot.select(&mut m, &scores, false)?;
                }
                let t = Instant::now();
                pilot.submit(&mut g, &v, &m, &m.actions[m.base])?;
                stats.submit_ns += t.elapsed().as_nanos() as u64;
            }
            Ok(())
        });
        *stats
            .status
            .entry(status.err().unwrap_or_else(|| "completed".into()))
            .or_default() += 1;
    }
    stats.seconds = start.elapsed().as_secs_f64();
    println!("{}", serde_json::to_string(&stats).unwrap());
    Ok(())
}
