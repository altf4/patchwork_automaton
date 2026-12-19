//! Offline forward-chaining check. Durations stay fixed as games move
//! between hosts; this cannot predict changes to dynamic thread allocation.
#[allow(dead_code)]
#[path = "../src/priority.rs"]
mod priority;
#[allow(dead_code)]
#[path = "../../belief-search/src/fleet_wire.rs"]
mod wire;

use anyhow::{Context, Result, ensure};
use priority::History;
use serde_json::{Value, json};
use std::{collections::VecDeque, env, fs, path::Path};
fn save(path: &Path, v: &Value) -> Result<()> {
    Ok(serde_json::to_writer_pretty(
        fs::File::create_new(path)?,
        v,
    )?)
}
struct Host {
    n: usize,
    active: bool,
    busy: usize,
    available: Vec<f64>,
    last: f64,
}
// Remove any pair overhang from the measured service times. A pair
// dispatched to a machine with a single idle CPU queues its second game.
fn service(h: &History) -> Result<Vec<f64>> {
    let mut free: Vec<_> = h.workers.iter().map(|(n, t, _)| vec![*t; *n]).collect();
    let mut ids: Vec<_> = (0..h.games.len()).collect();
    ids.sort_by(|&i, &j| h.games[i].start.total_cmp(&h.games[j].start));
    let mut secs = vec![0.; ids.len()];
    for i in ids {
        let g = &h.games[i];
        let soon = free[g.host]
            .iter_mut()
            .min_by(|a, b| a.total_cmp(b))
            .unwrap();
        let start = g.start.max(*soon);
        secs[i] = g.end - start;
        ensure!(secs[i] > 0., "nonpositive service time");
        *soon = g.end;
    }
    Ok(secs)
}
fn metrics(t0: f64, mut arrivals: Vec<f64>, hours: f64) -> Value {
    arrivals.sort_by(f64::total_cmp);
    let stop = arrivals.last().unwrap();
    let tail = stop - arrivals[(arrivals.len() * 99).div_ceil(100) - 1];
    json!({"span":stop-t0,"tail":tail,"hours":hours})
}
fn simulate(h: &History, t0: f64, dt: &[f64], scores: &[u64]) -> Result<Value> {
    let target = h.request["target"].as_u64().unwrap() as usize;
    let mut q: VecDeque<Vec<usize>> = (0..target).step_by(2).map(|i| vec![i, i + 1]).collect();
    let sort = |q: &mut VecDeque<Vec<usize>>| {
        if !scores.is_empty() {
            q.make_contiguous().sort_by_key(|g| {
                (
                    std::cmp::Reverse(g.iter().map(|&i| scores[i]).max().unwrap()),
                    g[0],
                )
            });
        }
    };
    sort(&mut q);
    let mut next = target;
    let mut hosts: Vec<_> = h
        .workers
        .iter()
        .map(|(n, t, _)| Host {
            n: *n,
            active: false,
            busy: 0,
            available: vec![*t; *n],
            last: *t,
        })
        .collect();
    let mut events: Vec<(f64, usize, Option<usize>)> = h
        .workers
        .iter()
        .enumerate()
        .map(|(k, (_, t, _))| (*t, k, None))
        .collect();
    let mut arrivals = Vec::new();
    while !events.is_empty() {
        let earliest = events
            .iter()
            .enumerate()
            .min_by(|(_, a), (_, b)| a.0.total_cmp(&b.0))
            .unwrap()
            .0;
        let (t, k, i) = events.swap_remove(earliest);
        let host = &mut hosts[k];
        if let Some(i) = i {
            arrivals.push(t);
            host.busy -= 1;
            host.last = t;
            if h.games[i].rejected {
                q.push_back(vec![next]);
                next += 1;
                sort(&mut q);
            }
        } else {
            host.active = true;
        }
        for (k, s) in hosts.iter_mut().enumerate().filter(|(_, s)| s.active) {
            while s.busy < s.n
                && let Some(g) = q.pop_front()
            {
                for j in g {
                    let soon = s
                        .available
                        .iter_mut()
                        .min_by(|a, b| a.total_cmp(b))
                        .unwrap();
                    *soon = soon.max(t) + dt[j];
                    s.busy += 1;
                    events.push((*soon, k, Some(j)));
                }
            }
            if s.busy == 0 {
                s.active = false;
            }
        }
    }
    ensure!(
        next == h.games.len() && arrivals.len() == next,
        "incomplete simulation"
    );
    let hours = hosts
        .iter()
        .zip(&h.workers)
        .map(|(s, (_, t, _))| (s.last - t) * s.n as f64 / 3600.)
        .sum();
    Ok(metrics(t0, arrivals, hours))
}
fn main() -> Result<()> {
    let args: Vec<_> = env::args().collect();
    let root = Path::new(
        args.get(1)
            .context("priority_backtest RELAY_DIR [round indices-to-rank]")?,
    );
    let data = priority::history(root, usize::MAX)?;
    ensure!(data.len() >= 2, "not enough eligible batches");
    for (i, h) in data.iter().enumerate().skip(1) {
        let n = priority::round(&h.request).unwrap();
        if args.len() > 2 && args[2] != n.to_string() {
            continue;
        }
        let p = priority::predict(&h.request, &data[..i])?;
        let scores: Vec<u64> = serde_json::from_value(p["scores"].clone())?;
        if let Some(count) = args.get(3) {
            let limit = count.parse::<usize>()?;
            ensure!(
                limit.is_multiple_of(2) && limit <= scores.len(),
                "invalid subset"
            );
            let ids: Vec<_> = p["ordered_pairs"]
                .as_array()
                .unwrap()
                .iter()
                .map(|n| n.as_u64().unwrap() as usize)
                .filter(|&x| x < limit)
                .flat_map(|k| [k, k + 1])
                .collect();
            ensure!(ids.len() == limit, "missing starts");
            println!("{}", json!(ids));
            continue;
        }
        let dt = service(h)?;
        let t0 = h
            .workers
            .iter()
            .map(|s| s.1)
            .min_by(f64::total_cmp)
            .unwrap();
        let hours = h
            .workers
            .iter()
            .enumerate()
            .map(|(k, (cpus, t, _))| {
                let end = h
                    .games
                    .iter()
                    .filter(|g| g.host == k)
                    .map(|g| g.end)
                    .fold(*t, f64::max);
                (end - t) * (*cpus as f64) / 3600.
            })
            .sum();
        let measured = metrics(t0, h.games.iter().map(|g| g.end).collect(), hours);
        let fifo = simulate(h, t0, &dt, &[])?;
        let ranked = simulate(h, t0, &dt, &scores)?;
        println!(
            "{}",
            json!({"n":n,"history":p["history"].as_array().unwrap().len(),"dynamic":h.request["dynamic_scoring"]==true,
        "digest":p["order_sha256"],"actual":measured,"fifo":fifo,"ranked":ranked})
        );
    }
    Ok(())
}
