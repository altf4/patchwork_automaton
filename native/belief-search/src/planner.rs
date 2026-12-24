//! Belief search at a single live decision. No real Game, deal seed or
//! opposing registration is accepted. A report is returned only after a
//! complete paired comparison. The caller already holds the baseline.
use crate::{
    Result,
    actor::Scratch,
    assets::Core,
    candidates,
    history::Labels,
    play::{Menu, Pilot},
    policy::Batch,
    rng::stream,
    rollout::{self, Budget, Flat, Horizon, Line, Models},
    tree::{Edge, Tree, puct},
    value::Kind,
    world::Worlds,
};
use serde::{Deserialize, Serialize};
use std::{
    collections::BTreeMap,
    sync::{Arc, atomic::AtomicBool},
    time::{Duration, Instant},
};

const PAIRED: u64 = 0x70616972;
const OPTIMIZE: u64 = 0x6f7074;
const SCORE: u64 = 0x74657374;
const RECHECK: u64 = 0x636865636b;

#[derive(Serialize, Deserialize, Clone)]
#[serde(default, deny_unknown_fields)]
pub struct Config {
    pub width: usize,
    /// Total threads for a scoring pass, including the calling thread.
    /// Keep at one when running many concurrent matches.
    pub scoring_threads: usize,
    pub worlds: usize,
    pub max_worlds: usize,
    pub depth: u32,
    pub horizon: Horizon,
    pub steps: u32,
    pub time_ms: u64,
    /// Optional cumulative thinking allowance for this seat in a game turn.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub turn_time_ms: Option<u64>,
    /// Complete this depth on all arms and worlds before the target depth.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub insurance_depth: Option<u32>,
    pub model: Kind,
    pub margin: f64,
    pub uncertainty: f64,
    pub uniform: bool,
    /// Limit large name menus in live play and simulations. Keep archived
    /// Control settings and serialized receipts unchanged when disabled.
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    pub shortlist_names: bool,
    /// Add one policy and search choice for an entire player-directed attack.
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    pub attack_all: bool,
    pub tree_rounds: usize,
    pub extra_per_action: usize,
    pub exploration: f64,
    pub adaptive_sigma: f64,
    pub verify_worlds: usize,
    pub max_lines: usize,
}
impl Default for Config {
    fn default() -> Self {
        Self {
            width: 4,
            scoring_threads: 1,
            worlds: 8,
            max_worlds: 8,
            depth: 8,
            horizon: Horizon::Fixed,
            steps: 0,
            model: Kind::Sampled,
            time_ms: 0,
            turn_time_ms: None,
            insurance_depth: None,
            uniform: false,
            shortlist_names: true,
            attack_all: true,
            margin: 0.,
            uncertainty: 0.,
            tree_rounds: 0,
            extra_per_action: 0,
            exploration: 0.65,
            adaptive_sigma: 1.96,
            verify_worlds: 0,
            max_lines: 2048,
        }
    }
}
impl Config {
    pub fn validate(&self) -> Result<()> {
        if !(1..=16).contains(&self.scoring_threads)
            || !(2..=16).contains(&self.width)
            || !(1..=128).contains(&self.worlds)
            || !(self.worlds..=128).contains(&self.max_worlds)
            || self.verify_worlds > 128
            || self.depth > 512
            || self.time_ms > 3600000
            || self
                .turn_time_ms
                .is_some_and(|t| self.time_ms == 0 || t == 0 || t > 3600000)
            || self
                .insurance_depth
                .is_some_and(|d| self.time_ms == 0 || d == 0 || d >= self.depth)
            || self.tree_rounds > 64
            || self.extra_per_action > 64
            || self.tree_rounds == 0 && self.extra_per_action != 0
            || !(0.0..=10.0).contains(&self.exploration)
            || !(0.0..=1.0).contains(&self.margin)
            || !(0.0..=10.0).contains(&self.uncertainty)
            || !(0.0..=10.0).contains(&self.adaptive_sigma)
            || !(1..=6144).contains(&self.max_lines)
        {
            return Err("invalid_search_config".into());
        }
        Ok(())
    }
}

#[derive(Serialize, Deserialize, Default, Debug, Clone, PartialEq)]
pub struct Work {
    pub builds: u32,
    pub lines: u32,
    pub terminal: u32,
    pub decisions: u32,
    pub steps: u32,
    pub payments: u32,
    pub payment_steps: u32,
    pub payment_fallback: u32,
    pub nodes: u32,
    pub tree_hits: u32,
    pub tree_queries: u32,
    pub leaf_batches: u32,
    pub valued: u32,
    pub requests: u32,
    pub evaluated: u32,
    pub batches: u32,
    pub largest_batch: u32,
    pub cache_full: bool,
    pub import_us: u64,
    pub rollout_us: u64,
    pub score_us: u64,
    pub codec_us: u64,
    pub actor_us: u64,
}

impl Work {
    fn add_batch(&mut self, batch: &Batch) {
        self.requests += batch.requests;
        self.evaluated += batch.evaluated;
        self.batches += batch.calls;
        self.largest_batch = self.largest_batch.max(batch.largest);
        self.cache_full |= batch.limited;
        self.actor_us += batch.actor_us;
        self.codec_us += batch.codec_us;
    }
    /// Keep counts separate from the per-worker caches. Worker times are
    /// summed effort, while Decision.elapsed_us measures latency at the host.
    fn merge(&mut self, other: &Self) {
        self.builds += other.builds;
        self.lines += other.lines;
        self.terminal += other.terminal;
        self.decisions += other.decisions;
        self.steps += other.steps;
        self.payments += other.payments;
        self.payment_steps += other.payment_steps;
        self.payment_fallback += other.payment_fallback;
        self.tree_hits += other.tree_hits;
        self.tree_queries += other.tree_queries;
        self.leaf_batches += other.leaf_batches;
        self.valued += other.valued;
        self.requests += other.requests;
        self.evaluated += other.evaluated;
        self.batches += other.batches;
        self.import_us += other.import_us;
        self.rollout_us += other.rollout_us;
        self.score_us += other.score_us;
        self.actor_us += other.actor_us;
        self.codec_us += other.codec_us;
        self.largest_batch = self.largest_batch.max(other.largest_batch);
        self.cache_full |= other.cache_full;
    }
}

#[derive(Serialize, Deserialize, Debug, Clone, PartialEq)]
pub struct Response {
    pub count: usize,
    pub mean: f64,
    pub paired_delta: f64,
}
#[derive(Serialize, Deserialize, Debug, Clone, PartialEq)]
pub struct Choice {
    pub action: String,
    pub semantic: String,
    pub prior: f64,
    pub planning_visits: u32,
    pub mean: f64,
    pub delta: f64,
    pub paired_se: f64,
    pub terminals: usize,
    pub responses: BTreeMap<String, Response>,
    #[serde(skip_serializing_if = "Vec::is_empty", default)]
    pub scores: Vec<f64>,
}
#[derive(Serialize, Deserialize, Debug, Clone, PartialEq)]
pub struct Estimate {
    pub worlds: usize,
    pub best: usize,
    pub chosen: usize,
    pub choices: Vec<Choice>,
}
#[derive(Serialize, Deserialize, Debug, Clone, PartialEq)]
pub struct Report {
    pub omitted_mass: f64,
    pub estimate: Estimate,
    pub recheck: Option<Estimate>,
    pub work: Work,
    #[serde(skip)]
    pub index: usize,
}
#[derive(Default)]
struct Returns {
    q: Vec<f64>,
    terminal: usize,
    replies: Vec<String>,
}
fn mean(q: &[f64]) -> f64 {
    q.iter().sum::<f64>() / q.len() as f64
}
fn se(a: &[f64], b: &[f64]) -> f64 {
    assert_eq!(a.len(), b.len());
    if a.len() < 2 {
        return 0.;
    }
    let d = mean(a) - mean(b);
    (a.iter()
        .zip(b)
        .map(|(x, y)| (x - y - d).powi(2))
        .sum::<f64>()
        / ((a.len() - 1) * a.len()) as f64)
        .sqrt()
}

/// Shared decision rule for live search and replaying prefixes of a
/// larger paired experiment. The independent recheck never selects moves.
pub struct Verdict {
    pub q: Vec<f64>,
    pub best: usize,
    pub chosen: usize,
    pub close: bool,
}
pub fn decide(cfg: &Config, prior: &[f64], samples: &[&[f64]], count: usize) -> Result<Verdict> {
    if count == 0
        || prior.len() < 2
        || prior.len() != samples.len()
        || samples.iter().any(|x| x.len() < count)
    {
        return Err("unpaired_scores".into());
    }
    let q: Vec<_> = samples.iter().map(|x| mean(&x[..count])).collect();
    let best = candidates::best(&q, prior);
    let other = (0..q.len())
        .filter(|&i| i != best)
        .max_by(|&i, &j| q[i].total_cmp(&q[j]))
        .unwrap();
    let error = |i: usize| se(&samples[best][..count], &samples[i][..count]);
    let close = q[best] - q[other] <= (cfg.adaptive_sigma * error(other)).max(0.01);
    let chosen = if q[best] - q[0] > cfg.margin + cfg.uncertainty * error(0) {
        best
    } else {
        0
    };
    Ok(Verdict {
        q,
        best,
        chosen,
        close,
    })
}

pub struct Search<'a> {
    pub core: &'a Core,
    pub models: &'a Models,
    pub cfg: &'a Config,
    pub seed: u64,
    pub cancel: Option<&'a AtomicBool>,
    pub trace: bool,
    pub reverse: bool,
}

struct Session<'a, 'b> {
    search: &'a Search<'b>,
    worlds: &'a Worlds<'a>,
    pilot: &'a Pilot,
    menu: &'a Menu,
    ids: Vec<usize>,
    prior: Vec<f64>,
    edges: Vec<Edge>,
    trees: Vec<Arc<Tree>>,
    work: Work,
    batch: Batch,
    scratch: Scratch,
    budget: Budget<'b>,
}

impl Search<'_> {
    pub fn run(
        &self,
        worlds: &Worlds,
        pilot: &Pilot,
        menu: &Menu,
        start: Instant,
    ) -> Result<Report> {
        self.run_with_tree(worlds, pilot, menu, start)
            .map(|(report, _)| report)
    }

    /// Keep only the selected arm. Scoring and verification use frozen trees,
    /// so their policy fallbacks never become additional planning visits.
    pub fn run_with_tree(
        &self,
        worlds: &Worlds,
        pilot: &Pilot,
        menu: &Menu,
        start: Instant,
    ) -> Result<(Report, Option<Arc<Tree>>)> {
        self.cfg.validate()?;
        let c = self.cfg;
        let budget = Budget {
            steps: c.steps,
            depth: c.depth,
            horizon: c.horizon,
            cancelled: self.cancel,
            deadline: (c.time_ms != 0).then(|| start + Duration::from_millis(c.time_ms)),
        };
        budget.check()?;
        if menu.len() < 2
            || menu.prior.len() != menu.len()
            || menu.factored
            || menu.base >= menu.len()
            || menu.prior.iter().any(|p| !p.is_finite() || *p < 0.)
            || (menu.prior.iter().sum::<f64>() - 1.).abs() > 1e-6
        {
            return Err("invalid_root_menu".into());
        }
        if !menu.expanded && crate::payment::is_source(menu.primitive(menu.base)?) {
            return Err("baseline_mana_source".into());
        }
        // A live group can exceed the smaller per-line step budget. Keep
        // the sampled baseline if it cannot be evaluated, otherwise still
        // compare the individual attacks without starting a partial group.
        let ids = candidates::within_steps(menu, c.width, c.steps)?;
        if ids.len() < 2 {
            return Err("no_strategic_alternative".into());
        }
        let prior: Vec<_> = ids.iter().map(|&j| menu.prior[j]).collect();
        let omitted_mass = (1. - prior.iter().sum::<f64>()).max(0.);
        let edges = prior.iter().copied().map(Edge::new).collect();
        let trees = if c.tree_rounds == 0 {
            vec![]
        } else {
            // Every extra planning visit could in principle select one arm.
            let max_visits = if menu.expanded {
                c.tree_rounds + c.extra_per_action * ids.len()
            } else {
                0
            };
            ids.iter()
                .map(|_| Arc::new(Tree::new(max_visits)))
                .collect()
        };
        let mut s = Session {
            search: self,
            worlds,
            pilot,
            menu,
            ids,
            prior,
            edges,
            trees,
            work: Work::default(),
            batch: Batch::default(),
            scratch: Scratch::default(),
            budget,
        };
        let arms = s.ids.len();
        let all: Vec<_> = (0..arms).collect();
        // Entire first pass is paired. Extra root draws adapt to backed-up
        // returns. They never appear in the final estimate.
        for k in 0..c.tree_rounds {
            s.round(
                stream(stream(self.seed, PAIRED), k as u64),
                &all,
                true,
                None,
            )?;
        }
        for k in 0..c.extra_per_action * arms {
            let pick = puct(&s.edges, c.exploration);
            s.round(
                stream(stream(self.seed, OPTIMIZE), k as u64),
                &[pick],
                true,
                None,
            )?;
        }
        let estimate = s.assess(SCORE, c.worlds, c.max_worlds)?;
        let recheck = if c.verify_worlds == 0 {
            None
        } else {
            Some(s.assess(RECHECK, c.verify_worlds, c.verify_worlds)?)
        };
        let index = s.ids[estimate.chosen];
        let mut work = s.work;
        work.nodes = s.trees.iter().map(|t| t.len() as u32).sum();
        work.add_batch(&s.batch);
        budget.check()?;
        let chosen = s.trees.get(estimate.chosen).cloned();
        Ok((
            Report {
                omitted_mass,
                estimate,
                recheck,
                index,
                work,
            },
            chosen,
        ))
    }
}

impl Session<'_, '_> {
    fn round(
        &mut self,
        seed: u64,
        arms: &[usize],
        train: bool,
        mut returns: Option<&mut [Returns]>,
    ) -> Result<()> {
        self.budget.check()?;
        if self.work.lines as usize + arms.len() > self.search.cfg.max_lines {
            return Err("search_line_limit".into());
        }
        let t = Instant::now();
        let (base, deck) = self
            .worlds
            .build_with_deck(stream(seed, 0), self.search.cfg.uniform)?;
        let view = self.worlds.view();
        self.work.builds += 1;
        self.work.import_us += t.elapsed().as_micros() as u64;
        self.budget.check()?;
        let trace = self.search.trace && !train;
        let core = self.search.core;
        let t = Instant::now();
        let mut order = arms.to_vec();
        if self.search.reverse {
            order.reverse()
        }
        let mut lines = order
            .iter()
            .map(|&i| {
                let j = self.ids[i];
                let mut line = Line::start(
                    &base,
                    view,
                    self.pilot,
                    self.menu.primitive(j)?,
                    stream(seed, 1),
                )?;
                line.pilot.follow_attack(view, self.menu, j);
                line.names = self.worlds.line_names(deck);
                Ok(line)
            })
            .collect::<Result<Vec<_>>>()?;
        let mut paths = vec![];
        let cutoff = if self.trees.is_empty() {
            let mut flat: Vec<_> = order.iter().map(|_| Flat).collect();
            rollout::batch(
                &mut lines,
                &mut flat,
                core,
                &mut self.scratch,
                &mut self.batch,
                self.budget,
                trace,
            )?
        } else {
            let labels = Labels::root(view);
            for (i, tree) in self.trees.iter_mut().enumerate() {
                if arms.contains(&i) {
                    let path = if train {
                        Arc::get_mut(tree).ok_or("frozen_tree")?.plan(
                            i,
                            &labels,
                            self.search.cfg.exploration,
                        )
                    } else {
                        tree.frozen(i, &labels)
                    };
                    paths.push(path);
                }
            }
            if self.search.reverse {
                paths.reverse();
            }
            rollout::batch(
                &mut lines,
                &mut paths,
                core,
                &mut self.scratch,
                &mut self.batch,
                self.budget,
                trace,
            )?
        };
        self.work.rollout_us += t.elapsed().as_micros() as u64;
        let t = Instant::now();
        let net = match self.search.cfg.model {
            Kind::Board => &self.search.models.board,
            Kind::Visible => &self.search.models.visible,
            Kind::Sampled => &self.search.models.sampled,
        };
        let mut x = Vec::with_capacity(lines.len());
        let mut todo = vec![];
        let mut scores = vec![0.; lines.len()];
        for (i, (line, end)) in lines.iter().zip(cutoff).enumerate() {
            self.budget.check()?;
            if let Some(v) = end {
                todo.push(i);
                x.push(core.projection.pair(&line.game, &v));
            } else {
                scores[i] = line.terminal()?;
                self.work.terminal += 1;
            }
        }
        if !todo.is_empty() {
            self.work.valued += x.len() as u32;
            self.work.leaf_batches += 1;
            for (i, p) in todo.into_iter().zip(net.batch(&x, self.menu.actor)?) {
                scores[i] = p;
            }
        }
        let mut paths = paths.into_iter();
        for ((mut line, i), q) in lines.into_iter().zip(order).zip(scores) {
            if !(0.0..=1.0).contains(&q) {
                return Err("invalid_value".into());
            }
            self.work.lines += 1;
            self.work.decisions += line.decisions;
            let st = &line.pilot.stats;
            self.work.steps += st.steps;
            self.work.payments += st.taps;
            self.work.payment_steps += st.tap_steps;
            self.work.payment_fallback += st.payment_fallback_steps;
            if let Some(path) = paths.next() {
                if !train {
                    self.work.tree_hits += path.hits;
                    self.work.tree_queries += path.choices;
                }
                path.backup(q);
            }
            if train {
                self.edges[i].update(q);
            }
            if let Some(rows) = returns.as_deref_mut() {
                rows[i].q.push(q);
                rows[i].terminal += usize::from(line.game.outcome().is_some());
                if trace {
                    if line.reply.is_empty() {
                        line.reply = "No observed spell, ability or block".into();
                    }
                    rows[i].replies.push(line.reply);
                }
            }
        }
        self.work.score_us += t.elapsed().as_micros() as u64;
        self.budget.check()
    }

    // Planning is sequential and mutates PUCT statistics. Once the last
    // backup commits, all scoring worlds are independent. Workers borrow
    // the redacted root and share read-only trees, never the live game.
    fn scoring_worker(&self) -> Self {
        Self {
            search: self.search,
            worlds: self.worlds,
            pilot: self.pilot,
            menu: self.menu,
            ids: self.ids.clone(),
            prior: Vec::new(),
            edges: Vec::new(),
            trees: self.trees.clone(),
            work: Work::default(),
            batch: Batch::default(),
            scratch: Scratch::default(),
            budget: self.budget,
        }
    }

    fn score_range(
        &mut self,
        root: u64,
        begin: usize,
        end: usize,
        arms: &[usize],
        samples: &mut [Returns],
    ) -> Result<()> {
        self.budget.check()?;
        if self.work.lines as usize + (end - begin) * arms.len() > self.search.cfg.max_lines {
            return Err("search_line_limit".into());
        }
        let lanes = self.search.cfg.scoring_threads.min(end - begin);
        #[cfg(all(feature = "fleet", target_os = "linux"))]
        let pass = if lanes == 1 && self.search.cfg.time_ms == 0 && end > begin + 1 {
            crate::scoring_slots::borrow(end - begin)
        } else {
            None
        };
        #[cfg(all(feature = "fleet", target_os = "linux"))]
        let lanes = pass.as_ref().map_or(lanes, |p| p.lanes());
        if lanes <= 1 {
            for k in begin..end {
                self.round(stream(root, k as u64), arms, false, Some(samples))?;
            }
            return Ok(());
        }
        // Use deterministic strides and join all workers before accepting
        // any result. A failed or late world invalidates the entire search.
        let evaluate = |mut worker: Self, lane| -> Result<_> {
            let mut rows = Vec::with_capacity((end - begin).div_ceil(lanes));
            for k in (begin + lane..end).step_by(lanes) {
                let mut returns = Vec::with_capacity(arms.len());
                returns.resize_with(arms.len(), Returns::default);
                worker.round(stream(root, k as u64), arms, false, Some(&mut returns))?;
                rows.push((k, returns));
            }
            worker.work.add_batch(&worker.batch);
            Ok((worker.work, rows))
        };
        let parts = std::thread::scope(|scope| -> Result<Vec<_>> {
            let mut jobs = Vec::with_capacity(lanes - 1);
            for lane in 1..lanes {
                let worker = self.scoring_worker();
                let handle = std::thread::Builder::new()
                    .name(format!("belief-score-{lane}"))
                    .stack_size(12 * 1024 * 1024)
                    .spawn_scoped(scope, move || {
                        crate::play::catch_engine(|| evaluate(worker, lane))
                    })
                    .map_err(|_| "search_worker_unavailable")?;
                jobs.push(handle);
            }
            let first = crate::play::catch_engine(|| evaluate(self.scoring_worker(), 0));
            let mut parts = vec![first];
            for job in jobs {
                parts.push(job.join().unwrap_or_else(|_| Err("engine_panic".into())));
            }
            parts.into_iter().collect()
        });
        // Different stride assignments can encounter failures in a
        // different order. Recreate the serial error on the pristine
        // caller before committing any samples or search counters.
        #[cfg(all(feature = "fleet", target_os = "linux"))]
        if pass.is_some() && parts.is_err() {
            drop(pass);
            for k in begin..end {
                self.round(stream(root, k as u64), arms, false, Some(samples))?;
            }
            return Ok(());
        }
        let parts = parts?;
        self.budget.check()?;
        let mut rows = Vec::with_capacity(end - begin);
        for (work, part) in parts {
            self.work.merge(&work);
            rows.extend(part);
        }
        // Preserve the serial floating-point reduction and trace order.
        rows.sort_unstable_by_key(|(k, _)| *k);
        for (expected, (k, row)) in (begin..end).zip(rows) {
            if k != expected || row.len() != samples.len() {
                return Err("unpaired_scores".into());
            }
            for (r, y) in samples.iter_mut().zip(row) {
                r.q.extend(y.q);
                r.terminal += y.terminal;
                r.replies.extend(y.replies);
            }
        }
        Ok(())
    }

    fn assess(&mut self, domain: u64, initial: usize, limit: usize) -> Result<Estimate> {
        let mut samples: Vec<_> = self.ids.iter().map(|_| Returns::default()).collect();
        let mut end = initial;
        let mut count = 0;
        let all: Vec<_> = (0..self.ids.len()).collect();
        let root = stream(self.search.seed, domain);
        let cfg = self.search.cfg;
        let Verdict {
            q, best, chosen, ..
        } = loop {
            self.score_range(root, count, end, &all, &mut samples)?;
            count = end;
            if samples.iter().any(|x| x.q.len() != count) {
                return Err("unpaired_scores".into());
            }
            let scores: Vec<_> = samples.iter().map(|x| x.q.as_slice()).collect();
            let result = decide(cfg, &self.prior, &scores, count)?;
            if end == limit || !result.close {
                break result;
            }
            end = (2 * end).min(limit);
        };
        let baseline = &samples[0].q;
        let trace = self.search.trace;
        let root_view = self.worlds.view();
        let labels = if trace {
            Some(Labels::root(root_view))
        } else {
            None
        };
        let mut choices = vec![];
        for (i, row) in samples.iter().enumerate() {
            let j = self.ids[i];
            let a = self.menu.primitive(j)?;
            let all = self.menu.is_all(j);
            let mut responses = BTreeMap::new();
            for (j, r) in row.replies.iter().enumerate() {
                let stat = responses.entry(r.clone()).or_insert(Response {
                    count: 0,
                    mean: 0.,
                    paired_delta: 0.,
                });
                stat.count += 1;
                stat.mean += row.q[j];
                stat.paired_delta += row.q[j] - baseline[j];
            }
            for r in responses.values_mut() {
                r.mean /= r.count as f64;
                r.paired_delta /= r.count as f64;
            }
            let semantic = if trace && all {
                r#"{"kind":"AttackAll"}"#.to_owned()
            } else {
                labels
                    .as_ref()
                    .and_then(|l| l.action(a))
                    .map(|k| String::from_utf8(k).unwrap())
                    .unwrap_or_default()
            };
            choices.push(Choice {
                action: if trace && all {
                    "AttackAll".into()
                } else if trace {
                    candidates::label(root_view, a)
                } else {
                    String::new()
                },
                semantic,
                prior: self.prior[i],
                planning_visits: self.edges[i].visits,
                mean: q[i],
                delta: q[i] - q[0],
                paired_se: se(&row.q, baseline),
                terminals: row.terminal,
                responses,
                scores: if trace { row.q.clone() } else { vec![] },
            });
        }
        Ok(Estimate {
            worlds: count,
            best,
            chosen,
            choices,
        })
    }
}
