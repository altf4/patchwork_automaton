//! Validate sibling action differences on new weighted deals, disjoint
//! from outcome fitting and from all gameplay panels. One root per deal.
//! A cutoff's prediction is frozen before drawing continuation actions.
use crate::{
    Result,
    actor::Scratch,
    assets::Core,
    candidates, io,
    knowledge::Knowledge,
    net::Weights,
    play::{Event, LIMIT, Menu, Pilot},
    report::interval,
    rng::{Rng, stream},
    rollout::{Budget, Flat, Horizon, Line, Models},
    sample::Belief,
    schedule::{Catalog, Deal, seat},
    value::{Kind, ValueNet},
    world::Worlds,
};
use rustmage::{Action, Game};
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};
use std::{
    collections::BTreeMap,
    fs::{self, File},
    io::{BufWriter, Write},
    path::Path,
    time::Instant,
};

const DOMAIN: u64 = 0x76616c696461;
const TACTICAL: u64 = 0x746163746963;
const STRATEGIC: u64 = 0x737472617431;
const RL_DOMAIN: u64 = 0x726c72616e6b3031;
const ARMS: [&str; 11] = [
    "policy",
    "board",
    "visible",
    "sampled",
    "response_visible",
    "response_sampled",
    "sampled_04",
    "sampled_10",
    "response_sampled_04",
    "visible_04",
    "board_04",
];

#[derive(Serialize, Deserialize)]
struct Row {
    id: usize,
    turn: u32,
    phase: String,
    prior: [f64; 2],
    scores: [[f64; 2]; 11],
    actions: [String; 2],
    target: [f64; 2],
    terminal: [bool; 2],
    reply_terminal: [bool; 2],
    #[serde(default, skip_serializing_if = "Option::is_none")]
    candidate: Option<[f64; 2]>,
}
struct Ranker<'a> {
    b: &'a Belief,
    core: &'a Core,
    models: &'a Models,
    candidate: Option<&'a ValueNet>,
    draws: usize,
    seed: u64,
    tactical: bool,
}
/// Request combat and responses explicitly. The first menu after a
/// random turn otherwise mostly tests playing land versus passing.
fn legacy_top(m: &Menu) -> Vec<usize> {
    let mut ids = vec![m.base];
    if let Some(i) = m.actions.iter().position(|a| a == &Action::Pass)
        && i != m.base
    {
        ids.push(i);
    }
    let mut rest: Vec<_> = (0..m.actions.len()).filter(|i| !ids.contains(i)).collect();
    rest.sort_by(|&i, &j| m.prior[j].total_cmp(&m.prior[i]));
    ids.extend(rest.into_iter().take(4 - ids.len()));
    ids
}
impl Ranker<'_> {
    fn point(&self, scratch: &mut Scratch, d: &Deal, sets: &Catalog) -> Result<Row> {
        let (mut g, mains) = sets.start(d)?;
        let hero = seat(d.learner_seat);
        let mut tracker = Knowledge::new(hero);
        let mut pilot = Pilot::new(d.seed);
        let mut rng = Rng::seeded(stream(self.seed.wrapping_add(1), d.block_id as u64) as u128);
        let turn = if self.tactical {
            4 + rng.index(8) as u32
        } else {
            2 + rng.index(8) as u32
        };
        let combat = self.tactical && rng.index(2) == 0;
        let mut failure = "no_qualifying_menu".to_owned();
        let mut tried = 0;
        while let Some(actor) = g.actor() {
            let v = g.observe(hero);
            tracker.observe(
                &v,
                g.search_shuffles(),
                &self.b.bank,
                g.search_exiles(v.viewer),
            );
            let other;
            let view = if actor == hero {
                &v
            } else {
                other = g.observe(actor);
                &other
            };
            match pilot.next(&mut g, view, &self.core.policy, scratch, false, LIMIT)? {
                Event::Paid(span) => tracker.paid(span, v.revision),
                Event::Choice(m) => {
                    if actor == hero {
                        if v.turn >= turn
                            && m.eligible(&v)
                            && !crate::payment::is_source(&m.actions[m.base])
                            && m.actions.iter().any(candidates::strategic)
                            && (!self.tactical || candidates::tactical(&v, &m))
                            && (!combat || matches!(v.decision, "attackers" | "blockers"))
                        {
                            let shortlist = if self.candidate.is_some() {
                                candidates::top(&m, 6)
                            } else if self.seed == STRATEGIC {
                                candidates::top(&m, 4)
                            } else {
                                legacy_top(&m)
                            };
                            let mut alts: Vec<_> = shortlist
                                .into_iter()
                                .filter(|&j| {
                                    j != m.base
                                        && !crate::payment::is_source(&m.actions[j])
                                        && (!self.tactical
                                            || !matches!(m.actions[j], Action::PlayLand { .. }))
                                })
                                .collect();
                            alts.sort_by(|&a, &b| m.prior[b].total_cmp(&m.prior[a]));
                            if !alts.is_empty() {
                                tried += 1;
                                let choice = if rng.index(4) > 0 {
                                    alts[0]
                                } else {
                                    alts[rng.index(alts.len())]
                                };
                                let root = g.search_position(hero, v.revision);
                                let world = root
                                    .and_then(|pos| {
                                        Worlds::new(
                                            self.b,
                                            &mut tracker,
                                            &v,
                                            &mains[hero.index()],
                                            pos,
                                        )
                                    })
                                    .and_then(|w| w.build(rng.next(), false));
                                match world {
                                    Ok(w) => {
                                        return self.compare(
                                            &w,
                                            &m,
                                            choice,
                                            pilot.simulation(hero, 0),
                                            d.block_id,
                                            scratch,
                                        );
                                    }
                                    Err(reason) => failure = reason,
                                }
                                if tried >= 3 {
                                    break;
                                }
                            }
                        }
                        tracker.own_action(&v, &m.actions[m.base]);
                    }
                    pilot.submit(&mut g, view, &m, &m.actions[m.base])?;
                }
            }
        }
        Err(failure)
    }

    fn compare(
        &self,
        g: &Game,
        m: &Menu,
        alternative: usize,
        controller: Pilot,
        id: usize,
        scratch: &mut Scratch,
    ) -> Result<Row> {
        let hero = m.actor;
        let v = g.observe(hero);
        let seed = stream(self.seed.wrapping_add(2), id as u64);
        let mut row = Row {
            id,
            turn: v.turn,
            phase: if matches!(v.decision, "attackers" | "blockers") {
                v.decision.into()
            } else if !v.stack.is_empty() {
                "response".into()
            } else {
                format!("{:?}", v.step)
            },
            prior: [m.prior[m.base], m.prior[alternative]],
            scores: [[0.; 2]; 11],
            actions: [m.base, alternative]
                .map(|i| json!(&m.actions[i])["kind"].as_str().unwrap().to_owned()),
            target: [0.; 2],
            terminal: [false; 2],
            reply_terminal: [false; 2],
            candidate: self.candidate.map(|_| [0.; 2]),
        };
        for (j, action) in [&m.actions[m.base], &m.actions[alternative]]
            .into_iter()
            .enumerate()
        {
            let mut line = Line::start(g, &v, &controller, action, seed)?;
            let budget = Budget {
                depth: 8,
                horizon: if self.seed == STRATEGIC || self.candidate.is_some() {
                    Horizon::Fixed
                } else {
                    Horizon::Raw
                },
                steps: 400,
                deadline: None,
                cancelled: None,
            };
            let view = line.advance(self.core, scratch, budget, &mut Flat, false)?;
            row.terminal[j] = view.is_none();
            if let Some(v) = &view {
                let x = self.core.projection.pair(&line.game, v);
                row.scores[1][j] = self.models.board.score(&x, hero)?;
                row.scores[2][j] = self.models.visible.score(&x, hero)?;
                row.scores[3][j] = self.models.sampled.score(&x, hero)?;
                if let (Some(net), Some(scores)) = (self.candidate, &mut row.candidate) {
                    scores[j] = net.score(&x, hero)?;
                }
            } else {
                for arm in 1..=3 {
                    row.scores[arm][j] = line.terminal()?;
                }
                if let Some(scores) = &mut row.candidate {
                    scores[j] = row.scores[3][j];
                }
            }
            // Preserve the historical extended-response probe only for
            // the standalone trial. Candidate comparisons share one cutoff.
            if self.candidate.is_none() {
                let mut reply = line.clone();
                let rv = reply.advance(
                    self.core,
                    scratch,
                    Budget {
                        horizon: if self.seed == STRATEGIC {
                            Horizon::Response
                        } else {
                            Horizon::FirstReply
                        },
                        steps: 900,
                        ..budget
                    },
                    &mut Flat,
                    false,
                )?;
                row.reply_terminal[j] = rv.is_none();
                row.scores[4][j] = reply.evaluate(self.core, rv.as_ref(), &self.models.visible)?;
                row.scores[5][j] = reply.evaluate(self.core, rv.as_ref(), &self.models.sampled)?;
            }
            // Independent policy draws from the common eight-decision leaf.
            // This never reuses an outcome from the longer forecast above.
            if view.is_none() {
                row.target[j] = line.terminal()?;
            } else {
                for k in 0..self.draws {
                    let mut rollout = line.clone();
                    rollout.pilot.reseed(stream(seed, k as u64 + 22));
                    rollout.advance(self.core, scratch, Budget::terminal(), &mut Flat, false)?;
                    row.target[j] += rollout.terminal()? / self.draws as f64;
                }
            }
        }
        for (i, (base, margin)) in [(3, 0.04), (3, 0.10), (5, 0.04), (2, 0.04), (1, 0.04)]
            .into_iter()
            .enumerate()
        {
            let [p, q] = row.scores[base];
            row.scores[i + 6] = [p, q - margin];
        }
        Ok(row)
    }
}

fn metrics(rows: &[&Row]) -> Value {
    let mut summary = BTreeMap::new();
    let n = rows.len().max(1) as f64;
    let take = |r: &Row, i: usize| r.target[usize::from(r.scores[i][1] > r.scores[i][0])];
    for (i, name) in ARMS.iter().enumerate() {
        let mut loss = 0.;
        let mut better = 0;
        let mut harmed = 0;
        let mut changed = 0;
        let mut correct = 0;
        let mut ties = 0;
        let mut difference_error = 0.;
        for r in rows {
            let y = take(r, i);
            loss += r.target[0].max(r.target[1]) - y;
            changed += usize::from(r.scores[i][1] > r.scores[i][0]);
            better += usize::from(y > r.target[0]);
            harmed += usize::from(y < r.target[0]);
            if r.target[0] == r.target[1] {
                ties += 1;
            } else {
                correct += usize::from(y == r.target[0].max(r.target[1]));
            }
            difference_error +=
                ((r.scores[i][1] - r.scores[i][0]) - (r.target[1] - r.target[0])).powi(2);
        }
        let difference = |j| {
            interval(
                &rows
                    .iter()
                    .map(|r| take(r, i) - take(r, j))
                    .collect::<Vec<_>>(),
                42,
            )
        };
        summary.insert(*name,json!({"regret":loss/n,"changed":changed,"helpful":better,"worse_on_changed":harmed, "equal_on_changed":changed-better-harmed,
            "accuracy_excluding_tied_outcomes":correct as f64/(rows.len()-ties).max(1)as f64,
            "outcome_ties":ties,"delta_mse":difference_error/n,"gain_vs_policy":difference(0),"gain_vs_board":difference(1),"gain_vs_visible":difference(2)}));
    }
    json!({"rows":rows.len(),"arms":summary})
}

// The unit of resampling is one independently scheduled deal, with one
// pair of alternatives. Within each pair the policy, history, sampled
// world, cutoff and continuation draws are common to both evaluators.
#[derive(Serialize)]
struct PairedRank {
    margin: f64,
    rows: usize,
    untied: usize,
    ties: usize,
    disagree: usize,
    incumbent: Value,
    candidate: Value,
    candidate_minus_incumbent_accuracy: [f64; 3],
    candidate_minus_incumbent_score: [f64; 3],
}

fn paired_rank(rows: &[Row], margin: f64) -> Result<PairedRank> {
    let mut score_delta = Vec::with_capacity(rows.len());
    let mut accuracy_delta = Vec::with_capacity(rows.len());
    let mut disagree = 0usize;
    let mut changed = [0usize; 2];
    let mut helped = [0usize; 2];
    let mut hurt = [0usize; 2];
    let mut correct = [0usize; 2];
    let mut regret = [0.; 2];
    let mut gain = [0.; 2];
    for row in rows {
        let predictions = [
            row.scores[3],
            row.candidate.ok_or("missing candidate scores")?,
        ];
        let target = row.target;
        let choice = predictions.map(|[base, alt]| usize::from(alt - base > margin));
        let scores = choice.map(|i| target[i]);
        let best = target[0].max(target[1]);
        let untied = target[0] != target[1];
        for i in 0..2 {
            changed[i] += choice[i];
            helped[i] += usize::from(scores[i] > target[0]);
            hurt[i] += usize::from(scores[i] < target[0]);
            regret[i] += best - scores[i];
            gain[i] += scores[i] - target[0];
            correct[i] += usize::from(untied && scores[i] == best);
        }
        disagree += usize::from(choice[0] != choice[1]);
        score_delta.push(scores[1] - scores[0]);
        if untied {
            accuracy_delta.push((scores[1] - scores[0]) / (target[1] - target[0]).abs());
        }
    }
    let n = rows.len().max(1) as f64;
    let m = accuracy_delta.len();
    let arm = |i: usize| {
        json!({
            "changed":changed[i], "helpful":helped[i], "harmful":hurt[i],
            "equal_on_changed":changed[i]-helped[i]-hurt[i],
            "correct":correct[i],
            "accuracy_excluding_tied_outcomes":(m > 0).then(||correct[i] as f64/m as f64),
            "mean_regret":regret[i]/n, "mean_gain_vs_policy":gain[i]/n,
        })
    };
    Ok(PairedRank {
        margin,
        rows: rows.len(),
        untied: m,
        ties: rows.len() - m,
        disagree,
        incumbent: arm(0),
        candidate: arm(1),
        candidate_minus_incumbent_accuracy: interval(&accuracy_delta, 42),
        candidate_minus_incumbent_score: interval(&score_delta, 42),
    })
}

const MIN_PAIRS: usize = 512;
const MIN_UNTIED: usize = 64;

fn rl_summary(rows: &[Row]) -> Result<Value> {
    let ranking = paired_rank(rows, 0.)?;
    let deployment = paired_rank(rows, 0.04)?;
    // This is a regression check. An inconclusive ranking comparison
    // cannot establish that the new evaluator improves playing strength.
    let sufficient = rows.len() >= MIN_PAIRS && ranking.untied >= MIN_UNTIED;
    let admit = sufficient
        && ranking.candidate_minus_incumbent_accuracy[2] >= 0.
        && deployment.candidate_minus_incumbent_score[2] >= 0.;
    Ok(json!({
        "admit":admit, "sufficient":sufficient, "ranking":ranking, "deployment":deployment,
        "both_nonterminal":rows.iter().filter(|r|r.terminal == [false,false]).count(),
        "interval_order":["mean","lower_95","upper_95"],
    }))
}

/// Probe one incumbent and one candidate evaluator without changing the
/// actor or the belief predictor. Run in the single-threaded supervisor.
#[cfg(feature = "fleet")]
pub(crate) fn remote_point(
    a: &crate::assets::Loaded,
    candidate: &ValueNet,
    d: &Deal,
    sets: &Catalog,
    seed: u64,
) -> Result<Value> {
    let ranker = Ranker {
        b: &a.belief,
        core: &a.core,
        models: &a.models,
        candidate: Some(candidate),
        draws: 2,
        seed,
        tactical: true,
    };
    let r = ranker.point(&mut Scratch::default(), d, sets)?;
    Ok(json!(r))
}

pub(crate) fn rl_compare(
    dir: &Path,
    catalog: &Path,
    models: &Path,
    candidate_models: &Path,
    out: &Path,
    round: u64,
    workers: usize,
) -> Result<Value> {
    run_inner(
        Request {
            dir,
            catalog,
            models,
            out,
            deals: 1024,
            draws: 2,
            workers,
            mode: "rank-rl-siblings",
            timeout: 480,
        },
        Some((candidate_models, round)),
    )
}

pub struct Request<'a> {
    pub dir: &'a Path,
    pub catalog: &'a Path,
    pub models: &'a Path,
    pub out: &'a Path,
    pub deals: usize,
    pub draws: usize,
    pub workers: usize,
    pub mode: &'a str,
    pub timeout: u64,
}

pub fn run(req: Request<'_>) -> Result<()> {
    run_inner(req, None).map(|_| ())
}

fn run_inner(req: Request<'_>, compare: Option<(&Path, u64)>) -> Result<Value> {
    let Request {
        dir,
        catalog,
        models,
        out,
        deals,
        draws,
        workers,
        mode,
        timeout,
    } = req;
    let tactical = mode != "rank";
    if !(1..=100000).contains(&deals)
        || !(1..=128).contains(&draws)
        || !(1..=96).contains(&workers)
        || !(1..=3600).contains(&timeout)
    {
        return Err("invalid ranking trial".into());
    }
    let sets = Catalog::read(catalog)?;
    let seed = if let Some((_, round)) = compare {
        stream(RL_DOMAIN, round)
    } else if mode == "rank-strategic" {
        STRATEGIC
    } else if tactical {
        TACTICAL
    } else {
        DOMAIN
    };
    let plan: Vec<_> = sets
        .sample(seed, deals)
        .into_iter()
        .filter(|d| d.index % 4 == d.block_id % 4)
        .collect();
    let mut w = Weights::read(dir)?;
    let core = Core::load(dir, &mut w)?;
    let b = Belief::load(dir, &mut w)?;
    w.check_empty()?;
    let nets = Models::load(models)?;
    let candidate = compare
        .map(|(dir, _)| ValueNet::load(&dir.join("sampled.json")))
        .transpose()?;
    if candidate.as_ref().is_some_and(|v| v.kind != Kind::Sampled) {
        return Err("candidate must be a sampled-hand evaluator".into());
    }
    let ranker = Ranker {
        b: &b,
        core: &core,
        models: &nets,
        candidate: candidate.as_ref(),
        draws,
        seed,
        tactical,
    };
    fs::create_dir(out).map_err(io)?;
    fs::write(
        out.join("schedule.json"),
        serde_json::to_vec(&plan).unwrap(),
    )
    .map_err(io)?;
    let mut protocol = json!({
        "mode":"shadow","temperature":0.5,"seed":seed,"tactical":tactical,"protocol":mode,
        "primary":"sampled_04","draws":draws,"workers":workers,"deals":deals,"horizon":8,
        "models":models,"actor_and_belief":crate::assets::manifest(dir)?,
        "value":crate::assets::digest(&models.join("sampled.json"))?,
        "board":crate::assets::digest(&models.join("board.json"))?,
        "visible":crate::assets::digest(&models.join("visible.json"))?,
        "binary":crate::assets::digest(&std::env::current_exe().map_err(io)?)?,
        "catalog":crate::assets::digest(catalog)?,
        "schedule":crate::assets::digest(&out.join("schedule.json"))?,"timeout":timeout,
    });
    if let Some((dir, round)) = compare {
        protocol["primary"] = json!("paired_raw_ranking_and_04_selected_score");
        protocol["round"] = json!(round);
        protocol["candidate_models"] = json!(dir);
        protocol["candidate"] = json!(crate::assets::digest(&dir.join("sampled.json"))?);
        protocol["shortlist"] = json!(6);
        protocol["worlds_per_pair"] = json!(1);
        protocol["admission"] = json!({
            "min_rows":MIN_PAIRS, "min_untied":MIN_UNTIED, "bootstrap":5000, "bootstrap_seed":42,
            "rule":"upper 95% limits for paired raw accuracy and score at four points must both reach zero"
        });
    }
    fs::write(
        out.join("protocol.json"),
        serde_json::to_vec_pretty(&protocol).unwrap(),
    )
    .map_err(io)?;
    let mut log = BufWriter::new(File::create(out.join("rows.jsonl")).map_err(io)?);
    let mut rows = Vec::new();
    let mut reasons = BTreeMap::<String, usize>::new();
    let t = Instant::now();
    crate::memory::trim();
    let imported = None;
    #[cfg(feature = "fleet")]
    let imported = if crate::fleet::enabled() && compare.is_some() {
        let (candidate, _) = compare.unwrap();
        Some(crate::fleet::ranking(
            dir.parent().ok_or("no ranking root")?,
            candidate,
            catalog,
            &plan,
            out,
            seed,
            timeout,
        )?)
    } else {
        imported
    };
    crate::pool::run_or_import(
        imported,
        deals,
        workers,
        timeout,
        &out.join("working"),
        |i| {
            let r = ranker.point(&mut Scratch::default(), &plan[i], &sets)?;
            Ok(serde_json::to_vec(&r).unwrap())
        },
        |i, r| {
            match r {
                Ok(b) => {
                    let row: Row = serde_json::from_slice(&b).map_err(|e| e.to_string())?;
                    writeln!(log, "{}", serde_json::to_string(&row).unwrap()).map_err(io)?;
                    rows.push(row);
                }
                Err(e) => {
                    writeln!(log, "{}", json!({"id":i,"reason":e})).map_err(io)?;
                    *reasons.entry(e).or_default() += 1;
                }
            }
            let n = rows.len() + reasons.values().sum::<usize>();
            if n % 50 == 0 {
                log.flush().map_err(io)?;
                if compare.is_none() {
                    println!(
                        "tried {n} paired {} elapsed {:.1}",
                        rows.len(),
                        t.elapsed().as_secs_f64()
                    );
                }
            }
            Ok(())
        },
    )?;
    log.flush().map_err(io)?;
    rows.sort_unstable_by_key(|r| r.id);
    if compare.is_some() {
        let mut summary = rl_summary(&rows)?;
        summary["attempted"] = json!(deals);
        summary["errors"] = json!(reasons);
        summary["seconds"] = json!(t.elapsed().as_secs_f64());
        fs::write(out.join("result.json"), summary.to_string()).map_err(io)?;
        return Ok(summary);
    }
    let summary = json!({"all":metrics(&rows.iter().collect::<Vec<_>>()),"nonterminal":metrics(&rows.iter().filter(|r|!r.terminal.iter().any(|&x|x)).collect::<Vec<_>>()),
        "combat":metrics(&rows.iter().filter(|r|matches!(r.phase.as_str(),"attackers"|"blockers")).collect::<Vec<_>>()),
        "outside_combat":metrics(&rows.iter().filter(|r|!matches!(r.phase.as_str(),"attackers"|"blockers")).collect::<Vec<_>>()),
        "attempted":deals,"errors":reasons,"seconds":t.elapsed().as_secs_f64()});
    fs::write(out.join("result.json"), summary.to_string()).map_err(io)?;
    println!("{summary}");
    Ok(summary)
}

#[cfg(test)]
mod rl_tests {
    use super::*;

    fn row(id: usize, candidate: [f64; 2], target: [f64; 2]) -> Row {
        let mut scores = [[0.; 2]; 11];
        scores[3] = [0.5, 0.4];
        Row {
            id,
            turn: 5,
            phase: "response".into(),
            prior: [0.8, 0.2],
            scores,
            candidate: Some(candidate),
            target,
            actions: ["pass".into(), "cast".into()],
            terminal: [false; 2],
            reply_terminal: [false; 2],
        }
    }

    #[test]
    fn rank_excludes_ties_and_distinguishes_actual_threshold() {
        let rows = [row(0, [0.5, 0.52], [0.5, 1.]), row(1, [0.5, 0.6], [0., 0.])];
        let raw = paired_rank(&rows, 0.).unwrap();
        assert_eq!(raw.untied, 1);
        assert_eq!(raw.candidate_minus_incumbent_accuracy, [1.; 3]);
        assert_eq!(raw.candidate_minus_incumbent_score[0], 0.25);
        assert_eq!(raw.disagree, 2);
        let active = paired_rank(&rows, 0.04).unwrap();
        assert_eq!(active.candidate_minus_incumbent_score, [0.; 3]);
        assert_eq!(active.disagree, 1);
        assert_eq!(active.candidate["equal_on_changed"], 1);
        assert_eq!(rl_summary(&rows).unwrap()["admit"], false);
    }

    #[test]
    fn rank_blocks_a_clear_regression() {
        let rows: Vec<_> = (0..MIN_PAIRS)
            .map(|i| row(i, [0.4, 0.5], [1., 0.]))
            .collect();
        let summary = rl_summary(&rows).unwrap();
        assert_eq!(summary["sufficient"], true);
        assert_eq!(summary["admit"], false);
        assert_eq!(
            summary["deployment"]["candidate_minus_incumbent_score"][2],
            -1.
        );
    }
}
