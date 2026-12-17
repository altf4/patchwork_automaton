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
}
struct Ranker<'a> {
    b: &'a Belief,
    core: &'a Core,
    models: &'a Models,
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
        let mut rng = Rng::seeded(stream(self.seed + 1, d.block_id as u64) as u128);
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
            tracker.observe(&v, g.search_shuffles(), &self.b.bank);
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
                            let shortlist = if self.seed == STRATEGIC {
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
        let seed = stream(self.seed + 2, id as u64);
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
        };
        for (j, action) in [&m.actions[m.base], &m.actions[alternative]]
            .into_iter()
            .enumerate()
        {
            let mut line = Line::start(g, &v, &controller, action, seed)?;
            let budget = Budget {
                depth: 8,
                horizon: if self.seed == STRATEGIC {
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
            } else {
                for arm in 1..=3 {
                    row.scores[arm][j] = line.terminal()?;
                }
            }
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
    let seed = if mode == "rank-strategic" {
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
    let ranker = Ranker {
        b: &b,
        core: &core,
        models: &nets,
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
    let protocol = json!({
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
    crate::pool::run(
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
                println!(
                    "tried {n} paired {} elapsed {:.1}",
                    rows.len(),
                    t.elapsed().as_secs_f64()
                );
            }
            Ok(())
        },
    )?;
    rows.sort_unstable_by_key(|r| r.id);
    let summary = json!({"all":metrics(&rows.iter().collect::<Vec<_>>()),"nonterminal":metrics(&rows.iter().filter(|r|!r.terminal.iter().any(|&x|x)).collect::<Vec<_>>()),
        "combat":metrics(&rows.iter().filter(|r|matches!(r.phase.as_str(),"attackers"|"blockers")).collect::<Vec<_>>()),
        "outside_combat":metrics(&rows.iter().filter(|r|!matches!(r.phase.as_str(),"attackers"|"blockers")).collect::<Vec<_>>()),
        "attempted":deals,"errors":reasons,"seconds":t.elapsed().as_secs_f64()});
    fs::write(out.join("result.json"), summary.to_string()).map_err(io)?;
    println!("{summary}");
    Ok(())
}
