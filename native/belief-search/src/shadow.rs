//! End-to-end acceptance probe. Search may recommend a change but this
//! driver only ever dispatches the original v6 decision.
use crate::{
    Result,
    actor::Scratch,
    assets::Loaded,
    candidates::tactical,
    io,
    knowledge::Knowledge,
    planner::{Config, Report, Search},
    play::{Event, LIMIT, Pilot},
    rng::stream,
    schedule::{Catalog, seat},
    world::Worlds,
};
use serde_json::json;
use std::{
    collections::BTreeMap,
    fs,
    path::Path,
    sync::atomic::AtomicBool,
    time::{Duration, Instant},
};

fn same(a: &Report, b: &Report) -> bool {
    a.estimate == b.estimate
        && a.recheck == b.recheck
        && a.index == b.index
        && a.omitted_mass == b.omitted_mass
}

pub fn run(dir: &Path, catalog: &Path, models: &Path, out: &Path) -> Result<()> {
    let sets = Catalog::read(catalog)?;
    let stack = Loaded::new(dir, models)?;
    let mut scratch = Scratch::default();
    let mut observed = 0;
    let mut reasons = BTreeMap::<String, usize>::new();
    let mut best = None;
    let mut validated = false;
    let mut confirmed = 0;
    let mut hits = 0;
    let mut completed = 0;
    let mut score_margin = -1.;
    let mut seen_payment = false;
    let config = Config {
        tree_rounds: 3,
        extra_per_action: 1,
        verify_worlds: 16,
        horizon: crate::rollout::Horizon::Fixed,
        ..Default::default()
    };
    let plan = sets.sample(0x736861646f77, 24);
    let mut starts = 0;
    let mut failure = None;
    let t = Instant::now();
    for d in plan.iter().step_by(4) {
        starts += 1;
        let (mut g, mains) = sets.start(d)?;
        let hero = seat(d.block_id % 2);
        let mut tracker = Knowledge::new(hero).with_names(config.shortlist_names);
        let mut pilot = Pilot::new(d.seed);
        let mut attempts = 0;
        while let Some(actor) = g.actor() {
            let own = g.observe(hero);
            tracker.observe(
                &own,
                g.search_shuffles(),
                &stack.belief.bank,
                g.search_exiles(own.viewer),
            );
            let other;
            let view = if actor == hero {
                &own
            } else {
                other = g.observe(actor);
                &other
            };
            let event = crate::play::catch_engine(|| {
                pilot.next(&mut g, view, &stack.core.policy, &mut scratch, false, LIMIT)
            });
            let m = match event {
                Ok(Event::Paid(span)) => {
                    tracker.paid(span, view.revision);
                    continue;
                }
                Ok(Event::Choice(m)) => m,
                Err(reason) => {
                    *reasons.entry(reason).or_default() += 1;
                    break;
                }
            };
            if actor == hero
                && m.eligible(view)
                && view.turn >= 3
                && tactical(view, &m)
                && crate::candidates::meaningful(&m)
                && !crate::payment::is_source(&m.actions[m.base])
                && attempts < 6
            {
                attempts += 1;
                let seed = stream(stream(0x7472656531, d.index as u64), view.revision);
                let shadow = pilot.simulation(hero, 0);
                let before = serde_json::to_vec(view).unwrap();
                let begin = Instant::now();
                let result = crate::play::catch_engine(|| -> Result<Report> {
                    let pos = g.search_position(hero, view.revision)?;
                    let worlds =
                        Worlds::new(&stack.belief, &mut tracker, view, &mains[hero.index()], pos)?;
                    let search = Search {
                        core: &stack.core,
                        models: &stack.models,
                        cfg: &config,
                        seed,
                        cancel: None,
                        trace: true,
                        reverse: false,
                    };
                    let report = search.run(&worlds, &shadow, &m, begin)?;
                    let changed = report.estimate.chosen != 0;
                    let stable = changed
                        && report
                            .recheck
                            .as_ref()
                            .is_some_and(|r| r.chosen == report.estimate.chosen);
                    if !validated || stable {
                        let twin = worlds.build(stream(seed, 77), false)?;
                        let cancelled = AtomicBool::new(true);
                        let stop = Search {
                            cancel: Some(&cancelled),
                            ..search
                        };
                        if stop.run(&worlds, &shadow, &m, begin).unwrap_err() != "search_cancelled"
                        {
                            return Err("check_cancellation".into());
                        }
                        let expired = Config {
                            time_ms: 1,
                            ..config.clone()
                        };
                        let stop = Search {
                            cfg: &expired,
                            ..search
                        };
                        if stop
                            .run(
                                &worlds,
                                &shadow,
                                &m,
                                Instant::now() - Duration::from_secs(1),
                            )
                            .unwrap_err()
                            != "search_timeout"
                        {
                            return Err("check_deadline".into());
                        }
                        let one = Config {
                            max_lines: 1,
                            tree_rounds: 0,
                            extra_per_action: 0,
                            width: 2,
                            ..config.clone()
                        };
                        let stop = Search {
                            cfg: &one,
                            ..search
                        };
                        if stop.run(&worlds, &shadow, &m, begin).unwrap_err() != "search_line_limit"
                        {
                            return Err("check_incomplete".into());
                        }
                        // Uneven partitions exercise the last partial batch.
                        // Compare every score and response, including rechecks.
                        let parallel = Config {
                            scoring_threads: 3,
                            ..config.clone()
                        };
                        let fast = Search {
                            cfg: &parallel,
                            ..search
                        }
                        .run(&worlds, &shadow, &m, begin)?;
                        if !same(&report, &fast)
                            || report.work.lines != fast.work.lines
                            || report.work.tree_hits != fast.work.tree_hits
                            || report.work.steps != fast.work.steps
                        {
                            return Err("check_parallel_tree".into());
                        }
                        if !validated {
                            let flat = Config {
                                worlds: 3,
                                max_worlds: 11,
                                verify_worlds: 5,
                                tree_rounds: 0,
                                extra_per_action: 0,
                                ..config.clone()
                            };
                            let many = Config {
                                scoring_threads: 4,
                                ..flat.clone()
                            };
                            let single = Search {
                                cfg: &flat,
                                ..search
                            }
                            .run(&worlds, &shadow, &m, begin)?;
                            let multi = Search {
                                cfg: &many,
                                ..search
                            }
                            .run(&worlds, &shadow, &m, begin)?;
                            if !same(&single, &multi) || single.work.lines != multi.work.lines {
                                return Err("check_parallel_flat".into());
                            }
                        }
                        let alt = Worlds::new(
                            &stack.belief,
                            &mut tracker,
                            view,
                            &mains[hero.index()],
                            twin.search_position(hero, 0)?,
                        )?;
                        let probe = Search {
                            reverse: true,
                            ..search
                        };
                        let repeat = probe.run(&alt, &shadow, &m, begin)?;
                        if !same(&report, &repeat) {
                            return Err("check_hidden_or_order".into());
                        }
                        let mut permuted = crate::play::Menu {
                            actions: m.actions.clone(),
                            prior: m.prior.clone(),
                            base: m.actions.len() - 1 - m.base,
                            actor: m.actor,
                            revision: m.revision,
                            factored: false,
                            attack_all: None,
                            expanded: false,
                        };
                        permuted.actions.reverse();
                        permuted.prior.reverse();
                        let mut by_name = search.run(&alt, &shadow, &permuted, begin)?;
                        if m.actions[report.index] != permuted.actions[by_name.index] {
                            return Err("check_root_mapping".into());
                        }
                        by_name.index = report.index;
                        if !same(&report, &by_name) {
                            return Err("check_menu_order".into());
                        }
                        validated = true;
                    }
                    Ok(report)
                });
                if before != serde_json::to_vec(&g.observe(hero)).unwrap() {
                    return Err("mutated real game".into());
                }
                observed += 1;
                match result {
                    Ok(r) => {
                        completed += 1;
                        seen_payment |= r.work.payments > 0;
                        hits += r.work.tree_hits;
                        let i = r.estimate.chosen;
                        let fresh = r.recheck.as_ref().unwrap();
                        if i != 0 && fresh.chosen == i {
                            confirmed += 1;
                            let margin = r.estimate.choices[i].delta.min(fresh.choices[i].delta);
                            if margin > score_margin
                                && r.estimate.choices.iter().any(|c| {
                                    c.responses.keys().any(|k| !k.starts_with("No observed"))
                                })
                            {
                                score_margin = margin;
                                best = Some(
                                    json!({"deal_id":d.block_id,"seat":hero,"turn":view.turn,"step":view.step,
                                 "decision":view.decision,"revision":view.revision,"life":view.players.each_ref().map(|p|p.life),
                                 "hand_counts":view.players.each_ref().map(|p|p.hand_count),
                                 "stack":view.stack.len(),"planner_seed":seed,"report":r}),
                                );
                            }
                        }
                    }
                    Err(reason) if reason.starts_with("check_") => return Err(reason),
                    Err(reason) => {
                        *reasons.entry(reason).or_default() += 1;
                    }
                }
                eprintln!(
                    "shadow attempted {observed}, completed {completed}, confirmed {confirmed}, frozen visits {hits}"
                );
            }
            if actor == hero {
                tracker.own_action(view, &m.actions[m.base]);
            }
            let mut replay = pilot.clone();
            let mut mirror = g.clone();
            let a = &m.actions[m.base];
            replay.submit(&mut mirror, view, &m, a)?;
            pilot.submit(&mut g, view, &m, a)?;
            if g.revision() != mirror.revision() || g.outcome() != mirror.outcome() {
                failure = Some("baseline dispatch");
                break;
            }
            if attempts >= 6 || confirmed >= 2 && hits > 0 && seen_payment && best.is_some() {
                break;
            }
        }
        if failure.is_some() || confirmed >= 2 && hits > 0 && seen_payment && best.is_some() {
            break;
        }
    }
    if let Some(f) = failure {
        return Err(f.into());
    }
    let output = json!({"mode":"shadow","temperature":0.5,"starts":starts,"attempts":observed,"completed":completed,"fallbacks":reasons,"stable_changes":confirmed,
      "checked_hidden_twin_and_reversed_traversal":validated,"checked_menu_permutation":validated,
      "guard_tests":validated,"checked_parallel_tree_and_flat":validated,"automatic_payment":seen_payment,"frozen_actions":hits,
      "config":config,"example":best,"seconds":t.elapsed().as_secs_f64()});
    fs::write(out, serde_json::to_vec_pretty(&output).unwrap()).map_err(io)?;
    if best.is_none() || !validated || confirmed == 0 || hits == 0 || !seen_payment {
        return Err(format!("shadow coverage incomplete {completed}, {hits}"));
    }
    println!("shadow checks passed {completed} complete, {confirmed} fresh confirmations");
    Ok(())
}
