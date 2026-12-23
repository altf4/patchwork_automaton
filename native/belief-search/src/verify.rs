//! Compare the native path against offline captures, including all actions, not only top-1.
use crate::{
    Result,
    actor::{Actor, Scratch},
    encoder::Encoder,
    net::Weights,
};
use serde::Deserialize;
use serde_json::{Value, json};
use std::{
    fs,
    io::{BufRead, BufReader},
    path::Path,
    time::Instant,
};

fn each<T: serde::de::DeserializeOwned>(
    path: &Path,
    mut f: impl FnMut(T) -> Result<()>,
) -> Result<()> {
    let file = fs::File::open(path).map_err(|e| format!("{}: {e}", path.display()))?;
    for (i, line) in BufReader::new(file).lines().enumerate() {
        let row =
            serde_json::from_str(&line.map_err(|e| e.to_string())?).map_err(|e| e.to_string())?;
        f(row).map_err(|e| format!("{} row {}: {e}", path.display(), i + 1))?;
    }
    Ok(())
}

#[derive(Deserialize)]
struct Query {
    raw: Value,
    request: Value,
    actions: Vec<Value>,
    logits: Vec<f32>,
}

fn argmax(a: &[f32]) -> usize {
    (0..a.len()).max_by(|&i, &j| a[i].total_cmp(&a[j])).unwrap()
}

pub fn check(dir: &Path, fixtures: &Path) -> Result<()> {
    crate::rng::verify()?;
    let mut w = Weights::read(dir)?;
    let actor = Actor::load(&mut w)?;
    let enc = Encoder::new(&fs::read(dir.join("encoder.json")).map_err(|e| e.to_string())?)?;
    let mut s = Scratch::default();
    let features = crate::policy::Features::load(dir)?;
    let (mut max_gap, mut changes, mut draws) = (0f32, 0, 0);
    let (mut worst, mut err, mut top, mut choices, mut calls, mut us, mut codec) =
        (0f32, 0f64, 0, 0, 0, 0u128, 0u128);
    each(&fixtures.join("policy.jsonl"), |q: Query| {
        let obs = serde_json::to_vec(&q.raw).unwrap();
        let our = features.make(&q.raw, &q.actions)?;
        for k in [
            "actions",
            "extras",
            "semantics",
            "context",
            "raw_projection",
        ] {
            if our[k] != q.request[k] {
                let (x, y) = (&our[k], &q.request[k]);
                if let Some(a) = x.as_array() {
                    for (i, j) in a.iter().enumerate() {
                        if j != &y[i] {
                            return Err(format!("{k} {:?} feature {j} vs {}", q.actions[i], y[i]));
                        }
                    }
                }
                for (j, v) in x.as_object().unwrap() {
                    if y[j] != *v {
                        return Err(format!("{k} {j} {v} vs {}", y[j]));
                    }
                }
                return Err(format!(
                    "missing {k} {:?}",
                    y.as_object()
                        .unwrap()
                        .keys()
                        .filter(|j| x.get(*j).is_none())
                        .collect::<Vec<_>>()
                ));
            }
        }
        let req = serde_json::to_vec(&our).unwrap();
        let now = Instant::now();
        let r = enc.encode(&obs, &req)?;
        codec += now.elapsed().as_nanos();
        let t = Instant::now();
        let y = actor.forward(&r, &mut s);
        us += t.elapsed().as_nanos();
        if y.len() != q.logits.len() || y.is_empty() || y.iter().any(|x| !x.is_finite()) {
            return Err(format!("logits {:?} expected {:?}", y, q.logits));
        }
        if calls < 3 && y.iter().zip(&q.logits).any(|(a, b)| (a - b).abs() > 0.0002) {
            eprintln!("observed {y:?} vs {:?}", q.logits);
        }
        max_gap = max_gap.max(q.logits[argmax(&q.logits)] - q.logits[argmax(&y)]);
        let probabilities = |v: &[f32]| {
            let z = v[argmax(v)];
            let mut p: Vec<f64> = v
                .iter()
                .map(|x| ((f64::from(*x) - f64::from(z)) * 2.).exp())
                .collect();
            let norm = p.iter().sum::<f64>();
            let mut c = 0.;
            for x in &mut p {
                c += *x / norm;
                *x = c;
            }
            p
        };
        let (p, q0) = (probabilities(&y), probabilities(&q.logits));
        for i in 0..256 {
            let u = (i as f64 + 0.5) / 256.;
            draws += 1;
            changes += usize::from(p.partition_point(|v| *v < u) != q0.partition_point(|v| *v < u));
        }
        top += usize::from(argmax(&y) != argmax(&q.logits));
        for (a, b) in y.iter().zip(q.logits) {
            let delta = (a - b).abs();
            worst = worst.max(delta);
            err += f64::from(delta);
            choices += 1;
        }
        calls += 1;
        Ok(())
    })?;
    if choices == 0 {
        return Err("empty reference".into());
    }
    println!(
        "{}",
        json!({"policy_calls":calls,"logits":choices,"different_top":top,"max_top_gap":max_gap,"draws":draws,"changed_draws":changes,"max_abs":worst,"mae":err/choices as f64,"actor_ns":us/calls as u128,"codec_ns":codec/calls as u128})
    );
    if worst > 0.0002 {
        return Err("actor diverges".into());
    }
    Ok(())
}
#[derive(Deserialize)]
struct Frame {
    game: usize,
    raw: Value,
}

pub fn games(dir: &Path, fixtures: &Path, catalog: &Path, plan: &Path) -> Result<()> {
    use crate::{
        net,
        play::{Event, LIMIT, Pilot},
        policy::Policy,
        schedule::{Catalog, Deal, seat},
    };
    use rustmage::Game;
    let sets = Catalog::read(catalog)?;
    let schedule: Vec<Deal> = net::json(plan)?;
    let mut w = Weights::read(dir)?;
    let mut policy = Policy::load(dir, &mut w)?;
    policy.audit = true;
    let mut scratch = Scratch::default();
    let mut state: Option<(usize, Game, Pilot)> = None;
    let mut track = crate::knowledge::Knowledge::new(seat(0));
    let b = crate::bank::Bank::load(dir)?;
    let mut refs = std::collections::BTreeMap::new();
    each(&fixtures.join("belief.jsonl"), |p: Point| {
        refs.insert((p.game, p.rev), p);
        Ok(())
    })?;
    let mut matches = 0;
    let mut games = 0;
    let mut frames = 0;
    let mut decisions = 0;
    let mut payments = 0;
    let mut primitives = 0;
    let mut capped = false;
    let mut turn_caps = 0;
    each(&fixtures.join("trajectory.jsonl"), |f: Frame| {
        let d = &schedule[f.game];
        if state.as_ref().is_none_or(|p| p.0 != f.game) {
            if !capped && state.as_ref().is_some_and(|p| p.1.outcome().is_none()) {
                return Err("unfinished reference".into());
            }
            capped = false;
            state = Some((f.game, sets.start(d)?.0, Pilot::new(d.seed)));
            games += 1;
            track = crate::knowledge::Knowledge::new(seat(d.learner_seat));
        }
        let (_, g, pilot) = state.as_mut().unwrap();
        let expected = &f.raw;
        let viewer = seat(d.learner_seat);
        let v = g.observe(viewer);
        let actual = json!(v);
        for (key, value) in expected.as_object().unwrap() {
            if actual.get(key) != Some(value) {
                return Err(format!(
                    "game {} rev {} decision {} vs {} -> {key} differs, got {} expected {}",
                    f.game,
                    v.revision,
                    v.decision,
                    expected["decision"],
                    actual[key]
                        .to_string()
                        .chars()
                        .take(170)
                        .collect::<String>(),
                    value.to_string().chars().take(170).collect::<String>()
                ));
            }
        }
        if actual != *expected {
            return Err("extra observation fields".into());
        }
        if capped {
            return Err("unexpected decision after turn cap".into());
        }
        frames += 1;
        // The archived driver emits the turn-51 observation before its
        // turn-limit adjudication. Compare that final observation as well.
        if v.turn > crate::play::MAX_TURN {
            capped = true;
            turn_caps += 1;
            return Ok(());
        }
        track.observe(&v, g.search_shuffles(), &b);
        if let Some(point) = refs.remove(&(f.game, v.revision)) {
            track.ready(&v)?;
            let mut seen = track.evidence.shown.clone();
            let mut ref_seen = point.exposed.clone();
            seen.sort_unstable();
            ref_seen.sort_unstable();
            if seen != ref_seen || track.evidence.board != point.board {
                return Err(format!("board mismatch game {} rev {}", f.game, v.revision));
            }
            if let Some(i) = track
                .events
                .iter()
                .zip(&point.events)
                .position(|(x, y)| x.as_slice() != y)
            {
                return Err(format!(
                    "prefix {} row {i}: {:?} vs {:?}",
                    f.game, track.events[i], point.events[i]
                ));
            }
            if track.events.len() != point.events.len() {
                return Err("different prefix length".into());
            }
            matches += 1;
        }
        if let Some(actor) = g.actor() {
            let view = if actor == viewer { v } else { g.observe(actor) };
            match pilot.next(g, &view, &policy, &mut scratch, false, LIMIT)? {
                Event::Paid(span) => {
                    track.paid(span, view.revision);
                    payments += 1;
                    primitives += span.steps;
                }
                Event::Choice(m) => {
                    if actor == viewer {
                        track.own_action(&view, &m.actions[m.base]);
                    }
                    decisions += usize::from(m.meaningful());
                    pilot.submit(g, &view, &m, &m.actions[m.base])?;
                }
            }
        }
        Ok(())
    })?;
    if frames == 0 || !refs.is_empty() || (!capped && state.is_none_or(|p| p.1.outcome().is_none()))
    {
        return Err("incomplete trajectory".into());
    }
    println!(
        "{}",
        json!({"games":games,"turn_caps":turn_caps,"typed_graphs_matched":policy.fast_calls.load(std::sync::atomic::Ordering::Relaxed),"identical_views":frames,"identical_reader_inputs":matches,"nonforced":decisions,"automatic_dispatches":payments,"payment_primitives":primitives})
    );
    Ok(())
}

/// Replace all unrevealed opposing cards. A seed from the planner determines
/// every unknown incarnation, including draws made *after* a branch diverges.
pub fn engine() -> Result<()> {
    use rustmage::{
        Action::*, Card, Config, DeckRules, Game, Observation, OutsideGameConfig, OutsideGameMode,
        Player, Step, Zone,
    };
    use rustmage_core::engine::{Completion, SeatCompletion};
    let card = |name: &str| Card::from_name(name).unwrap();
    let plains = card("Plains");
    let forest = card("Forest");
    let island = card("Island");
    let swamp = card("Swamp");
    let mountain = card("Mountain");
    let mut tests = 0;
    for viewer in [Player::P0, Player::P1] {
        let create = |hidden: Card, outside: Option<Vec<Card>>| -> Result<Game> {
            let mut decks = [vec![hidden; 60], vec![hidden; 60]];
            decks[viewer.index()] = vec![plains; 60];
            let config = Config {
                decks,
                seed: 427,
                starting_player: viewer,
                deck_rules: DeckRules::Constructed,
            };
            let mut g = match outside {
                None => Game::new_with_proposal_affordability(config),
                Some(pool) => {
                    let mut pools = [vec![], vec![]];
                    pools[viewer.other().index()] = pool;
                    Game::new_with_outside(
                        config,
                        OutsideGameConfig {
                            mode: OutsideGameMode::CasualCollection,
                            pools,
                        },
                    )
                }
            }
            .map_err(|e| format!("setup {e:?}"))?;
            for _ in 0..32 {
                let a = g.actor().ok_or("unexpected terminal")?;
                let v = g.observe(a);
                if a == viewer && v.step == Step::Main1 && v.decision == "priority" {
                    return Ok(g);
                }
                let x = if v.actions.contains(&Keep) {
                    Keep
                } else if v.actions.contains(&FinishOpeningHand) {
                    FinishOpeningHand
                } else if v.actions.contains(&Pass) {
                    Pass
                } else {
                    return Err(format!("unexpected setup menu {:?}", v.actions));
                };
                g.apply(a, x).map_err(|_| "advancing setup")?;
            }
            Err("no opening".into())
        };
        // A private collection's emptiness must not affect search eligibility.
        let empty = create(island, Some(vec![]))?;
        let private = create(island, Some(vec![forest]))?;
        if json!(empty.observe(viewer)) != json!(private.observe(viewer))
            || [empty, private].iter().any(|g| {
                g.search_position(viewer, g.revision()).err().as_deref()
                    != Some("unsupported pending rule state")
            })
        {
            return Err("outside registration leaked or admitted".into());
        }
        let real = create(island, None)?;
        let twin = create(mountain, None)?;
        let before = real.observe(viewer);
        let stable = json!(&before);
        if json!(twin.observe(viewer)) != stable {
            return Err("twins have different evidence".into());
        }
        let rev = real.revision();
        if real.search_position(viewer.other(), rev).is_ok()
            || real.search_position(viewer, rev + 1).is_ok()
        {
            return Err("stale seat admitted".into());
        }
        let pos = real.search_position(viewer, rev)?;
        let other = twin.search_position(viewer, rev)?;
        let seats = std::array::from_fn(|i| {
            let own = viewer.index() == i;
            let t = if own { plains } else { forest };
            let hand = vec![t; before.players[i].hand_count];
            let mut library = vec![t; before.players[i].library_count];
            if !own {
                library[0] = swamp;
                library[1] = island;
            }
            let main = hand.iter().chain(&library).copied().collect();
            SeatCompletion {
                main,
                hand,
                library,
            }
        });
        let completion = Completion {
            seats,
            concealed: Vec::new(),
            seed: 424242,
        };
        let mut bad = completion.clone();
        bad.seats[viewer.other().index()].main[0] = mountain;
        if Game::from_hypothesis(&pos, bad).is_ok() {
            return Err("inventory not enforced".into());
        }
        let mut bad = completion.clone();
        bad.seats[viewer.index()].hand[0] = forest;
        bad.seats[viewer.index()].main[0] = forest;
        if Game::from_hypothesis(&pos, bad).is_ok() {
            return Err("private hand not enforced".into());
        }
        let mut bad = completion.clone();
        bad.seats[viewer.index()].library.pop();
        if Game::from_hypothesis(&pos, bad).is_ok() {
            return Err("size not enforced".into());
        }
        // A face has the same inventory identity as its parent. Import must
        // still reject a face supplied as a physical card in a hidden zone.
        let split = card("Cease // Desist");
        let face = split.split_faces().unwrap()[0];
        for in_hand in [true, false] {
            let with_card = |c| {
                let mut sample = completion.clone();
                let seat = &mut sample.seats[viewer.other().index()];
                seat.main[0] = split;
                // Both slots originally contain a Forest.
                if in_hand {
                    seat.hand[0] = c;
                } else {
                    *seat.library.last_mut().unwrap() = c;
                }
                sample
            };
            Game::from_hypothesis(&pos, with_card(split))?;
            if Game::from_hypothesis(&pos, with_card(face)).is_ok() {
                return Err("accepted a split face as a hidden physical card".into());
            }
        }
        let mut world = Game::from_hypothesis(&pos, completion.clone())?;
        let mut mirror = Game::from_hypothesis(&other, completion)?;
        let seen = |v: &Observation, t: Card| {
            v.objects
                .iter()
                .any(|o| o.zone == Zone::Hand && o.owner == v.viewer && o.card == t)
        };
        let mut first = false;
        let mut second = false;
        let mut sibling = world.clone();
        let land = world
            .observe(viewer)
            .actions
            .iter()
            .find(|a| matches!(a, PlayLand { .. }))
            .unwrap()
            .clone();
        sibling.apply(viewer, land).map_err(|_| "sibling step")?;
        if world.revision() != 0 || sibling.revision() != 1 {
            return Err("fork isolation".into());
        }
        for _ in 0..160 {
            for seat in [viewer, viewer.other()] {
                if json!(world.observe(seat)) != json!(mirror.observe(seat)) {
                    return Err("hidden state affected branch".into());
                }
            }
            let v = world.observe(viewer.other());
            if seen(&v, swamp) && !seen(&v, island) {
                first = true;
            }
            if seen(&v, island) {
                second = true;
                break;
            }
            let a = world.actor().ok_or("unexpected terminal")?;
            let v = world.observe(a);
            let action = if v.actions.contains(&Pass) {
                Pass
            } else if v.actions.contains(&FinishAttackers) {
                FinishAttackers
            } else {
                v.actions
                    .iter()
                    .find(|x| matches!(x, Discard { .. }))
                    .ok_or_else(|| format!("unhandled draw test {:?}", v.actions))?
                    .clone()
            };
            for g in [&mut world, &mut mirror] {
                g.apply(a, action.clone())
                    .map_err(|_| "hypothetical step")?;
            }
        }
        if !first || !second || json!(real.observe(viewer)) != stable {
            return Err("draw order or live isolation".into());
        }
        tests += 1;
    }
    println!(
        "{}",
        json!({"hidden_twins":tests,"draws_per_twin":2,"wrong_seat":"rejected","stale":"rejected","wrong_hand":"rejected","wrong_inventory":"rejected","live_unchanged":true})
    );
    Ok(())
}
#[derive(Deserialize)]
struct Sample {
    hand: Vec<u16>,
    index: usize,
}
#[derive(Deserialize)]
struct Point {
    game: usize,
    rev: u64,
    events: Vec<Vec<i32>>,
    board: Vec<crate::reader::Object>,
    exposed: Vec<u16>,
    z: Vec<f32>,
    hidden: Vec<f32>,
    index: Vec<usize>,
    weight: Vec<f64>,
    samples: Vec<Sample>,
}

pub fn belief(dir: &Path, fixtures: &Path) -> Result<()> {
    use crate::{
        assets::Core,
        bank::Cache,
        reader::{Event, Memory},
        rng::Rng,
        sample::{Belief, Evidence},
    };
    let mut w = Weights::read(dir)?;
    let _c = Core::load(dir, &mut w)?;
    let b = Belief::load(dir, &mut w)?;
    w.check_empty()?;
    let mut m = Memory::default();
    let mut game = None;
    let mut cache = Cache::default();
    let mut stats = (0u32, 0u32, 0u32, 0u32);
    let (mut max_z, mut max_h, mut max_p, mut total) = (0f32, 0f32, 0f64, 0f64);
    each(&fixtures.join("belief.jsonl"), |f: Point| {
        if game != Some(f.game) {
            m = Memory::default();
            game = Some(f.game);
        }
        let events: Vec<Event> = f
            .events
            .iter()
            .map(|v| v.as_slice().try_into().unwrap())
            .collect();
        let last = events.last().unwrap();
        let v = Evidence {
            board: f.board,
            shown: f.exposed,
            hand: last[5] as usize,
            library: last[7] as usize,
            ..Default::default()
        };
        let start = Instant::now();
        let p = b.forecast(&mut m, &mut cache, &events, &v)?;
        total += start.elapsed().as_secs_f64();
        let dev = |x: &[f32], y: &[f32]| {
            x.iter()
                .zip(y)
                .map(|(a, b)| (a - b).abs())
                .fold(0f32, f32::max)
        };
        let dz = dev(&p.z, &f.z);
        let dh = dev(m.history.last().unwrap(), &f.hidden);
        if p.law.ids != f.index {
            return Err(format!(
                "different shortlist at {} {} {:?} vs {:?}",
                f.game,
                f.rev,
                p.law.ids.first(),
                f.index.first()
            ));
        }
        let dp = p
            .law
            .p
            .iter()
            .zip(&f.weight)
            .map(|(a, b)| (a - b).abs())
            .fold(0f64, f64::max);
        if stats.0 < 3 && (dz > 0.0005 || dh > 0.0005 || dp > 0.0001) {
            eprintln!(
                "{} rev {} dz={dz:.6} dh={dh:.6} dp={dp:.6} {:?} vs {:?}",
                f.game,
                f.rev,
                &p.z[..3],
                &f.z[..3]
            );
        }
        max_z = max_z.max(dz);
        max_h = max_h.max(dh);
        max_p = max_p.max(dp);
        let mut rng = Rng::seeded(42);
        for oracle in f.samples {
            let a = b.draw(&p, &v, &m, &mut rng, false)?;
            stats.1 += 1;
            stats.2 += u32::from(a.deck != oracle.index);
            stats.3 += u32::from(a.hand != oracle.hand);
        }
        let mut full = Memory::default();
        b.net.advance(&mut full, &events)?;
        if full.history != m.history {
            return Err("full vs incremental history".into());
        }
        stats.0 += 1;
        Ok(())
    })?;
    println!(
        "{}",
        json!({"forecasts":stats.0,"draws":stats.1,"different_mains":stats.2,"different_hands":stats.3,"max_z":max_z,"max_history":max_h,"max_p":max_p,"mean_ms":1000.*total/f64::from(stats.0)})
    );
    if stats.0 == 0
        || stats.1 == 0
        || stats.2 > 0
        || stats.3 > 0
        || max_z > 0.001
        || max_h > 0.001
        || max_p > 0.0001
    {
        return Err("reader parity".into());
    }
    Ok(())
}

pub fn worlds(dir: &Path, catalog: &Path, schedule: &Path, count: usize) -> Result<()> {
    use crate::{
        assets::Core,
        knowledge::Knowledge,
        net,
        play::{Event, LIMIT, Pilot},
        rng::stream,
        sample::Belief,
        schedule::{Catalog, Deal, seat},
        world::Worlds,
    };
    use std::collections::BTreeMap;
    let sets = Catalog::read(catalog)?;
    let schedule: Vec<Deal> = net::json(schedule)?;
    let mut w = Weights::read(dir)?;
    let core = Core::load(dir, &mut w)?;
    let b = Belief::load(dir, &mut w)?;
    let mut scratch = Scratch::default();
    let mut reasons = BTreeMap::<String, usize>::new();
    let (mut eligible, mut imports, mut pairs, mut launched, mut calls) = (0, 0, 0, 0, 0);
    let (mut forecast_time, mut build_time) = (0., 0.);
    for (i, d) in schedule.iter().take(count).enumerate() {
        let (mut g, mains) = sets.start(d)?;
        let mut pilot = Pilot::new(d.seed);
        let mut tracks = [Knowledge::new(seat(0)), Knowledge::new(seat(1))];
        while let Some(actor) = g.actor() {
            let views = [g.observe(seat(0)), g.observe(seat(1))];
            for (k, v) in tracks.iter_mut().zip(&views) {
                k.observe(v, g.search_shuffles(), &b.bank);
            }
            let v = &views[actor.index()];
            let m = match pilot.next(&mut g, v, &core.policy, &mut scratch, false, LIMIT)? {
                Event::Paid(span) => {
                    for k in &mut tracks {
                        k.paid(span, v.revision);
                    }
                    continue;
                }
                Event::Choice(m) => m,
            };
            let k = &mut tracks[actor.index()];
            if m.eligible(v) {
                eligible += 1;
                let seed = stream(30302 + i as u64, v.revision);
                if v.decision != "priority" || eligible % 12 == 1 {
                    calls += 1;
                    let start = Instant::now();
                    let before = serde_json::to_vec(v).unwrap();
                    let try_pair = (|| -> Result<()> {
                        k.ready(v)?;
                        let root = g.search_position(actor, v.revision)?;
                        let worlds = Worlds::new(&b, k, v, &mains[actor.index()], root)?;
                        forecast_time += start.elapsed().as_secs_f64();
                        let t = Instant::now();
                        let w1 = worlds.build(seed, false)?;
                        let w2 = worlds.build(stream(seed, 1), false)?;
                        build_time += t.elapsed().as_secs_f64();
                        imports += 2;
                        let wv = worlds.view();
                        if serde_json::to_vec(wv).unwrap()
                            != serde_json::to_vec(&w1.observe(actor)).unwrap()
                        {
                            return Err("root_mapping".into());
                        }
                        for a in &m.actions {
                            let mut fork = w1.clone();
                            pilot.simulation(actor, 1).start_line(&mut fork, wv, a)?;
                            launched += 1;
                        }
                        let root2 = w2.search_position(actor, 0)?;
                        let rebuilt = Worlds::new(&b, k, v, &mains[actor.index()], root2)?
                            .build(seed, false)?;
                        for p in [actor, actor.other()] {
                            if serde_json::to_vec(&rebuilt.observe(p)).unwrap()
                                != serde_json::to_vec(&w1.observe(p)).unwrap()
                            {
                                return Err("twin_disagreement".into());
                            }
                        }
                        Ok(())
                    })();
                    match try_pair {
                        Ok(()) => pairs += 1,
                        Err(e) => {
                            if e == "twin_disagreement" || e == "root_mapping" {
                                return Err(e);
                            }
                            *reasons.entry(e).or_default() += 1;
                        }
                    }
                    if before != serde_json::to_vec(&g.observe(actor)).unwrap() {
                        return Err("mutated live game".into());
                    }
                }
            }
            k.own_action(v, &m.actions[m.base]);
            pilot.submit(&mut g, v, &m, &m.actions[m.base])?;
        }
    }
    println!(
        "{}",
        json!({"games":count,"eligible":eligible,"calls":calls,"successful_pairs":pairs,"imports":imports,"candidate_dispatches":launched,"abstentions":reasons,
        "mean_forecast_ms":forecast_time*1000./f64::from(pairs.max(1)),"mean_import_ms":build_time*1000./f64::from(imports.max(1))})
    );
    if pairs < 1 {
        return Err("no validated worlds".into());
    }
    Ok(())
}
