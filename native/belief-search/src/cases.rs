//! Deterministic rule and privacy fixtures. Construct every starting
//! position by legal engine actions. No snapshot editing or fixture-only
//! ability is required. These examples do not measure playing strength.
use crate::{
    Result,
    actor::Scratch,
    assets::Loaded,
    history::Labels,
    knowledge::Knowledge,
    play::{Event, LIMIT, Menu, Pilot},
    rollout::{Budget, Decisions, Flat, Line},
    tree::Tree,
};
use rustmage::{
    Action::{self, *},
    Card, Config, DeckRules, Game, Observation,
    Player::{self, P0, P1},
    Step, Target, Zone,
};
use rustmage_core::engine::{Completion, SeatCompletion};
use serde_json::json;
use std::path::Path;

#[path = "exile_cases.rs"]
mod exile_cases;

fn card(name: &str) -> Card {
    Card::from_name(name).expect("pinned test card")
}
fn main_deck(land: &str, spells: &[&str]) -> Vec<Card> {
    let mut result = vec![];
    for name in spells {
        let c = card(name);
        if !result.contains(&c) {
            result.extend([c; 4]);
        }
    }
    result.resize(60, card(land));
    result
}
fn has(v: &Observation, names: &[&str]) -> bool {
    let mut hand: Vec<_> = v
        .objects
        .iter()
        .filter(|o| o.zone == Zone::Hand && o.owner == v.viewer)
        .map(|o| o.card)
        .collect();
    for c in names {
        let Some(i) = hand.iter().position(|x| *x == card(c)) else {
            return false;
        };
        hand.swap_remove(i);
    }
    true
}
fn main(v: &Observation, p: Player) -> bool {
    v.viewer == p
        && v.active == p
        && v.step == Step::Main1
        && v.decision == "priority"
        && v.stack.is_empty()
}
fn play(v: &Observation, name: &str) -> Option<Action> {
    let c = card(name);
    v.actions
        .iter()
        .find(|x| match x {
            AnnounceCast { card: id } | PlayLand { card: id } => {
                v.objects.iter().any(|o| o.id == *id && o.card == c)
            }
            _ => false,
        })
        .cloned()
}
fn take(v: &Observation, p: impl Fn(&Action) -> bool) -> Option<Action> {
    v.actions.iter().find(|a| p(a)).cloned()
}
fn board(v: &Observation, p: Player) -> usize {
    v.objects
        .iter()
        .filter(|o| o.zone == Zone::Battlefield && o.controller == p && o.kinds & 1 != 0)
        .count()
}
struct Rig {
    g: Game,
    pilot: Pilot,
    track: [Knowledge; 2],
    seen: Option<u64>,
    scratch: Scratch,
    decks: [Vec<Card>; 2],
}
impl Rig {
    fn deal(a: (&str, &[&str]), b: (&str, &[&str])) -> Result<Self> {
        let decks = [main_deck(a.0, a.1), main_deck(b.0, b.1)];
        for seed in 42..4096 {
            let g = Game::new_with_proposal_affordability(Config {
                decks: decks.clone(),
                seed,
                starting_player: P0,
                deck_rules: DeckRules::Constructed,
            })
            .map_err(|e| format!("fixture registration {e:?}"))?;
            if has(&g.observe(P0), a.1) && has(&g.observe(P1), b.1) {
                return Ok(Self {
                    g,
                    pilot: Pilot::new(123),
                    track: [Knowledge::new(P0), Knowledge::new(P1)],
                    seen: None,
                    scratch: Scratch::default(),
                    decks,
                });
            }
        }
        Err("no qualifying fixture opening".into())
    }

    fn from(&self, g: Game) -> Self {
        Self {
            g,
            pilot: self.pilot.simulation(self.g.actor().unwrap(), 123),
            track: [Knowledge::new(P0), Knowledge::new(P1)],
            seen: None,
            scratch: Scratch::default(),
            decks: self.decks.clone(),
        }
    }

    fn see(&mut self, assets: &Loaded) -> Result<Observation> {
        let actor = self.g.actor().ok_or("early terminal in setup")?;
        if self.seen != Some(self.g.revision()) {
            for k in &mut self.track {
                k.observe(
                    &self.g.observe(k.viewer),
                    self.g.search_shuffles(),
                    &assets.belief.bank,
                    self.g.search_exiles(k.viewer),
                );
            }
            self.seen = Some(self.g.revision());
        }
        Ok(self.g.observe(actor))
    }

    fn reach(
        &mut self,
        assets: &Loaded,
        done: impl Fn(&Observation) -> bool,
        mut script: impl FnMut(&Observation) -> Option<Action>,
    ) -> Result<Observation> {
        for _ in 0..1200 {
            let v = self.see(assets)?;
            if done(&v) {
                return Ok(v);
            }
            let actor = v.viewer;
            let m = match self.pilot.next(
                &mut self.g,
                &v,
                &assets.core.policy,
                &mut self.scratch,
                false,
                LIMIT,
            )? {
                Event::Paid(span) => {
                    for k in &mut self.track {
                        k.paid(span, v.revision);
                    }
                    continue;
                }
                Event::Choice(m) => m,
            };
            let pick=script(&v)
                .or_else(||[Keep,FinishOpeningHand,FinishAttackers,FinishBlockers].into_iter().find(|a|m.actions.contains(a)))
                .or_else(||m.actions.iter().find(|a|matches!(a,PlayLand{..})).cloned())
                .or_else(||m.actions.iter().find(|a|**a==Pass).cloned())
                .or_else(||m.actions.iter().find(|a|matches!(a,Discard{card:x} if v.objects.iter().any(|o|o.id==*x && o.kinds&2!=0))).cloned())
                .unwrap_or_else(||m.actions[m.base].clone());
            self.track[actor.index()].own_action(&v, &pick);
            self.pilot
                .submit(&mut self.g, &v, &m, &pick)
                .map_err(|e| format!("fixture {} {} {pick:?} {e}", v.turn, v.decision))?;
        }
        Err("fixture step cap".into())
    }

    fn apply(&mut self, v: &Observation, x: Action) -> Result<()> {
        self.track[v.viewer.index()].own_action(v, &x);
        self.pilot.start_line(&mut self.g, v, &x)
    }

    // The opposing unknown positions in these small tests are all basics
    // plus the explicitly supplied hypothetical threats. Build the entire
    // opponent main from that description and public objects, ignoring the
    // real opposing registration, hand, library and shuffle.
    fn complete(
        &self,
        v: &Observation,
        basic: &str,
        secret: &[&str],
        faces: &[&str],
    ) -> Result<Completion> {
        let mut seats = [
            SeatCompletion {
                main: vec![],
                hand: vec![],
                library: vec![],
            },
            SeatCompletion {
                main: vec![],
                hand: vec![],
                library: vec![],
            },
        ];
        let mut concealed = vec![];
        let mut hidden = faces.iter();
        for o in &v.objects {
            if o.token.is_some() || (o.zone == Zone::Command && o.emblem.is_some()) {
                continue;
            }
            let side = &mut seats[o.owner.index()];
            let c = if let Some(f) = v
                .face_down_permanents
                .iter()
                .find(|f| f.object == o.reference)
            {
                if let Some(c) = f.underlying {
                    c
                } else {
                    let c = card(hidden.next().ok_or("missing face in fixture")?);
                    concealed.push((o.reference, c));
                    c
                }
            } else {
                Game::search_front(o.card)
            };
            side.main.push(c);
            if o.zone == Zone::Hand {
                side.hand.push(c)
            }
        }
        if hidden.next().is_some() {
            return Err("extra hidden permanent".into());
        }
        let me = v.viewer.index();
        let ours = &mut seats[me];
        ours.library = self.decks[me].clone();
        for c in &ours.main {
            let j = ours
                .library
                .iter()
                .position(|k| k == c)
                .ok_or("fixture own inventory")?;
            ours.library.swap_remove(j);
        }
        ours.main = self.decks[me].clone();
        if let Some(t) = v.known_library_top[me] {
            let j = ours
                .library
                .iter()
                .position(|k| *k == t.card)
                .ok_or("fixture top")?;
            ours.library.swap(0, j);
        }
        let them = 1 - me;
        let foe = &mut seats[them];
        let hand = v.players[them].hand_count;
        let known = foe.hand.len();
        foe.hand.extend(secret.iter().map(|name| card(name)));
        if foe.hand.len() > hand {
            return Err("excess fixture hand".into());
        }
        foe.hand.resize(hand, card(basic));
        foe.library
            .resize(v.players[them].library_count, card(basic));
        if let Some(t) = v.known_library_top[them] {
            foe.library[0] = t.card;
        }
        foe.main.extend_from_slice(&foe.hand[known..]);
        foe.main.extend_from_slice(&foe.library);
        Ok(Completion {
            seats,
            concealed,
            exiled: vec![],
            seed: 319,
        })
    }
    fn world(&self, v: &Observation, basic: &str, secret: &[&str], faces: &[&str]) -> Result<Game> {
        Game::from_hypothesis(
            &self.g.search_position(v.viewer, v.revision)?,
            self.complete(v, basic, secret, faces)?,
        )
    }
}

fn search_with_emblems(
    a: &Loaded,
    f: &mut Rig,
    v: &Observation,
    action: &Action,
) -> Result<Observation> {
    let seat = v.viewer;
    let i = seat.index();
    f.track[i].ready(v)?;
    if f.track[i].evidence.size() != 60 {
        return Err("emblem counted as opposing card".into());
    }
    let Event::Choice(mut m) =
        f.pilot
            .next(&mut f.g, v, &a.core.policy, &mut f.scratch, false, LIMIT)?
    else {
        return Err("expected priority".into());
    };
    // Always score this action, even if the policy would pass.
    m.base = m.find(action)?;
    // Exercise both explicit fixture completions and sampled hidden cards.
    f.world(v, if seat == P0 { "Mountain" } else { "Island" }, &[], &[])?;
    let pos = f.g.search_position(seat, v.revision)?;
    let worlds = crate::world::Worlds::new(&a.belief, &mut f.track[i], v, &f.decks[i], pos)?;
    let simulated = worlds.build(42, false)?.observe(seat);
    let cfg = crate::SearchConfig {
        width: 2,
        worlds: 1,
        max_worlds: 1,
        depth: 1,
        tree_rounds: 1,
        ..Default::default()
    };
    let search = crate::planner::Search {
        core: &a.core,
        models: &a.models,
        cfg: &cfg,
        seed: 42,
        cancel: None,
        trace: false,
        reverse: false,
    };
    let report = search.run(
        &worlds,
        &f.pilot.simulation(seat, 0),
        &m,
        std::time::Instant::now(),
    )?;
    if report.estimate.choices.len() != 2 || report.estimate.worlds == 0 {
        return Err(format!("incomplete emblem search for {seat:?}"));
    }
    Ok(simulated)
}

// Kaito is himself a Ninja on his controller's turn. Hold the land drop so
// P0 can choose between playing it and passing. P1 can respond with Shock.
fn kaito_emblems(a: &Loaded) -> Result<()> {
    let name = "Kaito, Bane of Nightmares";
    let mut f = Rig::deal(("Island", &["Swamp", name]), ("Mountain", &["Shock"]))?;
    // Cast on turn 7, then activate +1 on our next two turns.
    for n in 1..=2 {
        let before = f.reach(
            a,
            |v| main(v, P0) && v.turn >= 7 + 2 * n,
            |v| {
                if !main(v, P0) {
                    return None;
                }
                if v.turn < 7 {
                    return play(v, "Swamp");
                }
                if v.turn == 7 && !v.actions.iter().any(|x| matches!(x, PlayLand { .. })) {
                    return play(v, name);
                }
                None
            },
        )?;
        let id = before
            .objects
            .iter()
            .find(|o| o.zone == Zone::Battlefield && o.card == card(name))
            .ok_or("missing Kaito")?
            .id;
        let plus = take(
            &before,
            |x| matches!(x, AnnounceActivate {card, ability: 0, ..} if *card == id),
        )
        .ok_or("missing +1")?;
        f.apply(&before, plus)?;
        let ours = f.reach(a, |v| main(v, P0), |_| None)?;
        let check = |obs: &Observation| -> Result<()> {
            for (old, new) in before.players.iter().zip(&obs.players) {
                if old.hand_count != new.hand_count || old.library_count != new.library_count {
                    return Err("emblem changed hidden zone counts".into());
                }
            }
            let count = obs
                .objects
                .iter()
                .filter(|o| o.zone == Zone::Command && o.emblem.is_some() && o.controller == P0)
                .count();
            let ninja = obs
                .objects
                .iter()
                .find(|o| o.id == id)
                .ok_or("lost Kaito")?;
            if count != n as usize
                || (ninja.power, ninja.toughness) != (3 + i128::from(n), 4 + i128::from(n))
            {
                return Err("incorrect stacked emblem effect".into());
            }
            Ok(())
        };
        check(&ours)?;
        check(&search_with_emblems(a, &mut f, &ours, &Pass)?)?;
        f.apply(&ours, Pass)?;
        let v = f.see(a)?;
        let cast = play(&v, "Shock").ok_or("missing Shock")?;
        check(&v)?;
        check(&search_with_emblems(a, &mut f, &v, &cast)?)?;
        if n == 1 {
            f.apply(&v, Pass)?;
            continue;
        }
        let events = f.track.each_ref().map(|k| k.events.len());
        f.apply(&v, cast)?;
        let target = ChooseTarget {
            target: Target::Player(P0),
        };
        let after = f.reach(
            a,
            |v| v.decision == "priority" && !v.stack.is_empty(),
            |v| v.actions.contains(&target).then(|| target.clone()),
        )?;
        f.track[after.viewer.index()].ready(&after)?;
        for (k, old) in f.track.iter().zip(events) {
            if k.broken.is_some()
                || k.unsupported.is_some()
                || k.events.len() <= old
                || k.evidence.size() != 60
            {
                return Err("lost track of spell after emblem".into());
            }
        }
    }
    Ok(())
}

fn lethal_position(a: &Loaded) -> Result<(Rig, Observation)> {
    let mut f = Rig::deal(("Forest", &["Gigantosaurus"]), ("Island", &[]))?;
    let v = f.reach(
        a,
        |v| v.turn >= 13 && v.decision == "attackers" && v.viewer == P0,
        |v| {
            if main(v, P0) && v.turn >= 9 && !v.actions.iter().any(|x| matches!(x, PlayLand { .. }))
            {
                play(v, "Gigantosaurus")
            } else if v.decision == "attackers" {
                take(v, |x| matches!(x, Attack { .. }))
            } else {
                None
            }
        },
    )?;
    if v.players[1].life != 10 || board(&v, P1) != 0 {
        return Err("lethal fixture failed".into());
    }
    Ok((f, v))
}

fn search_lethal(a: &Loaded) -> Result<()> {
    // Supply the exact legal menu and real prior but deliberately choose
    // the bad baseline, so this test still exercises search when the actor
    // itself would have attacked. No fixture hand or list is supplied.
    let (mut f, v) = lethal_position(a)?;
    let Event::Choice(mut m) =
        f.pilot
            .next(&mut f.g, &v, &a.core.policy, &mut f.scratch, false, LIMIT)?
    else {
        return Err("unexpected automatic combat".into());
    };
    m.base = m.find(&FinishAttackers)?;
    let pos = f.g.search_position(P0, v.revision)?;
    let worlds = crate::world::Worlds::new(&a.belief, &mut f.track[0], &v, &f.decks[0], pos)?;
    let ctrl = f.pilot.simulation(P0, 0);
    for tree_rounds in [0, 3] {
        let cfg = crate::SearchConfig {
            tree_rounds,
            worlds: 8,
            scoring_threads: 2,
            verify_worlds: 8,
            ..Default::default()
        };
        let search = crate::planner::Search {
            core: &a.core,
            models: &a.models,
            cfg: &cfg,
            seed: 42,
            cancel: None,
            trace: true,
            reverse: false,
        };
        let r = search.run(&worlds, &ctrl, &m, std::time::Instant::now())?;
        if !matches!(m.actions[r.index], Attack { .. })
            || r.recheck
                .as_ref()
                .is_none_or(|e| e.chosen != r.estimate.chosen)
            || r.estimate.choices[r.estimate.chosen].terminals == 0
        {
            return Err(format!(
                "missed winning attack in {tree_rounds} rounds: {:?}",
                r.estimate
            ));
        }
    }
    Ok(())
}

// Force the same new menu through the single and batched actor, both root
// planners, and a live training draw. The forced suffix consumes no draws.
fn attack_all(a: &Loaded) -> Result<()> {
    let name = "Gigantosaurus";
    let mut f = Rig::deal(("Forest", &[name, name]), ("Island", &[]))?;
    let v = f.reach(
        a,
        |v| v.turn >= 13 && v.decision == "attackers" && v.viewer == P0,
        |v| {
            (main(v, P0) && v.turn >= 9 && !v.actions.iter().any(|a| matches!(a, PlayLand { .. })))
                .then(|| play(v, name))
                .flatten()
        },
    )?;
    f.pilot.attack_all[0] = true;
    let p = &a.core.policy;
    let mut trace = crate::trace_rl::Trace::default();
    let before = f.pilot.stats.clone();
    let Event::Choice(m) = f.pilot.next_recorded(
        &mut f.g,
        &v,
        p,
        &mut f.scratch,
        false,
        LIMIT,
        Some(trace.begin()),
    )?
    else {
        return Err("automatic_attack_all".into());
    };
    let plan = m.attack_all.as_ref().ok_or("missing_attack_all")?;
    let all = m.actions.len();
    if plan.cards.len() != 2 || m.prior.len() != all + 1 {
        return Err("attack_all_menu".into());
    }
    let choices: Vec<_> = m.actions.iter().map(|a| json!(a)).collect();
    let request = p
        .features
        .make(&crate::policy::metadata(&v, &choices), &choices)?;
    let reference = p.codec.encode(
        &serde_json::to_vec(&v).unwrap(),
        &serde_json::to_vec(&request).unwrap(),
    )?;
    let graph = p.menu_record(&v, &[], &m)?;
    crate::direct::compare(&graph, &plan.encode(&v, &m.actions, reference)?)?;
    let mut plain = m.clone();
    plain.attack_all = None;
    let mut batch = crate::policy::Batch::default();
    let scores = batch.evaluate(p, &mut f.scratch, &[(&v, &plain), (&v, &m)])?;
    if scores[0].len() != all
        || scores[1][..all] != scores[0]
        || scores[1] != p.actor.forward(&graph, &mut f.scratch)
    {
        return Err("attack_all_batch".into());
    }
    let pos = f.g.search_position(P0, v.revision)?;
    let worlds = crate::world::Worlds::new(&a.belief, &mut f.track[0], &v, &f.decks[0], pos)?;
    let ctrl = f.pilot.simulation(P0, 0);
    for tree_rounds in [0, 1] {
        let cfg = crate::SearchConfig {
            tree_rounds,
            worlds: 2,
            max_worlds: 2,
            width: 3,
            scoring_threads: 2,
            ..Default::default()
        };
        let search = crate::planner::Search {
            core: &a.core,
            models: &a.models,
            cfg: &cfg,
            seed: 42,
            cancel: None,
            trace: true,
            reverse: false,
        };
        let r = search.run(&worlds, &ctrl, &m, std::time::Instant::now())?;
        if !r
            .estimate
            .choices
            .iter()
            .any(|c| c.action == "AttackAll" && c.scores.len() == 2)
        {
            return Err("attack_all_search".into());
        }
    }
    let probe = f.pilot.probe();
    f.pilot
        .submit_recorded(&mut f.g, &v, &m, all, Some(&mut trace.pending))?;
    let attempt = crate::Decision {
        revision: v.revision,
        changed: m.base != all,
        ..Default::default()
    };
    trace.commit(&m, all, Some(&attempt), None, None)?;
    for expected in [
        Attack {
            card: plan.cards[1],
        },
        FinishAttackers,
    ] {
        let v = f.g.observe(P0);
        let Event::Choice(one) = f.pilot.next_recorded(
            &mut f.g,
            &v,
            p,
            &mut f.scratch,
            false,
            LIMIT,
            Some(trace.begin()),
        )?
        else {
            return Err("automatic_attack_all_suffix".into());
        };
        if one.actions != [expected] {
            return Err("wrong_attack_all_suffix".into());
        }
        f.pilot
            .submit_recorded(&mut f.g, &v, &one, 0, Some(&mut trace.pending))?;
        trace.commit(&one, 0, None, None, None)?;
    }
    if f.pilot.attacking_all()
        || f.pilot.probe() != probe
        || trace.decisions() != 1
        || f.pilot.stats.decisions != before.decisions + 1
        || f.pilot.stats.forced != before.forced + 2
        || f.g.observe(P0).attackers != plan.cards
    {
        return Err("attack_all_accounting".into());
    }
    Ok(())
}

// RustMage permits declaring both attackers before collecting the tax.
// One spare Plains cannot pay for both. The actor can abort payment and
// retry with individual attackers, without a stale or repeated group.
fn attack_tax(a: &Loaded) -> Result<()> {
    let haste = "Gingerbrute";
    let tax = "Archangel of Tithes";
    let mut f = Rig::deal(("Plains", &[haste, haste]), ("Plains", &[tax]))?;
    let v = f.reach(
        a,
        |v| v.turn == 9 && v.viewer == P0 && v.decision == "attackers",
        |v| {
            if v.viewer == P0 && v.turn < 5 && v.decision == "priority" {
                return Some(Pass);
            }
            if v.actions.iter().any(|x| matches!(x, PlayLand { .. })) {
                return None;
            }
            if main(v, P1) && v.turn == 8 {
                return play(v, tax);
            }
            if main(v, P0) && v.turn == 9 && board(v, P0) < 2 {
                return play(v, haste);
            }
            None
        },
    )?;
    if v.actions
        .iter()
        .filter(|x| matches!(x, Attack { .. }))
        .count()
        != 2
        || board(&v, P1) != 1
    {
        return Err("attack_tax_setup".into());
    }
    f.pilot.attack_all[0] = true;
    for step in 0..7 {
        let v = f.see(a)?;
        let Event::Choice(m) =
            f.pilot
                .next(&mut f.g, &v, &a.core.policy, &mut f.scratch, false, LIMIT)?
        else {
            return Err("automatic_attack_tax".into());
        };
        if step == 0 {
            if m.attack_all.as_ref().is_none_or(|p| p.cards.len() != 2) {
                return Err("missing_taxed_group".into());
            }
            f.pilot
                .submit_recorded(&mut f.g, &v, &m, m.actions.len(), None)?;
        } else if f.pilot.attacking_all() || m.actions == [FinishAttackers] {
            if m.len() != 1 {
                return Err("taxed_group_continuation".into());
            }
            f.pilot.submit(&mut f.g, &v, &m, &m.actions[0])?;
        } else if let Some(payment) = &v.attack_payment {
            if payment.generic != 2 || !m.meaningful() {
                return Err("wrong_attack_payment".into());
            }
            f.pilot.submit(&mut f.g, &v, &m, &AbortAttackPayment)?;
        } else if m.actions == [CancelAttackDeclaration] {
            f.pilot.submit(&mut f.g, &v, &m, &CancelAttackDeclaration)?;
        } else if step >= 4
            && m.attack_all.is_none()
            && v.attackers.is_empty()
            && m.actions
                .iter()
                .filter(|x| matches!(x, Attack { .. }))
                .count()
                == 2
        {
            return Ok(());
        } else {
            return Err("attack_payment_retry".into());
        }
    }
    Err("attack_payment_loop".into())
}

fn lethal(a: &Loaded) -> Result<()> {
    let (mut f, v) = lethal_position(a)?;
    let setup = f.world(&v, "Island", &[], &[])?;
    let menu = setup.observe(P0);
    let attack = take(&menu, |x| matches!(x, Attack { .. })).ok_or("attack missing")?;
    let ctrl = f.pilot.simulation(P0, 23);
    let mut line = Line::start(&setup, &menu, &ctrl, &attack, 27)?;
    let end = line.advance(
        &a.core,
        &mut f.scratch,
        Budget {
            steps: 120,
            ..Budget::terminal()
        },
        &mut Flat,
        false,
    )?;
    if end.is_some() || line.terminal() != Ok(1.) || f.g.outcome().is_some() {
        return Err("unscored lethal".into());
    }
    let mut skip = f.from(setup);
    skip.apply(&menu, FinishAttackers)?;
    let after = skip.reach(a, |v| v.step == Step::Main2, |_| None)?;
    if after.players[1].life != 10 {
        return Err("passing dealt damage".into());
    }
    if line.game.outcome() != Some(rustmage::Outcome::Winner(P0))
        || crate::rollout::result(line.game.outcome().unwrap(), P1) != 0.
        || crate::rollout::result(rustmage::Outcome::Draw, P1) != 0.5
    {
        return Err("terminal polarity".into());
    }
    Ok(())
}
fn block(a: &Loaded) -> Result<()> {
    let mut f = Rig::deal(
        ("Plains", &["Savannah Lions"]),
        ("Forest", &["Llanowar Elves"]),
    )?;
    let v = f.reach(
        a,
        |v| v.decision == "blockers" && v.viewer == P1 && v.turn == 3,
        |v| {
            if main(v, P0) && v.turn == 1 {
                play(v, "Savannah Lions")
            } else if main(v, P1) && v.turn == 2 {
                play(v, "Llanowar Elves")
            } else if v.decision == "attackers" {
                take(v, |x| matches!(x, Attack { .. }))
            } else {
                None
            }
        },
    )?;
    let setup = f.world(&v, "Plains", &[], &[])?;
    let menu = setup.observe(P1);
    let block = take(&menu, |x| matches!(x, Block { .. })).ok_or("missing block")?;
    for (x, life, bodies) in [(FinishBlockers, 18, 1), (block, 20, 0)] {
        let mut line = f.from(setup.clone());
        line.apply(&menu, x)?;
        let after = line.reach(a, |v| v.step == Step::Main2, |_| None)?;
        if after.players[1].life != life
            || board(&after, P0) != bodies
            || board(&after, P1) != bodies
        {
            return Err("wrong block outcome".into());
        }
    }
    Ok(())
}
fn sweep(a: &Loaded) -> Result<()> {
    let mut f = Rig::deal(
        ("Plains", &["Savannah Lions", "Savannah Lions"]),
        ("Plains", &[]),
    )?;
    let v = f.reach(
        a,
        |v| main(v, P0) && v.turn == 9,
        |v| {
            if main(v, P0) && v.turn == 1 {
                play(v, "Savannah Lions")
            } else {
                None
            }
        },
    )?;
    if board(&v, P0) != 1 {
        return Err("sweep board".into());
    }
    let cast = play(&v, "Savannah Lions").ok_or("no second threat")?;
    for hidden in [false, true] {
        let secrets: &[&str] = if hidden { &["Day of Judgment"] } else { &[] };
        let g = f.world(&v, "Plains", secrets, &[])?;
        for (idx, x) in [Pass, cast.clone()].into_iter().enumerate() {
            let mut b = f.from(g.clone());
            let start = b.g.observe(P0);
            b.apply(&start, x)?;
            let end = b.reach(
                a,
                |s| s.turn == 10 && s.step == Step::BeginCombat,
                |s| {
                    if main(s, P1) {
                        play(s, "Day of Judgment")
                    } else {
                        None
                    }
                },
            )?;
            let expected = if hidden { 0 } else { 1 + idx };
            if board(&end, P0) != expected || b.pilot.stats.taps < idx as u32 + u32::from(hidden) {
                return Err(format!(
                    "sweeper {hidden} {idx}: expected {expected} creatures saw {} and {} auto payments",
                    board(&end, P0),
                    b.pilot.stats.taps
                ));
            }
        }
    }
    Ok(())
}

fn faces(a: &Loaded, disguise: bool) -> Result<()> {
    let spell = if disguise {
        "Nervous Gardener"
    } else {
        "Manifest Dread"
    };
    let mut f = Rig::deal(("Forest", &[spell]), ("Island", &[]))?;
    let v = f.reach(
        a,
        |v| {
            v.viewer == P1
                && v.decision == "priority"
                && v.stack.is_empty()
                && !v.face_down_permanents.is_empty()
        },
        |v| {
            if main(v, P0) {
                if disguise {
                    take(v, |x| matches!(x, AnnounceDisguise { .. }))
                } else {
                    play(v, spell)
                }
            } else {
                take(v, |x| matches!(x, ChooseManifest { .. }))
            }
        },
    )?;
    let hidden = v.face_down_permanents[0];
    if hidden.underlying.is_some()
        || f.track[1].evidence.slots.len() != 1
        || f.track[1].evidence.slots[0].disguise != disguise
    {
        return Err(format!(
            "face visibility {} {:?}",
            disguise, f.track[1].broken
        ));
    }
    let c = if disguise { spell } else { "Llanowar Elves" };
    let pos = f.g.search_position(P1, v.revision)?;
    let correct = f.complete(&v, "Forest", &[], &[c])?;
    let mut missing = correct.clone();
    missing.concealed.clear();
    if Game::from_hypothesis(&pos, missing).is_ok() {
        return Err("accepted absent concealed assignment".into());
    }
    let g = Game::from_hypothesis(&pos, correct)?;
    if g.observe(P0).face_down_permanents[0].underlying != Some(card(c))
        || g.observe(P1).face_down_permanents[0].underlying.is_some()
    {
        return Err("face ownership".into());
    }
    let off = f.complete(&v, "Forest", &[], &["Forest"])?;
    let alt = Game::from_hypothesis(&pos, off);
    if alt.is_ok() == disguise {
        return Err(format!("concealment mask {disguise}"));
    }
    if let Ok(alt) = alt
        && json!(alt.observe(P1)) != json!(g.observe(P1))
    {
        return Err("manifest leaked".into());
    }
    Ok(())
}

fn reveal(a: &Loaded) -> Result<()> {
    let mut f = Rig::deal(("Swamp", &["Duress"]), ("Island", &[]))?;
    let v = f.reach(
        a,
        |v| main(v, P0) && v.players[0].lands_entered_this_turn > 0,
        |_| None,
    )?;
    let mut public = vec![];
    let mut shown = vec![];
    for fill in ["Island", "Forest"] {
        let world = f.world(&v, fill, &[], &[])?;
        let before = world.observe(P0);
        let mut line = f.from(world);
        line.apply(
            &before,
            play(&before, "Duress").ok_or("Duress unavailable")?,
        )?;
        let after = line.reach(
            a,
            |v| main(v, P0) && v.known_hand.len() >= 7,
            |v| {
                take(v, |x| {
                    matches!(
                        x,
                        ChooseTarget {
                            target: Target::Player(P1)
                        }
                    )
                })
            },
        )?;
        let pos = line.g.search_position(P0, after.revision)?;
        let valid = line.complete(&after, fill, &[], &[])?;
        let mut bad = valid.clone();
        let replacement = card("Mountain");
        *bad.seats[1].hand.first_mut().unwrap() = replacement;
        *bad.seats[1].main.first_mut().unwrap() = replacement;
        if Game::from_hypothesis(&pos, bad).is_ok() {
            return Err("Duress knowledge lost".into());
        }
        Game::from_hypothesis(&pos, valid)?;
        public.push(before);
        shown.push(after);
    }
    if json!(public[0]) != json!(public[1]) {
        return Err("hidden twins differ before reveal".into());
    }
    // Same history and menu under two incompatible hands must share a
    // continuation. A private look remembered in the prefix splits it
    // even after the current observations become identical again.
    let labels = Labels::root(&public[0]);
    let x = play(&public[0], "Duress").ok_or("no bluff alternative")?;
    let m = Menu {
        actions: vec![Pass, x],
        prior: vec![0.5; 2],
        actor: P0,
        revision: 0,
        base: 0,
        factored: false,
        attack_all: None,
        expanded: false,
    };
    for reveal in [false, true] {
        let mut tree = Tree::default();
        for i in 0..16usize {
            let world = (i / 2) % 2;
            let mut path = tree.plan(0, &labels, 0.78);
            if reveal {
                path.observe(&shown[world])?;
            }
            path.observe(&public[world])?;
            let j = path.act(&public[world], &m)?;
            path.backup(if j == world { 1. } else { 0. });
        }
        let mut actions = [0; 2];
        for w in 0..2 {
            let mut p = tree.frozen(0, &labels);
            if reveal {
                p.observe(&shown[w])?;
            }
            p.observe(&public[w])?;
            actions[w] = p.act(&public[w], &m)?;
            if p.hits != 1 {
                return Err("unexpected policy fallback in bluff".into());
            }
        }
        if (!reveal && (tree.len() != 1 || actions[0] != actions[1]))
            || (reveal && (tree.len() != 2 || actions != [0, 1]))
        {
            return Err(format!("strategy fusion {reveal} {actions:?}"));
        }
    }
    Ok(())
}

fn scry(a: &Loaded) -> Result<()> {
    let mut f = Rig::deal(("Forest", &["Temple of Mystery"]), ("Island", &[]))?;
    let mut top = None;
    let v = f.reach(
        a,
        |v| main(v, P0) && v.players[0].lands_entered_this_turn == 1,
        |v| {
            if let Some(c) = &v.library_choice {
                top = c.remaining.first().map(|x| x.card);
                take(v, |x| {
                    matches!(
                        x,
                        ArrangeLibrary {
                            destination: rustmage::LibraryDestination::Top,
                            ..
                        }
                    )
                })
            } else {
                play(v, "Temple of Mystery")
            }
        },
    )?;
    if top.is_none()
        || f.track[0].own_slots().first().copied().flatten() != top
        || !f.track[1].evidence.known_library.is_empty()
    {
        return Err(format!("private scry lost {top:?} {:?}", f.track[0].broken));
    }
    f.track[0].ready(&v)?;
    let pos = f.g.search_position(P0, v.revision)?;
    let w = crate::world::Worlds::new(&a.belief, &mut f.track[0], &v, &f.decks[0], pos)?;
    let g = w.build(7781, false)?;
    let before = v
        .objects
        .iter()
        .filter(|o| o.zone == Zone::Hand && Some(o.card) == top)
        .count();
    let mut branch = f.from(g);
    let after = branch.reach(
        a,
        |s| s.turn == 3 && s.step == Step::Draw && s.viewer == P0,
        |_| None,
    )?;
    if after
        .objects
        .iter()
        .filter(|o| o.zone == Zone::Hand && Some(o.card) == top)
        .count()
        != before + 1
    {
        return Err("known top draw lost".into());
    }
    Ok(())
}

fn outside_decline(
    a: &Loaded,
    spell: &str,
    land: &str,
    opening: &[&str],
    count: usize,
) -> Result<()> {
    let resolve = |f: &mut Rig| -> Result<Observation> {
        let choice = f.reach(
            a,
            |v| v.outside_choice.is_some(),
            |v| {
                if main(v, P0) {
                    play(v, "Mountain").or_else(|| play(v, spell))
                } else if main(v, P1) && v.turn == 2 {
                    play(v, "Llanowar Elves")
                } else {
                    None
                }
            },
        )?;
        if choice.viewer != P0
            || !choice.actions.contains(&DeclineOutsideCards)
            || choice
                .actions
                .iter()
                .any(|x| !matches!(x, DeclineOutsideCards | Concede))
            || f.g.search_position(P0, choice.revision).is_ok()
        {
            return Err("expected a private outside choice with search suspended".into());
        }
        f.apply(&choice, DeclineOutsideCards)?;
        let priority = f.see(a)?;
        if !main(&priority, P0) {
            return Err("decline did not resume priority".into());
        }
        Ok(priority)
    };
    let mut f = Rig::deal((land, opening), ("Forest", &["Llanowar Elves"]))?;
    for i in 0..count {
        let priority = resolve(&mut f)?;
        f.track[0].ready(&priority)?;
        let before = f.g.snapshot();
        let mut child = f.world(&priority, "Forest", &[], &[])?;
        // Replace the opposing hand and library, then import the same
        // completion from that indistinguishable position.
        let twin = f.world(&priority, "Island", &[], &[])?;
        let rebuilt = Game::from_hypothesis(
            &twin.search_position(P0, twin.revision())?,
            f.complete(&priority, "Forest", &[], &[])?,
        )?;
        if rebuilt.snapshot() != child.snapshot() {
            return Err("hidden cards affected the outside branch".into());
        }
        child.apply(P0, Pass).map_err(|_| "pass after decline")?;
        if i + 1 < count {
            // Exercise another decline in the sampled game independently of
            // the live ledger, then import that game's next priority as well.
            let mut line = f.from(child);
            let next = resolve(&mut line)?;
            line.world(&next, "Forest", &[], &[])?;
        }
        if f.g.revision() != priority.revision || f.g.snapshot() != before {
            return Err("outside branch changed the live game".into());
        }
    }
    // The other player must be able to search too, even on later turns.
    let attack = f.reach(a, |v| v.viewer == P1 && v.decision == "attackers", |_| None)?;
    f.track[1].ready(&attack)?;
    let creature = take(&attack, |x| matches!(x, Attack { .. })).ok_or("missing attacker")?;
    let mut child = f.world(&attack, land, &[], &[])?;
    child
        .apply(P1, creature.clone())
        .map_err(|_| "attack after decline")?;
    if spell == "North Wind Avatar" {
        f.apply(&attack, creature)?;
        let blocks = f.reach(a, |v| v.decision == "blockers", |_| None)?;
        f.track[0].ready(&blocks)?;
        let block = take(&blocks, |x| matches!(x, Block { .. })).ok_or("missing blocker")?;
        f.world(&blocks, "Forest", &[], &[])?
            .apply(P0, block)
            .map_err(|_| "block after decline")?;
    }
    Ok(())
}

pub fn run(dir: &Path, models: &Path) -> Result<()> {
    let a = std::sync::Arc::new(Loaded::new(dir, models)?);
    let mut good = vec![];
    let mut failures = vec![];
    type Case = (&'static str, fn(&Loaded) -> Result<()>);
    let tests: [Case; _] = [
        ("extrapolate_twice", |a| {
            let spell = "Extrapolate the Impossible";
            outside_decline(a, spell, "Swamp", &[spell, spell], 2)
        }),
        ("north_wind_avatar", |a| {
            let spell = "North Wind Avatar";
            outside_decline(a, spell, "Island", &[spell, "Mountain"], 1)
        }),
        ("lethal", lethal),
        ("kaito_emblems", kaito_emblems),
        ("vulcan_mind_meld", exile_cases::run),
        ("search_for_lethal", search_lethal),
        ("attack_all", attack_all),
        ("attack_tax", attack_tax),
        ("block", block),
        ("sweeper", sweep),
        ("manifest", |a| faces(a, false)),
        ("disguise", |a| faces(a, true)),
        ("duress_and_bluff", reveal),
        ("scry", scry),
        ("repeated_mulligans", mulligans),
        ("shuffle", shuffle),
        ("watchdog", guard),
        ("atomic_payment", |a| atomic(a, false)),
        ("preset_atomic_payment", |a| atomic(a, true)),
        ("hold_mana_for_response", interaction),
        ("leaf_perspectives_and_batch", values),
        ("reused_token_slots", tokens),
        ("retired_stack_source", retired_source),
        ("unfinished_outcomes", unfinished),
        ("large_inventory", large_inventory),
        ("long_game", long_game),
    ];
    for (name, test) in tests {
        match crate::play::catch_engine(|| test(&a)) {
            Ok(()) => good.push(name),
            Err(e) => failures.push(format!("{name}: {e}")),
        }
    }
    match crate::play::catch_engine(|| spyglass(&a)) {
        Ok(()) => good.push("spyglass_both_decks"),
        Err(e) => failures.push(format!("spyglass_both_decks: {e}")),
    }
    for (name, land, spell, prompt) in [
        (
            "target_and_payment",
            "Mountain",
            "Lightning Strike",
            "targets",
        ),
        ("modal_spell", "Forest", "Pick Your Poison", "spell_mode"),
        ("spell_x", "Forest", "Nature's Rhythm", "x"),
        (
            "target_after_pass",
            "Mountain",
            "Viashino Pyromancer",
            "trigger",
        ),
    ] {
        match crate::play::catch_engine(|| spell_choices(&a, land, spell, prompt, false)) {
            Ok(()) => good.push(name),
            Err(e) => failures.push(format!("{name}: {e}")),
        }
    }
    match crate::play::catch_engine(|| {
        spell_choices(&a, "Mountain", "Lightning Strike", "targets", true)
    }) {
        Ok(()) => good.push("timed_target_and_automatic_payment"),
        Err(e) => failures.push(format!("timed_target_and_automatic_payment: {e}")),
    }
    match crate::play::catch_engine(|| both_seats(&a)) {
        Ok(()) => good.push("live_both_seats"),
        Err(e) => failures.push(format!("live_both_seats: {e}")),
    }
    println!("{}", json!({"passed":good,"failed":failures}));
    if !failures.is_empty() {
        return Err("fixture failures".into());
    }
    Ok(())
}

fn mulligans(a: &Loaded) -> Result<()> {
    let mut f = Rig::deal(("Forest", &["Llanowar Elves"]), ("Island", &[]))?;
    let mut redraw = [2, 1];
    let mut bottom = [Vec::new(), Vec::new()];
    let v = f.reach(
        a,
        |v| main(v, P0),
        |v| {
            let i = v.viewer.index();
            if redraw[i] != 0 && v.actions.contains(&Mulligan) {
                // RustMage bottoms after every redraw. Only cards from the
                // final redraw survive the next shuffle.
                bottom[i].clear();
                redraw[i] -= 1;
                return Some(Mulligan);
            }
            let next = take(v, |x| matches!(x, Bottom { .. }))?;
            if let Bottom { card: id } = next {
                bottom[i].insert(0, Some(v.objects.iter().find(|o| o.id == id)?.card));
            }
            Some(next)
        },
    )?;
    if bottom[0].len() != 2 || bottom[1].len() != 1 || redraw != [0, 0] {
        return Err("incorrect opening choices".into());
    }
    for i in [0, 1] {
        let t = &f.track[i];
        let event = t.events.first().ok_or("no public event after redraw")?;
        if t.broken.is_some()
            || !t.own_slots().ends_with(&bottom[i])
            || t.own_slots().iter().flatten().count() != bottom[i].len()
            || !t.evidence.known_library.is_empty()
            || event[25] != bottom[1 - i].len() as i32
            || event[26] != bottom[i].len() as i32
        {
            return Err(format!(
                "opening history seat {i} {:?} counts {:?} own known {}",
                t.broken,
                &event[25..27],
                t.own_slots().iter().flatten().count()
            ));
        }
    }
    let pos = f.g.search_position(P0, v.revision)?;
    let worlds = crate::world::Worlds::new(&a.belief, &mut f.track[0], &v, &f.decks[0], pos)?;
    worlds.build(991, false)?;
    Ok(())
}

fn shuffle(a: &Loaded) -> Result<()> {
    let mut f = Rig::deal(
        ("Forest", &["Evolving Wilds", "Temple of Mystery"]),
        ("Island", &[]),
    )?;
    let v = f.reach(
        a,
        |v| main(v, P0) && v.turn == 3 && v.players[0].lands_entered_this_turn == 1,
        |v| {
            if v.library_choice.is_some() {
                return take(v, |x| {
                    matches!(
                        x,
                        ArrangeLibrary {
                            destination: rustmage::LibraryDestination::Top,
                            ..
                        }
                    )
                });
            }
            play(
                v,
                if v.turn == 1 {
                    "Evolving Wilds"
                } else {
                    "Temple of Mystery"
                },
            )
        },
    )?;
    if !f.track[0].own_slots().first().is_some_and(Option::is_some) {
        return Err("no pre-shuffle knowledge".into());
    }
    let start = f.g.search_shuffles();
    let activate = take(&v, |x| {
        matches!(x, AnnounceActivate { .. } | Activate { .. })
    })
    .ok_or("activate Evolving Wilds")?;
    f.apply(&v, activate)?;
    let mut searched = false;
    let after = f.reach(
        a,
        |v| {
            main(v, P0)
                && v.turn == 3
                && v.objects
                    .iter()
                    .any(|o| o.card == card("Evolving Wilds") && o.zone == Zone::Graveyard)
                && v.players[0].lands_entered_this_turn > 1
        },
        |v| {
            if v.search_choice.is_some() {
                searched = true;
                return take(v, |x| matches!(x, ChooseSearch { .. }))
                    .or_else(|| take(v, |x| *x == FinishSearch));
            }
            None
        },
    )?;
    let end = f.g.search_shuffles();
    if !searched
        || end[0] != start[0] + 1
        || end[1] != start[1]
        || f.track[0].own_slots().iter().any(Option::is_some)
    {
        return Err(format!(
            "shuffle did not clear look {:?} -> {:?} searched={searched}",
            start, end
        ));
    }
    f.track[0].ready(&after)?;
    Ok(())
}

fn guard(_: &Loaded) -> Result<()> {
    use std::{
        sync::{atomic::AtomicBool, mpsc},
        time::{Duration, Instant},
    };
    let mut watchdog = crate::deadline::Guard::default();
    let later = || Instant::now() + Duration::from_secs(2);
    if watchdog.run(later(), Some(&AtomicBool::new(true)), |_| Ok(1))
        != Err("search_cancelled".into())
    {
        return Err("ignored cancellation".into());
    }
    if watchdog.run(later(), None, |_| Ok(2))? != 2 {
        return Err("lost answer".into());
    }
    let (tx, rx) = mpsc::sync_channel::<()>(1);
    let timeout = watchdog.run(
        Instant::now() + Duration::from_millis(15),
        None,
        move |_| {
            let _ = rx.recv_timeout(Duration::from_secs(2));
            Ok(3)
        },
    );
    let busy = watchdog.run(later(), None, |_| Ok(4));
    let _ = tx.send(());
    if timeout != Err("search_timeout".into()) || busy != Err("search_worker_busy".into()) {
        return Err("blocked caller or accepted another job".into());
    }
    Ok(())
}

fn atomic(a: &Loaded, preset: bool) -> Result<()> {
    let mut f = Rig::deal(("Forest", &["Gigantosaurus"]), ("Island", &[]))?;
    if preset {
        f.pilot.configure(0, &crate::SearchEffort::Max.settings()?);
        f.pilot
            .configure(1, &crate::SearchEffort::Normal.settings()?);
    }
    let v = f.reach(
        a,
        |v| v.viewer == P0 && v.decision == "pay_costs" && v.payment_request.is_some(),
        |v| {
            if main(v, P0) && v.turn >= 9 {
                play(v, "Gigantosaurus")
            } else {
                None
            }
        },
    )?;
    let start = f.g.revision();
    let original = json!(v);
    let before = f.pilot.probe();
    if preset {
        let mut branch = f.pilot.simulation(P0, 42);
        let mut game = f.g.clone();
        let streams = branch.probe();
        let Event::Paid(span) =
            branch.next(&mut game, &v, &a.core.policy, &mut f.scratch, false, LIMIT)?
        else {
            return Err("simulated spell payment became a policy choice".into());
        };
        if !span.native || span.steps < 5 || branch.probe() != streams {
            return Err("simulated payment split or consumed a policy draw".into());
        }
    }
    let mut limited = f.pilot.clone();
    let result = limited.next(&mut f.g, &v, &a.core.policy, &mut f.scratch, false, 1);
    if result.err().as_deref() != Some("payment_step_limit")
        || json!(f.g.observe(P0)) != original
        || f.g.revision() != start
    {
        return Err("partially committed over-budget payment".into());
    }
    let votes = f.pilot.stats.decisions;
    let Event::Paid(span) =
        f.pilot
            .next(&mut f.g, &v, &a.core.policy, &mut f.scratch, false, LIMIT)?
    else {
        return Err("spell payment became a policy choice".into());
    };
    if !span.native
        || span.steps < 5
        || f.g.revision() != start + span.steps as u64
        || f.pilot.probe() != before
        || f.pilot.stats.decisions != votes
    {
        return Err(format!("payment dispatch, {} primitive steps", span.steps));
    }
    for k in &mut f.track {
        k.paid(span, start);
    }
    let mut wrong = f.track[0].clone();
    wrong.paid(span, start);
    if wrong.broken.is_none() {
        return Err("duplicate grant not rejected".into());
    }
    f.see(a)?;
    if f.track.iter().any(|k| k.broken.is_some()) {
        return Err("lost observer at payment".into());
    }
    if f.pilot
        .next(&mut f.g, &v, &a.core.policy, &mut f.scratch, false, LIMIT)
        .err()
        .as_deref()
        != Some("stale_decision")
    {
        return Err("stale payment accepted".into());
    }
    Ok(())
}

// A Clue is already retired when the controller gets priority on
// the draw ability. No other token remains to keep the old id alive.
// Resolving the draw must work, and new Rabbits must not acquire the
// retired source's exact incarnation.
fn retired_source(a: &Loaded) -> Result<()> {
    let mut f = Rig::deal(
        ("Plains", &["Novice Inspector", "Hop to It"]),
        ("Swamp", &[]),
    )?;
    let activation = |v: &Observation| {
        let clue = v
            .objects
            .iter()
            .find(|o| o.zone == Zone::Battlefield && o.token.is_some())?;
        let action = take(v, |x| {
            matches!(x,
                AnnounceActivate {card,..} | Activate {card,..} if *card == clue.id
            )
        })?;
        Some((clue.reference, action))
    };
    let v = f.reach(
        a,
        |v| v.turn == 3 && main(v, P0) && activation(v).is_some(),
        |v| {
            if v.turn == 1 && main(v, P0) {
                play(v, "Novice Inspector")
            } else {
                None
            }
        },
    )?;
    let (clue, action) = activation(&v).ok_or("Clue activation missing")?;
    f.apply(&v, action)?;
    let ready = f.reach(
        a,
        |v| {
            v.viewer == P0
                && v.decision == "priority"
                && v.turn == 3
                && !v.stack.is_empty()
                && !v.objects.iter().any(|o| o.token.is_some())
        },
        |_| None,
    )?;
    let mut line = f.from(f.world(&ready, "Swamp", &[], &[])?);
    let after = line.reach(a, |v| main(v, P0), |_| None)?;
    if after.turn != 3 || after.players[0].hand_count != ready.players[0].hand_count + 1 {
        return Err("draw did not resolve on imported stack".into());
    }
    let next = line.reach(
        a,
        |v| v.turn == 5 && main(v, P0) && play(v, "Hop to It").is_some(),
        |_| None,
    )?;
    line.apply(
        &next,
        play(&next, "Hop to It").ok_or("token maker missing")?,
    )?;
    let end = line.reach(a, |v| main(v, P0), |_| None)?;
    let rabbits = end
        .objects
        .iter()
        .filter(|o| o.zone == Zone::Battlefield && o.token.is_some())
        .collect::<Vec<_>>();
    if rabbits.len() != 3
        || !rabbits.iter().any(|o| o.id == clue.card)
        || rabbits.iter().any(|o| o.reference == clue)
    {
        return Err("retired stack source was lost or resurrected".into());
    }
    Ok(())
}

fn tokens(a: &Loaded) -> Result<()> {
    let mut f = Rig::deal(
        ("Plains", &["Hop to It", "Hop to It"]),
        ("Swamp", &["Stab"]),
    )?;
    let v = f.reach(
        a,
        |v| v.turn == 7 && main(v, P0),
        |v| {
            if v.turn == 5 && main(v, P0) {
                return play(v, "Hop to It");
            }
            if v.turn == 6 && main(v, P1) {
                return play(v, "Stab");
            }
            if v.viewer == P1 {
                let target = v
                    .objects
                    .iter()
                    .filter(|o| o.token.is_some() && o.zone == Zone::Battlefield)
                    .map(|o| o.id)
                    .min()?;
                return take(
                    v,
                    |x| matches!(x,ChooseTarget{target:Target::Card(id)} if *id==target),
                );
            }
            None
        },
    )?;
    let count = |v: &Observation| {
        v.objects
            .iter()
            .filter(|o| o.token.is_some() && o.zone == Zone::Battlefield)
            .count()
    };
    if count(&v) != 2 {
        return Err(format!(
            "expected 2 tokens after removal, got {}",
            count(&v)
        ));
    }
    let g = f.world(&v, "Swamp", &[], &[])?;
    let mut line = f.from(g);
    let v = line.g.observe(P0);
    line.apply(
        &v,
        play(&v, "Hop to It").ok_or("missing second token producer")?,
    )?;
    let end = line.reach(a, |v| main(v, P0), |_| None)?;
    if count(&end) != 5 {
        return Err("retired token slot lost".into());
    }
    Ok(())
}

fn interaction(a: &Loaded) -> Result<()> {
    let mut f = Rig::deal(
        (
            "Plains",
            &["Savannah Lions", "Savannah Lions", "Shardmage's Rescue"],
        ),
        ("Swamp", &[]),
    )?;
    let v = f.reach(
        a,
        |v| v.turn == 3 && main(v, P0),
        |v| {
            if v.turn == 1 && main(v, P0) {
                play(v, "Savannah Lions")
            } else {
                None
            }
        },
    )?;
    let first = v
        .objects
        .iter()
        .find(|o| o.card == card("Savannah Lions") && o.zone == Zone::Battlefield)
        .ok_or("first creature missing")?
        .id;
    let spend = play(&v, "Savannah Lions").ok_or("second creature missing")?;
    let world = f.world(&v, "Swamp", &["Stab"], &[])?;
    for (hold, x) in [(true, Pass), (false, spend)] {
        let mut b = f.from(world.clone());
        let initial = b.g.observe(P0);
        b.apply(&initial, x)?;
        let mut used = false;
        let after = b.reach(
            a,
            |v| v.turn >= 4 && main(v, P1),
            |s| {
                if let Some(x) = take(
                    s,
                    |x| matches!(x,ChooseTarget{target:Target::Card(id)} if *id==first),
                ) {
                    return Some(x);
                }
                if s.viewer == P1 && s.decision == "priority" && s.stack.is_empty() {
                    return play(s, "Stab");
                }
                if s.viewer == P0 && s.decision == "priority" {
                    if s.stack.last().is_some_and(|x| x.controller == P1)
                        && let Some(x) = play(s, "Shardmage's Rescue")
                    {
                        used = true;
                        return Some(x);
                    }
                    return take(s, |x| *x == Pass);
                }
                None
            },
        )?;
        let live = after
            .objects
            .iter()
            .any(|o| o.id == first && o.zone == Zone::Battlefield);
        if used != hold
            || live != hold
            || !after
                .objects
                .iter()
                .any(|o| o.card == card("Stab") && o.zone == Zone::Graveyard)
        {
            return Err(format!(
                "holding up mana {hold}, protection {used}, survived {live}"
            ));
        }
    }
    Ok(())
}

fn values(a: &Loaded) -> Result<()> {
    let mut f = Rig::deal(("Forest", &["Llanowar Elves"]), ("Island", &[]))?;
    let v = f.reach(a, |v| main(v, P0), |_| None)?;
    let mut pairs = vec![];
    for spell in [None, Some("Day of Judgment"), Some("Stab")] {
        let world = f.world(&v, "Island", spell.as_slice(), &[])?;
        let x = a.core.projection.pair(&world, &world.observe(P0));
        let y = a.core.projection.pair(&world, &world.observe(P1));
        if x != y {
            return Err("different seat projections".into());
        }
        pairs.push(x);
    }
    if pairs[0][1] == pairs[1][1] {
        return Err("sampled hand not represented".into());
    }
    let m = &a.models;
    for model in [&m.board, &m.visible, &m.sampled] {
        let us = model.batch(&pairs, P0)?;
        let them = model.batch(&pairs, P1)?;
        for (i, x) in pairs.iter().enumerate() {
            if (us[i] - model.score(x, P0)?).abs() > 1e-7
                || (them[i] - model.score(x, P1)?).abs() > 1e-7
            {
                return Err("batch/scalar value mismatch".into());
            }
            if model.kind == crate::value::Kind::Visible {
                if us[i] != us[0] {
                    return Err("visible model read opponent hand".into());
                }
            } else if (us[i] + them[i] - 1.).abs() > 1e-6 {
                return Err("seat inversion".into());
            }
        }
    }
    Ok(())
}

fn unfinished(_: &Loaded) -> Result<()> {
    use crate::{panel::GameRow, report, schedule::Deal};
    let games: Vec<_> = ["win", "loss", "draw", "unfinished"]
        .into_iter()
        .enumerate()
        .map(|(index, s)| GameRow {
            index,
            outcome: s.into(),
            reason: (index == 3).then(|| "turn_limit".to_string()),
            ..Default::default()
        })
        .collect();
    let deals: Vec<_> = (0..4)
        .map(|index| Deal {
            index,
            block_id: 0,
            seed: 0,
            learner_seat: index % 2,
            starting_player: crate::schedule::seat(index / 2),
            decks: Default::default(),
            deck_variants: Default::default(),
        })
        .collect();
    let r = report::summarize(&games, &deals, 1.)?;
    if r["results"]["score"] != 0.5
        || r["results"]["sensitivity"] != json!([0.375, 0.625])
        || r["natural_score_and_95pct"] != json!([0.5, 0.5, 0.5])
        || r["unfinished_as_losses_and_95pct"][1] != 0.375
        || r["unfinished_as_wins_and_95pct"][2] != 0.625
        || !r["all_natural_block_score_and_95pct"].is_null()
        || report::resolved_interval(&[(0., 0)]).is_some()
    {
        return Err("incorrect unfinished-game accounting".into());
    }
    Ok(())
}

// Spyglass sees the opposing hand through a private entry prompt. Its
// controller must still be able to name a card from their own hand.
fn spyglass(a: &std::sync::Arc<Loaded>) -> Result<()> {
    use crate::{Mode, Seat, Settings, Table, Transition};
    use rustmage::{CardName, EntryChoiceValue};
    let spell = "Sorcerous Spyglass";
    let mut f = Rig::deal(("Plains", &[spell, "Bear Cub"]), ("Island", &["Shock"]))?;
    f.track[0] = Knowledge::new(P0).with_names(true);
    let mut v = f.reach(
        a,
        |v| v.viewer == P0 && v.decision == "entry_value",
        |v| main(v, P0).then(|| play(v, spell)).flatten(),
    )?;
    if !crate::naming::large(&v) {
        return Err("expected a full name menu".into());
    }
    f.track[0].shortlist(&mut v, &f.decks[0], &a.belief);
    let named = |name| ChooseEntryValue {
        value: EntryChoiceValue::CardName(CardName::from_name(name).unwrap()),
    };
    if !v.actions.contains(&named("Bear Cub"))
        || !v.actions.contains(&named("Shock"))
        || crate::naming::large(&v)
    {
        return Err("missing own or privately inspected name".into());
    }
    let known = ["Plains", spell, "Bear Cub", "Island", "Shock"].map(named);
    if !v
        .actions
        .iter()
        .any(|x| *x != Concede && !known.contains(x))
    {
        return Err("missing belief names".into());
    }

    // Starting the live table here also exercises the missing-history
    // fallback. The dispatched choice must match the filtered policy draw.
    let mut prompt = f.g.observe(P0);
    let mut track = Knowledge::new(P0).with_names(true);
    track.observe(
        &prompt,
        f.g.search_shuffles(),
        &a.belief.bank,
        f.g.search_exiles(prompt.viewer),
    );
    track.shortlist(&mut prompt, &f.decks[0], &a.belief);
    let Event::Choice(m) = Pilot::new(123).next(
        &mut f.g,
        &prompt,
        &a.core.policy,
        &mut Scratch::default(),
        false,
        LIMIT,
    )?
    else {
        return Err("expected a naming choice".into());
    };
    let cfg = Settings {
        mode: Mode::Search,
        ..Default::default()
    };
    let seats = [Seat::configured(a, &cfg), Seat::sampled(&a.core.policy)];
    let mut table = Table::start(f.g, f.decks, seats, 123, 42)?;
    match table.step(P0, v.revision, None)? {
        Transition::Played(x) if x == m.actions[m.base] => Ok(()),
        _ => Err("live card name disagreed with filtered policy".into()),
    }
}

fn long_game(a: &Loaded) -> Result<()> {
    let mut f = Rig::deal(("Forest", &[]), ("Island", &[]))?;
    f.pilot.stats.steps = 6000;
    let v = f.reach(a, |v| v.turn > 50 && main(v, P0), |_| None)?;
    f.track[0].ready(&v)?;
    let pos = f.g.search_position(P0, v.revision)?;
    let worlds = crate::world::Worlds::new(&a.belief, &mut f.track[0], &v, &f.decks[0], pos)?;
    worlds.build(42, false)?;
    Ok(())
}

// Exercise the reader independently of the engine's opening hand size.
fn large_inventory(a: &Loaded) -> Result<()> {
    let mut f = Rig::deal(("Forest", &[]), ("Island", &[]))?;
    f.reach(a, |v| main(v, P0), |_| None)?;
    let k = &mut f.track[0];
    let e = &mut k.evidence;
    e.board.resize(171, [3, 9, 0, 1, 1]);
    e.hand = 17;
    e.library = 43;
    let pred = a
        .belief
        .forecast(&mut k.memory, &mut k.cache, &k.events, e)?;
    let draw = a
        .belief
        .draw(&pred, e, &k.memory, &mut crate::rng::Rng::seeded(42), false)?;
    if draw.hand.len() != 17 || draw.rest.len() != 43 {
        return Err("large inventory lost cards".into());
    }
    Ok(())
}

fn spell_choices(
    a: &std::sync::Arc<Loaded>,
    land: &str,
    spell: &str,
    prompt: &str,
    timed: bool,
) -> Result<()> {
    use crate::{
        Mode, Settings,
        player::{LiveDecision, PlayerSearch},
    };
    // Force comparisons even if a fixture gives one action over 95%.
    let mut cfg = Settings {
        mode: Mode::Search,
        confidence_threshold: None,
        search: crate::SearchConfig {
            width: 2,
            worlds: 1,
            max_worlds: 1,
            depth: 1,
            tree_rounds: 1,
            ..Default::default()
        },
        ..Default::default()
    };
    if timed {
        let max = crate::SearchEffort::Max.settings()?;
        cfg.gate = max.gate;
        cfg.search.depth = 2;
        cfg.search.insurance_depth = Some(1);
        cfg.search.time_ms = max.search.time_ms;
        cfg.search.turn_time_ms = max.search.turn_time_ms;
    }
    let mut f = Rig::deal((land, &[spell]), ("Island", &[]))?;
    let mut p = PlayerSearch::new(P0, &cfg, 0);
    let triggered = prompt == "trigger";
    if triggered {
        let v = f.reach(
            a,
            |v| v.viewer == P1 && v.decision == "priority" && !v.stack.is_empty(),
            |v| main(v, P0).then(|| play(v, spell)).flatten(),
        )?;
        p.track = f.track[0].clone();
        p.begin_choice(&f.g, &f.g.observe(P0), &Pass);
        f.apply(&v, Pass)?;
    } else {
        let v = f.reach(
            a,
            |v| main(v, P0) && v.turn >= 7 && play(v, spell).is_some(),
            |_| None,
        )?;
        p.track = f.track[0].clone();
        let cast = play(&v, spell).unwrap();
        p.begin_choice(&f.g, &v, &cast);
        f.apply(&v, cast)?;
    }
    if !f.g.search_needs_origin() {
        return Err("expected pending choice".into());
    }
    f.pilot.configure(0, &cfg);
    f.pilot.configure(1, &cfg);
    let mut compared = vec![];
    for _ in 0..16 {
        let v = f.see(a)?;
        if v.decision == "priority" {
            break;
        }
        let before = f.pilot.probe();
        let decisions = f.pilot.stats.decisions;
        let steps = f.pilot.stats.steps;
        let taps = f.pilot.stats.taps;
        let m = match f
            .pilot
            .next(&mut f.g, &v, &a.core.policy, &mut f.scratch, false, LIMIT)?
        {
            Event::Paid(span) => {
                // Lightning Strike needs a strategic target. Its mana then
                // belongs to one native transaction with no policy draw.
                if !timed
                    || prompt != "targets"
                    || !compared.contains(&"targets")
                    || v.decision != "pay_costs"
                    || !span.native
                    || span.steps < 2
                    || f.g.revision() != v.revision + u64::from(span.steps)
                    || f.pilot.stats.steps != steps + span.steps
                    || f.pilot.stats.taps != taps + 1
                    || f.pilot.stats.decisions != decisions
                    || f.pilot.probe() != before
                {
                    return Err(format!("unexpected payment {span:?} after {compared:?}"));
                }
                return Ok(());
            }
            Event::Choice(menu) => menu,
        };
        if cfg.automatic_spells()
            && m.actions
                .iter()
                .any(|action| crate::payment::funding(&v, action))
        {
            return Err("manual funding offered to spell policy".into());
        }
        if m.meaningful() && crate::world::searchable(&v) {
            p.track = f.track[0].clone();
            p.choose(
                LiveDecision {
                    game: &f.g,
                    view: &v,
                    menu: &m,
                    pilot: &f.pilot,
                },
                &f.decks[0],
                a,
                None,
            )?;
            let d = p
                .stats
                .attempts
                .last()
                .filter(|d| d.revision == v.revision)
                .ok_or_else(|| format!("{} skipped {:?}", v.decision, m.actions))?;
            if let Some(e) = &d.failure {
                return Err(format!("{}: {e}", v.decision));
            }
            if timed
                && (d.completed_depth != Some(2)
                    || d.shallow_us.is_none()
                    || d.backup_reason.is_some())
            {
                return Err("expected a complete preliminary and target search".into());
            }
            compared.push(v.decision);
            if triggered && v.decision == "targets"
                || compared.contains(&prompt)
                    && (prompt != "targets" || !timed && compared.contains(&"pay_costs"))
            {
                return Ok(());
            }
        }
        let next = m
            .actions
            .iter()
            .find(|x| {
                matches!(
                    x,
                    ChooseTarget {
                        target: Target::Player(P1)
                    } | TapMana { .. }
                        | PayCosts { .. }
                )
            })
            .unwrap_or(&m.actions[0])
            .clone();
        p.extend_choice(v.revision, &next);
        f.apply(&v, next)?;
    }
    Err(format!("expected {prompt}, compared {compared:?}"))
}

fn both_seats(a: &std::sync::Arc<Loaded>) -> Result<()> {
    use crate::{Gate, Mode, Seat, Settings, Table, Transition};
    use std::sync::atomic::AtomicBool;
    let cfg = Settings {
        mode: Mode::Shadow,
        gate: Gate::All,
        // Exercise both cancellation and a completed comparison per seat.
        // The fixture often gives almost all the probability to one action.
        confidence_threshold: None,
        max_attempts: 5,
        search: crate::SearchConfig {
            worlds: 2,
            max_worlds: 2,
            depth: 2,
            ..Default::default()
        },
        ..Default::default()
    };
    let make = || Config {
        decks: [
            main_deck("Forest", &["Llanowar Elves"]),
            main_deck("Plains", &["Savannah Lions"]),
        ],
        seed: 42,
        starting_player: P0,
        deck_rules: DeckRules::Constructed,
    };
    // Run ordinary policy inference and training recording through the
    // confidence shortcut before testing cancellation on the same seed.
    let mut learner = cfg.clone();
    learner.mode = Mode::Search;
    learner.use_uncapped_search();
    learner.search.tree_rounds = 2;
    // The low-spell control decks often spend four turns on confident
    // passes. Give the learner an actual casting and payment sequence.
    let mut opening = make();
    opening.decks[0] = main_deck(
        "Mountain",
        &[
            "Lightning Strike",
            "Burst Lightning",
            "Charming Scoundrel",
            "Viashino Pyromancer",
            "Heartfire Hero",
            "Fanatical Firebrand",
            "Goblin Boarders",
            "Scorching Dragonfire",
        ],
    );
    let mut training = Table::new(
        opening,
        [Seat::configured(a, &learner), Seat::configured(a, &learner)],
        1457,
        0,
    )?;
    let mut trace = crate::trace_rl::Trace::default();
    let mut skipped = false;
    let mut reused = false;
    while let Some(p) = training.actor() {
        if training.controller().turns > 4 {
            break;
        }
        let rev = training.revision();
        let old = training.stats(p).unwrap();
        let before = (old.confidence_skips, old.plan_reuses, trace.decisions());
        training.step_training(p, rev, &mut trace)?;
        let stats = training.stats(p).unwrap();
        let confident = stats.confidence_skips > before.0;
        let planned = stats.plan_reuses > before.1;
        if confident || planned {
            if confident && planned
                || stats.attempts.iter().any(|d| d.revision == rev)
                || trace.decisions() != before.2 + 1
            {
                return Err("shortcut counted twice or missing training draw".into());
            }
            skipped |= confident;
            reused |= planned;
            if skipped && reused {
                break;
            }
        }
    }
    if !skipped || !reused {
        return Err(format!(
            "live shortcut coverage: confidence={skipped}, plan={reused}"
        ));
    }
    let mut table = Table::new(
        make(),
        [Seat::configured(a, &cfg), Seat::configured(a, &cfg)],
        1457,
        0,
    )?;
    let policy = Settings::default();
    let mut control = Table::new(
        make(),
        [Seat::configured(a, &policy), Seat::configured(a, &policy)],
        1457,
        0,
    )?;
    let actor = table.actor().ok_or("missing actor")?;
    if table.step(actor.other(), 0, None).is_ok()
        || table.step(actor, 1, None).is_ok()
        || table.revision() != 0
    {
        return Err("stale token consumed".into());
    }
    let stop = AtomicBool::new(true);
    while let Some(p) = table.actor() {
        let rev = table.revision();
        let first = table.stats(p).unwrap().attempts.is_empty();
        let next = table.step(p, rev, first.then_some(&stop))?;
        let normal = control.step(p, rev, None)?;
        let same = match (next, normal) {
            (Transition::Played(x), Transition::Played(y)) => x == y,
            (
                Transition::Paid {
                    steps: x,
                    native: a,
                },
                Transition::Paid {
                    steps: y,
                    native: b,
                },
            ) => x == y && a == b && rev + u64::from(x) == table.revision(),
            _ => false,
        };
        if !same || table.revision() != control.revision() {
            return Err("two-sided shadow changed action".into());
        }
        if [P0, P1].iter().all(|&p| {
            table
                .stats(p)
                .unwrap()
                .attempts
                .iter()
                .any(|d| d.failure.is_none())
        }) {
            break;
        }
        if table.controller().turns > 14 {
            break;
        }
    }
    for p in [P0, P1] {
        let s = table.stats(p).unwrap();
        if s.changed != 0
            || s.attempts.first().and_then(|d| d.failure.as_deref()) != Some("search_cancelled")
            || !s.attempts.iter().any(|d| d.failure.is_none())
        {
            return Err(format!(
                "incomplete seat {p:?}: {:?}",
                s.attempts.iter().map(|d| &d.failure).collect::<Vec<_>>()
            ));
        }
    }
    Ok(())
}
