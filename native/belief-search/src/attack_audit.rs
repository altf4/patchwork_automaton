//! Offline, paired replays of the first empty-board attack menu.
//! The diagnosis only receives redacted roots. Both hands may be inspected
//! inside synthetic worlds, never on the replay's actual game object.
#[path = "attack_time.rs"]
mod timing;
use crate::{
    Mode, Result, Settings,
    actor::Scratch,
    assets::{Loaded, digest},
    candidates, io, leaf,
    net::json as read,
    planner,
    play::{Event, LIMIT, Menu, Pilot, catch_engine},
    player::{LiveDecision, PlayerSearch},
    policy::Batch,
    rng::stream,
    rollout::{self, Budget, Flat, Line},
    schedule::{Catalog, Deal, seat},
    value::{Kind, ValueNet},
    world::Worlds,
};
use rustmage::{Action, Keywords, Observation, Player, Step, Zone};
use serde::Serialize;
use serde_json::{Value, json};
use std::{
    collections::{BTreeMap, BTreeSet, hash_map::DefaultHasher},
    env,
    fs::{self, File},
    hash::Hasher,
    io::{BufRead, BufReader},
    path::{Path, PathBuf},
    sync::Arc,
    time::Instant,
};

#[derive(Debug, Clone, Eq, PartialEq)]
enum Restrict {
    None,
    // Allow all mandatory actions, including mana payment.
    Combat,
    CombatCard(String),
    Throughout(String),
    NoBlock,
    NoHaste,
    OwnSpell(String),
}

fn this_combat(turn: u32, v: &Observation) -> bool {
    v.turn == turn
        && matches!(
            v.step,
            Step::Attackers
                | Step::Blockers
                | Step::FirstStrikeDamage
                | Step::CombatDamage
                | Step::EndCombat
        )
}

// The actor already selected the original action. Force only a legal
// priority pass at the targeted responses. Never alter block declarations,
// automatic mana payment, other costs, or the actual opponent's decisions.
#[derive(Default, Clone, Debug, Serialize)]
struct Evidence {
    options: BTreeSet<String>,
    responses: BTreeSet<String>,
    announced: BTreeSet<String>,
    before_blocks: BTreeSet<String>,
    later_spells: BTreeSet<String>,
    flash_options: BTreeSet<String>,
    combat_spells: BTreeSet<String>,
    combat_abilities: BTreeSet<String>,
    combat_creatures: BTreeSet<String>,
    blockers: BTreeSet<String>,
    blocked_by: BTreeSet<String>,
    counterattackers: BTreeSet<String>,
    /// Only the immediate response turn and the remainder of this one.
    next_attackers: BTreeSet<String>,
    hasty: BTreeSet<String>,
    can_block: BTreeSet<String>,
    can_block_haste: BTreeSet<String>,
    did_block: BTreeSet<String>,
    did_block_haste: BTreeSet<String>,
    mana_used: u32,
    funded: BTreeSet<String>,
    own_spells: BTreeSet<String>,
    saw_blocks: bool,
    reached_reply: bool,
    passed: u32,
    attack_present: bool,
    attack_tapped: bool,
    next_turn: bool,
    cutoff: String,
}

#[derive(Clone)]
pub(crate) struct Watch {
    hero: Player,
    turn: u32,
    attacker: u32,
    source: rustmage::ObjectRef,
    mana_packets: BTreeSet<u64>,
    restrict: Restrict,
    log: Evidence,
}

fn card_label(v: &Observation, id: u32) -> String {
    v.objects
        .iter()
        .find(|o| o.id == id)
        .map(|o| format!("{} ({}/{})", o.name, o.power, o.toughness))
        .unwrap_or_else(|| "Unknown".into())
}

fn proposed_source(v: &Observation, x: &Action) -> Option<String> {
    let object = json!(x);
    let id = ["card", "object", "source", "grantor"]
        .iter()
        .filter_map(|&k| object.get(k))
        .find_map(|z| z.as_u64().or_else(|| z["card"].as_u64()))?;
    v.objects
        .iter()
        .find(|o| u64::from(o.id) == id)
        .map(|o| o.name.to_owned())
}

impl Watch {
    fn new(hero: Player, turn: u32, source: rustmage::ObjectRef, restrict: Restrict) -> Self {
        Self {
            hero,
            turn,
            attacker: source.card,
            source,
            restrict,
            log: Evidence::default(),
            mana_packets: BTreeSet::new(),
        }
    }

    /// The payment controller retains only source IDs for its last
    /// completed atomic event. Join to a spell only once it hits the stack.
    pub(crate) fn paid(&mut self, v: &Observation, pilot: &Pilot) {
        if v.viewer == self.hero {
            self.paid_by(v, &pilot.payment_before(self.hero));
        }
    }
    fn paid_by(&mut self, v: &Observation, payment: &crate::payment::Payment) {
        if v.viewer == self.hero
            && v.turn <= self.turn + 1
            && let Some(context) = v.attempt.as_ref().and_then(|a| a.context)
            && v.objects.iter().any(|o| {
                o.reference == self.source
                    && o.zone == Zone::Battlefield
                    && o.controller == self.hero
            })
            && payment.audit_sources.contains(&self.attacker)
        {
            self.log.mana_used += 1;
            self.mana_packets.insert(context);
        }
    }

    fn after_declaration(&mut self, v: &Observation) {
        if v.turn > self.turn + 1 {
            return;
        }
        for item in &v.stack {
            if item.controller == self.hero
                && item.kind == rustmage::StackKind::Spell
                && let Some((id, card)) = item.source_identity()
                && !v.face_down_spells.iter().any(|f| f.object == id)
            {
                self.log.own_spells.insert(card.name().to_owned());
                if self.mana_packets.contains(&item.id) {
                    self.log.funded.insert(card.name().to_owned());
                }
            }
        }
        if v.turn != self.turn + 1 || v.active == self.hero {
            return;
        }
        let e = &mut self.log;
        e.reached_reply = true;
        let haste = |id| {
            v.objects
                .iter()
                .any(|o| o.id == id && o.keywords.contains(Keywords::HASTE))
        };
        if v.step == Step::Attackers && v.decision == "priority" {
            for &id in &v.attackers {
                let name = card_label(v, id);
                e.next_attackers.insert(name.clone());
                if haste(id) {
                    e.hasty.insert(name);
                }
            }
        }
        if v.step != Step::Blockers {
            return;
        }
        e.saw_blocks = true;
        if !v.objects.iter().any(|o| {
            o.reference == self.source && o.zone == Zone::Battlefield && o.controller == self.hero
        }) {
            return;
        }
        if v.viewer == self.hero && v.decision == "blockers" {
            for action in &v.actions {
                if let Action::Block { blocker, attacker } = *action
                    && blocker == self.attacker
                {
                    let name = card_label(v, attacker);
                    e.can_block.insert(name.clone());
                    if haste(attacker) {
                        e.can_block_haste.insert(name);
                    }
                }
            }
        }
        if v.decision == "priority" {
            for &(blocker, attacker) in &v.blocks {
                if blocker != self.attacker {
                    continue;
                }
                let name = card_label(v, attacker);
                e.did_block.insert(name.clone());
                if haste(attacker) {
                    e.did_block_haste.insert(name);
                }
            }
        }
    }

    pub(crate) fn observe(&mut self, v: &Observation) {
        self.after_declaration(v);
        if v.turn > self.turn && v.active != self.hero {
            for &id in &v.attackers {
                self.log.counterattackers.insert(card_label(v, id));
            }
        }
        if !this_combat(self.turn, v) {
            for item in &v.stack {
                if item.controller != self.hero
                    && item.kind == rustmage::StackKind::Spell
                    && let Some((id, card)) = item.source_identity()
                    && !v.face_down_spells.iter().any(|f| f.object == id)
                {
                    self.log.later_spells.insert(format!(
                        "+{} {:?} {}",
                        v.turn.saturating_sub(self.turn),
                        v.step,
                        card.name()
                    ));
                }
            }
            return;
        }
        let log = &mut self.log;
        if v.step == Step::Blockers && v.decision == "priority" {
            for &(blocker, attacker) in &v.blocks {
                let name = card_label(v, blocker);
                log.blockers.insert(name.clone());
                if attacker == self.attacker {
                    log.blocked_by.insert(name);
                }
            }
        }
        if v.step == Step::Attackers || v.decision == "blockers" {
            for o in &v.objects {
                if o.zone == Zone::Battlefield
                    && o.controller != self.hero
                    && o.kinds & 1 != 0
                    && !o.phased_out
                {
                    log.combat_creatures.insert(card_label(v, o.id));
                }
            }
        }
        for item in &v.stack {
            if item.controller == self.hero {
                continue;
            }
            if let Some((id, card)) = item.source_identity() {
                let name = if v.face_down_spells.iter().any(|f| f.object == id) {
                    "face down"
                } else {
                    card.name()
                };
                if item.kind == rustmage::StackKind::Spell {
                    log.combat_spells.insert(name.into());
                    if v.step == Step::Attackers {
                        log.before_blocks.insert(name.into());
                    }
                } else {
                    log.combat_abilities.insert(name.into());
                }
            }
        }
    }
    pub(crate) fn reply(&mut self, v: &Observation, m: &Menu, j: usize) -> usize {
        if v.turn == self.turn + 1 && v.active != self.hero {
            let swap = match (&self.restrict, &m.actions[j]) {
                (
                    Restrict::NoHaste,
                    Action::Attack { card }
                    | Action::AttackPlaneswalker { card, .. }
                    | Action::AttackBattle { card, .. },
                ) if v.viewer != self.hero
                    && v.objects
                        .iter()
                        .any(|o| o.id == *card && o.keywords.contains(Keywords::HASTE)) =>
                {
                    Some(Action::FinishAttackers)
                }
                (Restrict::NoBlock, Action::Block { blocker, .. })
                    if v.viewer == self.hero
                        && *blocker == self.attacker
                        && v.objects
                            .iter()
                            .any(|o| o.reference == self.source && o.zone == Zone::Battlefield) =>
                {
                    Some(Action::FinishBlockers)
                }
                _ => None,
            };
            if let Some(finish) = swap
                && let Some(index) = m.actions.iter().position(|a| *a == finish)
            {
                self.log.passed += 1;
                return index;
            }
        }
        if let Restrict::OwnSpell(card) = &self.restrict
            && v.viewer == self.hero
            && v.turn <= self.turn + 1
            && v.decision == "priority"
            && v.attempt.is_none()
            && v.announcing.is_none()
            && !crate::payment::is_source(&m.actions[j])
            && !matches!(m.actions[j], Action::PlayLand { .. })
            && proposed_source(v, &m.actions[j]).as_ref() == Some(card)
            && let Some(pass) = m.actions.iter().position(|a| *a == Action::Pass)
        {
            self.log.passed += 1;
            return pass;
        }
        if v.viewer == self.hero
            || v.decision != "priority"
            || v.attempt.is_some()
            || v.announcing.is_some()
        {
            return j;
        }
        let Some(pass) = m.actions.iter().position(|x| *x == Action::Pass) else {
            return j;
        };
        let combat = this_combat(self.turn, v);
        let original = &m.actions[j];
        if combat && v.step == Step::Attackers {
            for act in &m.actions {
                if *act == Action::Pass || crate::payment::is_source(act) {
                    continue;
                }
                if let Some(name) = proposed_source(v, act) {
                    if v.objects.iter().any(|o| {
                        o.zone == Zone::Hand
                            && o.owner == v.viewer
                            && o.name == name
                            && o.card.is_creature()
                            && o.card.keywords().contains(Keywords::FLASH)
                    }) {
                        self.log.flash_options.insert(name.clone());
                    }
                    self.log.options.insert(name);
                }
            }
        }
        if j == pass
            || crate::payment::is_source(original)
            || matches!(original, Action::PlayLand { .. })
        {
            return j;
        }
        let name = proposed_source(v, original).unwrap_or_else(|| candidates::label(v, original));
        self.log.responses.insert(name.clone());
        if combat {
            self.log.announced.insert(name.clone());
        }
        if match &self.restrict {
            Restrict::None | Restrict::NoHaste | Restrict::NoBlock | Restrict::OwnSpell(_) => false,
            Restrict::Combat => combat,
            Restrict::CombatCard(ban) => combat && name == *ban,
            Restrict::Throughout(ban) => name == *ban,
        } {
            self.log.passed += 1;
            return pass;
        }
        j
    }
}

#[derive(Serialize)]
struct Matrix {
    scores: Vec<Vec<f64>>,
    original_net: Vec<Vec<f64>>,
    hidden_masked: Vec<Vec<f64>>,
    flash_masked: Vec<Vec<f64>>,
    ready: Vec<Vec<f64>>,
    evidence: Vec<Vec<Evidence>>,
    flash_hands: Vec<Vec<String>>,
    #[serde(skip)]
    identity: BTreeMap<String, Vec<(usize, usize, f64)>>,
}

struct Case<'a, 'b> {
    worlds: &'a Worlds<'b>,
    menu: &'a Menu,
    simulation: &'a Pilot,
    assets: &'a Loaded,
    old: &'a ValueNet,
    cfg: &'a Settings,
    ids: Vec<usize>,
    prior: Vec<f64>,
    attacker: u32,
    stream: u64,
}
impl Case<'_, '_> {
    fn decide(&self, scores: &[Vec<f64>]) -> Result<planner::Verdict> {
        let rows: Vec<_> = scores.iter().map(Vec::as_slice).collect();
        planner::decide(&self.cfg.search, &self.prior, &rows, self.cfg.search.worlds)
    }

    fn sample(&self, restrict: Restrict, stream_index: usize) -> Result<Matrix> {
        let detailed = restrict == Restrict::None && stream_index == 0;
        let arms = self.ids.len();
        let mut samples = Matrix {
            scores: vec![vec![]; arms],
            original_net: vec![vec![]; arms],
            hidden_masked: vec![vec![]; arms],
            flash_masked: vec![vec![]; arms],
            ready: vec![vec![]; arms],
            evidence: vec![vec![]; arms],
            flash_hands: vec![],
            identity: BTreeMap::new(),
        };
        let mut scratch = Scratch::default();
        let mut batch = Batch::default();
        let cfg = &self.cfg.search;
        let core = &self.assets.core;
        let view = self.worlds.view();
        let hero = self.menu.actor;
        let same_object = view
            .objects
            .iter()
            .find(|o| o.id == self.attacker)
            .ok_or("missing proposed attacker")?
            .reference;
        let budget = Budget {
            depth: cfg.depth,
            horizon: cfg.horizon,
            steps: cfg.steps,
            deadline: None,
            cancelled: None,
        };
        for k in 0..cfg.worlds {
            let seed = stream(self.stream, (k + stream_index * cfg.worlds) as u64);
            let (generated, deck) = self.worlds.build_with_deck(stream(seed, 0), false)?;
            let opp = hero.other();
            samples.flash_hands.push(
                generated
                    .observe(opp)
                    .objects
                    .iter()
                    .filter(|o| {
                        o.zone == Zone::Hand
                            && o.owner == opp
                            && o.card.is_creature()
                            && o.card.keywords().contains(Keywords::FLASH)
                    })
                    .map(|o| o.name.to_owned())
                    .collect(),
            );
            let mut lines = Vec::with_capacity(arms);
            for &index in &self.ids {
                let mut line = Line::start(
                    &generated,
                    view,
                    self.simulation,
                    &self.menu.actions[index],
                    stream(seed, 1),
                )?;
                line.names = self.worlds.line_names(deck);
                line.audit = Some(Box::new(Watch::new(
                    hero,
                    view.turn,
                    same_object,
                    restrict.clone(),
                )));
                lines.push(line);
            }
            let mut controls: Vec<_> = (0..arms).map(|_| Flat).collect();
            let cutoff = rollout::batch(
                &mut lines,
                &mut controls,
                core,
                &mut scratch,
                &mut batch,
                budget,
                false,
            )?;
            let mut scores = vec![0.; arms];
            let mut pending = vec![];
            let mut inputs = vec![];
            let mut flash_inputs = vec![];
            let mut ready_inputs = vec![];
            let mut identity_inputs = vec![];
            let mut identity_keys = vec![];
            for (i, (line, end)) in lines.iter_mut().zip(cutoff).enumerate() {
                let mut watch = line.audit.take().unwrap();
                if let Some(mut v) = end {
                    pending.push(i);
                    let original = core.projection.pair(&line.game, &v);
                    inputs.push(original);
                    // Score-only sensitivity tests. Never alter the branch or
                    // action sequence. Preserve the opponent's hand count.
                    if detailed {
                        // Recompute the opponent's hand group with just one
                        // name omitted. An omitted card can affect several
                        // features. Do not change hand size, tempo or state.
                        let mut other = line.game.observe(opp);
                        let names: BTreeSet<_> = other
                            .objects
                            .iter()
                            .filter(|o| o.zone == Zone::Hand && o.owner == opp)
                            .map(|o| o.name)
                            .collect();
                        for name in names {
                            let mut omitted = other.clone();
                            omitted.objects.retain(|o| {
                                !(o.zone == Zone::Hand && o.owner == opp && o.name == name)
                            });
                            let hand = core.projection.pair(&line.game, &omitted);
                            let mut row = original;
                            row[opp.index()][leaf::HAND..]
                                .copy_from_slice(&hand[opp.index()][leaf::HAND..]);
                            identity_keys.push((name.to_owned(), i));
                            identity_inputs.push(row);
                        }
                        let mut masked = original;
                        other.objects.retain(|o| {
                            !(o.owner == opp
                                && o.zone == Zone::Hand
                                && o.card.is_creature()
                                && o.card.keywords().contains(Keywords::FLASH))
                        });
                        let changed = core.projection.pair(&line.game, &other);
                        masked[opp.index()][leaf::HAND..]
                            .copy_from_slice(&changed[opp.index()][leaf::HAND..]);
                        flash_inputs.push(masked);
                        if let Some(o) = v.objects.iter_mut().find(|o| {
                            o.reference == same_object
                                && o.zone == Zone::Battlefield
                                && o.controller == hero
                                && o.kinds & 1 != 0
                        }) {
                            o.tapped = false;
                        }
                        ready_inputs.push(core.projection.pair(&line.game, &v));
                    }
                } else {
                    scores[i] = line.terminal()?;
                }
                let last = line.game.observe(hero);
                watch.log.next_turn = last.turn > view.turn;
                watch.log.cutoff =
                    format!("+{} {:?}", last.turn.saturating_sub(view.turn), last.step);
                if let Some(o) = last.objects.iter().find(|o| {
                    o.reference == same_object
                        && o.zone == Zone::Battlefield
                        && o.controller == hero
                }) {
                    watch.log.attack_present = true;
                    watch.log.attack_tapped = o.tapped;
                }
                samples.evidence[i].push(watch.log);
            }
            let net = &self.assets.models.sampled;
            let mut original = scores.clone();
            let mut masked = scores.clone();
            let mut flash = scores.clone();
            let mut ready = scores.clone();
            if !pending.is_empty() {
                for (&i, v) in pending.iter().zip(net.batch(&inputs, hero)?) {
                    scores[i] = v;
                }
                if detailed {
                    if !identity_keys.is_empty() {
                        for ((name, i), value) in identity_keys
                            .into_iter()
                            .zip(net.batch(&identity_inputs, hero)?)
                        {
                            samples
                                .identity
                                .entry(name)
                                .or_default()
                                .push((i, k, value));
                        }
                    }
                    for (&i, v) in pending.iter().zip(net.batch(&flash_inputs, hero)?) {
                        flash[i] = v;
                    }
                    for (&i, v) in pending.iter().zip(net.batch(&ready_inputs, hero)?) {
                        ready[i] = v;
                    }
                }
                for (&i, v) in pending.iter().zip(self.old.batch(&inputs, hero)?) {
                    original[i] = v;
                }
                for x in &mut inputs {
                    x[opp.index()][leaf::HAND..].fill(0.);
                }
                for (&i, v) in pending.iter().zip(net.batch(&inputs, hero)?) {
                    masked[i] = v;
                }
            }
            for i in 0..arms {
                samples.scores[i].push(scores[i]);
                samples.original_net[i].push(original[i]);
                samples.hidden_masked[i].push(masked[i]);
                samples.flash_masked[i].push(flash[i]);
                samples.ready[i].push(ready[i]);
            }
        }
        Ok(samples)
    }

    fn test(&self, rule: Restrict) -> Value {
        match catch_engine(|| {
            let samples = self.sample(rule, 0)?;
            let result = self.decide(&samples.scores)?;
            let passed: u32 = samples.evidence.iter().flatten().map(|e| e.passed).sum();
            Ok(
                json!({"pick":result.chosen,"gap":result.q[1]-result.q[0],"passed":passed,"scores":samples.scores}),
            )
        }) {
            Ok(t) => t,
            Err(e) => json!({"failed":e}),
        }
    }
    fn inspect(&self, recorded_gap: f64) -> Result<Value> {
        let base = self.sample(Restrict::None, 0)?;
        let result = self.decide(&base.scores)?;
        if result.chosen != 1 || (result.q[1] - result.q[0] - recorded_gap).abs() > 1e-12 {
            return Err(format!(
                "failed score replay: expected {recorded_gap}, saw {}, choice {}",
                result.q[1] - result.q[0],
                result.chosen
            ));
        }
        let old = self.decide(&base.original_net)?;
        let masked = self.decide(&base.hidden_masked)?;
        let flash = self.decide(&base.flash_masked)?;
        let ready = self.decide(&base.ready)?;
        let mut cards = BTreeSet::new();
        let mut other = BTreeSet::new();
        for e in base.evidence.iter().flatten() {
            cards.extend(e.announced.iter().cloned());
            other.extend(e.responses.iter().cloned());
        }
        let mut effects = BTreeMap::new();
        for name in &cards {
            effects.insert(name.clone(), self.test(Restrict::CombatCard(name.clone())));
        }
        let mut full = BTreeMap::new();
        for name in other {
            full.insert(name.clone(), self.test(Restrict::Throughout(name)));
        }
        // Forcing the first spell to pass can expose a *different*
        // response even if there was originally only one card.
        let silence = if cards.is_empty() {
            Value::Null
        } else {
            self.test(Restrict::Combat)
        };
        let blocked = base
            .evidence
            .iter()
            .flatten()
            .any(|e| !e.did_block.is_empty());
        let haste = base.evidence.iter().flatten().any(|e| !e.hasty.is_empty());
        let no_block = blocked.then(|| self.test(Restrict::NoBlock));
        let no_haste = haste.then(|| self.test(Restrict::NoHaste));
        let paid_names = base.evidence[1]
            .iter()
            .flat_map(|e| e.funded.iter())
            .collect::<BTreeSet<_>>();
        let own_spells = paid_names
            .into_iter()
            .map(|name| (name, self.test(Restrict::OwnSpell(name.clone()))))
            .collect::<BTreeMap<_, _>>();
        let mut each_hand_card = BTreeMap::new();
        for (name, substitutions) in &base.identity {
            let mut scores = base.scores.clone();
            for &(i, k, value) in substitutions {
                scores[i][k] = value;
            }
            let result = self.decide(&scores)?;
            each_hand_card.insert(name, json!({"pick":result.chosen,"gap":result.q[1]-result.q[0],"leaves":substitutions.len()}));
        }
        // Estimate selection noise on fresh, disjoint streams. Preserve
        // the exact six-world protocol for each independent recheck.
        let rechecks: Vec<_> = (1..=8)
            .map(|batch| {
                let check = catch_engine(|| {
                    let trial = self.sample(Restrict::None, batch)?;
                    let result = self.decide(&trial.scores)?;
                    Ok(json!({"pick":result.chosen,"gap":result.q[1]-result.q[0],
                    "scores": trial.scores, "attack":trial.evidence[0],
                    "flash_hands":trial.flash_hands}))
                });
                check.unwrap_or_else(|e| json!({"failed":e}))
            })
            .collect();
        let v = self.worlds.view();
        let attacker = v
            .objects
            .iter()
            .find(|o| o.id == self.attacker)
            .ok_or("missing proposed attacker")?;
        let i = v.viewer.index();
        let valid = self
            .ids
            .iter()
            .map(|&j| candidates::label(v, &self.menu.actions[j]))
            .collect::<Vec<_>>();
        Ok(
            json!({"revision":self.menu.revision,"turn":v.turn,"seat":i,"attacker":attacker.name,
            "power":attacker.power,"toughness":attacker.toughness,"vigilance":attacker.keywords.contains(Keywords::VIGILANCE),
            "life":[v.players[i].life,v.players[i^1].life],
            "opp_lands_up":v.objects.iter().filter(|o|o.controller!=v.viewer && o.zone==Zone::Battlefield && o.kinds&2!=0 && !o.tapped).count(),
            "gap":recorded_gap, "choices":valid, "original_pick":old.chosen, "masked_pick":masked.chosen,
            "original_gap":old.q[1]-old.q[0],"masked_gap":masked.q[1]-masked.q[0],
            "flash_pick":flash.chosen,"flash_gap":flash.q[1]-flash.q[0],
            "ready_pick":ready.chosen,"ready_gap":ready.q[1]-ready.q[0],
            "no_block":no_block,"no_haste":no_haste,"own_spells":own_spells,
            "rechecks":rechecks,"hand_cards":each_hand_card,"combat_suppressed":silence, "combat_cards":effects, "any_time_cards":full, "base":base}),
        )
    }
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum Sample {
    Stops,
    Timing,
    Boards,
    Proposals,
}
impl Sample {
    fn field(self) -> &'static str {
        if self == Self::Proposals {
            "baseline_attacks"
        } else {
            "stopped"
        }
    }
}
#[allow(clippy::too_many_arguments)]
fn replay(
    assets: &Arc<Loaded>,
    old: &ValueNet,
    catalog: &Catalog,
    cfg: &Settings,
    d: &Deal,
    stored: &Value,
    group: &str,
    sample: Sample,
) -> Result<Value> {
    let (mut g, main) = catalog.start(d)?;
    let mut pilot = Pilot::new(stream(d.seed, 0x706f6c));
    let mut scratch = Scratch::default();
    let mut players = [0, 1].map(|i| PlayerSearch::new(seat(i), cfg, d.index as u64));
    let mut hash = DefaultHasher::new();
    let mut results = vec![];
    let mut observed = 0;
    let mut actual: Vec<(usize, Watch)> = vec![];
    while let Some(p) = g.actor() {
        let revision = g.revision();
        let i = p.index();
        hash.write_u64(revision);
        hash.write_usize(i);
        let mut v = g.observe(p);
        players[i].track.observe(
            &v,
            g.search_shuffles(),
            &assets.belief.bank,
            g.search_exiles(v.viewer),
        );
        players[1 - i].track.observe(
            &g.observe(p.other()),
            g.search_shuffles(),
            &assets.belief.bank,
            g.search_exiles(p.other()),
        );
        for (_, w) in &mut actual {
            if v.turn <= w.turn + 1 {
                if w.hero == p {
                    w.observe(&v);
                } else {
                    w.observe(&g.observe(w.hero));
                }
            }
        }
        players[i].track.shortlist(&mut v, &main[i], &assets.belief);
        match pilot.next(&mut g, &v, &assets.core.policy, &mut scratch, false, LIMIT)? {
            Event::Paid(span) => {
                for (_, w) in &mut actual {
                    w.paid(&v, &pilot);
                }
                for player in &mut players {
                    player.track.paid(span, revision);
                }
                hash.write_u32(span.steps);
                hash.write_u8(u8::from(span.native));
            }
            Event::Choice(m) => {
                let player = &mut players[i];
                let stopped = player.stats.open_attacks.stopped;
                let proposed = player.stats.open_attacks.baseline_attacks;
                let j = player.choose(
                    LiveDecision {
                        game: &g,
                        view: &v,
                        menu: &m,
                        pilot: &pilot,
                    },
                    &main[i],
                    assets,
                    None,
                )?;
                player.record_choice(&v, &m, j);
                let changed = player.stats.open_attacks.stopped > stopped;
                let proposal = player.stats.open_attacks.baseline_attacks > proposed;
                if (if sample == Sample::Proposals {
                    proposal
                } else {
                    changed
                }) && eligible(group, &d.decks[i])
                {
                    observed += 1;
                    let item = catch_engine(|| {
                        let mut track = player.track.clone();
                        let pos = g.search_position(p, revision)?;
                        let worlds = Worlds::new(&assets.belief, &mut track, &v, &main[i], pos)?;
                        let ids = candidates::top(&m, cfg.search.width);
                        if ids.len() < 2
                            || (changed && j != ids[1])
                            || m.actions[ids[1]] != Action::FinishAttackers
                        {
                            return Err("unexpected stop".into());
                        }
                        let attacker = match m.actions[m.base] {
                            Action::Attack { card }
                            | Action::AttackBattle { card, .. }
                            | Action::AttackPlaneswalker { card, .. } => card,
                            _ => return Err("missing attack".into()),
                        };
                        let source = v
                            .objects
                            .iter()
                            .find(|o| o.id == attacker)
                            .ok_or("unknown attacker")?
                            .reference;
                        if sample == Sample::Stops {
                            actual.push((
                                results.len(),
                                Watch::new(p, v.turn, source, Restrict::None),
                            ));
                        }
                        let seed = stream(stream(cfg.seed, d.index as u64), revision);
                        let case = Case {
                            worlds: &worlds,
                            menu: &m,
                            assets,
                            old,
                            cfg,
                            attacker,
                            simulation: &pilot.simulation(p, 0),
                            prior: ids.iter().map(|&k| m.prior[k]).collect(),
                            ids,
                            stream: stream(seed, 0x74657374),
                        };
                        if sample == Sample::Proposals {
                            return case.immediate(changed);
                        }
                        let gap = player
                            .stats
                            .attempts
                            .last()
                            .filter(|a| a.revision == revision && a.changed)
                            .ok_or("unattributed stop")?
                            .gap;
                        if matches!(sample, Sample::Timing | Sample::Boards) {
                            case.timing(gap, sample == Sample::Boards)
                        } else {
                            case.inspect(gap)
                        }
                    });
                    results.push(item.unwrap_or_else(|e| json!({"revision":revision,"failed":e})));
                }
                player.track.own_action(&v, &m.actions[j]);
                pilot.submit(&mut g, &v, &m, &m.actions[j])?;
                hash.write(&serde_json::to_vec(&m.actions[j]).unwrap());
            }
        }
    }
    let reward = match g.outcome().ok_or("no outcome")? {
        rustmage::Outcome::Winner(Player::P0) => 1,
        rustmage::Outcome::Winner(Player::P1) => -1,
        rustmage::Outcome::Draw => 0,
    };
    if stored["transcript"] != hash.finish()
        || stored["probe"] != pilot.probe()
        || stored["controller"] != json!(pilot.stats)
        || stored["reward"] != reward
        || observed != expected(stored, d, group, sample)?
        || players
            .iter()
            .enumerate()
            .any(|(i, p)| json!(p.stats.open_attacks) != stored["seats"][i]["open_attacks"])
    {
        return Err(format!("unmatched game {}", d.index));
    }
    for (idx, w) in actual {
        results[idx]["actual_hold"] = json!(w.log);
    }
    Ok(json!({"game":d.index,"block":d.block_id,"transcript":hash.finish(),"cases":results}))
}

fn eligible(group: &str, name: &str) -> bool {
    (group == "aggro") == name.starts_with("Aggro / ")
}
fn expected(row: &Value, d: &Deal, group: &str, sample: Sample) -> Result<usize> {
    let mut n = 0;
    for (i, name) in d.decks.iter().enumerate() {
        if eligible(group, name) {
            n += row["seats"][i]["open_attacks"][sample.field()]
                .as_u64()
                .ok_or("missing counter")? as usize;
        }
    }
    Ok(n)
}

// Restore precisely one proposal in a copy of the scheduled deal. All
// subsequent moves still search. This observer gets the attacker's public
// view and never records the other player's private hand or action menu.
fn restore(
    assets: &Arc<Loaded>,
    catalog: &Catalog,
    cfg: &Settings,
    d: &Deal,
    stored: &Value,
    checked: &Value,
) -> Result<Value> {
    use crate::{Seat, Table, Transition};
    if checked["game"] != d.index || checked["transcript"] != stored["transcript"] {
        return Err("missing verified transcript".into());
    }
    let mut cases = vec![];
    for original in checked["cases"]
        .as_array()
        .ok_or("missing verified cancellations")?
    {
        let revision = original["revision"].as_u64().ok_or("missing revision")?;
        let seat_id = original["seat"]
            .as_u64()
            .filter(|&x| x < 2)
            .ok_or("bad seat")? as usize;
        let hero = seat(seat_id);
        let gap = original["gap"].as_f64().ok_or("missing stop gap")?;
        let score = (1.
            + stored["reward"].as_f64().ok_or("unfinished original")?
                * if seat_id == 0 { 1. } else { -1. })
            / 2.;
        let (g, mains) = catalog.start(d)?;
        let seats = std::array::from_fn(|_| Seat::configured(assets, cfg));
        let mut t = Table::start(g, mains, seats, stream(d.seed, 0x706f6c), d.index as u64)?;
        while t.revision() < revision {
            t.step(
                t.actor().ok_or("terminal before target")?,
                t.revision(),
                None,
            )?;
        }
        let root = t.observe(hero);
        if t.revision() != revision
            || t.actor() != Some(hero)
            || root.decision != "attackers"
            || !root.attackers.is_empty()
            || root.objects.iter().any(|o| {
                o.zone == Zone::Battlefield
                    && !o.phased_out
                    && o.controller != hero
                    && o.kinds & 1 != 0
            })
        {
            return Err("mismatched attack position".into());
        }
        t.retain_current_policy(hero)?;
        let Transition::Played(action) = t.step(hero, revision, None)? else {
            return Err("not an action".into());
        };
        let attacker = match action {
            Action::Attack { card }
            | Action::AttackBattle { card, .. }
            | Action::AttackPlaneswalker { card, .. } => card,
            _ => return Err("not an attack".into()),
        };
        let attempt = t
            .stats(hero)
            .and_then(|s| s.attempts.last())
            .ok_or("decision missing")?;
        if attempt.revision != revision
            || !attempt.recommended
            || attempt.changed
            || (attempt.gap - gap).abs() > 1e-12
            || root
                .objects
                .iter()
                .find(|o| o.id == attacker)
                .map(|o| o.name)
                != original["attacker"].as_str()
        {
            return Err("intervention failed to reproduce the stop".into());
        }
        let source = root
            .objects
            .iter()
            .find(|o| o.id == attacker)
            .ok_or("missing attack")?
            .reference;
        let mut watch = Watch::new(hero, root.turn, source, Restrict::None);
        let mut finished_reply = false;
        let mut combat_finished = false;
        let result = catch_engine(|| {
            while let Some(p) = t.actor() {
                let visible = (!finished_reply).then(|| t.observe(hero));
                if let Some(v) = &visible {
                    if !this_combat(root.turn, v) {
                        combat_finished = true;
                    }
                    if v.turn > root.turn + 1 {
                        finished_reply = true;
                    } else {
                        watch.observe(v);
                    }
                }
                let action = t.step(p, t.revision(), None)?;
                if p == hero
                    && matches!(action, Transition::Paid { .. })
                    && let Some(v) = &visible
                {
                    watch.paid(v, t.pilot_for_replay());
                }
            }
            combat_finished = true;
            t.outcome()
                .map(|o| rollout::result(o, hero))
                .ok_or_else(|| "unfinished".to_string())
        });
        cases.push(json!({"revision":revision,"turn":root.turn,"seat":seat_id,"attacker":original["attacker"],
            "actual_attack":watch.log,"held":score,"attacked":result.as_ref().ok(),"unfinished":result.as_ref().err(),"combat_finished":combat_finished,
            "spells":watch.log.combat_spells,"before_blocks":watch.log.before_blocks,
            "abilities":watch.log.combat_abilities,"creatures":watch.log.combat_creatures,
            "blockers":watch.log.blockers,"blocked_by":watch.log.blocked_by}));
    }
    Ok(json!({"game":d.index,"block":d.block_id,"transcript":stored["transcript"],"cases":cases}))
}

pub fn run() -> Result<()> {
    let args: Vec<String> = env::args().skip(1).collect();
    let (args, restore_from, sample) = match args.as_slice() {
        [parts @ .., flag, path] if flag == "--restore" => {
            (parts, Some(Path::new(path)), Sample::Stops)
        }
        [parts @ .., flag] if flag == "--boards" => (parts, None, Sample::Boards),
        [parts @ .., flag] if flag == "--timing" => (parts, None, Sample::Timing),
        [parts @ .., flag] if flag == "--proposals" => (parts, None, Sample::Proposals),
        _ => (args.as_slice(), None, Sample::Stops),
    };
    let [
        run,
        root,
        round,
        archive,
        group,
        offset,
        limit,
        workers,
        out,
    ] = args
    else {
        return Err("usage: attack_audit RUN INPUT_PLAYER ROUND STARTS.jsonl aggro|other OFFSET LIMIT WORKERS OUT [--restore VERIFIED_DIR|--timing|--boards|--proposals]".into());
    };
    let parse = |s: &str| s.parse::<usize>().map_err(|e| e.to_string());
    let (round, offset, limit, workers) = (
        parse(round)?,
        parse(offset)?,
        parse(limit)?,
        parse(workers)?,
    );
    if !(2..=125).contains(&round)
        || !["aggro", "other"].contains(&group.as_str())
        || !(1..=48).contains(&workers)
        || limit == 0
    {
        return Err("invalid options".into());
    }
    let run = Path::new(run);
    let root = Path::new(root);
    let out = PathBuf::from(out);
    let proto: Value = read(run.join("protocol.json"))?;
    let control = Path::new(proto["control"].as_str().ok_or("no control")?);
    let cfg: Settings =
        serde_json::from_value(proto["player"].clone()).map_err(|e| e.to_string())?;
    cfg.validate()?;
    let c = &cfg.search;
    if cfg.mode != Mode::Search
        || cfg.greedy()
        || c.attack_all
        || c.width != 6
        || c.worlds != 6
        || c.max_worlds != 6
        || c.depth != 8
        || c.tree_rounds != 0
        || c.extra_per_action != 0
        || c.margin != 0.04
        || c.uncertainty != 0.
        || c.model != Kind::Sampled
        || c.uniform
        || c.time_ms != 0
    {
        return Err("unsupported search recipe".into());
    }
    let dir = run.join(format!("round-{round:03}"));
    let last: Value = read(run.join(format!("round-{:03}/receipt.json", round - 1)))?;
    for (name, h) in last["live"].as_object().ok_or("missing live bundle")? {
        if digest(&root.join(name))? != *h {
            return Err(format!("incorrect input player {name}"));
        }
    }
    let receipt: Value = read(dir.join("receipt.json"))?;
    if receipt["schedule"] != digest(&dir.join("schedule.json"))?
        || receipt["round"] != round
        || last["round"] != round - 1
    {
        return Err("inconsistent schedule".into());
    }
    let catalog = Catalog::read(&control.join("family-decks.json"))?;
    let baseline = control.join("outcome-v1/sampled.json");
    let old = ValueNet::load(&baseline)?;
    let assets = Arc::new(Loaded::new(&root.join("assets"), &root.join("outcome-v1"))?);
    let deals: Vec<Deal> = read(dir.join("schedule.json"))?;
    let rows = BufReader::new(File::open(archive).map_err(io)?)
        .lines()
        .map(|s| serde_json::from_str::<Value>(&s.map_err(io)?).map_err(|e| e.to_string()))
        .collect::<Result<Vec<_>>>()?;
    let mut selected = vec![];
    let mut total = 0;
    let mut finished = 0;
    for (i, row) in rows.iter().enumerate() {
        let d = deals.get(i).ok_or("missing scheduled start")?;
        if d.index != i
            || row["index"] != i
            || row["seed"] != d.seed
            || row["decks"] != json!(d.deck_variants)
        {
            return Err("wrong archive".into());
        }
        if row["reward"].is_null() {
            continue;
        }
        finished += 1;
        let n = expected(row, d, group, sample)?;
        if n > 0 {
            selected.push(i);
            total += n;
        }
    }
    if receipt["collection"]["starts"] != rows.len()
        || receipt["collection"]["finished"] != finished
        || offset >= selected.len()
    {
        return Err("starts or selection mismatch".into());
    }
    let ids = &selected[offset..selected.len().min(offset.saturating_add(limit))];
    fs::create_dir(&out).map_err(io)?;
    let meta = json!({"restore_from":restore_from,"timing":matches!(sample, Sample::Timing | Sample::Boards),"boards":sample==Sample::Boards,"proposals":sample==Sample::Proposals,"round":round,"input":root,"policy_and_belief":last["live"]["assets/weights.f32"],
        "evaluator":last["live"]["outcome-v1/sampled.json"],"original_evaluator":digest(&baseline)?,
        "binary":digest(&env::current_exe().map_err(io)?)?, "archive":digest(Path::new(archive))?,
        "protocol":cfg,"schedule":receipt["schedule"],"input_hashes":last["live"],
        "group":group,"games":selected.len(),"stops":(sample!=Sample::Proposals).then_some(total),"decisions":total,"offset":offset,"selected":ids,"workers":workers});
    if let Some(source) = restore_from {
        let prior: Value = read(source.join("protocol.json"))?;
        if !prior["restore_from"].is_null()
            || prior["timing"] == true
            || prior["proposals"] == true
            || [
                "round",
                "archive",
                "group",
                "policy_and_belief",
                "evaluator",
            ]
            .iter()
            .any(|&key| prior[key] != meta[key])
        {
            return Err("wrong source for attack restoration".into());
        }
    }
    fs::write(out.join("protocol.json"), meta.to_string()).map_err(io)?;
    let start = Instant::now();
    println!(
        "round {round} {group} {total} decisions in {} games, processing {}",
        selected.len(),
        ids.len()
    );
    let mut errors = 0;
    let mut done = 0;
    let mut verified = 0;
    crate::memory::trim();
    crate::pool::run(
        ids.len(),
        workers,
        1200,
        &out.join("working"),
        |j| {
            let i = ids[j];
            let item = if let Some(source) = restore_from {
                let checked: Value = read(source.join(format!("game-{i:04}.json")))?;
                if checked["cases"].as_array().ok_or("missing cases")?.len()
                    != expected(&rows[i], &deals[i], group, Sample::Stops)?
                {
                    return Err("missing stops".into());
                }
                restore(&assets, &catalog, &cfg, &deals[i], &rows[i], &checked)?
            } else {
                replay(
                    &assets, &old, &catalog, &cfg, &deals[i], &rows[i], group, sample,
                )?
            };
            serde_json::to_vec(&item).map_err(|e| e.to_string())
        },
        |j, r| {
            let i = ids[j];
            let bytes = match r {
                Ok(bytes) => {
                    let item: Value = serde_json::from_slice(&bytes).map_err(|e| e.to_string())?;
                    for case in item["cases"].as_array().ok_or("missing cases")? {
                        if case.get("failed").is_some() {
                            errors += 1;
                        } else {
                            verified += 1;
                        }
                    }
                    bytes
                }
                Err(reason) => {
                    errors += 1;
                    json!({"game":i,"error":reason}).to_string().into_bytes()
                }
            };
            let path = out.join(format!("game-{i:04}.json"));
            let staging = path.with_extension("tmp");
            fs::write(&staging, bytes).map_err(io)?;
            fs::rename(staging, &path).map_err(io)?;
            done += 1;
            if done % 5 == 0 || done == ids.len() || done <= 3 {
                println!(
                    "games {done}/{} verified {verified} failures {errors} time {:.1}s",
                    ids.len(),
                    start.elapsed().as_secs_f64()
                );
            }
            Ok(())
        },
    )?;
    if errors != 0 {
        return Err(format!("review {errors} failures"));
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use rustmage::{Card, Config, DeckRules, Game};

    // Exercise the observer with a priority-menu fixture. These tests do not
    // ask the engine to execute hypothetical fixture actions.
    fn fixture() -> (Observation, Menu, Watch) {
        let land = Card::from_name("Island").unwrap();
        let flash = Card::from_name("Aven Interrupter").unwrap();
        let mut cards = vec![land; 60];
        cards[..4].fill(flash);
        let mut v = (42..200)
            .find_map(|seed| {
                let g = Game::new_with_proposal_affordability(Config {
                    decks: [vec![land; 60], cards.clone()],
                    seed,
                    starting_player: Player::P0,
                    deck_rules: DeckRules::Constructed,
                })
                .unwrap();
                let v = g.observe(Player::P1);
                v.objects
                    .iter()
                    .any(|o| o.zone == Zone::Hand && o.card == flash)
                    .then_some(v)
            })
            .unwrap();
        let card = v
            .objects
            .iter()
            .find(|o| o.zone == Zone::Hand && o.card == flash)
            .unwrap()
            .id;
        v.decision = "priority";
        v.step = Step::Attackers;
        let m = Menu {
            actions: vec![Action::AnnounceCast { card }, Action::Pass],
            prior: vec![0.9, 0.1],
            base: 0,
            actor: Player::P1,
            revision: v.revision,
            factored: false,
            attack_all: None,
            expanded: false,
        };
        let watch = Watch::new(
            Player::P0,
            v.turn,
            rustmage::ObjectRef {
                card: 900,
                generation: 1,
            },
            Restrict::CombatCard("Aven Interrupter".into()),
        );
        (v, m, watch)
    }
    #[test]
    fn board_trace_shows_only_battlefield_and_graveyard_cards() {
        let (mut v, _, _) = fixture();
        assert_eq!(timing::board(&v)["objects"], json!([]));
        let mut objects = v.objects.iter_mut().filter(|o| o.zone == Zone::Hand);
        let first = objects.next().unwrap();
        first.zone = Zone::Battlefield;
        let id = first.id;
        let second = objects.next().unwrap();
        second.zone = Zone::Graveyard;
        let other = second.id;
        objects.next().unwrap().zone = Zone::Exile;
        let state = timing::board(&v);
        let found = state["objects"].as_array().unwrap();
        assert_eq!(found.len(), 2);
        assert_eq!(found[0]["id"], id);
        assert_eq!(found[1]["id"], other);
        assert_eq!(found[0]["token"], false);
    }
    #[test]
    fn passes_only_on_the_targeted_opposing_priority_action() {
        let (mut v, mut m, mut w) = fixture();
        assert_eq!(w.reply(&v, &m, 0), 1);
        assert!(w.log.flash_options.contains("Aven Interrupter"));
        assert_eq!(w.log.passed, 1);
        w.restrict = Restrict::CombatCard("Another card".into());
        assert_eq!(w.reply(&v, &m, 0), 0);
        w.restrict = Restrict::Combat;
        v.step = Step::Main2;
        assert_eq!(w.reply(&v, &m, 0), 0);
        v.step = Step::Attackers;
        v.decision = "payment";
        assert_eq!(w.reply(&v, &m, 0), 0);
        v.decision = "priority";
        v.viewer = Player::P0;
        assert_eq!(w.reply(&v, &m, 0), 0);
        v.viewer = Player::P1;
        m.actions.pop();
        assert_eq!(w.reply(&v, &m, 0), 0);
        assert_eq!(w.log.passed, 1);
    }

    #[test]
    fn distinguishes_appearance_and_a_committed_block_on_the_proposed_creature() {
        let (mut v, _, mut w) = fixture();
        let creature = v
            .objects
            .iter_mut()
            .find(|o| o.name == "Aven Interrupter")
            .unwrap();
        let id = creature.id;
        creature.zone = Zone::Battlefield;
        creature.kinds = 1;
        creature.controller = Player::P1;
        creature.power = 2;
        creature.toughness = 2;
        w.observe(&v);
        assert!(w.log.combat_creatures.contains("Aven Interrupter (2/2)"));
        assert!(w.log.blockers.is_empty());
        v.blocks = vec![(id, 900)];
        v.decision = "blockers";
        v.step = Step::Blockers;
        w.observe(&v);
        assert!(w.log.blockers.is_empty());
        v.decision = "priority";
        v.blocks = vec![(id, 901)];
        w.observe(&v);
        assert_eq!(w.log.blockers.len(), 1);
        assert!(w.log.blocked_by.is_empty());
        v.blocks = vec![(id, 900)];
        w.observe(&v);
        assert_eq!(w.log.blocked_by, w.log.blockers);
    }
    #[test]
    fn hasty_counterattack_needs_a_real_block_by_the_same_permanent() {
        let (mut v, mut menu, mut w) = fixture();
        let opponent = v
            .objects
            .iter_mut()
            .find(|o| o.name == "Aven Interrupter")
            .unwrap();
        let id = opponent.id;
        opponent.zone = Zone::Battlefield;
        opponent.keywords = Keywords::HASTE;
        let blocker = v.objects.iter_mut().find(|o| o.id != id).unwrap();
        blocker.reference = w.source;
        blocker.id = w.attacker;
        blocker.zone = Zone::Battlefield;
        blocker.controller = w.hero;
        v.active = Player::P1;
        v.turn = w.turn + 1;
        v.attackers = vec![id];
        v.decision = "attackers";
        w.observe(&v);
        assert!(w.log.hasty.is_empty());
        w.restrict = Restrict::NoHaste;
        menu.actions = vec![Action::Attack { card: id }, Action::FinishAttackers];
        assert_eq!(w.reply(&v, &menu, 0), 1);
        v.decision = "priority";
        w.observe(&v);
        assert!(!w.log.hasty.is_empty());
        v.viewer = Player::P0;
        v.step = Step::Blockers;
        v.decision = "blockers";
        let block = Action::Block {
            blocker: w.attacker,
            attacker: id,
        };
        v.actions = vec![block.clone(), Action::FinishBlockers];
        v.blocks = vec![(w.attacker, id)];
        w.observe(&v);
        assert!(!w.log.can_block_haste.is_empty());
        assert!(w.log.did_block.is_empty());
        menu.actions = v.actions.clone();
        w.restrict = Restrict::NoBlock;
        assert_eq!(w.reply(&v, &menu, 0), 1);
        menu.actions.pop();
        assert_eq!(w.reply(&v, &menu, 0), 0);
        v.decision = "priority";
        w.observe(&v);
        assert_eq!(w.log.did_block_haste, w.log.can_block_haste);
        let mut copy = w.clone();
        copy.log = Evidence::default();
        copy.source.generation += 1;
        copy.observe(&v);
        assert!(copy.log.did_block.is_empty());
    }

    #[test]
    fn never_changes_taps_or_land_plays_when_suppressing_own_followup() {
        let (v, mut m, mut w) = fixture();
        w.hero = v.viewer;
        w.restrict = Restrict::OwnSpell("Aven Interrupter".into());
        let Action::AnnounceCast { card } = m.actions[0] else {
            panic!()
        };
        assert_eq!(w.reply(&v, &m, 0), 1);
        m.actions[0] = Action::TapMana { card };
        assert_eq!(w.reply(&v, &m, 0), 0);
        assert_eq!(w.log.passed, 1);
    }
    #[test]
    fn counts_the_elves_only_when_the_autotapper_funds_a_spell() {
        use Action::*;
        let forest = Card::from_name("Forest").unwrap();
        let elf = Card::from_name("Llanowar Elves").unwrap();
        let bear = Card::from_name("Grizzly Bears").unwrap();
        let mut cards = vec![forest; 60];
        cards[..4].fill(elf);
        cards[4..8].fill(bear);
        let hero = Player::P0;
        let mut g = (42..2000)
            .find_map(|seed| {
                let g = Game::new_with_proposal_affordability(Config {
                    decks: [cards.clone(), vec![forest; 60]],
                    seed,
                    starting_player: hero,
                    deck_rules: DeckRules::Constructed,
                })
                .unwrap();
                let v = g.observe(hero);
                [forest, elf, bear]
                    .into_iter()
                    .all(|card| {
                        v.objects
                            .iter()
                            .any(|o| o.zone == Zone::Hand && o.card == card)
                    })
                    .then_some(g)
            })
            .unwrap();
        let mut payment = crate::payment::Payment::default();
        let mut watch: Option<Watch> = None;
        for _ in 0..300 {
            let who = g.actor().unwrap();
            let v = g.observe(who);
            if who == hero && v.turn == 3 && v.decision == "attackers" && watch.is_none() {
                let source = v
                    .objects
                    .iter()
                    .find(|o| o.card == elf && o.zone == Zone::Battlefield)
                    .unwrap()
                    .reference;
                watch = Some(Watch::new(hero, v.turn, source, Restrict::None));
            }
            if let Some(w) = &mut watch {
                w.observe(&g.observe(hero));
                if !w.log.funded.is_empty() {
                    assert_eq!(w.log.funded, BTreeSet::from(["Grizzly Bears".into()]));
                    assert_eq!(w.log.mana_used, 1);
                    return;
                }
            }
            if who == hero {
                payment.observe(&v);
                if let Some(span) = payment.advance(&mut g, &v, LIMIT).unwrap() {
                    if let Some(w) = &mut watch {
                        if !payment.audit_sources.is_empty() {
                            assert!(span.native);
                        }
                        w.paid_by(&v, &payment);
                    }
                    continue;
                }
            }
            let cast = if v.turn == 1 && v.step == Step::Main1 {
                Some(elf)
            } else if v.turn == 3 && v.step == Step::Main2 {
                Some(bear)
            } else {
                None
            };
            let action=v.actions.iter().find(|a|match **a{
                PlayLand{..}=>who==hero && v.turn==1,
                AnnounceCast{card}=>who==hero && v.objects.iter().any(|o|o.id==card && Some(o.card)==cast),
                _=>false,
            }).or_else(||v.actions.iter().find(|a|matches!(a,Keep|FinishOpeningHand|FinishAttackers|FinishBlockers|Pass)))
             .or_else(||v.actions.iter().find(|a|matches!(a,Discard{card:x} if v.objects.iter().any(|o|o.id==*x && o.card==forest))))
             .or_else(||v.actions.iter().find(|a|!matches!(a,Concede))).expect("fixture action").clone();
            if matches!(action, AnnounceCast { .. }) {
                payment.record("AnnounceCast", v.revision);
            }
            g.apply(who, action).unwrap();
        }
        panic!("missed automatic mana-creature payment");
    }
}
