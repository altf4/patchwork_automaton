//! The same controller is used for the real player and every rollout.
//! Caller supplies just the acting seat's view. No model can request the
//! other seat's view through this interface.
use crate::{
    Result,
    actor::Scratch,
    attack_all::{AttackAll, PendingAttack},
    domains::{self, Draw},
    guard::{Combat, Priority},
    payment::{self, Payment, Span},
    policy::Policy,
    rng::Rng,
    trace_rl::Pending,
};
use rustmage::{Action, Game, Observation, Player};
use serde::{Deserialize, Serialize};
use serde_json::json;
use std::collections::HashSet;
/// No additional primitive budget. Finite callers still supply their own bound.
pub const LIMIT: u32 = u32::MAX;

#[derive(Clone, Default, Debug, Serialize, Deserialize, PartialEq, Eq)]
pub struct Stats {
    pub steps: u32,
    pub decisions: u32,
    pub forced: u32,
    pub taps: u32,
    pub tap_steps: u32,
    pub payment_fallback_steps: u32,
    pub factored: u32,
    pub turns: u32,
}

#[derive(Clone)]
struct Controller {
    rng: Rng,
    priority: Priority,
    combat: Combat,
    payment: Payment,
}

#[derive(Clone)]
pub struct Pilot {
    seats: [Controller; 2],
    pub stats: Stats,
    pending_attack: Option<PendingAttack>,
    pub(crate) attack_all: [bool; 2],
    pub expanded: [bool; 2],
    automatic_spells: [bool; 2],
}
#[derive(Clone)]
pub struct Menu {
    pub actions: Vec<Action>,
    pub prior: Vec<f64>,
    pub base: usize,
    pub actor: Player,
    pub revision: u64,
    pub factored: bool,
    /// One extra policy slot after the engine actions, if the entire draft is legal.
    pub attack_all: Option<AttackAll>,
    pub expanded: bool,
}
pub enum Event {
    Paid(Span),
    Choice(Menu),
}

impl Menu {
    pub fn len(&self) -> usize {
        self.actions.len() + usize::from(self.attack_all.is_some())
    }
    pub fn is_all(&self, j: usize) -> bool {
        j == self.actions.len() && self.attack_all.is_some()
    }
    pub fn primitive(&self, j: usize) -> Result<&Action> {
        let index = if j == self.actions.len() {
            self.attack_all.as_ref().ok_or("bad_dispatch")?.first
        } else {
            j
        };
        self.actions.get(index).ok_or_else(|| "bad_dispatch".into())
    }
    pub fn needs_scores(&self) -> bool {
        self.prior.is_empty()
    }
    pub fn meaningful(&self) -> bool {
        self.actions.len() > 1 || self.factored
    }
    pub fn eligible(&self, v: &Observation) -> bool {
        self.actions.len() > 1
            && !self.factored
            && if self.expanded {
                crate::world::searchable(v) && self.actions.iter().all(|a| domains::legal(v, a))
            } else {
                matches!(v.decision, "priority" | "attackers" | "blockers")
                    && v.attempt.is_none()
                    && v.announcing.is_none()
                    && self.actions.iter().all(|a| v.actions.contains(a))
            }
    }
    /// Resolve by the complete typed action, never by a foreign ordinal.
    pub fn find(&self, action: &Action) -> Result<usize> {
        self.actions
            .iter()
            .position(|a| a == action)
            .ok_or_else(|| "missing_semantic_choice".into())
    }
}

fn unique(actions: &mut Vec<Action>) {
    if actions.len() <= 48 {
        let mut next = 0;
        for i in 0..actions.len() {
            if !actions[..next].contains(&actions[i]) {
                actions.swap(i, next);
                next += 1;
            }
        }
        actions.truncate(next);
    } else {
        let mut seen = HashSet::with_capacity(actions.len());
        actions.retain(|a| seen.insert(serde_json::to_vec(a).unwrap()));
    }
}

impl Pilot {
    pub fn attacking_all(&self) -> bool {
        self.pending_attack.is_some()
    }
    // Called only after the first attack has successfully been dispatched.
    pub fn follow_attack(&mut self, v: &Observation, menu: &Menu, j: usize) {
        if j == menu.actions.len()
            && let Some(plan) = &menu.attack_all
        {
            self.pending_attack = Some(plan.after_first(v.viewer, v.revision));
        }
    }
    pub(crate) fn payment_before(&self, actor: Player) -> Payment {
        self.seats[actor.index()].payment.clone()
    }
    pub(crate) fn recovering(&self, actor: Player) -> bool {
        self.seats[actor.index()].combat.recovering()
    }

    pub fn new(seed: u64) -> Self {
        let seats = std::array::from_fn(|i| Controller {
            rng: Rng::seeded(u128::from(seed) * 2 + i as u128),
            priority: Priority::default(),
            combat: Combat::default(),
            payment: Payment::default(),
        });
        Self {
            seats,
            stats: Stats::default(),
            pending_attack: None,
            attack_all: [false; 2],
            expanded: [false; 2],
            automatic_spells: [true; 2],
        }
    }

    pub(crate) fn configure(&mut self, i: usize, cfg: &crate::Settings) {
        self.attack_all[i] = cfg.mode == crate::Mode::Search && cfg.search.attack_all;
        self.expanded[i] = cfg.expanded();
        self.automatic_spells[i] = cfg.automatic_spells();
    }

    /// The other controller starts fresh. There are no real opponent
    /// receipts, attempted mana routes or PRNG state in a simulated game.
    pub fn simulation(&self, hero: Player, seed: u64) -> Self {
        let mut pilot = Self::new(seed);
        // Both simulated players use the searching seat's action space.
        pilot.attack_all = [self.attack_all[hero.index()]; 2];
        pilot.expanded = [self.expanded[hero.index()]; 2];
        pilot.automatic_spells = [self.automatic_spells[hero.index()]; 2];
        let own = &self.seats[hero.index()];
        let shadow = &mut pilot.seats[hero.index()];
        shadow.priority = own.priority.at_root();
        shadow.combat = own.combat.clone();
        // The search may begin at a target or mode prompt mid-cast.
        // Only the searching seat's payment state may cross this boundary.
        if pilot.expanded[hero.index()] && pilot.automatic_spells[hero.index()] {
            shadow.payment = own.payment.clone();
        }
        pilot
    }
    /// Probe the next draws on copies. Never expose a live stream to a branch.
    pub fn probe(&self) -> u64 {
        use std::hash::{DefaultHasher, Hasher};
        let mut h = DefaultHasher::new();
        for seat in &self.seats {
            let mut rng = seat.rng;
            for _ in 0..8 {
                h.write_u64(rng.next());
            }
        }
        h.finish()
    }
    pub fn reseed(&mut self, seed: u64) {
        for (i, s) in self.seats.iter_mut().enumerate() {
            s.rng = Rng::seeded(u128::from(seed) * 2 + i as u128);
        }
    }

    pub fn next(
        &mut self,
        g: &mut Game,
        v: &Observation,
        policy: &Policy,
        scratch: &mut Scratch,
        greedy: bool,
        remaining: u32,
    ) -> Result<Event> {
        self.next_recorded(g, v, policy, scratch, greedy, remaining, None)
    }

    // Only Table::step_training supplies storage. The pilot can be cloned
    // for simulations without sharing or copying a live training trace.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn next_recorded(
        &mut self,
        g: &mut Game,
        v: &Observation,
        policy: &Policy,
        scratch: &mut Scratch,
        greedy: bool,
        remaining: u32,
        mut pending: Option<&mut Pending>,
    ) -> Result<Event> {
        if greedy && pending.is_some() {
            return Err("greedy_training_policy".into());
        }
        let mut event = self.prepare_recorded(
            g,
            v,
            policy,
            scratch,
            greedy,
            remaining,
            pending.as_deref_mut(),
        )?;
        if let Event::Choice(m) = &mut event
            && m.needs_scores()
        {
            let record = policy.menu_record(v, &[], m)?;
            let scores = policy.actor.forward(&record, scratch);
            if scores.iter().any(|s| !s.is_finite()) {
                return Err("invalid policy scores".into());
            }
            self.select(m, &scores, greedy)?;
            if let Some(pending) = pending {
                pending.factor(&record, m.base, &m.prior, None)?;
            }
        }
        Ok(event)
    }
    pub fn select(&mut self, m: &mut Menu, y: &[f32], greedy: bool) -> Result<()> {
        if !m.needs_scores() || y.len() != m.len() {
            return Err("batch_menu_mismatch".into());
        }
        (m.base, m.prior) = domains::select(&mut self.seats[m.actor.index()].rng, y, greedy);
        Ok(())
    }

    /// Complete automatic payments and filtered numeric domains first.
    /// A non-singleton menu is suspended until its batch scores arrive.
    pub fn prepare(
        &mut self,
        g: &mut Game,
        v: &Observation,
        policy: &Policy,
        scratch: &mut Scratch,
        greedy: bool,
        remaining: u32,
    ) -> Result<Event> {
        self.prepare_recorded(g, v, policy, scratch, greedy, remaining, None)
    }

    #[allow(clippy::too_many_arguments)]
    fn prepare_recorded(
        &mut self,
        g: &mut Game,
        v: &Observation,
        policy: &Policy,
        scratch: &mut Scratch,
        greedy: bool,
        remaining: u32,
        pending: Option<&mut Pending>,
    ) -> Result<Event> {
        if g.revision() != v.revision || v.actor != Some(v.viewer) || g.actor() != v.actor {
            return Err("stale_decision".into());
        }
        self.stats.turns = v.turn;
        // A finite limit, when requested, applies only to this rollout.
        let expanded = self.expanded[v.viewer.index()];
        let automatic = self.automatic_spells[v.viewer.index()];
        let left = remaining;
        if left == 0 {
            return Err("step_limit".into());
        }
        let p = &mut self.seats[v.viewer.index()];
        p.priority.observe(v);
        p.combat.observe(v)?;
        p.payment.observe(v);
        if automatic && let Some(span) = p.payment.advance(g, v, left)? {
            self.stats.steps += span.steps;
            if span.native {
                self.stats.taps += 1;
                self.stats.tap_steps += span.steps;
            } else {
                self.stats.payment_fallback_steps += 1;
            }
            return Ok(Event::Paid(span));
        }
        let spell = automatic && p.payment.owns(v);
        let mut actions = v
            .actions
            .iter()
            .filter(|a| **a != Action::Concede)
            .cloned()
            .collect::<Vec<_>>();
        p.priority.filter(v, &mut actions)?;
        if matches!(v.decision, "attackers" | "blockers") {
            p.combat.prepare(g, v, &mut actions)?;
        }
        if let Some(plan) = &mut self.pending_attack
            && plan.advance(v, &mut actions)?
        {
            self.pending_attack = None;
        }
        if spell {
            actions.retain(|x| !payment::funding(v, x));
        }
        unique(&mut actions);
        let mut draw = Draw {
            policy,
            rng: &mut p.rng,
            scratch,
            greedy,
            pending,
        };
        let factored = domains::expand(v, spell, &mut actions, &mut draw, expanded)?;
        if actions.is_empty() {
            return Err(if v.actions.iter().all(|a| *a == Action::Concede) {
                "native_empty_menu"
            } else if spell {
                "empty_spell_menu"
            } else {
                "empty_menu"
            }
            .into());
        }
        if spell && actions.iter().any(|a| payment::funding(v, a)) {
            return Err("neural_spell_payment".into());
        }
        let (base, prior) = if actions.len() == 1 {
            (0, vec![1.])
        } else {
            (usize::MAX, vec![])
        };
        if factored {
            self.stats.factored += 1;
        }
        let attack_all =
            if self.attack_all[v.viewer.index()] && !factored && p.combat.fresh_declaration() {
                AttackAll::plan(g, v, &actions, remaining)
            } else {
                None
            };
        let menu = Menu {
            actions,
            prior,
            base,
            actor: v.viewer,
            revision: v.revision,
            factored,
            attack_all,
            expanded,
        };
        if menu.meaningful() {
            self.stats.decisions += 1
        } else {
            self.stats.forced += 1;
        }
        Ok(Event::Choice(menu))
    }

    pub fn start_line(&mut self, g: &mut Game, v: &Observation, a: &Action) -> Result<()> {
        if !domains::legal(v, a) {
            return Err("root_mapping".into());
        }
        let menu = Menu {
            actions: vec![a.clone()],
            base: 0,
            prior: vec![1.],
            actor: v.viewer,
            revision: v.revision,
            factored: false,
            attack_all: None,
            expanded: self.expanded[v.viewer.index()],
        };
        self.submit(g, v, &menu, a)
    }
    pub fn submit(
        &mut self,
        g: &mut Game,
        v: &Observation,
        m: &Menu,
        choice: &Action,
    ) -> Result<()> {
        self.submit_recorded(g, v, m, m.find(choice)?, None)
    }

    pub(crate) fn submit_recorded(
        &mut self,
        g: &mut Game,
        v: &Observation,
        m: &Menu,
        j: usize,
        pending: Option<&mut Pending>,
    ) -> Result<()> {
        if m.actor != v.viewer
            || g.actor() != Some(m.actor)
            || m.revision != v.revision
            || m.revision != g.revision()
        {
            return Err("stale_submission".into());
        }
        if m.needs_scores() {
            return Err("unscored_menu".into());
        }
        let choice = m.primitive(j)?;
        let p = &mut self.seats[m.actor.index()];
        let a = p.combat.resolve(v, choice.clone());
        if let Some(pending) = pending
            && a != *choice
        {
            pending.guard_dispatch = Some(a.clone());
        }
        if self.automatic_spells[m.actor.index()] && p.payment.owns(v) && payment::funding(v, &a) {
            return Err("manual_spell_payment".into());
        }
        if a == Action::Pass && v.decision == "priority" {
            for seat in &mut self.seats {
                seat.priority.clear();
            }
        } else if !matches!(
            a,
            Action::Pass
                | Action::Block { .. }
                | Action::Attack { .. }
                | Action::FinishAttackers
                | Action::FinishBlockers
                | Action::TapMana { .. }
        ) {
            let wire = json!(&a);
            p.priority.record(v, &wire);
            p.payment.record(wire["kind"].as_str().unwrap(), v.revision);
        }
        g.apply(m.actor, a).map_err(|e| format!("apply_{e:?}"))?;
        self.follow_attack(v, m, j);
        self.stats.steps += 1;
        Ok(())
    }
}

/// RustMage uses unwind for some unsupported rule states. At the harness
/// boundary quarantine an entire affected game, or the whole paired search.
/// No partial result can become a training label or affect a live action.
pub fn catch_engine<T>(f: impl FnOnce() -> Result<T>) -> Result<T> {
    match std::panic::catch_unwind(std::panic::AssertUnwindSafe(f)) {
        Ok(res) => res,
        Err(_) => Err("engine_panic".into()),
    }
}
