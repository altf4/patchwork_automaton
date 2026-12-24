//! The live hook. Observe every revision. Ask the policy once. Search
//! receives a redacted projection and an isolated root controller. Keep
//! the sampled move if any part of that comparison fails.
use crate::{
    Result,
    assets::Loaded,
    candidates,
    knowledge::Knowledge,
    payment,
    planner::{Config, Report, Search, Work},
    play::{Menu, Pilot, catch_engine},
    rng::stream,
    tree::Plan,
    world::{self, Root, Worlds},
};
use rustmage::{Action, Card, Game, Observation, Player, Zone};
use serde::{Deserialize, Serialize};
use std::{
    sync::{
        Arc,
        atomic::{AtomicBool, Ordering},
    },
    time::{Duration, Instant},
};

#[derive(Clone, Copy, Serialize, Deserialize, Default, PartialEq, Eq)]
#[serde(rename_all = "lowercase")]
pub enum Mode {
    #[default]
    Policy,
    Shadow,
    Search,
    Greedy,
}
impl Mode {
    pub fn plans(self) -> bool {
        matches!(self, Self::Shadow | Self::Search)
    }
}
#[derive(Clone, Copy, Serialize, Deserialize, Default, PartialEq, Eq)]
#[serde(rename_all = "lowercase")]
pub enum Gate {
    #[default]
    All,
    /// All strategic decisions, with automatic spell funding.
    Strategic,
    Tactical,
    Combat,
    Priority,
    Focus,
}

/// Named search settings. The default effort applies only when opting into
/// search. A plain `Settings::default()` is still the policy baseline.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum SearchEffort {
    Low,
    #[default]
    Normal,
    High,
    Max,
}

impl SearchEffort {
    /// Load the same player profile as the CLI, once when configuring a seat.
    pub fn settings(self) -> Result<Settings> {
        let profile = match self {
            Self::Low => include_str!("../configs/low.json"),
            Self::Normal => include_str!("../configs/normal.json"),
            Self::High => include_str!("../configs/high.json"),
            Self::Max => include_str!("../configs/max.json"),
        };
        let panel: crate::panel::Protocol =
            serde_json::from_str(profile).map_err(|e| e.to_string())?;
        panel.validate()?;
        Ok(panel.player)
    }
}

const DEFAULT_CONFIDENCE: f64 = 0.95;

#[derive(Serialize, Deserialize, Clone)]
#[serde(default, deny_unknown_fields)]
pub struct Settings {
    pub mode: Mode,
    pub search: Config,
    pub gate: Gate,
    pub seed: u64,
    pub from_turn: u32,
    pub max_attempts: u32,
    pub per_turn: u32,
    pub max_prior: f64,
    pub max_pass_prior: f64,
    /// Select the most probable action directly at or above this prior.
    /// Archived profiles without the field retain their sampled behavior.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub confidence_threshold: Option<f64>,
    pub greedy_baseline: bool,
    pub trace: usize,
}
impl Default for Settings {
    fn default() -> Self {
        Self {
            mode: Mode::Policy,
            search: Config::default(),
            gate: Gate::All,
            seed: 0x706c616e,
            from_turn: 1,
            max_attempts: 0,
            per_turn: 0,
            max_prior: 1.,
            max_pass_prior: 1.,
            confidence_threshold: Some(DEFAULT_CONFIDENCE),
            greedy_baseline: false,
            trace: 0,
        }
    }
}
impl Settings {
    pub fn greedy(&self) -> bool {
        self.mode == Mode::Greedy || self.greedy_baseline
    }
    pub(crate) fn expanded(&self) -> bool {
        self.mode == Mode::Search && matches!(self.gate, Gate::All | Gate::Strategic)
    }

    pub(crate) fn automatic_spells(&self) -> bool {
        !self.expanded() || self.gate == Gate::Strategic
    }

    /// Use the live self-play filters, keeping width, depth and world counts.
    pub fn use_uncapped_search(&mut self) {
        if self.gate != Gate::Strategic {
            self.gate = Gate::All;
        }
        self.search.margin = 0.;
        self.search.steps = 0;
        self.from_turn = 1;
        self.max_attempts = 0;
        self.per_turn = 0;
        self.max_prior = 1.;
        self.max_pass_prior = 1.;
        self.confidence_threshold = Some(DEFAULT_CONFIDENCE);
    }
    pub fn validate(&self) -> Result<()> {
        self.search.validate()?;
        if self
            .confidence_threshold
            .is_some_and(|t| !(0.5..=1.).contains(&t))
        {
            return Err("invalid_confidence_threshold".into());
        }
        if !(0.0..=1.0).contains(&self.max_pass_prior) || self.greedy_baseline && !self.mode.plans()
        {
            return Err("invalid_baseline_config".into());
        }
        if !(0.0..=1.0).contains(&self.max_prior) || self.trace > 128 {
            return Err("invalid_player_config".into());
        }
        Ok(())
    }
}
#[derive(Serialize, Deserialize, Default)]
pub struct Decision {
    pub revision: u64,
    pub turn: u32,
    pub phase: String,
    pub evidence: String,
    pub baseline_prior: f64,
    pub elapsed_us: u64,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub completed_depth: Option<u32>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub shallow_us: Option<u64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub backup_reason: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub budget_us: Option<u64>,
    #[cfg(feature = "fleet")]
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub cpu_us: Option<u64>,
    pub setup_us: u64,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub failure: Option<String>,
    pub recommended: bool,
    pub changed: bool,
    pub worlds: usize,
    pub width: usize,
    pub omitted: f64,
    pub gap: f64,
    pub se: f64,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub reversed: Option<bool>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub work: Option<Work>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub detail: Option<Report>,
}
/// First non-forced attacker menu in a turn with a direct attack, the
/// option to finish without attacking, and no opposing creatures. This
/// measures the initial declaration, not eventual combat damage.
#[derive(Serialize, Deserialize, Default)]
pub struct OpenAttacks {
    pub opportunities: u32,
    pub searched: u32,
    pub baseline_attacks: u32,
    pub submitted_attacks: u32,
    pub started: u32,
    pub stopped: u32,
    // Offline replays use these events in memory. Do not retain action indices.
    #[serde(skip)]
    pub(crate) switches: Vec<(u64, bool)>,
}

#[derive(Serialize, Deserialize, Default)]
pub struct AttackAllStats {
    pub offered: u32,
    pub proposed: u32,
    pub selected: u32,
    pub creatures: u32,
}

#[derive(Serialize, Deserialize, Default)]
pub struct Stats {
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub attack_all: Option<AttackAllStats>,
    #[serde(default)]
    pub open_attacks: OpenAttacks,
    #[serde(default)]
    pub changes_by_kind: std::collections::BTreeMap<String, u32>,
    pub nonforced: u32,
    pub eligible: u32,
    pub qualifying: u32,
    #[serde(default)]
    pub confidence_skips: u32,
    #[serde(default, skip_serializing_if = "no_reuse")]
    pub plan_reuses: u32,
    #[serde(default, skip_serializing_if = "std::collections::BTreeMap::is_empty")]
    pub confidence_by_phase: std::collections::BTreeMap<String, u32>,
    pub proposed: u32,
    pub changed: u32,
    pub attempts: Vec<Decision>,
}

fn no_reuse(n: &u32) -> bool {
    *n == 0
}

/// Live inputs stay here until projection. Only the resulting sanitized
/// SearchPosition may enter a worker or a simulated branch.
pub struct LiveDecision<'a> {
    pub game: &'a Game,
    pub view: &'a Observation,
    pub menu: &'a Menu,
    pub pilot: &'a Pilot,
}

pub struct PlayerSearch<'a> {
    pub stats: Stats,
    pub track: Knowledge,
    pending: Option<Result<(Root, Knowledge)>>,
    plan: Option<Plan>,
    pub(crate) plan_pick: Option<usize>,
    cfg: &'a Settings,
    nonce: u64,
    turn: u32,
    used: u32,
    traced: usize,
    recorded_combat_turn: Option<u32>,
    pub(crate) retain_policy: Option<u64>,
    pub(crate) confidence_pick: Option<usize>,
    watchdog: crate::deadline::Guard,
    pub(crate) clock: crate::deadline::Clock,
}
fn phase(v: &Observation) -> String {
    if v.decision != "priority" {
        v.decision.into()
    } else if !v.stack.is_empty() {
        "response".into()
    } else {
        format!("{:?}", v.step)
    }
}
impl<'a> PlayerSearch<'a> {
    /// game_index is an opaque scheduling index. No deal seed is supplied.
    pub fn new(viewer: Player, cfg: &'a Settings, game_index: u64) -> Self {
        Self {
            stats: Stats::default(),
            cfg,
            track: Knowledge::new(viewer)
                .with_names(cfg.search.shortlist_names && cfg.mode.plans()),
            pending: None,
            plan: None,
            plan_pick: None,
            nonce: stream(cfg.seed, game_index),
            turn: 0,
            used: 0,
            traced: 0,
            recorded_combat_turn: None,
            retain_policy: None,
            confidence_pick: None,
            watchdog: Default::default(),
            clock: Default::default(),
        }
    }
    pub(crate) fn uses_clock(&self) -> bool {
        let cfg = &self.cfg.search;
        cfg.turn_time_ms.is_some() || cfg.insurance_depth.is_some()
    }
    pub(crate) fn observe_plan(&mut self, v: &Observation, shuffles: [u32; 2]) {
        if self.plan.as_mut().is_some_and(|p| !p.observe(v, shuffles)) {
            self.plan = None;
        }
    }

    pub(crate) fn discard_plan(&mut self) {
        self.plan = None;
    }

    /// Save only a redacted checkpoint and actions known to this seat.
    /// The only opposing action that can start a prefix is a public pass.
    pub(crate) fn begin_choice(&mut self, g: &Game, v: &Observation, action: &Action) {
        self.pending = None;
        let opposing = v.actor != Some(v.viewer);
        if !self.cfg.expanded()
            || opposing && *action != Action::Pass
            || self.track.ready_for(v, opposing).is_err()
        {
            return;
        }
        let pos = catch_engine(|| {
            if opposing {
                g.search_before_pass(v.viewer, v.revision)
            } else {
                g.search_position(v.viewer, v.revision)
            }
        });
        // A rejected projection is distinct from never having a legal origin.
        self.pending = Some(pos.map(|pos| {
            let mut root = Root::from(pos);
            root.base = Some(Arc::new(v.clone()));
            root.commands.push(action.clone());
            (root, self.track.clone())
        }));
    }

    pub(crate) fn extend_choice(&mut self, revision: u64, action: &Action) {
        if let Some(Ok((root, _))) = &mut self.pending {
            if root
                .base
                .as_ref()
                .is_some_and(|v| v.revision + root.commands.len() as u64 == revision)
            {
                root.commands.push(action.clone());
            } else {
                self.pending = None;
            }
        }
    }

    pub(crate) fn end_choice(&mut self) {
        self.pending = None;
    }

    /// Record the baseline on the exact same position as the selected
    /// action. Count attempts that fell back in the denominator as well.
    pub fn record_choice(&mut self, v: &Observation, m: &Menu, j: usize) {
        if let Some(plan) = &m.attack_all {
            let stats = self.stats.attack_all.get_or_insert_default();
            stats.offered += 1;
            stats.proposed += u32::from(m.is_all(m.base));
            if m.is_all(j) {
                stats.selected += 1;
                stats.creatures += plan.cards.len() as u32;
            }
        }
        let original = m.primitive(m.base).expect("validated proposal");
        let final_action = m.primitive(j).expect("submitted choice");
        if j != m.base && self.confidence_pick.is_none() && self.plan_pick.is_none() {
            let kind = |i: usize, x: &Action| {
                if m.is_all(i) {
                    "AttackAll".to_owned()
                } else {
                    serde_json::json!(x)["kind"].as_str().unwrap().to_owned()
                }
            };
            let key = format!("{} to {}", kind(m.base, original), kind(j, final_action));
            *self.stats.changes_by_kind.entry(key).or_default() += 1;
        }
        if v.decision != "attackers"
            || self.recorded_combat_turn == Some(v.turn)
            || !v.attackers.is_empty()
            || !m.actions.contains(&Action::FinishAttackers)
            || !v.actions.contains(&Action::FinishAttackers)
            || !m.actions.iter().any(|x| matches!(x, Action::Attack { .. }))
            || v.objects.iter().any(|o| {
                o.zone == Zone::Battlefield
                    && !o.phased_out
                    && o.controller != v.viewer
                    && o.kinds & 1 != 0
            })
        {
            return;
        }
        self.recorded_combat_turn = Some(v.turn);
        let attack = |x: &Action| {
            matches!(
                x,
                Action::Attack { .. }
                    | Action::AttackPlaneswalker { .. }
                    | Action::AttackBattle { .. }
            )
        };
        let (before, after) = (attack(original), attack(final_action));
        let stats = &mut self.stats.open_attacks;
        stats.opportunities += 1;
        stats.baseline_attacks += u32::from(before);
        stats.submitted_attacks += u32::from(after);
        stats.started += u32::from(!before && after);
        stats.stopped += u32::from(before && !after);
        if before != after {
            stats.switches.push((m.revision, after));
        }
        stats.searched += u32::from(
            self.stats
                .attempts
                .last()
                .is_some_and(|a| a.revision == m.revision && a.failure.is_none()),
        );
    }
    fn accepts(&mut self, v: &Observation, m: &Menu) -> bool {
        self.stats.nonforced += u32::from(m.meaningful());
        let base = m.primitive(m.base).expect("validated proposal");
        if !m.eligible(v) || !candidates::meaningful(m) || !m.expanded && payment::is_source(base) {
            return false;
        }
        self.stats.eligible += 1;
        let cfg = self.cfg;
        let combat = matches!(v.decision, "attackers" | "blockers");
        if v.turn < cfg.from_turn
            || m.prior[m.base] > cfg.max_prior
            || *base == Action::Pass && m.prior[m.base] > cfg.max_pass_prior
            || !match cfg.gate {
                Gate::All | Gate::Strategic => true,
                Gate::Tactical => candidates::tactical(v, m),
                Gate::Combat => combat,
                Gate::Priority => !combat && candidates::tactical(v, m),
                // Skip early empty-stack passes that exhaust a turn's
                // budget before a creature can actually attack or block.
                Gate::Focus => {
                    combat
                        || candidates::tactical(v, m)
                            && (*base != Action::Pass
                                || !v.stack.is_empty()
                                || matches!(
                                    v.step,
                                    rustmage::Step::Main1
                                        | rustmage::Step::Main2
                                        | rustmage::Step::Attackers
                                        | rustmage::Step::Blockers
                                        | rustmage::Step::End
                                ))
                }
            }
        {
            return false;
        }
        self.stats.qualifying += 1;
        if v.turn != self.turn {
            self.turn = v.turn;
            self.used = 0;
        }
        cfg.mode.plans()
            && (cfg.max_attempts == 0 || self.stats.attempts.len() < cfg.max_attempts as usize)
            && (cfg.per_turn == 0 || self.used < cfg.per_turn)
    }
    // The policy draw is stochastic. Even if it sampled a rare alternative,
    // follow the most likely action when its probability reaches the cutoff.
    // Keep this deterministic in fast replays that cancel all other searches.
    fn before_search(&mut self, v: &Observation, m: &Menu) -> Option<usize> {
        self.confidence_pick = None;
        self.plan_pick = None;
        let accepted = self.accepts(v, m);
        // Forced steps were already observed. Only meaningful decisions
        // advance through a menu and an evaluated edge in the tree.
        if m.meaningful()
            && let Some(mut plan) = self.plan.take()
        {
            if accepted
                && self.retain_policy != Some(m.revision)
                && let Some(j) = plan.pick(m)
                && let Ok(action) = m.primitive(j)
                && crate::domains::legal(v, action)
                && *action != Action::Concede
            {
                self.plan = Some(plan);
                self.plan_pick = Some(j);
                self.stats.plan_reuses += 1;
                return Some(j);
            }
        }
        if !accepted {
            return Some(m.base);
        }
        let cutoff = self.cfg.confidence_threshold?;
        let pick = m.prior.iter().position(|&p| p >= cutoff)?;
        self.stats.confidence_skips += 1;
        *self.stats.confidence_by_phase.entry(phase(v)).or_default() += 1;
        if self.cfg.mode == Mode::Shadow || self.retain_policy == Some(m.revision) {
            return Some(m.base);
        }
        self.confidence_pick = Some(pick);
        Some(pick)
    }

    /// The returned choice is valid only for this exact menu token. Pilot
    /// checks actor and revision immediately before dispatch.
    pub fn choose(
        &mut self,
        decision: LiveDecision<'_>,
        main: &[Card],
        loaded: &Arc<Loaded>,
        cancel: Option<&AtomicBool>,
    ) -> Result<usize> {
        let LiveDecision {
            game: g,
            view: v,
            menu: m,
            pilot,
        } = decision;
        if m.revision != g.revision()
            || v.revision != m.revision
            || v.viewer != self.track.viewer
            || m.actor != v.viewer
            || g.actor() != Some(m.actor)
            || m.base >= m.len()
            || m.prior.len() != m.len()
        {
            return Err("stale_decision".into());
        }
        if cancel.is_some_and(|f| f.load(Ordering::Relaxed))
            || self.retain_policy == Some(v.revision)
        {
            self.discard_plan();
        }
        if let Some(pick) = self.before_search(v, m) {
            return Ok(pick);
        }
        #[cfg(feature = "fleet")]
        let clock = crate::effort::before(v.viewer, v.revision, m, |cfg, repeat| {
            let mut trial = PlayerSearch::new(v.viewer, cfg, 0);
            trial.track = self.track.clone();
            trial.pending = self.pending.clone();
            trial.nonce = if repeat {
                stream(self.nonce, 0xe44806)
            } else {
                self.nonce
            };
            let pick = trial.choose(
                LiveDecision {
                    game: g,
                    view: v,
                    menu: m,
                    pilot,
                },
                main,
                loaded,
                None,
            )?;
            Ok((
                pick,
                trial
                    .stats
                    .attempts
                    .pop()
                    .ok_or("calibration missed search")?,
            ))
        })?;
        self.used += 1;
        let start = Instant::now();
        let mut d = Decision {
            revision: m.revision,
            phase: phase(v),
            turn: v.turn,
            evidence: self.track.seen_names().into(),
            baseline_prior: m.prior[m.base],
            ..Default::default()
        };
        let trace = self.traced < self.cfg.trace;
        let seed = stream(self.nonce, v.revision);
        let outcome = catch_engine(|| {
            if cancel.is_some_and(|f| f.load(Ordering::Relaxed)) {
                return Err("search_cancelled".into());
            }
            let uses_clock = self.uses_clock();
            let (pos, track) = if world::direct(v) {
                self.track.ready(v)?;
                let mut root = Root::from(g.search_position(v.viewer, v.revision)?);
                if m.expanded && self.cfg.search.tree_rounds > 0 {
                    // Preserve live revision numbers, including attempt IDs,
                    // for exact comparisons with the chosen continuation.
                    root.base = Some(Arc::new(v.clone()));
                }
                (root, &mut self.track)
            } else {
                let (root, track) = self
                    .pending
                    .as_mut()
                    .ok_or("missing_announcement_root")?
                    .as_mut()
                    .map_err(|e| e.clone())?;
                (root.clone(), track)
            };
            let simulation = pilot.simulation(v.viewer, 0);
            let cfg = &self.cfg.search;
            let (r, tree) = if cfg.time_ms == 0 {
                let worlds = Worlds::new(&loaded.belief, track, v, main, pos)?;
                d.setup_us = start.elapsed().as_micros() as u64;
                Search {
                    core: &loaded.core,
                    models: &loaded.models,
                    cfg,
                    seed,
                    cancel,
                    trace,
                    reverse: false,
                }
                .run_with_tree(&worlds, &simulation, m, start)?
            } else {
                // Everything crossing this boundary is redacted, immutable
                // or disposable. An abandoned worker has no way to apply a move.
                // A completed fallback belongs to this revision only. Send it
                // before the expensive pass. Neither an incomplete world
                // nor a late reply can win the comparison.
                let until = if uses_clock {
                    let end = self.clock.limit(start, cfg.time_ms, cfg.turn_time_ms)?;
                    d.budget_us = Some(end.saturating_duration_since(start).as_micros() as u64);
                    end
                } else {
                    start + Duration::from_millis(cfg.time_ms)
                };
                let assets = Arc::clone(loaded);
                let mut state = track.clone();
                let (view, menu, deck, mut options) =
                    (v.clone(), m.clone(), main.to_vec(), cfg.clone());
                let (save, saved) = std::sync::mpsc::sync_channel(1);
                let result = self.watchdog.run(until, cancel, move |abort| {
                    let worlds = Worlds::new(&assets.belief, &mut state, &view, &deck, pos)?;
                    let setup = start.elapsed().as_micros() as u64;
                    options.time_ms =
                        until.saturating_duration_since(start).as_millis().max(1) as u64;
                    let run = |profile: &Config| {
                        Search {
                            core: &assets.core,
                            models: &assets.models,
                            cfg: profile,
                            seed,
                            cancel: Some(abort),
                            trace,
                            reverse: false,
                        }
                        .run_with_tree(&worlds, &simulation, &menu, start)
                    };
                    let mut initial = None;
                    if let Some(depth) = options.insurance_depth {
                        let mut shallow = options.clone();
                        shallow.depth = depth;
                        shallow.insurance_depth = None;
                        match run(&shallow) {
                            Ok(backup) => {
                                let completed = Instant::now();
                                if completed >= until {
                                    return Err("search_timeout".into());
                                }
                                initial = Some(completed.duration_since(start).as_micros() as u64);
                                let _ = save.send((backup, setup, initial, depth));
                            }
                            // An incomplete preliminary search is unusable.
                            Err(e) => return Err(e),
                        }
                    }
                    let target = run(&options)?;
                    Ok((target, setup, state.memory, state.cache, initial))
                });
                match result {
                    Ok((report, setup, memory, cache, initial)) => {
                        d.setup_us = setup;
                        d.completed_depth = uses_clock.then_some(cfg.depth);
                        d.shallow_us = initial;
                        track.memory = memory;
                        track.cache = cache;
                        report
                    }
                    Err(reason) => {
                        if reason == "search_cancelled"
                            || cancel.is_some_and(|c| c.load(Ordering::Relaxed))
                        {
                            return Err("search_cancelled".into());
                        }
                        let Ok((backup, setup, initial, depth)) = saved.try_recv() else {
                            return Err(reason);
                        };
                        d.setup_us = setup;
                        d.completed_depth = Some(depth);
                        d.shallow_us = initial;
                        d.backup_reason = Some(reason);
                        backup
                    }
                }
            };
            let proposed = m.primitive(r.index)?;
            if !m.expanded && payment::is_source(proposed)
                || *proposed == Action::Concede
                || !crate::domains::legal(v, proposed)
            {
                return Err("invalid_live_mapping".into());
            }
            if cancel.is_some_and(|f| f.load(Ordering::Relaxed)) {
                return Err("search_cancelled".into());
            }
            if cfg.time_ms > 0
                && Instant::now() >= self.clock.hard_limit(start, cfg.time_ms, cfg.turn_time_ms)
            {
                return Err("search_timeout".into());
            }
            Ok((r, tree))
        });
        let mut pick = m.base;
        d.elapsed_us = start.elapsed().as_micros() as u64;
        #[cfg(feature = "fleet")]
        if let Some(t) = clock {
            d.cpu_us = Some(crate::effort::cpu_us().saturating_sub(t));
        }
        match outcome {
            Err(e) => d.failure = Some(e),
            Ok((r, tree)) => {
                let a = &r.estimate;
                d.worlds = a.worlds;
                d.width = a.choices.len();
                d.omitted = r.omitted_mass;
                d.gap = a.choices[a.best].delta;
                d.se = a.choices[a.best].paired_se;
                d.recommended = r.index != m.base;
                self.stats.proposed += u32::from(d.recommended);
                d.reversed = r.recheck.as_ref().map(|other| other.chosen != a.chosen);
                if self.cfg.mode == Mode::Search && self.retain_policy != Some(m.revision) {
                    pick = r.index;
                    if m.expanded
                        && let Some(tree) = tree
                    {
                        self.plan = Plan::new(tree, a.chosen, v, g.search_shuffles());
                    }
                }
                d.changed = pick != m.base;
                self.stats.changed += u32::from(d.changed);
                if trace {
                    self.traced += 1;
                    d.work = Some(r.work.clone());
                    d.detail = Some(r)
                } else {
                    d.work = Some(r.work)
                }
            }
        }
        self.stats.attempts.push(d);
        Ok(pick)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use rustmage::{Config as GameConfig, DeckRules};

    fn priority() -> (Observation, Menu) {
        let game = Game::new_with_proposal_affordability(GameConfig {
            decks: [
                vec![Card::from_name("Swamp").unwrap(); 60],
                vec![Card::from_name("Island").unwrap(); 60],
            ],
            deck_rules: DeckRules::Constructed,
            starting_player: Player::P0,
            seed: 42,
        })
        .unwrap();
        let mut v = game.observe(Player::P0);
        v.decision = "priority";
        v.step = rustmage::Step::Main1;
        v.turn = 1;
        v.actions = vec![Action::AnnounceCast { card: 3 }, Action::Pass];
        let m = Menu {
            actions: v.actions.clone(),
            base: 0,
            prior: vec![0.05, 0.95],
            actor: v.viewer,
            revision: v.revision,
            factored: false,
            attack_all: None,
            expanded: false,
        };
        (v, m)
    }

    // Each planning visit gets its own continuation choices. The first
    // action gets a single perfect result and otherwise loses. The other
    // action has a higher mean and should win even against a 95% prior.
    fn planned(rounds: usize, draw: bool) -> (Plan, Vec<Observation>, Menu) {
        use crate::{history::Labels, rollout::Decisions, tree::Tree};
        let (mut root, mut m) = priority();
        root.actions[0] = Action::PlayLand {
            card: root.objects[0].id,
        };
        m.actions = root.actions.clone();
        m.expanded = true;
        m.prior = vec![0.95, 0.05];
        let mut forced = root.clone();
        forced.revision += 1;
        forced.actions = vec![Action::Pass];
        let mut opponent = forced.clone();
        opponent.revision += 1;
        opponent.actor = Some(root.viewer.other());
        opponent.actions.clear();
        let mut first = root.clone();
        first.revision += 3;
        if draw {
            first.players[0].cards_drawn_this_turn += 1;
        }
        m.revision = first.revision;
        let mut next = first.clone();
        next.revision += 1;
        let views = vec![forced, opponent, first, next];
        let labels = Labels::root(&root);
        let mut tree = Tree::new(rounds);
        for k in 0..rounds {
            let mut path = tree.plan(2, &labels, 0.65);
            for v in &views[..3] {
                path.observe(v).unwrap();
            }
            let j = path.act(&views[2], &m).unwrap();
            path.observe(&views[3]).unwrap();
            let mut tail = m.clone();
            tail.revision += 1;
            let second = path.act(&views[3], &tail).unwrap();
            path.backup(if j == 0 {
                f64::from(k == 0)
            } else if second == 0 {
                0.8
            } else {
                0.7
            });
        }
        (
            Plan::new(Arc::new(tree), 2, &root, [0; 2]).unwrap(),
            views,
            m,
        )
    }

    #[test]
    fn winning_means_survive_forced_steps_and_override_confident_proposals() {
        let (plan, views, mut m) = planned(32, false);
        let cfg = Settings {
            mode: Mode::Search,
            ..Default::default()
        };
        let mut p = PlayerSearch::new(views[0].viewer, &cfg, 0);
        p.plan = Some(plan);
        p.observe_plan(&views[0], [0; 2]);
        let mut forced = m.clone();
        forced.revision = views[0].revision;
        forced.actions = views[0].actions.clone();
        forced.prior = vec![1.];
        assert_eq!(p.before_search(&views[0], &forced), Some(0));
        p.observe_plan(&views[1], [0; 2]);
        p.observe_plan(&views[2], [0; 2]);
        assert_eq!(p.before_search(&views[2], &m), Some(1));
        p.observe_plan(&views[3], [0; 2]);
        m.revision += 1;
        // Indices in the live menu may change. Match the typed action.
        m.actions.reverse();
        assert_eq!(p.before_search(&views[3], &m), Some(1));
        assert_eq!(p.stats.plan_reuses, 2);
        assert_eq!(p.stats.confidence_skips, 0);
        assert!(p.stats.attempts.is_empty());
        assert_eq!(p.used, 0);
    }

    #[test]
    fn a_single_visit_ends_the_plan_and_requests_search() {
        let (plan, views, mut m) = planned(2, false);
        let cfg = Settings {
            mode: Mode::Search,
            ..Default::default()
        };
        let mut p = PlayerSearch::new(views[0].viewer, &cfg, 0);
        p.plan = Some(plan);
        for v in &views[..3] {
            p.observe_plan(v, [0; 2]);
        }
        m.prior = vec![0.55, 0.45];
        assert_eq!(p.before_search(&views[2], &m), Some(0));
        assert_eq!(p.stats.plan_reuses, 1);
        p.observe_plan(&views[3], [0; 2]);
        m.revision += 1;
        assert_eq!(p.before_search(&views[3], &m), None);
        assert!(p.plan.is_none());
    }

    #[test]
    fn mismatches_and_new_information_invalidate_the_plan() {
        for change in [
            "gap",
            "shuffle",
            "opponent",
            "new_fact",
            "predicted_draw",
            "menu",
        ] {
            let (plan, mut views, mut m) = planned(2, change == "predicted_draw");
            let cfg = Settings {
                mode: Mode::Search,
                ..Default::default()
            };
            let mut p = PlayerSearch::new(views[0].viewer, &cfg, 0);
            p.plan = Some(plan);
            match change {
                "gap" => views[0].revision += 1,
                "opponent" => views[1].players[1].life -= 1,
                // Outside the canonical frame, still visible to the seat.
                "new_fact" => views[1].casting_prohibited = true,
                "menu" => {
                    m.actions[0] = Action::FinishBlockers;
                    views[2].actions = m.actions.clone();
                }
                _ => (),
            }
            for v in &views[..3] {
                p.observe_plan(v, [u32::from(change == "shuffle"), 0]);
            }
            m.prior = vec![0.55, 0.45];
            assert_eq!(p.before_search(&views[2], &m), None, "{change}");
            assert!(p.plan.is_none(), "{change}");
            assert_eq!(p.stats.plan_reuses, 0);
        }
    }

    #[test]
    fn a_changed_filtered_menu_still_uses_the_confidence_rule() {
        let (plan, views, mut m) = planned(2, false);
        let cfg = Settings {
            mode: Mode::Search,
            ..Default::default()
        };
        let mut p = PlayerSearch::new(views[0].viewer, &cfg, 0);
        p.plan = Some(plan);
        for v in &views[..3] {
            p.observe_plan(v, [0; 2]);
        }
        // The raw view matched. A different set of legal alternatives at
        // dispatch must still prevent following the cached action.
        let mut v = views[2].clone();
        v.actions.push(Action::FinishBlockers);
        m.actions.push(Action::FinishBlockers);
        m.prior = vec![0.02, 0.97, 0.01];
        assert_eq!(p.before_search(&v, &m), Some(1));
        assert!(p.plan.is_none());
        assert_eq!(p.stats.plan_reuses, 0);
        assert_eq!(p.stats.confidence_skips, 1);
    }

    #[test]
    fn uncapped_learner_can_search_the_first_turn_and_beyond_old_limits() {
        let (v, mut m) = priority();
        let mut cfg: Settings = serde_json::from_str(r#"{"mode":"search","gate":"focus","from_turn":3,"per_turn":8,"max_attempts":80,"max_pass_prior":0.98}"#).unwrap();
        assert!(cfg.confidence_threshold.is_none());
        assert!(
            serde_json::to_value(&cfg)
                .unwrap()
                .get("confidence_threshold")
                .is_none()
        );
        assert_eq!(
            PlayerSearch::new(v.viewer, &cfg, 0).before_search(&v, &m),
            Some(0)
        );
        cfg.use_uncapped_search();
        assert_eq!(cfg.confidence_threshold, Some(0.95));
        let mut player = PlayerSearch::new(v.viewer, &cfg, 0);
        m.prior = vec![0.51, 0.49];
        assert_eq!(player.before_search(&v, &m), None);
        player.used = 8;
        player.stats.attempts.resize_with(80, Decision::default);
        assert_eq!(player.before_search(&v, &m), None);
    }

    #[test]
    fn land_and_early_pass_use_the_same_cutoff() {
        let (mut v, mut m) = priority();
        let cfg = Settings {
            mode: Mode::Search,
            ..Default::default()
        };
        let mut p = PlayerSearch::new(v.viewer, &cfg, 0);
        m.expanded = cfg.expanded();
        m.prior = vec![0.51, 0.49];
        v.actions[0] = Action::PlayLand { card: 3 };
        m.actions = v.actions.clone();
        assert_eq!(p.before_search(&v, &m), None);
        v.actions[0] = Action::AnnounceCast { card: 3 };
        m.actions = v.actions.clone();
        m.base = 1;
        for step in [rustmage::Step::Upkeep, rustmage::Step::Draw] {
            v.step = step;
            assert_eq!(p.before_search(&v, &m), None);
        }
        m.prior = vec![0.05, 0.95];
        assert_eq!(p.before_search(&v, &m), Some(1));
        assert_eq!(p.stats.confidence_by_phase["Draw"], 1);
        let verdict =
            crate::planner::decide(&cfg.search, &[0.51, 0.49], &[&[0.5], &[0.501]], 1).unwrap();
        assert_eq!(verdict.chosen, 1);
    }

    #[test]
    fn confidence_uses_top_action_including_pass_and_keeps_shadow_draw() {
        let (v, mut m) = priority();
        let mut cfg = Settings {
            mode: Mode::Search,
            gate: Gate::All,
            ..Default::default()
        };
        let mut player = PlayerSearch::new(v.viewer, &cfg, 0);
        assert_eq!(player.before_search(&v, &m), Some(1));
        assert_eq!(player.confidence_pick, Some(1));
        m.prior = vec![0.9501, 0.0499];
        m.base = 1;
        assert_eq!(player.before_search(&v, &m), Some(0));
        assert_eq!(player.stats.confidence_skips, 2);
        assert_eq!(player.used, 0);
        assert!(player.stats.attempts.is_empty());
        m.prior = vec![0.9499, 0.0501];
        assert_eq!(player.before_search(&v, &m), None);
        assert_eq!(player.confidence_pick, None);
        drop(player);
        cfg.confidence_threshold = Some(0.90);
        assert_eq!(
            PlayerSearch::new(v.viewer, &cfg, 0).before_search(&v, &m),
            Some(0)
        );
        cfg.mode = Mode::Shadow;
        assert_eq!(
            PlayerSearch::new(v.viewer, &cfg, 0).before_search(&v, &m),
            Some(1)
        );
        cfg.confidence_threshold = Some(f64::NAN);
        assert!(cfg.validate().is_err());
    }
}
