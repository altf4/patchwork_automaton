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
    world::Worlds,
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
    All,
    #[default]
    Tactical,
    Combat,
    Priority,
    Focus,
}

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
    pub greedy_baseline: bool,
    pub trace: usize,
}
impl Default for Settings {
    fn default() -> Self {
        Self {
            mode: Mode::Policy,
            search: Config::default(),
            gate: Gate::Tactical,
            seed: 0x706c616e,
            from_turn: 1,
            max_attempts: 0,
            per_turn: 0,
            max_prior: 1.,
            max_pass_prior: 1.,
            greedy_baseline: false,
            trace: 0,
        }
    }
}
impl Settings {
    pub fn greedy(&self) -> bool {
        self.mode == Mode::Greedy || self.greedy_baseline
    }
    pub fn validate(&self) -> Result<()> {
        self.search.validate()?;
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
    pub proposed: u32,
    pub changed: u32,
    pub attempts: Vec<Decision>,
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
    cfg: &'a Settings,
    nonce: u64,
    turn: u32,
    used: u32,
    traced: usize,
    recorded_combat_turn: Option<u32>,
    pub(crate) retain_policy: Option<u64>,
    watchdog: crate::deadline::Guard,
}
fn phase(v: &Observation) -> String {
    if matches!(v.decision, "attackers" | "blockers") {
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
            nonce: stream(cfg.seed, game_index),
            turn: 0,
            used: 0,
            traced: 0,
            recorded_combat_turn: None,
            retain_policy: None,
            watchdog: Default::default(),
        }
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
        if j != m.base {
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
        if !m.eligible(v) || !candidates::meaningful(m) || payment::is_source(base) {
            return false;
        }
        self.stats.eligible += 1;
        let cfg = self.cfg;
        let combat = matches!(v.decision, "attackers" | "blockers");
        if v.turn < cfg.from_turn
            || m.prior[m.base] > cfg.max_prior
            || *base == Action::Pass && m.prior[m.base] > cfg.max_pass_prior
            || !match cfg.gate {
                Gate::All => true,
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
        if !self.accepts(v, m) {
            return Ok(m.base);
        }
        #[cfg(feature = "fleet")]
        let clock = crate::effort::before(v.viewer, v.revision, m, |cfg, repeat| {
            let mut trial = PlayerSearch::new(v.viewer, cfg, 0);
            trial.track = self.track.clone();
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
            self.track.ready(v)?;
            let pos = g.search_position(v.viewer, v.revision)?;
            let simulation = pilot.simulation(v.viewer, 0);
            let cfg = &self.cfg.search;
            let r = if cfg.time_ms == 0 {
                let worlds = Worlds::new(&loaded.belief, &mut self.track, v, main, pos)?;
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
                .run(&worlds, &simulation, m, start)?
            } else {
                // Everything crossing this boundary is redacted, immutable
                // or disposable. An abandoned worker has no way to apply a move.
                let until = start + Duration::from_millis(cfg.time_ms);
                let assets = Arc::clone(loaded);
                let mut state = self.track.clone();
                let (view, menu, deck, options) =
                    (v.clone(), m.clone(), main.to_vec(), cfg.clone());
                let (report, setup, memory, cache) =
                    self.watchdog.run(until, cancel, move |abort| {
                        let worlds = Worlds::new(&assets.belief, &mut state, &view, &deck, pos)?;
                        let setup = start.elapsed().as_micros() as u64;
                        let report = Search {
                            core: &assets.core,
                            models: &assets.models,
                            cfg: &options,
                            seed,
                            cancel: Some(abort),
                            trace,
                            reverse: false,
                        }
                        .run(&worlds, &simulation, &menu, start)?;
                        Ok((report, setup, state.memory, state.cache))
                    })?;
                d.setup_us = setup;
                self.track.memory = memory;
                self.track.cache = cache;
                report
            };
            let proposed = m.primitive(r.index)?;
            if payment::is_source(proposed)
                || *proposed == Action::Concede
                || !v.actions.contains(proposed)
            {
                return Err("invalid_live_mapping".into());
            }
            if cancel.is_some_and(|f| f.load(Ordering::Relaxed)) {
                return Err("search_cancelled".into());
            }
            if cfg.time_ms > 0 && start.elapsed() >= Duration::from_millis(cfg.time_ms) {
                return Err("search_timeout".into());
            }
            Ok(r)
        });
        let mut pick = m.base;
        d.elapsed_us = start.elapsed().as_micros() as u64;
        #[cfg(feature = "fleet")]
        if let Some(t) = clock {
            d.cpu_us = Some(crate::effort::cpu_us().saturating_sub(t));
        }
        match outcome {
            Err(e) => d.failure = Some(e),
            Ok(r) => {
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
