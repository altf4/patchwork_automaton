//! In-process integration shared by the CLI and Rust hosts. A table owns
//! the live game and both independent controllers. It is the only layer
//! that can see registrations for both seats. Each observer and planner
//! is passed its own main, its own view and public facts.
use crate::{
    Result,
    actor::Scratch,
    assets::Loaded,
    play::{Event, LIMIT, Pilot},
    player::{LiveDecision, Mode, PlayerSearch, Settings, Stats},
    policy::Policy,
    trace_rl::Trace,
};
use rustmage::{Action, Card, Config, Game, Outcome, Player};
use std::{
    path::Path,
    sync::{Arc, atomic::AtomicBool},
};

/// Immutable weights, suitable for sharing across simultaneous matches.
#[derive(Clone)]
pub struct Models(Arc<Loaded>);

impl Models {
    pub fn load(assets: &Path, values: &Path) -> Result<Self> {
        crate::assets::manifest(assets)?;
        Ok(Self(Arc::new(Loaded::new(assets, values)?)))
    }
}

/// Configure one side of a match. Policy-only seats do not build histories.
pub struct Seat<'a> {
    policy: &'a Policy,
    search: Option<(&'a Arc<Loaded>, &'a Settings)>,
}

impl<'a> Seat<'a> {
    pub fn new(models: &'a Models, settings: &'a Settings) -> Self {
        Self::configured(&models.0, settings)
    }
    pub(crate) fn configured(models: &'a Arc<Loaded>, settings: &'a Settings) -> Self {
        Self {
            policy: &models.core.policy,
            search: Some((models, settings)),
        }
    }
    pub(crate) fn sampled(policy: &'a Policy) -> Self {
        Self {
            policy,
            search: None,
        }
    }
}

struct Agent<'a> {
    assets: &'a Arc<Loaded>,
    own: Vec<Card>,
    mode: Mode,
    greedy: bool,
    player: PlayerSearch<'a>,
}

/// A completed transition, for the match host. A payment includes the
/// entire committed span. Treat actions as private to the deciding seat.
pub enum Transition {
    Paid { steps: u32, native: bool },
    Played(Action),
}

pub struct Table<'a> {
    game: Game,
    pilot: Pilot,
    scratch: Scratch,
    policies: [&'a Policy; 2],
    agents: [Option<Agent<'a>>; 2],
}

impl<'a> Table<'a> {
    /// game_id is an opaque index used to diversify planner streams.
    /// Pass a counter independent of the game seed or hidden cards.
    pub fn new(
        config: Config,
        seats: [Seat<'a>; 2],
        policy_seed: u64,
        game_id: u64,
    ) -> Result<Self> {
        let mains = config.decks.clone();
        let game = Game::new_with_proposal_affordability(config)
            .map_err(|e| format!("initial game {e:?}"))?;
        Self::start(game, mains, seats, policy_seed, game_id)
    }
    pub(crate) fn start(
        game: Game,
        mains: [Vec<Card>; 2],
        seats: [Seat<'a>; 2],
        policy_seed: u64,
        game_id: u64,
    ) -> Result<Self> {
        for seat in &seats {
            if let Some((_, cfg)) = seat.search {
                cfg.validate()?;
            }
        }
        let mut pilot = Pilot::new(policy_seed);
        for (i, seat) in seats.iter().enumerate() {
            if let Some((_, cfg)) = seat.search {
                pilot.configure(i, cfg);
            }
        }
        let policies = seats.each_ref().map(|s| s.policy);
        let mut mains = mains.into_iter();
        let agents = std::array::from_fn(|i| {
            let own = mains.next().unwrap();
            seats[i].search.map(|(assets, cfg)| Agent {
                assets,
                own,
                mode: cfg.mode,
                greedy: cfg.greedy(),
                player: PlayerSearch::new(crate::schedule::seat(i), cfg, game_id),
            })
        });
        Ok(Self {
            game,
            pilot,
            scratch: Scratch::default(),
            policies,
            agents,
        })
    }
    pub fn actor(&self) -> Option<Player> {
        self.game.actor()
    }
    pub fn revision(&self) -> u64 {
        self.game.revision()
    }
    pub fn outcome(&self) -> Option<Outcome> {
        self.game.outcome()
    }
    pub fn observe(&self, seat: Player) -> rustmage::Observation {
        self.game.observe(seat)
    }
    pub fn stats(&self, seat: Player) -> Option<&Stats> {
        self.agents[seat.index()].as_ref().map(|a| &a.player.stats)
    }
    pub(crate) fn pilot_for_replay(&self) -> &Pilot {
        &self.pilot
    }
    pub fn controller(&self) -> &crate::play::Stats {
        &self.pilot.stats
    }
    // Offline intervention on one decision only. The planner still runs,
    // and the match uses the ordinary sampled action at this revision.
    pub(crate) fn retain_current_policy(&mut self, seat: Player) -> Result<()> {
        if self.actor() != Some(seat) {
            return Err("wrong intervention seat".into());
        }
        let revision = self.revision();
        let agent = self.agents[seat.index()]
            .as_mut()
            .ok_or("no configured seat")?;
        agent.player.retain_policy = Some(revision);
        Ok(())
    }
    pub(crate) fn finish(self, hero: Player) -> (u64, crate::play::Stats, Stats) {
        (
            self.pilot.probe(),
            self.pilot.stats,
            self.agents
                .into_iter()
                .nth(hero.index())
                .flatten()
                .map(|a| a.player.stats)
                .unwrap_or_default(),
        )
    }

    /// Atomically dispatch one controller event. Stale tokens do not consume
    /// policy randomness. Cancellation affects search only and submits the
    /// captured fallback. A live engine or actor error is a game failure.
    pub fn step(
        &mut self,
        expected: Player,
        revision: u64,
        cancel: Option<&AtomicBool>,
    ) -> Result<Transition> {
        self.step_inner(expected, revision, cancel, None)
    }

    /// Only for the training host's offline outcome labels.
    pub(crate) fn training_game(&self) -> &Game {
        &self.game
    }

    pub(crate) fn step_training(
        &mut self,
        expected: Player,
        revision: u64,
        trace: &mut Trace,
    ) -> Result<Transition> {
        self.step_inner(expected, revision, None, Some(trace))
    }

    fn step_inner(
        &mut self,
        expected: Player,
        revision: u64,
        cancel: Option<&AtomicBool>,
        trace: Option<&mut Trace>,
    ) -> Result<Transition> {
        // Charge physical decisions only, including early returns for
        // automatic payments and already planned actions.
        let result = self.dispatch(expected, revision, cancel, trace);
        if let Some(agent) = &mut self.agents[expected.index()] {
            agent.player.clock.finish();
        }
        result
    }

    fn dispatch(
        &mut self,
        expected: Player,
        revision: u64,
        cancel: Option<&AtomicBool>,
        mut trace: Option<&mut Trace>,
    ) -> Result<Transition> {
        if self.game.actor() != Some(expected) || self.game.revision() != revision {
            return Err("stale_decision".into());
        }
        let timed = self.agents[expected.index()]
            .as_mut()
            .filter(|a| a.player.uses_clock());
        let start = timed.map(|agent| (agent, std::time::Instant::now()));
        let mut real = self.game.observe(expected);
        if let Some((agent, start)) = start {
            agent.player.clock.begin(real.turn, start);
        }
        for a in self.agents.iter_mut().flatten().filter(|a| a.mode.plans()) {
            let track = &mut a.player.track;
            let other;
            let v = if track.viewer == expected {
                &real
            } else {
                other = self.game.observe(track.viewer);
                &other
            };
            let shuffles = self.game.search_shuffles();
            track.observe(
                v,
                shuffles,
                &a.assets.belief.bank,
                self.game.search_exiles(v.viewer),
            );
            a.player.observe_plan(v, shuffles);
        }
        let i = expected.index();
        // Shadow must dispatch the original policy draw for parity. Its
        // hypothetical lines still use the same name choices as search.
        if let Some(a) = &mut self.agents[i]
            && a.mode == Mode::Search
        {
            a.player
                .track
                .shortlist(&mut real, &a.own, &a.assets.belief);
        }
        let greedy = self.agents[i].as_ref().is_some_and(|a| a.greedy);
        match self.pilot.next_recorded(
            &mut self.game,
            &real,
            self.policies[i],
            &mut self.scratch,
            greedy,
            LIMIT,
            trace.as_deref_mut().map(Trace::begin),
        )? {
            Event::Paid(span) => {
                for a in self.agents.iter_mut().flatten().filter(|a| a.mode.plans()) {
                    a.player.track.paid(span, real.revision);
                    a.player.discard_plan();
                }
                Ok(Transition::Paid {
                    steps: span.steps,
                    native: span.native,
                })
            }
            Event::Choice(menu) => {
                if let Some(t) = &mut trace {
                    let a = self.agents[i].as_ref().ok_or("missing_training_player")?;
                    let opponent = self.agents[1 - i]
                        .as_ref()
                        .ok_or("missing_training_opponent")?;
                    t.belief.record(
                        &self.game,
                        &a.player.track,
                        &a.assets.belief.bank,
                        &opponent.own,
                    )?;
                }
                let mut j = menu.base;
                if let Some(a) = &mut self.agents[i] {
                    j = a.player.choose(
                        LiveDecision {
                            game: &self.game,
                            view: &real,
                            menu: &menu,
                            pilot: &self.pilot,
                        },
                        &a.own,
                        a.assets,
                        cancel,
                    )?;
                }
                let x = menu.primitive(j)?;
                // Keep the pre-action handle local to the host until dispatch.
                // Ordinary priority changes need no projection or history copy.
                let public_pass = real.decision == "priority" && x == &Action::Pass;
                let origin = (crate::world::direct(&real)
                    && (menu.expanded || public_pass && self.pilot.expanded[1 - i])
                    && (real.decision == "priority"
                        || matches!(x, Action::FinishAttackers | Action::FinishBlockers)))
                .then(|| self.game.clone());
                self.pilot.submit_recorded(
                    &mut self.game,
                    &real,
                    &menu,
                    j,
                    trace.as_deref_mut().map(|t| &mut t.pending),
                )?;
                if self.game.search_needs_origin() {
                    if self.game.actor() == Some(expected) {
                        if let Some(a) = &mut self.agents[i] {
                            if let Some(before) = &origin {
                                a.player.begin_choice(before, &real, x);
                            } else if menu.expanded {
                                a.player.extend_choice(revision, x);
                            }
                        }
                    } else if public_pass
                        && self.pilot.expanded[1 - i]
                        && let (Some(before), Some(other)) = (&origin, &mut self.agents[1 - i])
                    {
                        let view = before.observe(expected.other());
                        other.player.begin_choice(before, &view, x);
                    }
                } else {
                    for a in self.agents.iter_mut().flatten() {
                        a.player.end_choice();
                    }
                }
                if let Some(a) = &mut self.agents[i] {
                    if a.mode.plans() {
                        a.player.track.own_action(&real, x);
                    }
                    // The combat recovery guard may turn an unavailable
                    // finish into a cancellation. The plan no longer applies.
                    if x == &Action::FinishAttackers && !real.actions.contains(x) {
                        a.player.discard_plan();
                    }
                    a.player.record_choice(&real, &menu, j);
                    if let Some(t) = trace {
                        t.commit(
                            &menu,
                            j,
                            a.player.stats.attempts.last(),
                            a.player.confidence_pick,
                            a.player.plan_pick,
                        )?;
                    }
                }
                Ok(Transition::Played(x.clone()))
            }
        }
    }
}
