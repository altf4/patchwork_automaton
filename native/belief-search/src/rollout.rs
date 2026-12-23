//! Simulate within one completed world. Cutoffs are meaningful decisions
//! across both players. Only stable priority boundaries can be valued.
use crate::{
    Result,
    actor::Scratch,
    assets::Core,
    leaf,
    play::{Event, LIMIT, Menu, Pilot},
    value::ValueNet,
};
use rustmage::{Action, Game, Observation, Outcome, Player, Step};
use serde::{Deserialize, Serialize};
use std::{path::Path, time::Instant};

pub fn result(o: Outcome, seat: Player) -> f64 {
    match o {
        Outcome::Winner(p) => {
            if p == seat {
                1.
            } else {
                0.
            }
        }
        Outcome::Draw => 0.5,
    }
}

pub struct Models {
    pub board: ValueNet,
    pub visible: ValueNet,
    pub sampled: ValueNet,
}
impl Models {
    pub fn load(path: &Path) -> Result<Self> {
        use crate::value::Kind;
        let m = Self {
            board: ValueNet::load(&path.join("board.json"))?,
            visible: ValueNet::load(&path.join("visible.json"))?,
            sampled: ValueNet::load(&path.join("sampled.json"))?,
        };
        if m.board.kind != Kind::Board
            || m.visible.kind != Kind::Visible
            || m.sampled.kind != Kind::Sampled
        {
            return Err("wrong value models".into());
        }
        Ok(m)
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum Horizon {
    Fixed,
    Response,
    Terminal,
    // Historical controls for the original decision ranking protocol.
    Raw,
    FirstReply,
}
#[derive(Clone, Copy)]
pub struct Budget<'a> {
    pub depth: u32,
    pub horizon: Horizon,
    pub steps: u32,
    pub deadline: Option<Instant>,
    pub cancelled: Option<&'a std::sync::atomic::AtomicBool>,
}
impl Budget<'_> {
    pub fn terminal() -> Self {
        Self {
            depth: 0,
            horizon: Horizon::Terminal,
            steps: 0,
            deadline: None,
            cancelled: None,
        }
    }
    fn remaining(&self, used: u32) -> u32 {
        if self.steps == 0 {
            LIMIT
        } else {
            self.steps.saturating_sub(used)
        }
    }
    pub fn check(&self) -> Result<()> {
        if self
            .cancelled
            .is_some_and(|f| f.load(std::sync::atomic::Ordering::Relaxed))
        {
            return Err("search_cancelled".into());
        }
        if self.deadline.is_some_and(|t| Instant::now() >= t) {
            return Err("search_timeout".into());
        }
        Ok(())
    }
}

/// A continuation controller sees only the searcher's simulated view and
/// actions. At the other seat its only possible intervention is observation.
pub trait Decisions {
    fn observe(&mut self, _view: &Observation) -> Result<()> {
        Ok(())
    }
    fn act(&mut self, _view: &Observation, m: &Menu) -> Result<usize> {
        Ok(m.base)
    }
    fn active(&self) -> bool {
        true
    }
}
pub struct Flat;
impl Decisions for Flat {
    fn active(&self) -> bool {
        false
    }
}

#[derive(Clone)]
pub struct Line<'a> {
    pub names: Option<crate::world::LineNames<'a>>,
    #[cfg(feature = "attack-audit")]
    pub(crate) audit: Option<Box<crate::attack_audit::Watch>>,
    #[cfg(feature = "attack-audit")]
    pub(crate) until: Option<(u32, Step)>,
    pub game: Game,
    pub pilot: Pilot,
    pub hero: Player,
    root_turn: u32,
    root_active: Player,
    root_step: Step,
    pub decisions: u32,
    pub strategic: u32,
    pub reply: String,
    root_stack: Vec<u64>,
    last_answered: Option<u64>,
    opposing_main: bool,
}

impl Line<'_> {
    pub fn start(
        base: &Game,
        view: &Observation,
        controller: &Pilot,
        action: &Action,
        rollout_seed: u64,
    ) -> Result<Self> {
        let mut game = base.clone();
        let mut pilot = controller.clone();
        pilot.reseed(rollout_seed);
        pilot.start_line(&mut game, view, action)?;
        Ok(Self {
            #[cfg(feature = "attack-audit")]
            audit: None,
            #[cfg(feature = "attack-audit")]
            until: None,
            game,
            pilot,
            names: None,
            hero: view.viewer,
            root_turn: view.turn,
            root_active: view.active,
            root_step: view.step,
            decisions: 0,
            strategic: 0,
            reply: String::new(),
            root_stack: view.stack.iter().map(|p| p.id).collect(),
            last_answered: None,
            opposing_main: false,
        })
    }
    fn enough(&self, v: &Observation, b: &Budget) -> bool {
        if self.pilot.attacking_all() {
            return false;
        }
        #[cfg(feature = "attack-audit")]
        if let Some((turn, step)) = self.until {
            return (v.turn, v.step as u8) >= (turn, step as u8)
                && leaf::boundary(v)
                && v.stack.is_empty()
                && v.actor == Some(v.active);
        }
        let count = if matches!(b.horizon, Horizon::Raw | Horizon::FirstReply) {
            self.decisions
        } else {
            self.strategic
        };
        if b.horizon == Horizon::Terminal || count < b.depth || !leaf::boundary(v) {
            return false;
        }
        if b.horizon == Horizon::FirstReply {
            return self.opposing_main && v.actor == Some(self.hero);
        }
        if b.horizon == Horizon::Response {
            return self.opposing_main
                && v.actor == Some(self.hero)
                && (v.active == self.hero || v.step as u8 > Step::Main1 as u8)
                && v.stack.is_empty();
        }
        // If a cast is still waiting for its first answer, do not cut it
        // off before the opposing player has actually had a chance to act.
        v.stack
            .last()
            .is_none_or(|s| s.controller != self.hero || Some(s.id) == self.last_answered)
    }

    /// Only visible, committed answers enter a trace. In particular the
    /// other seat's attempt, private look and hand menu never supply names.
    fn response(&mut self, v: &Observation) {
        if self.reply.starts_with("Spell ") {
            return;
        }
        for s in v.stack.iter().rev() {
            if s.controller == self.hero || self.root_stack.contains(&s.id) {
                continue;
            }
            if let Some((id, name)) = s.source_identity() {
                let card = if v.face_down_spells.iter().any(|f| f.object == id) {
                    "face down"
                } else {
                    name.name()
                };
                if s.kind == rustmage::StackKind::Spell {
                    self.reply = format!("Spell {card}");
                    return;
                }
                if self.reply.is_empty() {
                    self.reply = format!("Ability {card}");
                }
            }
        }
        if self.reply.is_empty() && v.active == self.hero && !v.blocks.is_empty() {
            self.reply = "Block".into();
        }
    }

    fn dispatch(&mut self, control: &mut impl Decisions, v: &Observation, m: &Menu) -> Result<()> {
        let mut j = m.base;
        if m.meaningful() {
            self.decisions += 1;
            self.strategic += u32::from(crate::candidates::meaningful(m));
            if v.viewer == self.hero && control.active() {
                j = control.act(v, m)?;
            }
        }
        #[cfg(feature = "attack-audit")]
        if let Some(watch) = &mut self.audit {
            j = watch.reply(v, m, j);
        }
        self.pilot.submit_recorded(&mut self.game, v, m, j, None)
    }

    fn next_request(
        &mut self,
        core: &Core,
        scratch: &mut Scratch,
        b: Budget,
        control: &mut impl Decisions,
        trace: bool,
    ) -> Result<Stop> {
        loop {
            b.check()?;
            if self.game.outcome().is_some() {
                return Ok(Stop::Reached(None));
            }
            let actor = self.game.actor().ok_or("missing_actor")?;
            let mut v = self.game.observe(actor);
            #[cfg(feature = "attack-audit")]
            if let Some(watch) = &mut self.audit {
                watch.observe(&v);
            }
            if trace && actor == self.hero {
                self.response(&v);
            }
            if self.enough(&v, &b) {
                if trace && actor != self.hero {
                    self.response(&self.game.observe(self.hero));
                }
                return Ok(Stop::Reached(Some(v)));
            }
            let remaining = b.remaining(self.pilot.stats.steps);
            if remaining == 0 {
                return Err("rollout_step_limit".into());
            }
            if control.active() {
                if actor == self.hero {
                    control.observe(&v)?;
                } else {
                    control.observe(&self.game.observe(self.hero))?;
                }
            }
            if actor != self.hero && v.decision == "priority" {
                self.last_answered = v.stack.last().map(|s| s.id);
                if v.active == actor
                    && v.step == Step::Main1
                    && (v.turn > self.root_turn
                        || self.root_active == actor && (self.root_step as u8) <= Step::Main1 as u8)
                {
                    self.opposing_main = true;
                }
            }
            if let Some(names) = &mut self.names {
                names.observe(&mut v, &self.game);
            }
            match self
                .pilot
                .prepare(&mut self.game, &v, &core.policy, scratch, false, remaining)?
            {
                Event::Paid(_) => {
                    #[cfg(feature = "attack-audit")]
                    if let Some(watch) = &mut self.audit {
                        watch.paid(&v, &self.pilot);
                    }
                    continue;
                }
                Event::Choice(m) if m.needs_scores() => return Ok(Stop::Request(v, m)),
                Event::Choice(m) => self.dispatch(control, &v, &m)?,
            }
        }
    }
    pub fn advance(
        &mut self,
        core: &Core,
        scratch: &mut Scratch,
        b: Budget,
        control: &mut impl Decisions,
        trace: bool,
    ) -> Result<Option<Observation>> {
        loop {
            match self.next_request(core, scratch, b, control, trace)? {
                Stop::Reached(v) => return Ok(v),
                Stop::Request(v, mut m) => {
                    let y = core.policy.logits(&v, &m, scratch)?;
                    self.pilot.select(&mut m, &y, false)?;
                    self.dispatch(control, &v, &m)?;
                }
            }
        }
    }
    pub fn terminal(&self) -> Result<f64> {
        self.game
            .outcome()
            .map(|o| result(o, self.hero))
            .ok_or_else(|| "nonterminal_line".into())
    }
    pub fn evaluate(&self, core: &Core, view: Option<&Observation>, net: &ValueNet) -> Result<f64> {
        if let Some(v) = view {
            net.score(&core.projection.pair(&self.game, v), self.hero)
        } else {
            self.terminal()
        }
    }
}

enum Stop {
    Reached(Option<Observation>),
    Request(Observation, Menu),
}

/// Advance unrelated lines to the next actual model call, score all
/// pending requests, then submit each draw into its original branch.
/// A compulsory sequence, including the autotapper, never yields midway.
pub fn batch<C: Decisions>(
    lines: &mut [Line],
    controllers: &mut [C],
    core: &Core,
    scratch: &mut Scratch,
    queue: &mut crate::policy::Batch,
    b: Budget,
    trace: bool,
) -> Result<Vec<Option<Observation>>> {
    if controllers.len() != lines.len() {
        return Err("batch_controllers".into());
    }
    let mut done = vec![false; lines.len()];
    let mut leaves = vec![None; lines.len()];
    let mut requests = Vec::with_capacity(lines.len());
    loop {
        for (i, line) in lines.iter_mut().enumerate() {
            if done[i] {
                continue;
            }
            match line.next_request(core, scratch, b, &mut controllers[i], trace)? {
                Stop::Reached(v) => {
                    leaves[i] = v;
                    done[i] = true;
                }
                Stop::Request(v, m) => requests.push((i, v, m)),
            }
        }
        if requests.is_empty() {
            return Ok(leaves);
        }
        b.check()?;
        let inputs: Vec<_> = requests.iter().map(|(_, v, m)| (v, m)).collect();
        let scores = queue.evaluate(&core.policy, scratch, &inputs)?;
        if scores.len() != requests.len() {
            return Err("batch_scores".into());
        }
        b.check()?;
        for ((i, v, mut m), y) in requests.drain(..).zip(scores) {
            lines[i].pilot.select(&mut m, &y, false)?;
            lines[i].dispatch(&mut controllers[i], &v, &m)?;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn only_an_explicit_finite_budget_stops_a_long_rollout() {
        let mut b = Budget::terminal();
        b.steps = crate::SearchConfig::default().steps;
        assert_eq!(b.remaining(401), LIMIT);
        assert_eq!(b.remaining(6001), LIMIT);
        b.steps = 400;
        assert_eq!(b.remaining(399), 1);
        assert_eq!(b.remaining(400), 0);
    }
}
