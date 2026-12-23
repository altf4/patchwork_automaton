//! The only bridge between a forecast and the simulator. No real Game,
//! opposing deck, policy RNG, snapshot, or deal seed is accepted here.
use crate::{
    Result,
    knowledge::Knowledge,
    rng::{Rng, stream},
    sample::{Belief, Prediction, SlotKey},
};
use rustmage::{Action, Card, Game, Observation, Player, Zone};
use rustmage_core::engine::{Completion, SearchPosition, SeatCompletion};
use std::sync::Arc;

/// A normal search starts immediately. A choice during an announcement
/// starts at its last stable position with only the viewer's command prefix or a public priority pass.
#[derive(Clone)]
pub(crate) struct Root {
    position: Arc<SearchPosition>,
    pub base: Option<Arc<Observation>>,
    pub commands: Vec<Action>,
}

impl From<SearchPosition> for Root {
    fn from(position: SearchPosition) -> Self {
        Self {
            position: Arc::new(position),
            base: None,
            commands: vec![],
        }
    }
}

pub(crate) fn direct(v: &Observation) -> bool {
    matches!(v.decision, "priority" | "attackers" | "blockers")
        && v.attempt.is_none()
        && v.announcing.is_none()
}

pub(crate) fn searchable(v: &Observation) -> bool {
    direct(v)
        || matches!(
            v.decision,
            "targets"
                | "target_amount"
                | "retarget"
                | "target_library"
                | "target_counter_removal"
                | "target_existing_counter_kind_to_put"
                | "spell_mode"
                | "x"
                | "resolution_x"
                | "plot_x"
                | "cast_costs"
                | "spell_cost"
                | "activation_cost"
                | "pay_costs"
                | "mana_choice"
                | "mana_lot_spend"
                | "mana_rollback"
                | "resolution_mana"
                | "attack_payment"
                | "block_payment"
                | "face_up_payment"
                | "plot_payment"
                | "foretell_payment"
                | "room_unlock_payment"
                | "convoke"
                | "improvise"
                | "delve"
                | "waterbend"
                | "creature_tap_payment"
        )
}

struct Own {
    main: Vec<Card>,
    hand: Vec<Card>,
    unknown: Vec<Card>,
    // The top-first library is followed by the concealed exile slots.
    fixed: Vec<Option<Card>>,
    markers: Vec<u64>,
}

impl Own {
    fn from_view(v: &Observation, main: &[Card], track: &Knowledge) -> Result<Self> {
        let mut remaining = main.to_vec();
        let mut hand = vec![];
        let mut remove = |card: Card| -> Result<()> {
            let j = remaining
                .iter()
                .position(|c| *c == card)
                .ok_or("own_inventory")?;
            remaining.swap_remove(j);
            Ok(())
        };
        for o in &v.objects {
            if o.owner != v.viewer
                || o.token.is_some()
                || (o.zone == Zone::Command && o.emblem.is_some())
            {
                continue;
            }
            let front = if let Some(f) = v
                .face_down_permanents
                .iter()
                .find(|f| f.object == o.reference)
            {
                f.underlying.ok_or("unknown_own_face")?
            } else {
                Game::search_front(o.card)
            };
            if o.zone == Zone::Hand {
                hand.push(front);
            }
            remove(front)?;
        }
        let slots = track.own_slots();
        let mut fixed = slots.to_vec();
        let mut markers = Vec::new();
        for (marker, known) in track.own_exiles() {
            markers.push(marker);
            fixed.push(known);
        }
        for &c in fixed.iter().flatten() {
            remove(c)?;
        }
        if !markers.is_empty() {
            // Registration order must not identify a concealed exile, even
            // with a fixed sampling seed and otherwise identical observations.
            remaining.sort_unstable();
        }
        let seat = &v.players[v.viewer.index()];
        if remaining.len() != fixed.iter().filter(|s| s.is_none()).count()
            || seat.hand_count != hand.len()
            || seat.library_count != slots.len()
        {
            return Err("own_zone_counts".into());
        }
        Ok(Self {
            main: main.to_vec(),
            hand,
            unknown: remaining,
            fixed,
            markers,
        })
    }
}
fn fill<T: Copy>(mut rest: Vec<T>, fixed: &[Option<T>], rng: &mut Rng) -> Result<Vec<T>> {
    rng.shuffle(&mut rest);
    let mut cards = Vec::with_capacity(fixed.len());
    for &f in fixed {
        cards.push(f.or_else(|| rest.pop()).ok_or("library_short")?);
    }
    if !rest.is_empty() {
        return Err("library_long".into());
    }
    Ok(cards)
}

pub struct Worlds<'a> {
    belief: &'a Belief,
    track: &'a Knowledge,
    view: Observation,
    root: Root,
    pub prediction: Prediction,
    names: std::sync::OnceLock<Vec<rustmage::CardName>>,
    own: Own,
}
impl<'a> Worlds<'a> {
    pub fn new(
        belief: &'a Belief,
        track: &'a mut Knowledge,
        v: &'a Observation,
        main: &[Card],
        root: impl Into<Root>,
    ) -> Result<Self> {
        let root = root.into();
        let base = root.base.as_deref().unwrap_or(v);
        let opposing_pass =
            base.actor != Some(v.viewer) && root.commands.first() == Some(&Action::Pass);
        track.ready_for(base, opposing_pass)?;
        if track.exiles() != root.position.exiles() {
            return Err("stale exile knowledge".into());
        }
        let own = Own::from_view(base, main, track)?;
        let prediction = belief.forecast(
            &mut track.memory,
            &mut track.cache,
            &track.events,
            &track.evidence,
        )?;
        let mut view = v.clone();
        if root.base.is_none() {
            view.revision = 0;
        }
        Ok(Self {
            belief,
            track,
            view,
            root,
            prediction,
            names: Default::default(),
            own,
        })
    }
    pub fn line_names(&self, sampled: usize) -> Option<LineNames<'_>> {
        self.track.names.as_ref().map(|history| LineNames {
            worlds: self,
            sampled,
            history: history.clone(),
        })
    }

    pub fn view(&self) -> &Observation {
        &self.view
    }
    pub fn build(&self, seed: u64, uniform: bool) -> Result<Game> {
        self.build_with_deck(seed, uniform).map(|(game, _)| game)
    }
    pub(crate) fn build_with_deck(&self, seed: u64, uniform: bool) -> Result<(Game, usize)> {
        let v = &self.track.evidence;
        let guess = self.belief.draw(
            &self.prediction,
            v,
            &self.track.memory,
            &mut Rng::seeded(stream(seed, 1).into()),
            uniform,
        )?;
        let bank = &self.belief.bank;
        let main = bank.decks[guess.deck]
            .items
            .iter()
            .flat_map(|&(id, n)| std::iter::repeat_n(id, n as usize))
            .map(|id| bank.card(id))
            .collect::<Result<_>>()?;
        let mut known = vec![None; v.library];
        for &(i, id) in &v.known_library {
            if known
                .get_mut(i)
                .ok_or("unknown_offset")?
                .replace(id)
                .is_some()
            {
                return Err("duplicate_offset".into());
            }
        }
        let opponent = SeatCompletion {
            main,
            hand: guess
                .hand
                .into_iter()
                .map(|id| bank.card(id))
                .collect::<Result<_>>()?,
            library: fill(guess.rest, &known, &mut Rng::seeded(stream(seed, 2).into()))?
                .into_iter()
                .map(|id| bank.card(id))
                .collect::<Result<_>>()?,
        };
        // Draw library and concealed exiles from one residual multiset.
        let mut library = fill(
            self.own.unknown.clone(),
            &self.own.fixed,
            &mut Rng::seeded(stream(seed, 3).into()),
        )?;
        let mut exiled: Vec<_> = self
            .own
            .markers
            .iter()
            .copied()
            .zip(library.drain(self.track.own_slots().len()..))
            .collect();
        let own = SeatCompletion {
            main: self.own.main.clone(),
            hand: self.own.hand.clone(),
            library,
        };
        let seats = if self.track.viewer == Player::P0 {
            [own, opponent]
        } else {
            [opponent, own]
        };
        let mut concealed = Vec::new();
        for (key, id) in guess.faces {
            match key {
                SlotKey::Permanent(reference) => {
                    if v.slots.iter().any(|s| s.key == key && s.known.is_none()) {
                        concealed.push((reference, bank.card(id)?));
                    }
                }
                SlotKey::Exile(marker) => {
                    // A remembered card can still lack a visible object.
                    if self
                        .track
                        .exiles()
                        .iter()
                        .any(|s| s.marker == marker && s.visible.is_none())
                    {
                        exiled.push((marker, bank.card(id)?));
                    }
                }
            }
        }
        let draw = Completion {
            seats,
            concealed,
            exiled,
            seed: stream(seed, 4),
        };
        let game = if self.root.base.is_some() {
            Game::resume_hypothesis(&self.root.position, draw, &self.root.commands, &self.view)?
        } else {
            Game::from_hypothesis(&self.root.position, draw)?
        };
        Ok((game, guess.deck))
    }
}

/// Each branch starts with the root's observations and learns independently.
/// The sampled registration belongs only to the simulated opponent.
#[derive(Clone)]
pub struct LineNames<'a> {
    worlds: &'a Worlds<'a>,
    sampled: usize,
    history: crate::naming::History,
}

impl LineNames<'_> {
    pub fn observe(&mut self, v: &mut Observation, game: &Game) {
        self.history.observe(v);
        if !crate::naming::large(v) {
            return;
        }
        let w = self.worlds;
        let seen = self.history.against(v.viewer);
        if v.viewer == w.track.viewer {
            let predicted = w
                .names
                .get_or_init(|| crate::naming::predicted(&w.belief.bank, &w.prediction.law));
            crate::naming::filter(v, &w.own.main, seen, predicted);
        } else {
            let bank = &w.belief.bank;
            let main: Vec<_> = bank.decks[self.sampled]
                .items
                .iter()
                .filter_map(|&(id, _)| bank.card(id).ok())
                .collect();
            let predicted = Knowledge::from_prompt(v, w.belief, game.search_exiles(v.viewer));
            crate::naming::filter(v, &main, seen, &predicted);
        }
    }
}
