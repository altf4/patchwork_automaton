//! Per-seat, revision-checked observation stream. The recurrent input has
//! public counts and card names only. Private facts are tracked separately.
use crate::{
    Result,
    bank::{Bank, Cache},
    payment::Span,
    reader::{Event, Id, Memory, Object},
    sample::{Evidence, Slot},
};
use rustmage::{
    Action, Card, FaceDownCause, LibraryDestination, ObjectRef, Observation, Player, Step, Zone,
};
use std::collections::HashMap;

#[derive(Clone, Default)]
struct Order {
    // Top first. None at every unconstrained offset, including every card
    // beyond a known top or above a remembered mulligan bottom.
    slots: Vec<Option<Card>>,
    shuffle: u32,
    bottomed: usize,
}

impl Order {
    fn sync(&mut self, n: usize, shuffles: u32, opening: bool, top: Option<Card>) -> Result<()> {
        if self.shuffle != shuffles || opening && self.bottomed == 0 || self.slots.is_empty() {
            self.slots.clear();
            self.slots.resize(n, None);
            self.bottomed = 0;
        } else if n < self.slots.len() {
            self.slots.drain(..self.slots.len() - n);
        } else if n > self.slots.len() {
            if self.slots.iter().any(Option::is_some) {
                return Err("unresolved_library_insertion".into());
            }
            self.slots.resize(n, None);
        }
        self.shuffle = shuffles;
        if let Some(c) = top {
            let first = self.slots.first_mut().ok_or("empty_known_library")?;
            if first.is_some_and(|x| x != c) {
                return Err("conflicting_library_look".into());
            }
            *first = Some(c);
        }
        Ok(())
    }
    fn put(&mut self, look: usize, top: &[Card], bottom: &[Card]) -> Result<()> {
        if look > self.slots.len() || top.len() + bottom.len() > look {
            return Err("library_arrangement".into());
        }
        let mut slots = Vec::with_capacity(self.slots.len());
        slots.extend(top.iter().copied().map(Some));
        slots.extend_from_slice(&self.slots[look..]);
        slots.extend(bottom.iter().copied().map(Some));
        self.slots = slots;
        Ok(())
    }
}

/// Reporting only. A public name still counts after the card leaves view.
#[derive(Clone, Copy, Default, PartialEq, Eq)]
enum Seen {
    #[default]
    None,
    Lands,
    Nonland,
}
impl Seen {
    fn note(&mut self, card: Card) {
        if *self != Self::Nonland {
            *self = if rustmage::Game::search_front(card).is_land() {
                Self::Lands
            } else {
                Self::Nonland
            };
        }
    }
}

#[derive(Clone)]
pub struct Knowledge {
    pub names: Option<crate::naming::History>,
    pub viewer: Player,
    pub events: Vec<Event>,
    pub evidence: Evidence,
    pub memory: Memory,
    pub cache: Cache,
    pub broken: Option<String>,
    pub unsupported: Option<String>,
    last_revision: u64,
    next: u64,
    last_decision: &'static str,
    initial: usize,
    seen: Seen,
    bottom: Option<usize>,
    mulls: [i32; 2],
    orders: [Order; 2],
    areas: [Vec<Id>; 10],
    origins: HashMap<ObjectRef, usize>,
}

fn clamp(n: i128) -> i32 {
    n.clamp(-1000, 1000) as i32
}
fn first_new(before: &[Id], after: &[Id]) -> i32 {
    let mut i = 0;
    for &id in after {
        while i < before.len() && before[i] < id {
            i += 1;
        }
        if i >= before.len() || before[i] != id {
            return i32::from(id);
        }
        i += 1;
    }
    0
}

impl Knowledge {
    pub fn new(viewer: Player) -> Self {
        Self {
            viewer,
            names: None,
            events: Vec::new(),
            evidence: Evidence::default(),
            memory: Memory::default(),
            cache: Cache::default(),
            broken: None,
            unsupported: None,
            last_revision: 0,
            next: 0,
            last_decision: "",
            initial: 0,
            seen: Seen::None,
            bottom: None,
            mulls: [0; 2],
            orders: Default::default(),
            areas: Default::default(),
            origins: HashMap::new(),
        }
    }

    pub fn with_names(mut self, enabled: bool) -> Self {
        self.names = enabled.then(crate::naming::History::default);
        self
    }
    pub fn observe(&mut self, v: &Observation, shuffles: [u32; 2], bank: &Bank) {
        if v.viewer == self.viewer
            && let Some(names) = &mut self.names
        {
            names.observe(v);
        }
        if self.broken.is_none()
            && let Err(e) = self.record(v, shuffles, bank)
        {
            self.broken = Some(e);
        }
    }
    pub fn paid(&mut self, span: Span, start: u64) {
        if self.broken.is_some() || span.steps == 1 {
            return;
        }
        if !span.native
            || span.steps < 2
            || self.last_decision != "pay_costs"
            || start != self.last_revision
            || self.next != start + 1
        {
            self.broken = Some("invalid_payment_span".into());
            return;
        }
        self.next = start + u64::from(span.steps);
        self.last_decision = "";
    }
    pub fn own_action(&mut self, v: &Observation, action: &Action) {
        if self.broken.is_none()
            && let Err(e) = self.remember(v, action)
        {
            self.broken = Some(e);
        }
    }
    fn remember(&mut self, v: &Observation, x: &Action) -> Result<()> {
        if v.actor != Some(self.viewer)
            || v.viewer != self.viewer
            || v.revision != self.last_revision
        {
            return Err("wrong_private_action".into());
        }
        let order = &mut self.orders[self.viewer.index()];
        match x {
            Action::Bottom { card } => {
                let c = v
                    .objects
                    .iter()
                    .find(|o| o.id == *card && o.owner == self.viewer && o.zone == Zone::Hand)
                    .ok_or("missing_bottom")?
                    .card;
                let i = order
                    .slots
                    .len()
                    .checked_sub(order.bottomed)
                    .ok_or("bottom_overflow")?;
                order.slots.insert(i, Some(c));
                order.bottomed += 1;
            }
            Action::ArrangeLibrary { card, destination } => {
                let choice = v.library_choice.as_ref().ok_or("missing_arrangement")?;
                if choice.remaining.len() == 1 {
                    let last = &choice.remaining[0];
                    if last.id != *card || last.owner != self.viewer {
                        return Err("unknown_arrangement_owner".into());
                    }
                    let mut top: Vec<_> = choice.top.iter().map(|x| x.card).collect();
                    let mut bottom: Vec<_> = choice.bottom.iter().map(|x| x.card).collect();
                    let n = 1 + top.len() + bottom.len() + choice.graveyard.len();
                    match destination {
                        LibraryDestination::Top => top.push(last.card),
                        LibraryDestination::Bottom => bottom.push(last.card),
                        LibraryDestination::Graveyard => (),
                        _ => return Err("unknown_arrangement".into()),
                    }
                    order.put(n, &top, &bottom)?;
                }
            }
            Action::OrderLibraryBottom { card } => {
                let choice = v.library_selection.as_ref().ok_or("missing_order")?;
                if choice.remaining.len() == 1 {
                    let last = &choice.remaining[0];
                    if last.id != *card
                        || last.owner != self.viewer
                        || choice.remainder != "bottom_any"
                    {
                        return Err("unknown_bottom_owner".into());
                    }
                    let mut bottom: Vec<_> = choice.bottom.iter().map(|x| x.card).collect();
                    bottom.push(last.card);
                    let top: Vec<_> = choice
                        .selected
                        .iter()
                        .filter(|_| choice.destination == "top")
                        .map(|x| x.card)
                        .collect();
                    order.put(bottom.len() + choice.selected.len(), &top, &bottom)?;
                }
            }
            _ => (),
        }
        Ok(())
    }
    /// A naming prompt is not a search root. Forecast only the deck, with
    /// no world import, draw, or access to the other player's tracker.
    pub fn shortlist(
        &mut self,
        v: &mut Observation,
        main: &[Card],
        belief: &crate::sample::Belief,
    ) {
        if self.names.is_none() || v.viewer != self.viewer || !crate::naming::large(v) {
            return;
        }
        let predictions = if self.broken.is_none()
            && self.last_revision == v.revision
            && self.unsupported.is_none()
        {
            self.forecast_names(belief)
        } else {
            Self::from_prompt(v, belief)
        };
        let seen = self.names.as_ref().unwrap().against(self.viewer);
        crate::naming::filter(v, main, seen, &predictions);
    }

    fn forecast_names(&mut self, belief: &crate::sample::Belief) -> Vec<rustmage::CardName> {
        belief
            .forecast(
                &mut self.memory,
                &mut self.cache,
                &self.events,
                &self.evidence,
            )
            .map(|prediction| crate::naming::predicted(&belief.bank, &prediction.law))
            .unwrap_or_default()
    }

    /// A simulated opponent starts without its live counterpart's private
    /// history. Run the reader on its own current observation. The full
    /// prefix and cached belief of the searching seat must never be used.
    pub fn from_prompt(v: &Observation, belief: &crate::sample::Belief) -> Vec<rustmage::CardName> {
        let mut seat = Self::new(v.viewer);
        if seat.read_view(v, [0; 2], &belief.bank).is_err() || seat.unsupported.is_some() {
            return Vec::new();
        }
        seat.forecast_names(belief)
    }

    pub fn ready(&self, v: &Observation) -> Result<()> {
        self.ready_for(v, false)
    }

    pub(crate) fn ready_for(&self, v: &Observation, opposing_pass: bool) -> Result<()> {
        let actor = if opposing_pass {
            self.viewer.other()
        } else {
            self.viewer
        };
        if let Some(e) = self.broken.as_ref().or(self.unsupported.as_ref()) {
            return Err(e.clone());
        }
        if self.events.is_empty()
            || v.viewer != self.viewer
            || v.actor != Some(actor)
            || opposing_pass && v.decision != "priority"
            || v.revision != self.last_revision
            || v.revision + 1 != self.next
            || !matches!(v.decision, "priority" | "attackers" | "blockers")
            || !v.waiting_triggers.is_empty()
            || v.attempt.is_some()
            || !v.face_down_spells.is_empty()
        {
            return Err("unsupported_root".into());
        }
        Ok(())
    }
    pub fn seen_names(&self) -> &'static str {
        match self.seen {
            Seen::None => "none",
            Seen::Lands => "lands_only",
            Seen::Nonland => "nonland",
        }
    }

    pub fn own_slots(&self) -> &[Option<Card>] {
        &self.orders[self.viewer.index()].slots
    }

    fn record(&mut self, v: &Observation, shuffles: [u32; 2], bank: &Bank) -> Result<()> {
        if self.viewer != v.viewer || v.schema != 227 || v.revision != self.next {
            return Err("history_gap".into());
        }
        self.last_revision = v.revision;
        self.last_decision = v.decision;
        self.next += 1;
        self.read_view(v, shuffles, bank)?;
        if v.step != Step::Pregame && self.evidence.size() != self.initial {
            self.unsupported = Some("unaccounted_physical_card".into());
        }
        Ok(())
    }

    fn read_view(&mut self, v: &Observation, shuffles: [u32; 2], bank: &Bank) -> Result<()> {
        self.unsupported = None;
        if v.player_control.is_some() {
            return Err("player_control".into());
        }
        let foe = v.viewer.other();
        let opening = v.step == Step::Pregame;
        if let Some(i) = self.bottom.take() {
            self.mulls[i] = self.mulls[i].max(7 - v.players[i].hand_count as i32);
        }
        if opening && v.decision == "bottom" {
            self.bottom = v.actor.map(Player::index);
        }
        for (i, p) in v.players.iter().enumerate() {
            if p.library_count > 1000 || p.hand_count > 1000 {
                return Err("zone_limit".into());
            }
            self.orders[i].sync(
                p.library_count,
                shuffles[i],
                opening,
                v.known_library_top[i].map(|x| x.card),
            )?;
        }
        if let Some(top) = v.known_library_top[foe.index()] {
            self.seen.note(top.card);
        }
        let a = &v.players[foe.index()];
        let b = &v.players[v.viewer.index()];
        if v.revision == 0 {
            if !opening {
                return Err("missing_opening".into());
            }
            self.initial = a.hand_count + a.library_count;
        }
        if opening {
            return Ok(());
        }
        let mut now = [0; 37];
        now[..9].copy_from_slice(&[
            v.turn as i32,
            v.step as i32 - 1,
            i32::from(v.active == foe),
            clamp(a.life),
            clamp(b.life),
            a.hand_count as i32,
            b.hand_count as i32,
            a.library_count as i32,
            b.library_count as i32,
        ]);
        now[25] = self.mulls[foe.index()];
        now[26] = self.mulls[v.viewer.index()];
        let mut current = Evidence {
            hand: a.hand_count,
            library: a.library_count,
            ..Default::default()
        };
        let mut areas: [Vec<Id>; 10] = Default::default();
        let mut refs = 0;
        for obj in &v.objects {
            let controller = usize::from(obj.controller != foe);
            let owner = usize::from(obj.owner != foe);
            if obj.zone == Zone::Hand {
                let known = v.known_hand.contains(&obj.reference);
                refs += usize::from(known);
                if owner == 0 {
                    if !known {
                        return Err("unverified_opposing_hand".into());
                    }
                    self.seen.note(obj.card);
                    current.known_hand.push(bank.physical(obj.card));
                }
                continue;
            }
            let offset = match obj.zone {
                Zone::Battlefield => 0,
                Zone::Graveyard => 2,
                Zone::Exile => 4,
                Zone::Stack => 6,
                // Emblems affect play but provide no evidence about a physical deck.
                Zone::Command if obj.emblem.is_some() => continue,
                _ => return Err("unrepresented_zone".into()),
            };
            let seat = if offset == 0 || offset == 6 {
                controller
            } else {
                owner
            };
            let face = v
                .face_down_permanents
                .iter()
                .chain(&v.face_down_spells)
                .find(|f| f.object == obj.reference);
            let token = obj.token.is_some();
            let id = if face.is_some() {
                2
            } else if token {
                3
            } else {
                bank.id(obj.card)
            };
            if offset == 6 && !token {
                if id < 4 {
                    self.unsupported = Some("unknown_stack_card".into());
                } else {
                    current
                        .board
                        .push([i32::from(id), 11 + owner as i32, 0, 0, 0]);
                }
            }
            if owner == 0 && !token {
                if let Some(f) = face {
                    if let Some(c) = f.underlying {
                        self.seen.note(c);
                    }
                    if f.cause == FaceDownCause::OtherEffect {
                        self.unsupported = Some("unknown_face_rule".into());
                    }
                    let origin = *self.origins.entry(f.object).or_insert(self.events.len());
                    if offset != 6 {
                        current.slots.push(Slot {
                            key: f.object,
                            kind: if offset == 0 { 2 } else { 3 },
                            origin,
                            known: f.underlying.map(|c| bank.physical(c)),
                            disguise: f.cause == FaceDownCause::Disguise,
                        });
                    }
                } else {
                    self.seen.note(obj.card);
                    let physical = bank.physical(obj.card);
                    if physical < 4 {
                        self.unsupported = Some("unknown_physical_name".into());
                    }
                    current.shown.push(physical);
                }
            }
            let mut row: Object = [i32::from(id), (1 + offset + seat) as i32, 0, 0, 0];
            if offset == 0 {
                row[2] = i32::from(obj.tapped);
                if face.is_none() && obj.kinds & 2 != 0 {
                    now[9 + seat] += 1;
                    now[11 + seat] += 1 - row[2];
                }
                if face.is_some() || obj.kinds & 1 != 0 {
                    row[3] = clamp(obj.power);
                    row[4] = clamp(obj.toughness);
                    now[13 + seat] += 1;
                    now[15 + seat] += row[3];
                    if obj.attacking {
                        now[21 + seat] += 1;
                        areas[8 + seat].push(id);
                    }
                    if v.blocking.contains(&obj.id) || v.blocks.iter().any(|p| p.0 == obj.id) {
                        now[23 + seat] += 1;
                    }
                }
                if owner != controller {
                    row[1] += 6;
                }
            } else if offset != 6 {
                now[15 + offset + seat] += 1;
            }
            let group = match offset {
                0 => 0,
                2 => 4,
                4 => 6,
                _ => 2,
            };
            areas[group + seat].push(id);
            if offset != 6 {
                if token {
                    row[1] = (9 + seat) as i32;
                }
                current.board.push(row);
            }
        }
        if refs != v.known_hand.len() {
            self.unsupported = Some("missing_known_hand".into());
        }
        for (i, card) in self.orders[foe.index()].slots.iter().enumerate() {
            if let Some(c) = card {
                current.known_library.push((i, bank.physical(*c)));
            }
        }
        for a in &mut areas {
            a.sort_unstable();
        }
        current.board.sort_unstable();
        current.known_hand.sort_unstable();
        if self.events.last().is_none_or(|e| e[..27] != now[..27])
            || self.evidence.board != current.board
            || self.areas != areas
        {
            for (j, area) in areas.iter().enumerate() {
                now[27 + j] = first_new(&self.areas[j], area);
            }
            self.events.push(now);
            self.areas = areas;
        }
        for x in &mut current.slots {
            x.origin = x.origin.min(self.events.len() - 1);
        }
        self.evidence = current;
        Ok(())
    }
}
