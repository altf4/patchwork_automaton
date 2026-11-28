//! Optional game-one experiment. Physical slots filter starting-deck provenance.
//! Distinctness in a hidden zone is established only by a simultaneous disclosure.
use super::*;
use std::collections::BTreeMap;
use std::sync::Arc;

type Counts = BTreeMap<&'static str, usize>;

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub enum DecklistMode {
    Control,
    A,
    B,
    C,
}

#[derive(Clone, Debug, Serialize)]
pub struct DeckSide {
    status: &'static str,
    cards: Vec<(&'static str, usize)>,
}

#[derive(Clone, Debug, Serialize)]
pub struct DecklistView {
    version: u8,
    mode: DecklistMode,
    own: DeckSide,
    opponent: DeckSide,
}

fn side(status: &'static str, counts: Option<&Counts>) -> DeckSide {
    DeckSide {
        status,
        cards: counts
            .into_iter()
            .flatten()
            .map(|(&k, &v)| (k, v))
            .collect(),
    }
}

#[derive(Clone, Default, Debug, PartialEq, Eq)]
struct Knowledge {
    confirmed: Counts,
    // At least these copies still occupy the opponent's hand/library. A
    // shuffle preserves the bucket but discards any physical correspondence.
    hidden: [Counts; 2],
    public: BTreeMap<CardId, &'static str>,
}

fn bucket(zone: Zone) -> Option<usize> {
    match zone {
        Zone::Hand => Some(0),
        Zone::Library => Some(1),
        _ => None,
    }
}

impl Knowledge {
    fn confirm(&mut self) {
        let mut totals = self.hidden[0].clone();
        for (name, count) in &self.hidden[1] {
            *totals.entry(name).or_default() += count;
        }
        for name in self.public.values() {
            *totals.entry(name).or_default() += 1;
        }
        for (name, count) in totals {
            let floor = self.confirmed.entry(name).or_default();
            *floor = (*floor).max(count);
        }
    }

    fn departure(&mut self, id: CardId, from: Zone, to: Zone, disclosed: Option<&'static str>) {
        let face_up = self.public.remove(&id).or(disclosed);
        if let Some(i) = bucket(from) {
            self.hidden[i].retain(|name, count| {
                if face_up.is_none_or(|shown| shown == *name) {
                    *count = count.saturating_sub(1);
                }
                *count > 0
            });
        }
        if let (Some(name), Some(i)) = (face_up, bucket(to)) {
            *self.hidden[i].entry(name).or_default() += 1;
        }
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub(super) struct Decklists {
    modes: [DecklistMode; 2],
    // Eligibility and normalization only. These IDs never go on the wire and
    // cannot distinguish a resighting after entry into a hidden zone.
    registered: Arc<BTreeMap<CardId, &'static str>>,
    starting: Arc<[Counts; 2]>,
    knowledge: [Knowledge; 2],
}

fn front(card: Card) -> &'static str {
    card.face_parent()
        .or_else(|| card.split_parent())
        .or_else(|| card.room_parent())
        .or_else(|| card.inset_parent())
        .unwrap_or(card)
        .identity()
}

impl Decklists {
    pub(super) fn new(game: &Game, modes: [DecklistMode; 2]) -> Self {
        let mut registered = BTreeMap::new();
        let mut starting = [Counts::new(), Counts::new()];
        for (id, object) in game.state.objects.iter().enumerate() {
            if matches!(object.zone, Zone::Library | Zone::Hand) && object.is_card() {
                let name = front(object.card);
                *starting[object.owner.index()].entry(name).or_default() += 1;
                registered.insert(id as CardId, name);
            }
        }
        Self {
            modes,
            registered: Arc::new(registered),
            starting: Arc::new(starting),
            knowledge: Default::default(),
        }
    }

    pub(super) fn rekey(&mut self, old: CardId, new: CardId) {
        let registration = Arc::make_mut(&mut self.registered);
        if let Some(name) = registration.remove(&old) {
            registration.insert(new, name);
        }
        for knowledge in &mut self.knowledge {
            knowledge.public.remove(&old);
        }
    }

    pub(super) fn view(&self, viewer: Player) -> DecklistView {
        let mode = self.modes[viewer.index()];
        DecklistView {
            version: 1,
            mode,
            own: match mode {
                DecklistMode::Control => side("hidden", None),
                _ => side("complete", Some(&self.starting[viewer.index()])),
            },
            opponent: match mode {
                DecklistMode::B => side("complete", Some(&self.starting[viewer.other().index()])),
                DecklistMode::C => side("partial", Some(&self.knowledge[viewer.index()].confirmed)),
                _ => side("hidden", None),
            },
        }
    }

    fn observe(&mut self, view: &Observation) {
        let viewer = view.viewer;
        let mut seen = BTreeMap::new();
        let mut reveal = |id: CardId, zone: Zone, name: &'static str| {
            if self.registered.get(&id) == Some(&name) {
                seen.insert(id, (zone, name));
            }
        };
        let mut objects = |rows: &[ObjectView]| {
            for row in rows.iter().filter(|row| row.owner != viewer) {
                let card = row
                    .temporary_copy
                    .as_ref()
                    .map(|c| c.physical_card)
                    .or_else(|| row.face.as_ref().map(|c| c.physical_card))
                    .unwrap_or(row.card);
                reveal(row.id, row.zone, front(card));
            }
        };
        objects(&view.objects);
        if let Some(x) = &view.hand_choice {
            objects(x.inspected_cards.as_deref().unwrap_or(&[]));
        }
        if let Some(x) = &view.effect_choice {
            objects(x.inspected_cards.as_deref().unwrap_or(&[]));
        }
        if let Some(x) = &view.entry_value {
            objects(x.opponent_hand.as_deref().unwrap_or(&[]));
        }
        if let Some(x) = &view.entry_transform {
            objects(std::slice::from_ref(&x.object));
        }
        if let Some(x) = &view.library_cast_look {
            objects(&x.cards);
        }
        if let Some(x) = &view.legendary_split_search {
            objects(&x.library);
        }
        if let Some(x) = &view.zone_search {
            objects(x.cards.as_deref().unwrap_or(&[]));
        }
        if let Some(x) = &view.hand_library_search {
            objects(x.cards.as_deref().unwrap_or(&[]));
        }
        if let Some(x) = &view.search_choice {
            objects(&x.cards);
        }
        if let Some(x) = &view.search_destination_choice {
            objects(&x.cards);
        }
        if let Some(x) = &view.search_distribution {
            objects(&x.candidates);
        }
        if let Some(x) = &view.library_choice {
            for rows in [&x.remaining, &x.top, &x.bottom, &x.graveyard] {
                objects(rows);
            }
        }
        if let Some(x) = &view.library_selection {
            for rows in [&x.remaining, &x.selected, &x.bottom] {
                objects(rows);
            }
        }
        if let Some(x) = &view.library_piles {
            objects(&x.remaining);
            objects(&x.face_up);
            objects(x.face_down.as_deref().unwrap_or(&[]));
            if let Some(piles) = &x.revealed_piles {
                for pile in piles {
                    objects(pile);
                }
            }
        }
        if let Some(x) = view.known_library_top[viewer.other().index()] {
            reveal(x.object.card, Zone::Library, front(x.card));
        }
        for (reference, card) in view
            .manifest_choice
            .iter()
            .filter(|x| x.player != viewer)
            .flat_map(|x| &x.candidates)
        {
            reveal(reference.card, Zone::Library, front(*card));
        }
        for x in view
            .face_down_spells
            .iter()
            .chain(&view.face_down_permanents)
        {
            if let Some(card) = x.underlying
                && let Some(row) = view
                    .objects
                    .iter()
                    .find(|row| row.id == x.object.card && row.owner != viewer)
            {
                reveal(row.id, row.zone, front(card));
            }
        }
        let knowledge = &mut self.knowledge[viewer.index()];
        let mut hidden = [Counts::new(), Counts::new()];
        knowledge.public.clear();
        for (id, (zone, name)) in seen {
            if let Some(i) = bucket(zone) {
                *hidden[i].entry(name).or_default() += 1;
            } else {
                knowledge.public.insert(id, name);
            }
        }
        for (known, shown) in knowledge.hidden.iter_mut().zip(hidden) {
            for (name, count) in shown {
                let min = known.entry(name).or_default();
                *min = (*min).max(count);
            }
        }
        knowledge.confirm();
    }
}

impl Game {
    /// Opt into the experiment at game creation, before either seat acts.
    pub fn new_with_decklist_visibility(
        config: Config,
        modes: [DecklistMode; 2],
    ) -> Result<Self, Error> {
        Ok(Self::new(config)?.with_decklists(Some(modes)))
    }

    pub(crate) fn with_decklists(mut self, modes: Option<[DecklistMode; 2]>) -> Self {
        self.state.decklists = modes.map(|m| Arc::new(Decklists::new(&self, m)));
        self.update_decklists(None);
        self
    }

    pub(super) fn update_decklists(&mut self, prior: Option<&Decklists>) {
        let Some(mut lists) = self.state.decklists.take() else {
            return;
        };
        for viewer in [Player::P0, Player::P1] {
            if lists.modes[viewer.index()] == DecklistMode::C {
                let view = self.observe(viewer);
                let ledger = Arc::make_mut(&mut lists);
                ledger.observe(&view);
                // A failed staged cast can restore the rules state after
                // revealing cards. Keep what the viewer already learned.
                if let Some(previous) = prior {
                    let confirmed = &mut ledger.knowledge[viewer.index()].confirmed;
                    for (&name, &floor) in &previous.knowledge[viewer.index()].confirmed {
                        let count = confirmed.entry(name).or_default();
                        *count = (*count).max(floor);
                    }
                }
            }
        }
        self.state.decklists = Some(lists);
    }

    // One disclosure at an actual rules event, including events which have
    // already finished by the next decision. The engine supplies *only*
    // simultaneously exposed copies here. Hidden positions are never retained.
    pub(super) fn decklist_reveal(&mut self, owner: Player, zone: Zone, cards: &[(CardId, Card)]) {
        let viewer = owner.other().index();
        let Some(lists) = &mut self.state.decklists else {
            return;
        };
        if lists.modes[viewer] != DecklistMode::C {
            return;
        }
        let lists = Arc::make_mut(lists);
        let knowledge = &mut lists.knowledge[viewer];
        let mut shown = Counts::new();
        let mut visible = knowledge.public.clone();
        for &(id, card) in cards {
            let name = front(card);
            if lists.registered.get(&id) != Some(&name) {
                continue;
            }
            if self.state.objects[id as usize].zone != zone {
                // Historical reveal emitted after the card has moved. Its old
                // zone cannot be combined with evidence about its new one.
                knowledge.confirmed.entry(name).or_insert(1);
                continue;
            }
            if bucket(zone).is_some() {
                *shown.entry(name).or_default() += 1;
            } else {
                visible.insert(id, name);
            }
        }
        if let Some(i) = bucket(zone) {
            for (name, count) in shown {
                let min = knowledge.hidden[i].entry(name).or_default();
                *min = (*min).max(count);
            }
        }
        std::mem::swap(&mut knowledge.public, &mut visible);
        knowledge.confirm();
        std::mem::swap(&mut knowledge.public, &mut visible);
    }

    // Record only the evidence that survives departure. Anonymous hidden
    // departures consume one possible copy of each still-plausible identity.
    pub(super) fn decklist_departure(&mut self, before: &ObjectView, destination: Zone) {
        let viewer = before.owner.other();
        let Some(lists) = self.state.decklists.as_ref() else {
            return;
        };
        if lists.modes[viewer.index()] != DecklistMode::C {
            return;
        }
        let id = before.id;
        let shown = match before.zone {
            // The actual identity is disclosed by a face-up discard/mill,
            // or a face-up spell proposal. Disguise supplies a placeholder.
            Zone::Hand | Zone::Library => {
                destination == Zone::Graveyard
                    || destination == Zone::Stack
                    || (destination == Zone::Battlefield
                        && front(self.state.objects[id as usize].card) == front(before.card))
                    || self.shares_information(viewer, before.owner)
            }
            Zone::Outside => false,
            Zone::Exile => self.can_view_hideaway(viewer, before.reference),
            _ => true,
        };
        let name = front(before.card);
        let disclosed = (shown && lists.registered.get(&id) == Some(&name)).then_some(name);
        let knowledge =
            &mut Arc::make_mut(self.state.decklists.as_mut().unwrap()).knowledge[viewer.index()];
        // When an exposed card passes through a public zone inside one action,
        // include it before removing it from the current public evidence.
        if let Some(name) = disclosed {
            if let Some(i) = bucket(before.zone) {
                let count = knowledge.hidden[i].entry(name).or_default();
                *count = (*count).max(1);
            } else {
                knowledge.public.insert(id, name);
            }
            knowledge.confirm();
        }
        knowledge.departure(id, before.zone, destination, disclosed);
    }
}
