//! Reduce large name prompts using only the deciding seat's knowledge.
//! The rules engine still validates the original, typed choice.
use crate::bank::{Bank, Law};
use rustmage::{Action, Card, CardName, EntryChoiceValue, Observation};
use std::collections::{HashMap, HashSet};

const MAX_PREDICTED: usize = 32;
const LARGE_MENU: usize = 1024;

// Match the engine's named search: both Room or split halves qualify, but
// the reverse face of a double-faced card does not exist in the library.
fn names(card: Card) -> impl Iterator<Item = CardName> {
    let rules = rustmage::Game::search_card_names(card);
    rules
        .into_iter()
        .flatten()
        .copied()
        .chain(rules.is_none().then(|| card.name()))
        .filter_map(CardName::from_name)
}

fn ranked<I: IntoIterator<Item = CardName>>(
    decks: impl IntoIterator<Item = (f64, I)>,
) -> Vec<CardName> {
    let mut mass = HashMap::<CardName, f64>::new();
    let mut present = HashSet::new();
    for (probability, cards) in decks {
        if probability <= 0.0 || !probability.is_finite() {
            continue;
        }
        present.clear();
        for name in cards {
            if present.insert(name) {
                *mass.entry(name).or_default() += probability;
            }
        }
    }
    let mut scores: Vec<_> = mass.into_iter().collect();
    scores.sort_unstable_by(|(a, pa), (b, pb)| {
        pb.total_cmp(pa).then_with(|| a.as_str().cmp(b.as_str()))
    });
    scores.truncate(MAX_PREDICTED);
    scores.into_iter().map(|(name, _)| name).collect()
}

/// Law.p is normalized over registered lists. Count each list's probability
/// once per name, regardless of how many copies or aliases the list contains.
pub(crate) fn predicted(bank: &Bank, law: &Law) -> Vec<CardName> {
    ranked(law.ids.iter().zip(&law.p).map(|(&id, &p)| {
        let choices = bank.decks[id]
            .items
            .iter()
            .filter_map(|&(card, _)| bank.card(card).ok())
            .flat_map(names);
        (p, choices)
    }))
}

fn choice(action: &Action) -> Option<CardName> {
    match action {
        Action::ChooseEntryValue {
            value: EntryChoiceValue::CardName(name),
        } => Some(*name),
        _ => None,
    }
}

/// Check the menu before asking the caller to run a belief forecast.
pub(crate) fn large(view: &Observation) -> bool {
    view.actions.len() >= LARGE_MENU
        && view.actor == Some(view.viewer)
        && matches!(
            view.decision,
            "card_name" | "entry_value" | "land_card_name"
        )
        && view
            .actions
            .iter()
            .all(|a| *a == Action::Concede || choice(a).is_some())
}

/// The caller supplies the actor's registered main and previously observed
/// cards. Intersect with the actual menu to preserve restrictions and order.
/// Never leave just Concede, even if no prediction is legal for this prompt.
pub(crate) fn filter(
    view: &mut Observation,
    owned: &[Card],
    seen: &[Card],
    predictions: &[CardName],
) -> bool {
    if !large(view) {
        return false;
    }
    let wanted: HashSet<_> = owned
        .iter()
        .copied()
        .flat_map(names)
        .chain(seen.iter().copied().flat_map(names))
        .chain(
            seen.iter()
                .filter_map(|card| CardName::from_name(card.name())),
        )
        .chain(predictions.iter().copied())
        .collect();
    let keep = |action: &Action| choice(action).is_some_and(|n| wanted.contains(&n));
    if wanted.is_empty() || !view.actions.iter().any(keep) {
        return false;
    }
    let before = view.actions.len();
    view.actions.retain(|a| *a == Action::Concede || keep(a));
    view.actions.len() != before
}

/// Names learned about each opponent. A root tracker receives observations
/// from one viewer only, so the opposite entry contains public facts alone.
/// In a rollout both simulated viewers add their own legally observed names.
#[derive(Clone, Default)]
pub(crate) struct History {
    seen: [Vec<Card>; 2],
}

impl History {
    pub fn against(&self, viewer: rustmage::Player) -> &[Card] {
        &self.seen[viewer.index()]
    }

    pub fn observe(&mut self, v: &Observation) {
        use rustmage::{Game, Player, Zone};
        let mut note = |owner: Player, card: Card| {
            let seen = &mut self.seen[owner.other().index()];
            if !seen.contains(&card) {
                seen.push(card);
            }
        };
        for obj in &v.objects {
            if obj.token.is_some()
                || obj.emblem.is_some()
                || v.preparations.iter().any(|p| p.spell_copy == obj.reference)
                || (obj.zone == Zone::Stack
                    && v.stack.iter().any(|packet| {
                        packet.is_copy
                            && packet.kind == rustmage::StackKind::Spell
                            && packet
                                .source_identity()
                                .is_some_and(|(source, _)| source == obj.reference)
                    }))
            {
                continue;
            }
            if let Some(face) = v
                .face_down_permanents
                .iter()
                .chain(&v.face_down_spells)
                .find(|f| f.object == obj.reference)
            {
                if obj.owner != v.viewer
                    && let Some(card) = face.underlying
                {
                    note(obj.owner, card);
                }
                continue;
            }
            // A viewer's own hand and private exile information are never
            // evidence for the other player.
            let visible = match obj.zone {
                Zone::Hand => v.known_hand.contains(&obj.reference),
                Zone::Battlefield | Zone::Stack | Zone::Graveyard => true,
                _ => obj.owner != v.viewer,
            };
            if visible {
                let physical = obj
                    .temporary_copy
                    .as_ref()
                    .map_or(obj.card, |copy| copy.physical_card);
                note(obj.owner, Game::search_front(physical));
                note(obj.owner, obj.card);
            }
        }
        if let Some(selection) = &v.library_selection {
            for x in selection
                .remaining
                .iter()
                .chain(&selection.selected)
                .chain(&selection.bottom)
            {
                if selection.public || x.owner != v.viewer {
                    note(x.owner, x.card);
                }
            }
        }
        for x in &v.zone_reveals {
            note(x.owner, x.card);
        }
        if let Some(x) = &v.last_library_reveal {
            note(x.player, x.revealed.card);
        }
        if let Some(x) = &v.last_explore
            && let Some(card) = x.revealed
        {
            note(x.explorer.controller, card.card);
        }
        let foe = v.viewer.other();
        if let Some(x) = v.known_library_top[foe.index()] {
            note(foe, x.card);
        }
        for x in [
            v.hand_library_search
                .as_ref()
                .and_then(|x| x.cards.as_ref()),
            v.entry_value
                .as_ref()
                .and_then(|e| e.opponent_hand.as_ref()),
            v.hand_choice
                .as_ref()
                .and_then(|h| h.inspected_cards.as_ref()),
            v.effect_choice
                .as_ref()
                .and_then(|h| h.inspected_cards.as_ref()),
        ]
        .into_iter()
        .flatten()
        .flatten()
        {
            if x.owner == foe {
                note(foe, x.card);
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use rustmage::{Config, DeckRules, Game, Player};

    fn card(s: &str) -> Card {
        Card::from_name(s).unwrap()
    }

    fn name(s: &str) -> CardName {
        CardName::from_name(s).unwrap()
    }

    fn action(n: CardName) -> Action {
        Action::ChooseEntryValue {
            value: EntryChoiceValue::CardName(n),
        }
    }

    // Synthetic policy input. No game state or hidden zones are edited.
    fn menu() -> Observation {
        let g = Game::new_with_proposal_affordability(Config {
            decks: [vec![card("Swamp"); 60], vec![card("Island"); 60]],
            seed: 42,
            starting_player: Player::P0,
            deck_rules: DeckRules::Constructed,
        })
        .unwrap();
        let mut v = g.observe(g.actor().unwrap());
        v.decision = "land_card_name";
        v.actions = CardName::lands().map(action).collect();
        v
    }

    #[test]
    fn probability_of_presence_is_independent_of_copies() {
        let [a, b, c] = ["Forest", "Island", "Swamp"].map(name);
        let choices = ranked([
            (0.25, vec![a, a, a, a, b]),
            (0.5, vec![b, c]),
            (0.25, vec![c]),
            (0.0, vec![name("Mountain")]),
        ]);
        assert_eq!(choices, [b, c, a]);
    }

    #[test]
    fn ties_use_name_order_at_the_cutoff() {
        let mut choices: Vec<_> = CardName::all().take(50).collect();
        choices.reverse();
        let expected: Vec<_> = CardName::all().take(32).collect();
        assert_eq!(ranked([(1.0, choices)]), expected);
    }

    #[test]
    fn use_the_rules_names_in_the_deck() {
        let c = card("The Rise of Sozin // Fire Lord Sozin");
        assert_eq!(names(c).collect::<Vec<_>>(), [name("The Rise of Sozin")]);
        let room = card("Bottomless Pool // Locker Room");
        assert_eq!(
            names(room).collect::<Vec<_>>(),
            [name("Bottomless Pool"), name("Locker Room")]
        );
    }

    #[test]
    fn union_preserves_order_concede_and_restrictions() {
        let mut v = menu();
        v.actions.reverse();
        v.actions.insert(0, Action::Concede);
        let own = [card("Island"), card("Island")];
        let seen = [card("Forest")];
        let predicted = [name("Mountain"), name("Island"), name("Duress")];
        assert!(filter(&mut v, &own, &seen, &predicted));
        assert_eq!(
            v.actions,
            [
                Action::Concede,
                action(name("Mountain")),
                action(name("Island")),
                action(name("Forest"))
            ]
        );
    }

    #[test]
    fn leave_unusable_mixed_small_and_inactive_menus_intact() {
        let mut v = menu();
        let original = v.actions.clone();
        assert!(!filter(&mut v, &[], &[], &[name("Duress")]));
        assert_eq!(v.actions, original);
        assert!(filter(&mut v, &[], &[], &[name("Island")]));
        assert_eq!(v.actions, [action(name("Island"))]);
        assert!(!large(&v));
        v.actions = original;
        v.actions.push(Action::Pass);
        assert!(!filter(&mut v, &[], &[], &[name("Island")]));
        assert_eq!(v.actions.pop(), Some(Action::Pass));
        v.actor = Some(v.viewer.other());
        assert!(!large(&v));
    }

    #[test]
    fn remember_public_hand_cards_without_sharing_private_cards() {
        let mut v = menu();
        let viewer = v.viewer;
        let mut history = History::default();
        // The owner sees a full hand. Initially nothing has been disclosed.
        history.observe(&v);
        assert!(history.against(viewer.other()).is_empty());
        let shown = v
            .objects
            .iter_mut()
            .find(|x| x.zone == rustmage::Zone::Hand)
            .unwrap();
        shown.card = card("Duress");
        v.known_hand.push(shown.reference);
        history.observe(&v);
        v.known_hand.clear();
        v.objects.clear();
        history.observe(&v);
        assert_eq!(history.against(viewer.other()), [card("Duress")]);
        assert!(history.against(viewer).is_empty());
    }

    #[test]
    fn new_searches_enable_both_decks_and_old_configs_round_trip() {
        let settings = crate::SearchConfig::default();
        assert!(settings.shortlist_names);
        let mut data = serde_json::to_value(&settings).unwrap();
        assert_eq!(data["shortlist_names"], true);
        assert!(
            serde_json::from_value::<crate::SearchConfig>(data.clone())
                .unwrap()
                .shortlist_names
        );

        data.as_object_mut().unwrap().remove("shortlist_names");
        let old: crate::SearchConfig = serde_json::from_value(data.clone()).unwrap();
        assert!(!old.shortlist_names);
        assert_eq!(serde_json::to_value(&old).unwrap(), data);
    }
}
