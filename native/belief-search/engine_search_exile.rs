//! Seat-safe projection of persistent face-down library exiles. The marker
//! survives across observations. A concealed physical ID must never do so.
use super::*;

/// Each beneficiary may look at and play the card, paying its normal cost,
/// for exactly as long as this incarnation remains in exile.
#[derive(Clone, Debug, PartialEq, Eq, serde::Serialize)]
pub struct SearchExile {
    pub marker: u64,
    pub owner: Player,
    pub visible: Option<ObjectRef>,
    /// Original position in the top-card batch, before replacements.
    pub top_offset: usize,
    pub viewers: u8,
    pub spend_any_mana: bool,
}

impl Game {
    /// Only support the grant made by the top-of-library play instruction.
    /// Other private mechanisms may have links, counters, secret choices or
    /// restrictions that cannot be reconstructed from this representation.
    pub fn search_exiles(&self, viewer: Player) -> Result<Vec<SearchExile>, String> {
        let Some(choices) = self.state.linked_choices.as_deref() else {
            return Ok(Vec::new());
        };
        let mut slots = Vec::with_capacity(choices.hidden.len());
        for (&object, hidden) in &choices.hidden {
            let physical = self
                .state
                .objects
                .get(object.card as usize)
                .ok_or("stale face-down exile")?;
            let top_offset = hidden
                .search_top_offset
                .ok_or("unsupported face-down exile")?;
            if hidden.hideaway_source.is_some()
                || hidden.public_marker == 0
                || hidden.public_marker > choices.last_public_exile_marker
                || physical.zone != Zone::Exile
                || physical.generation != object.generation
                || physical.copy_kind != CopyKind::None
                || physical.controller != physical.owner
                || self.counter_amounts(object.card).has_any()
                || self.is_foretold(object)
                || choices.linked_exile_selected == Some(object)
                || choices.links.iter().any(|l| l.exiled == object)
                || choices.craft_links.iter().any(|l| l.exiled == object)
                || choices
                    .evidence_links
                    .iter()
                    .any(|l| l.view.exiled == object)
                || choices.null_cast_links.iter().any(|l| l.exiled == object)
                || self.state.exile_links.iter().any(|l| l.exiled == object)
            {
                return Err("unsupported face-down exile".into());
            }

            // Never retain a grant's live key, even inside an opaque position.
            // Multiple beneficiaries from one instruction share its spend rule.
            let mut beneficiaries = 0;
            let mut spend = None;
            for grant in self
                .state
                .exile_permissions
                .iter()
                .filter(|g| g.object == object)
            {
                let bit = 1 << grant.player.index();
                if !grant.simple_search_grant()
                    || beneficiaries & bit != 0
                    || spend.is_some_and(|value| value != grant.spend_any_mana)
                {
                    return Err("unsupported face-down play grant".into());
                }
                beneficiaries |= bit;
                spend = Some(grant.spend_any_mana);
            }
            if beneficiaries != hidden.viewers {
                return Err("inconsistent face-down play grant".into());
            }
            slots.push(SearchExile {
                marker: hidden.public_marker,
                owner: physical.owner,
                visible: self.can_view_hideaway(viewer, object).then_some(object),
                top_offset,
                viewers: beneficiaries,
                spend_any_mana: spend.ok_or("missing face-down play grant")?,
            });
        }
        // The live BTreeMap iterates by physical ID, which can itself disclose
        // a card's identity. Only public markers may determine sample order.
        slots.sort_unstable_by_key(|s| s.marker);
        if slots.windows(2).any(|w| w[0].marker == w[1].marker) {
            return Err("duplicate face-down exile marker".into());
        }
        Ok(slots)
    }

    /// Called on a fresh hypothesis with only the viewer's observed grants.
    /// Recreate look restrictions even for visible cards so other seats do
    /// not learn their identities during a rollout.
    pub(crate) fn restore_search_exiles(
        &mut self,
        slots: &[SearchExile],
        refs: &BTreeMap<u64, ObjectRef>,
    ) -> Result<(), String> {
        if refs.len() != slots.iter().filter(|s| s.visible.is_none()).count() {
            return Err("unexpected face-down exile assignment".into());
        }
        let mut prior = 0;
        for slot in slots {
            let object = slot
                .visible
                .or_else(|| refs.get(&slot.marker).copied())
                .ok_or("missing face-down exile assignment")?;
            let physical = self
                .state
                .objects
                .get(object.card as usize)
                .ok_or("missing face-down exile object")?;
            let choices = self
                .state
                .linked_choices
                .as_mut()
                .ok_or("missing exile state")?;
            if slot.marker <= prior
                || slot.marker > choices.last_public_exile_marker
                || physical.zone != Zone::Exile
                || physical.owner != slot.owner
                || physical.generation != object.generation
                || choices.hidden.contains_key(&object)
            {
                return Err("invalid face-down exile assignment".into());
            }
            prior = slot.marker;
            choices.hidden.insert(
                object,
                HiddenExile {
                    public_marker: slot.marker,
                    viewers: slot.viewers,
                    hideaway_source: None,
                    search_top_offset: Some(slot.top_offset),
                },
            );
            if slot.visible.is_none() {
                for player in [Player::P0, Player::P1] {
                    if slot.viewers & (1 << player.index()) != 0 {
                        // The engine maintains the sorted permission index and
                        // removes these grants on an exact incarnation change.
                        let grant = self
                            .grant_exile_play_permission_with_expiry(
                                player,
                                object,
                                None,
                                ExilePlayExpiry::WhileExiled,
                            )
                            .ok_or("invalid face-down play grant")?;
                        grant.spend_any_mana = slot.spend_any_mana;
                    }
                }
            }
        }
        Ok(())
    }
}
