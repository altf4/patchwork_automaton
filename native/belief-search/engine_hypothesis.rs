//! One-way bridge from an information set to independently playable games.
//!
//! This module has no checkpoint decoder. SearchPosition owns only projected
//! rule facts, public/seat-visible objects and a witness of the viewer's menu.
//! The constructor below cannot access a Session, a live Game or its RNG.

use super::*;
use std::collections::{BTreeMap, BTreeSet};

const SEATS: [Player; 2] = [Player::P0, Player::P1];

#[derive(Clone, Debug, serde::Deserialize)]
#[serde(deny_unknown_fields)]
pub struct SeatCompletion {
    pub main: Vec<Card>,
    pub hand: Vec<Card>,
    pub library: Vec<Card>, // top first
}

#[derive(Clone, Debug, serde::Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Completion {
    pub seats: [SeatCompletion; 2],
    pub concealed: Vec<(ObjectRef, Card)>,
    /// Exactly one assignment per exile marker absent from this seat's observation.
    #[serde(default)]
    pub exiled: Vec<(u64, Card)>,
    pub seed: u64,
}

pub struct SearchPosition {
    revision: u64,
    viewer: Player,
    public: State,
    witness: Vec<u8>,
    size: [usize; 2],
    hand: [usize; 2],
    library: [usize; 2],
    top: [Option<RevealedLibraryCard>; 2],
    visible: Vec<(CardId, Object)>,
    unknown: BTreeSet<ObjectRef>,
    exiles: Vec<SearchExile>,
    public_extent: usize,
}

impl SearchPosition {
    pub fn exiles(&self) -> &[SearchExile] {
        &self.exiles
    }
}

// Deliberately exhaustive. New fields must be classified when updating the
// engine. Never clone a PlayerState first and then clear its library.
fn player(p: &PlayerState) -> PlayerState {
    PlayerState {
        turns_started: p.turns_started.clone(),
        has_begun_extra_turn_this_game: p.has_begun_extra_turn_this_game.clone(),
        enduring_story: p.enduring_story.clone(),
        cannot_gain_life_for_game: p.cannot_gain_life_for_game.clone(),
        speed: p.speed.clone(),
        speed_triggered_this_turn: p.speed_triggered_this_turn.clone(),
        turn_facts: p.turn_facts.clone(),
        hexproof_until_end_turn: p.hexproof_until_end_turn.clone(),
        token_creation_attempted_this_turn: p.token_creation_attempted_this_turn.clone(),
        mountain_mana_bonus: p.mountain_mana_bonus.clone(),
        jace_loyalty_anytime: p.jace_loyalty_anytime.clone(),
        library_top_life_play: p.library_top_life_play.clone(),
        library_top_play: p.library_top_play.clone(),
        exile_opposing_creature_deaths: p.exile_opposing_creature_deaths.clone(),
        no_maximum_hand_size: p.no_maximum_hand_size.clone(),
        extra_land_plays_remaining: p.extra_land_plays_remaining.clone(),
        extra_land_plays_granted: p.extra_land_plays_granted.clone(),
        nonland_permanents_entered_this_turn: p.nonland_permanents_entered_this_turn.clone(),
        lands_entered_this_turn: p.lands_entered_this_turn.clone(),
        mount_or_vehicle_entries_this_turn: p.mount_or_vehicle_entries_this_turn.clone(),
        spells_cast_this_turn: p.spells_cast_this_turn.clone(),
        dilemmas_faced_this_turn: p.dilemmas_faced_this_turn.clone(),
        has_cast_spell_this_game: p.has_cast_spell_this_game.clone(),
        spell_mana_spent_this_turn: p.spell_mana_spent_this_turn.clone(),
        instant_sorcery_cast_this_turn: p.instant_sorcery_cast_this_turn.clone(),
        creature_spells_cast_this_turn: p.creature_spells_cast_this_turn.clone(),
        equip_activated_this_turn: p.equip_activated_this_turn.clone(),
        cards_drawn_this_turn: p.cards_drawn_this_turn.clone(),
        scried_or_surveilled_this_turn: p.scried_or_surveilled_this_turn.clone(),
        committed_crime_this_turn: p.committed_crime_this_turn.clone(),
        loyalty_ability_activated_this_turn: p.loyalty_ability_activated_this_turn.clone(),
        legend_rule_ignored_this_turn: p.legend_rule_ignored_this_turn.clone(),
        noncombat_damage_this_turn: p.noncombat_damage_this_turn.clone(),
        noncombat_damage_last_turn: p.noncombat_damage_last_turn.clone(),
        noncombat_damage_dealt_by_color_this_turn: p
            .noncombat_damage_dealt_by_color_this_turn
            .clone(),
        drew_in_own_draw_step: p.drew_in_own_draw_step.clone(),
        cards_discarded_this_turn: p.cards_discarded_this_turn.clone(),
        permanents_sacrificed_this_turn: p.permanents_sacrificed_this_turn.clone(),
        cards_library_to_graveyard_this_turn: p.cards_library_to_graveyard_this_turn.clone(),
        descended_this_turn: p.descended_this_turn.clone(),
        cards_left_graveyard_this_turn: p.cards_left_graveyard_this_turn.clone(),
        food_sacrificed_this_turn: p.food_sacrificed_this_turn.clone(),
        controlled_creature_died_this_turn: p.controlled_creature_died_this_turn.clone(),
        controlled_creatures_died_this_turn: p.controlled_creatures_died_this_turn.clone(),
        controlled_creature_departures_this_turn: p
            .controlled_creature_departures_this_turn
            .clone(),
        controlled_creatures_exiled_this_turn: p.controlled_creatures_exiled_this_turn.clone(),
        life_gain_events_this_turn: p.life_gain_events_this_turn.clone(),
        life_gained_this_turn: p.life_gained_this_turn.clone(),
        life_lost_this_turn: p.life_lost_this_turn.clone(),
        attacked_this_turn: p.attacked_this_turn.clone(),
        greatest_declared_attack_power_this_turn: p
            .greatest_declared_attack_power_this_turn
            .clone(),
        life: p.life.clone(),
        poison_counters: p.poison_counters.clone(),
        other_player_counters: p.other_player_counters.clone(),
        mana: p.mana.clone(),
        library: SharedVec::default(),
        mulligans: p.mulligans.clone(),
        kept: p.kept.clone(),
        attempted_empty_draw: p.attempted_empty_draw.clone(),
        combat_red_mana: p.combat_red_mana.clone(),
    }
}

fn private_object(card: Card, p: Player, zone: Zone, generation: u64) -> Object {
    Object {
        card,
        copy_kind: CopyKind::None,
        owner: p,
        controller: p,
        zone,
        generation,
        phased_out_under: None,
        phased_out_indirectly: false,
        tapped: false,
        summoning_sick: false,
        flashback: false,
        cast_for_warp: false,
        cast_for_impending: false,
        damage: 0,
        damaged_this_turn: false,
        dealt_damage_this_turn: false,
        targeted_this_turn_by: 0,
        dealt_damage_this_incarnation: false,
        dealt_combat_damage_this_incarnation: false,
        deathtouch_since_sba: false,
        growth: Stats::default(),
        gained_keywords: Keywords::NONE,
        counters: InitialCounters::default(),
        used_abilities: 0,
        loyalty_activated_this_turn: false,
        class_level: 1,
        attached_to: None,
        attached_to_player: None,
    }
}

fn witness(v: &Observation) -> Result<Vec<u8>, String> {
    serde_json::to_vec(v).map_err(|_| String::from("unserializable seat observation"))
}

impl Game {
    /// Exact rules names for a registered card in the library. Split and
    /// Room cards may have multiple names. Only a double-faced card's front counts.
    pub fn search_card_names(card: Card) -> Option<&'static [&'static str]> {
        outside_names::names(card)
    }

    pub fn search_front(card: Card) -> Card {
        card.room_parent()
            .or_else(|| card.split_parent())
            .or_else(|| card.inset_parent())
            .unwrap_or_else(|| card.front_face())
    }

    pub fn search_shuffles(&self) -> [u32; 2] {
        self.state.search_shuffles
    }

    /// Static rule mask, independent of any game and both actual lists.
    pub fn search_disguises() -> Vec<Card> {
        Card::catalogue()
            .filter(|c| c.disguise_spec().is_some())
            .collect()
    }

    /// The host needs an earlier position only while the importer cannot
    /// construct the next decision directly (e.g. a spell is being cast).
    pub fn search_needs_origin(&self) -> bool {
        self.actor().is_some()
            && (!matches!(
                self.state.pending,
                Pending::Priority | Pending::Attackers | Pending::Blockers
            ) || self.state.announcing.is_some()
                || self.state.cast_rollback.is_some())
    }

    pub fn search_position(&self, viewer: Player, revision: u64) -> Result<SearchPosition, String> {
        if self.actor() != Some(viewer) {
            return Err("stale decision or wrong actor".into());
        }
        self.project_search_position(viewer, revision)
    }

    /// A public priority pass can open a choice for the other seat. Project
    /// that seat's own view before the pass, never the passer's private view.
    pub fn search_before_pass(
        &self,
        viewer: Player,
        revision: u64,
    ) -> Result<SearchPosition, String> {
        if self.actor() != Some(viewer.other()) || !matches!(self.state.pending, Pending::Priority)
        {
            return Err("expected opposing priority".into());
        }
        self.project_search_position(viewer, revision)
    }

    fn project_search_position(
        &self,
        viewer: Player,
        revision: u64,
    ) -> Result<SearchPosition, String> {
        let s = &self.state;
        if self.revision != revision {
            return Err("stale decision or wrong actor".into());
        }
        if !matches!(
            s.pending,
            Pending::Priority | Pending::Attackers | Pending::Blockers
        ) || s.outcome.is_some()
            || s.step == Step::Pregame
            || s.announcing.is_some()
            || s.resolving.is_some()
            || s.cast_rollback.is_some()
            || s.mana_announcement_stack.is_some()
            || s.activation_payment.is_some()
            || s.combat_payment.is_some()
            || s.replacements.is_some()
            || s.mobilize.is_some()
            || s.saddle_payment.is_some()
            || s.crew.as_ref().is_some_and(|r| r.payment.is_some())
            || s.sba_batch.is_some()
            || s.entry_batch.is_some()
            || !s.ordering_triggers.is_empty()
            || !s.pending_triggers.is_empty()
            || !s.hits.is_empty()
            || !s.damage_choices.is_empty()
            // A configured collection is private even when it happens to be empty.
            // Only games started without one can have a supported lazy record.
            || s.search_outside_configured
            || s.outside_game.as_ref().is_some_and(|o| {
                o.choice.is_some()
                    || o.pending_entry.is_some()
                    || o.mode != OutsideGameMode::CasualCollection
                    || o.pool_versions != [0; 2]
                    || o.known.iter().any(|cards| !cards.is_empty())
                    || o.pools.iter().any(|cards| !cards.is_empty())
            })
            || s.player_control.is_some()
            || s.outside_play.is_some()
            || s.resolution_free_casts.is_some()
            || s.nightmare_cull.is_some()
            || s.ending_turn
        {
            return Err("unsupported pending rule state".into());
        }
        let mut v = self.observe(viewer);
        v.revision = 0; // independent session and decision sequence
        if !v.face_down_spells.is_empty() || !v.secret_creature_types.is_empty() {
            return Err("unsupported private choice or face-down spell".into());
        }
        let hand = std::array::from_fn(|i| v.players[i].hand_count);
        let library_len = std::array::from_fn(|i| v.players[i].library_count);
        let mut size = std::array::from_fn(|i| hand[i] + library_len[i]);
        let exiles = self.search_exiles(viewer)?;
        for slot in &exiles {
            // Privately visible exiles are already included in v.objects.
            if slot.visible.is_none() {
                size[slot.owner.index()] += 1;
            }
        }
        let mut visible = Vec::with_capacity(v.objects.len());
        let mut board = BTreeSet::new();
        for obj in &v.objects {
            // Only use ids which passed the engine's per-seat visibility test.
            let o = &s.objects[obj.id as usize];
            let supported = match obj.zone {
                Zone::Command => o.card.is_emblem(),
                Zone::Battlefield | Zone::Stack | Zone::Hand | Zone::Graveyard | Zone::Exile => {
                    !o.card.is_emblem()
                }
                _ => false,
            };
            if obj.phased_out || !supported {
                return Err("unsupported zone or phased permanent".into());
            }
            if o.is_spell_copy() || o.card.is_meld_face() {
                return Err("unsupported generated spell or meld".into());
            }
            // Keep public emblems and their ability sources at their original ids.
            // Only physical cards contribute to the registered deck size.
            if o.zone != Zone::Hand && o.is_card() {
                size[obj.owner.index()] += 1;
            }
            if o.zone != Zone::Hand {
                board.insert(obj.id);
            }
            visible.push((obj.id, o.clone()));
        }
        // Rebuild the public event indexes from the active public witnesses in
        // their original registration order. Drop retired, now-private sources.
        let index = |ids: &[CardId]| -> Vec<CardId> {
            ids.iter()
                .copied()
                .filter(|id| board.contains(id))
                .collect()
        };
        let shared_index =
            |ids: &Option<SharedVec<CardId>>| ids.as_ref().map(|r| SharedVec::from(index(r)));
        let top = v.known_library_top;
        let mut attempts = [None; 2];
        attempts[viewer.index()] = v.last_attempt_outcome;
        let mut unknown = BTreeSet::new();
        let mut faces = None;
        if let Some(records) = &s.manifest {
            if !records.choices.is_empty()
                || !records.spells.is_empty()
                || records.payment.is_some()
                || records.face_up_completion.is_some()
                || !records.deaths.is_empty()
            {
                return Err("unresolved face-down interaction".into());
            }
            let mut projected = manifest::ManifestState {
                last_event: v.last_manifest_dread.clone(),
                last_face_up: records.last_face_up,
                temporary_opposing_look: records.temporary_opposing_look,
                ..Default::default()
            };
            for view in &v.face_down_permanents {
                let Some(obj) = v.objects.iter().find(|o| o.reference == view.object) else {
                    return Err("missing face-down permanent".into());
                };
                if obj.controller != obj.owner || obj.card != view.cause.definition() {
                    return Err("unsupported concealed control change or copy".into());
                }
                let underlying = match view.underlying {
                    Some(card) => card,
                    None => {
                        unknown.insert(view.object);
                        view.cause.definition() // shell, must be filled before observation
                    }
                };
                // The source's cause and the public fact of a reveal persist.
                // Never read the original physical definition of a concealed card.
                let disclosed = records
                    .permanents
                    .iter()
                    .any(|f| f.object == view.object && f.known);
                projected.permanents.push(manifest::FaceDownPermanent {
                    object: view.object,
                    cause: view.cause,
                    underlying,
                    known: disclosed,
                    known_to: if view.underlying.is_some() {
                        1 << viewer.index()
                    } else {
                        0
                    },
                });
            }
            faces = Some(Box::new(projected));
        }
        let mut explore = s.explore_data.as_ref().map(|e| {
            Box::new(explore::ExploreState {
                sources: index(&e.sources),
                known_top: [None; 2],
                last: v.last_explore.clone(),
                sequence: e.sequence,
            })
        });
        if let Some(e) = &mut explore {
            for i in 0..2 {
                if let Some(k) = top[i] {
                    if s.explore_data.as_ref().unwrap().known_top[i] == Some(k.object) {
                        e.known_top[i] = Some(k.object);
                    }
                }
            }
        }
        let library =
            if v.last_library_reveal.is_some() || !v.used_library_top_cast_permissions.is_empty() {
                Some(Box::new(library_top::LibraryTopState {
                    reveal: v.last_library_reveal.clone(),
                    cast_uses: v.used_library_top_cast_permissions.clone(),
                    ..Default::default()
                }))
            } else {
                None
            };
        let mana = s.mana_lots.as_ref().map(|m| {
            Box::new(mana_lots::ManaState {
                pools: m.pools.clone(),
                retained_colors_until_cleanup: m.retained_colors_until_cleanup,
                inert_copy_sources: m.inert_copy_sources.clone(),
                ..Default::default()
            })
        });
        let links = match &s.linked_choices {
            None => None,
            Some(l) => Some(Box::new(l.for_search()?)),
        };
        // The presence of this optimization alone depends on both starting
        // decks. Build an empty projection even if the live cache is absent.
        let zone = Some(Box::new(match &s.zone_rules {
            None => zone_replacements::ZoneState::default(),
            Some(z) => z.for_search()?,
        }));
        let public = State {
            search_shuffles: [0; 2],
            search_outside_configured: false,
            proposal_affordability: s.proposal_affordability.clone(),
            // Declining leaves the choice sequence allocated. Preserve its
            // identity for later effects without carrying over either pool.
            outside_game: s.outside_game.as_ref().map(|o| {
                Box::new(OutsideGameState {
                    mode: OutsideGameMode::CasualCollection,
                    pools: [Vec::new(), Vec::new()],
                    choice: None,
                    pending_entry: None,
                    pool_versions: [0; 2],
                    next_choice_id: o.next_choice_id,
                    known: [Vec::new(), Vec::new()],
                })
            }),
            library_top: library,
            cast_rollback: None,
            last_attempt_outcome: attempts,
            paradigm: s.paradigm.clone(),
            linked_choices: links,
            combat_rules: s.combat_rules.clone(),
            combat_payment: None,
            ending_turn: s.ending_turn.clone(),
            turn_skips: s.turn_skips.clone(),
            player_control: None,
            turn_schedule: s.turn_schedule.clone(),
            zone_rules: zone,
            mana_lots: mana,
            controls: s.controls.clone(),
            temporary_controls: s.temporary_controls.clone(),
            casting_prohibited: s.casting_prohibited.clone(),
            damage_prevention_prohibited: s.damage_prevention_prohibited.clone(),
            temporary_abilities: s.temporary_abilities.clone(),
            self_granted_abilities: s.self_granted_abilities.clone(),
            suspected: s.suspected.clone(),
            solved_cases: s.solved_cases.clone(),
            death_exile_replacements: s.death_exile_replacements.clone(),
            roles: s.roles.clone(),
            hand_size: s.hand_size.clone(),
            replacements: None,
            activation_payment: None,
            delayed_sacrifices: s.delayed_sacrifices.clone(),
            delayed_returns: s.delayed_returns.clone(),
            earthbend_returns: s.earthbend_returns.clone(),
            mobilize: None,
            exertions: s.exertions.clone(),
            saddle_history: s.saddle_history.clone(),
            saddle_payment: None,
            crew: s.crew.clone(),
            objects: SharedVec::default(),
            named_counters: s.named_counters.clone(),
            battle_protectors: s.battle_protectors.clone(),
            battle_combat_types: s.battle_combat_types.clone(),
            combat_defender_types: s.combat_defender_types.clone(),
            permanent_damage_history: s.permanent_damage_history.clone(),
            turn_event_history: s.turn_event_history.clone(),
            tap_history: s.tap_history.clone(),
            counter_placement_history: s.counter_placement_history.clone(),
            first_counter_kind_events: s.first_counter_kind_events.clone(),
            cast_entry_counters: s.cast_entry_counters.clone(),
            entry_values: s.entry_values.clone(),
            entered_this_turn: s.entered_this_turn.clone(),
            entered_creature_types: s.entered_creature_types.clone(),
            creature_entry_history: s.creature_entry_history.clone(),
            power_up_uses: s.power_up_uses.clone(),
            copy_recipes: s.copy_recipes.clone(),
            temporary_copies: s.temporary_copies.clone(),
            copy_grant_origins: s.copy_grant_origins.clone(),
            graveyard_entries: s.graveyard_entries.clone(),
            mayhem_discards: s.mayhem_discards.clone(),
            battlefield_graveyard_entries: s.battlefield_graveyard_entries.clone(),
            nightmare_cull: None,
            stack_copy_data: s.stack_copy_data.clone(),
            delayed_artifact_copies: s.delayed_artifact_copies.clone(),
            delayed_attack_this_turn: s.delayed_attack_this_turn.clone(),
            declared_attack_history: s.declared_attack_history.clone(),
            delayed_target_events: s.delayed_target_events.clone(),
            delayed_opponent_attack_until_next_turn: s
                .delayed_opponent_attack_until_next_turn
                .clone(),
            delayed_main_mana: s.delayed_main_mana.clone(),
            delayed_upkeep_tokens: s.delayed_upkeep_tokens.clone(),
            modal_history: s.modal_history.clone(),
            face_changes: s.face_changes.clone(),
            room_state: s.room_state.clone(),
            ability_resolutions: s.ability_resolutions.clone(),
            attacked_this_turn: s.attacked_this_turn.clone(),
            cards_exiled_this_turn: s.cards_exiled_this_turn.clone(),
            void_active_this_turn: s.void_active_this_turn.clone(),
            creatures_died_this_turn: s.creatures_died_this_turn.clone(),
            non_zombie_creature_died_this_turn: s.non_zombie_creature_died_this_turn.clone(),
            free_tokens: Vec::new(),
            static_sources: index(&s.static_sources),
            cast_sources: index(&s.cast_sources),
            expend_sources: shared_index(&s.expend_sources),
            bend_sources: shared_index(&s.bend_sources),
            activation_observers: shared_index(&s.activation_observers),
            attack_sources: index(&s.attack_sources),
            tap_sources: index(&s.tap_sources),
            damage_sources: index(&s.damage_sources),
            discard_sources: index(&s.discard_sources),
            draw_sources: index(&s.draw_sources),
            cleanup_discards: s.cleanup_discards.clone(),
            triggered_this_turn: s.triggered_this_turn.clone(),
            creature_type_casts: s.creature_type_casts.clone(),
            step_sources: index(&s.step_sources),
            life_sources: index(&s.life_sources),
            scry_sources: index(&s.scry_sources),
            counter_sources: index(&s.counter_sources),
            death_sources: index(&s.death_sources),
            ability_target_sources: shared_index(&s.ability_target_sources),
            attachment_sources: index(&s.attachment_sources),
            exile_links: s.exile_links.clone(),
            exile_permissions: v.exile_permissions.clone().into(),
            hand_play_bans: s.hand_play_bans.clone(),
            borrowed_links: s.borrowed_links.clone(),
            graveyard_borrowing: s.graveyard_borrowing.clone(),
            borrowed_slots: s.borrowed_slots.clone(),
            borrowed_uses: s.borrowed_uses.clone(),
            granted_exhaust_uses: s.granted_exhaust_uses.clone(),
            used_free_hand_permissions: s.used_free_hand_permissions.clone(),
            graveyard_cast_permissions: s.graveyard_cast_permissions.clone(),
            embalm_abilities: s.embalm_abilities.clone(),
            turn_cast_grants: s.turn_cast_grants.clone(),
            uncounterable_spell_ids: s.uncounterable_spell_ids.clone(),
            graveyard_type_uses: s.graveyard_type_uses.clone(),
            source_play_uses: s.source_play_uses.clone(),
            outside_play: None,
            exiled_copy_grants: s.exiled_copy_grants.clone(),
            resolution_free_casts: None,
            suspend: s.suspend.clone(),
            miracle: None,
            preparations: s.preparations.clone(),
            adventures: s.adventures.clone(),
            plot: s.plot.clone(),
            warp: s.warp.clone(),
            known_hand: v.known_hand.clone(),
            explore_data: explore,
            manifest: faces,
            evidence_data: s.evidence_data.clone(),
            last_target_library_move: s.last_target_library_move.clone(),
            players: std::array::from_fn(|i| player(&s.players[i])),
            rng: Rng(0),
            active: s.active.clone(),
            priority: s.priority.clone(),
            starting: s.starting.clone(),
            turn: s.turn.clone(),
            step: s.step.clone(),
            pending: s.pending.clone(),
            sba_batch: None,
            entry_batch: None,
            mulligan_round: s.mulligan_round.clone(),
            stack: s.stack.clone(),
            resolving: None,
            announcing: None,
            mana_announcement_stack: None,
            pending_triggers: Vec::new(),
            trigger_multiplicity: s.trigger_multiplicity.clone(),
            ordering_triggers: Vec::new(),
            next_stack_id: s.next_stack_id.clone(),
            passes: s.passes.clone(),
            land_played: s.land_played.clone(),
            continuous_land_plays_used: s.continuous_land_plays_used.clone(),
            attack_declared: s.attack_declared.clone(),
            attackers: s.attackers.clone(),
            blocking: s.blocking.clone(),
            blocks: s.blocks.clone(),
            selected_attackers: s.selected_attackers.clone(),
            selected_blocks: s.selected_blocks.clone(),
            hits: Vec::new(),
            damage_choices: Vec::new(),
            first_strikers: s.first_strikers.clone(),
            outcome: None,
        };
        // A sacrificed token can outlive its battlefield slot as a source,
        // target or event on the stack. Rules code can look up its id before
        // checking the incarnation. Reserve retired placeholders for all
        // such public references, even above the last surviving object.
        // Never copy the size of the live arena or its free list.
        let mut public_extent = 0;
        let mut reserve = |id: CardId| public_extent = public_extent.max(id as usize + 1);
        for packet in &v.stack {
            if let Some(source) = packet.source {
                reserve(source.id);
            }
            for object in [
                packet.entering_object,
                packet.entering_explorer.as_ref().map(|e| e.object),
                packet.event_object.as_ref().map(|e| e.object),
                packet.source_attachment,
            ]
            .into_iter()
            .flatten()
            {
                reserve(object.card);
            }
            for bound in &packet.targets {
                if let Target::Card(id) | Target::Spell(id) = bound.target {
                    reserve(id);
                }
            }
        }
        Ok(SearchPosition {
            revision,
            public_extent,
            viewer,
            public,
            witness: witness(&v)?,
            size,
            hand,
            library: library_len,
            top,
            visible,
            unknown,
            exiles,
        })
    }

    /// Continue a verified redacted position through the viewer's commands.
    /// Never copy the live rollback stack, which contains both private zones.
    /// Preserve the revision so the rules generate the same attempt IDs.
    pub fn resume_hypothesis(
        pos: &SearchPosition,
        c: Completion,
        commands: &[Action],
        expected: &Observation,
    ) -> Result<Self, String> {
        if expected.viewer != pos.viewer
            || expected.actor != Some(pos.viewer)
            || pos.revision.checked_add(commands.len() as u64) != Some(expected.revision)
        {
            return Err("stale pending decision".into());
        }
        let mut game = Self::from_hypothesis(pos, c)?;
        game.revision = pos.revision;
        for x in commands {
            let actor = game.actor().ok_or("early terminal in announcement")?;
            // A public pass can resolve our spell and prompt us for a choice.
            if actor != pos.viewer
                && (*x != Action::Pass || !matches!(game.state.pending, Pending::Priority))
            {
                return Err("private opposing command".into());
            }
            game.apply(actor, x.clone())
                .map_err(|_| "announcement replay failed")?;
        }
        if witness(&game.observe(pos.viewer))? != witness(expected)? {
            return Err("pending decision projection differs".into());
        }
        Ok(game)
    }

    pub fn from_hypothesis(pos: &SearchPosition, c: Completion) -> Result<Self, String> {
        let Completion {
            seats,
            concealed,
            exiled,
            seed,
        } = c;
        let total = pos.size[0] + pos.size[1];
        for i in 0..2 {
            if seats[i].main.len() != pos.size[i]
                || seats[i].hand.len() != pos.hand[i]
                || seats[i].library.len() != pos.library[i]
            {
                return Err("completion size mismatch".into());
            }
        }
        // Use the same physical-card admission and copy limits as the game
        // driver. This temporary game sees only the supplied hypothetical lists.
        let registration = Self::new(Config {
            decks: std::array::from_fn(|i| seats[i].main.clone()),
            seed,
            starting_player: pos.public.starting,
            deck_rules: DeckRules::Constructed,
        })
        .map_err(|_| "inadmissible hypothetical main")?;
        let mut state = pos.public.clone();
        if registration.state.zone_rules.is_none()
            && state.zone_rules.as_deref() == Some(&zone_replacements::ZoneState::default())
        {
            state.zone_rules = None;
        }
        state.rng = Rng(seed);
        let mut assignment = BTreeMap::new();
        for (slot, card) in concealed {
            if !pos.unknown.contains(&slot) || assignment.insert(slot, card).is_some() {
                return Err("unexpected or repeated concealed assignment".into());
            }
        }
        if let Some(manifest) = &mut state.manifest {
            for row in &mut manifest.permanents {
                if pos.unknown.contains(&row.object) {
                    let card = assignment
                        .remove(&row.object)
                        .ok_or("missing concealed assignment")?;
                    if row.cause == FaceDownCause::Disguise && card.disguise_spec().is_none() {
                        return Err("illegal disguise".into());
                    }
                    row.underlying = card;
                }
            }
        }
        if !assignment.is_empty() {
            return Err("unconsumed concealed assignment".into());
        }
        let extent = pos
            .visible
            .iter()
            .map(|(id, _)| *id as usize + 1)
            .max()
            .unwrap_or(0)
            .max(
                pos.top
                    .iter()
                    .flatten()
                    .map(|k| k.object.card as usize + 1)
                    .max()
                    .unwrap_or(0),
            )
            .max(pos.public_extent)
            .max(total);
        // Casting with disguise or cloaking can move a *physical* card to
        // a new id above both mains. Its former hidden id is unknowable.
        // Preserve only visible ids, choose replacement slots independently
        // and retire the surplus. Never reuse an actual hidden slot map.
        let mut objects = vec![None; extent];
        let mut hands: [Vec<Card>; 2] = std::array::from_fn(|i| seats[i].hand.clone());
        let owner = |id: usize| {
            if id < pos.size[0] {
                Player::P0
            } else {
                Player::P1
            }
        };
        for (id, o) in &pos.visible {
            let j = *id as usize;
            if objects[j].is_some() || (j < total && (!o.is_card() || owner(j) != o.owner)) {
                return Err("inconsistent public object slot".into());
            }
            if o.zone == Zone::Hand {
                let hand = &mut hands[o.owner.index()];
                let at = hand
                    .iter()
                    .position(|c| *c == o.card)
                    .ok_or("known hand card missing")?;
                hand.remove(at);
            }
            objects[j] = Some(o.clone());
        }
        if !hands[pos.viewer.index()].is_empty() {
            return Err("viewer hand was not fully observed".into());
        }
        // Reserve public/privately known top incarnations before assigning
        // unknown ids. Id permutation is independent of the play RNG.
        let mut exile_faces = BTreeMap::new();
        for (marker, card) in exiled {
            if Self::search_front(card) != card {
                return Err("invalid face-down exile face".into());
            }
            if exile_faces.insert(marker, card).is_some() {
                return Err("duplicate exile assignment".into());
            }
        }
        let mut exile_refs = BTreeMap::new();
        let mut random = Rng(seed ^ 0x8bc1_fa2b_feb7_caa5);
        for seat in SEATS {
            let i = seat.index();
            if let Some(top) = pos.top[i] {
                let id = top.object.card as usize;
                if seats[i].library.first() != Some(&top.card)
                    || (id < total && owner(id) != seat)
                    || objects[id].is_some()
                {
                    return Err("known library top mismatch".into());
                }
                objects[id] = Some(private_object(
                    top.card,
                    seat,
                    Zone::Library,
                    top.object.generation,
                ));
            }
            let mut available: Vec<usize> = (0..total)
                .filter(|&j| owner(j) == seat && objects[j].is_none())
                .collect();
            random.shuffle(&mut available);
            // Synthetic generations are outside the live decision budget, so
            // retired references cannot accidentally reattach to a new card.
            for slot in pos
                .exiles
                .iter()
                .filter(|x| x.owner == seat && x.visible.is_none())
            {
                let card = exile_faces
                    .remove(&slot.marker)
                    .ok_or("missing exile assignment")?;
                let j = available.pop().ok_or("too many exiled cards")?;
                let object = private_object(card, seat, Zone::Exile, 1 << 20);
                exile_refs.insert(
                    slot.marker,
                    ObjectRef {
                        card: j as CardId,
                        generation: object.generation,
                    },
                );
                objects[j] = Some(object);
            }
            for &card in &hands[i] {
                let j = available.pop().ok_or("too many hand cards")?;
                objects[j] = Some(private_object(card, seat, Zone::Hand, 1 << 20));
            }
            let mut order = Vec::with_capacity(pos.library[i]);
            for (offset, &card) in seats[i].library.iter().enumerate() {
                if offset == 0
                    && let Some(top) = pos.top[i]
                {
                    order.push(top.object.card);
                    continue;
                }
                let j = available.pop().ok_or("too many library cards")?;
                objects[j] = Some(private_object(card, seat, Zone::Library, 1 << 20));
                order.push(j as CardId);
            }
            if !available.is_empty() {
                // Remaining slots were retired when their physical cards
                // acquired fresh public ids. The free-token list must not
                // contain these synthetic retired physical slots.
                for j in available {
                    objects[j] = Some(Object {
                        copy_kind: CopyKind::Card,
                        ..private_object(
                            FaceDownCause::Manifest.definition(),
                            seat,
                            Zone::Outside,
                            1 << 20,
                        )
                    });
                }
            }
            order.reverse(); // one conversion to the engine's top-last convention
            state.players[i].library = order.into();
        }
        state.objects = objects
            .into_iter()
            .enumerate()
            .map(|(j, o)| {
                o.unwrap_or_else(|| {
                    state.free_tokens.push(j as CardId);
                    // Reusable slots are required to be retired tokens or
                    // copies. A plain physical placeholder would violate
                    // the allocation contract when a later token enters.
                    Object {
                        copy_kind: CopyKind::Token,
                        ..private_object(
                            FaceDownCause::Manifest.definition(),
                            Player::P0,
                            Zone::Outside,
                            1 << 20,
                        )
                    }
                })
            })
            .collect();
        if !exile_faces.is_empty() {
            return Err("unexpected exile assignment".into());
        }
        let mut game = Self { state, revision: 0 };
        game.restore_search_exiles(&pos.exiles, &exile_refs)?;
        if game.search_exiles(pos.viewer)? != pos.exiles {
            return Err("exile projection differs".into());
        }
        for seat in SEATS {
            let i = seat.index();
            if let Some(k) = pos.top[i]
                && game.visible_library_top(pos.viewer, seat) != Some(k.object)
            {
                game.remember_private_library_top(seat, pos.viewer, k.object);
            }
            let mut inventory = Vec::with_capacity(pos.size[i]);
            for (id, obj) in game.state.objects.iter().enumerate() {
                if obj.owner != seat || obj.zone == Zone::Outside || !obj.is_card() {
                    continue;
                }
                let id = id as CardId;
                let card = game
                    .state
                    .manifest
                    .as_deref()
                    .and_then(|m| m.permanents.iter().find(|row| row.object.card == id))
                    .map(|row| row.underlying)
                    .unwrap_or_else(|| game.physical_definition(id));
                inventory.push(
                    card.room_parent()
                        .or_else(|| card.split_parent())
                        .or_else(|| card.inset_parent())
                        .unwrap_or_else(|| card.front_face()),
                );
            }
            let mut main = seats[i].main.clone();
            main.sort_unstable();
            inventory.sort_unstable();
            if inventory != main {
                return Err("hypothetical inventory mismatch".into());
            }
        }
        // Includes actor, turn, controller, resources, counters, stack and
        // full legal menu. The comparison never consults a real hidden card.
        let observed = game.observe(pos.viewer);
        if witness(&observed)? != pos.witness {
            let prior: serde_json::Value =
                serde_json::from_slice(&pos.witness).map_err(|_| "invalid witness")?;
            let actual = serde_json::to_value(&observed).map_err(|_| "invalid witness")?;
            let field = prior
                .as_object()
                .and_then(|m| m.keys().find(|k| actual.get(k) != prior.get(k)))
                .map(String::as_str)
                .unwrap_or("extra field");
            return Err(format!("seat projection differs: {field}"));
        }
        Ok(game)
    }
}
