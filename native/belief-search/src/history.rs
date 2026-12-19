//! Canonical keys for *future* decisions inside one search. This module
//! accepts a single seat's Observation. Handles are used only for joins
//! within that view. Keys contain local labels in order of first sight.
//! The pre-root prefix is common to every line and implicit in the tree.
use rustmage::{Action, ObjectRef, Observation, Target};
use serde_json::{Value, json};
use std::collections::HashMap;

#[derive(Default, Clone)]
pub struct Labels {
    seen: HashMap<ObjectRef, u32>,
    current: HashMap<u32, u32>,
    stack: HashMap<u64, u32>,
}

impl Labels {
    fn sight(&mut self, r: ObjectRef) -> u32 {
        let next = self.seen.len() as u32 + 1;
        let k = *self.seen.entry(r).or_insert(next);
        self.current.insert(r.card, k);
        k
    }

    pub fn root(v: &Observation) -> Self {
        let mut labels = Self::default();
        labels.frame(v);
        labels
    }

    // The numeric labels are defined by objects the player has actually
    // seen. Include the known top and all private looks at their offsets.
    pub fn frame(&mut self, v: &Observation) -> Vec<u8> {
        self.current.clear();
        self.stack.clear();
        let mut objects: Vec<_> = v.objects.iter().collect();
        objects.sort_by_key(|o| {
            (
                self.seen.get(&o.reference).copied().unwrap_or(u32::MAX),
                o.owner.index(),
                o.zone as u8,
                o.card.index(),
                o.controller.index(),
                o.tapped,
                o.power,
                o.toughness,
                o.attacking,
            )
        });
        let mut data = Vec::with_capacity(256 + objects.len() * 96);
        let decision = if v.actor == Some(v.viewer)
            || matches!(v.decision, "priority" | "attackers" | "blockers")
        {
            v.decision
        } else {
            "other"
        };
        serde_json::to_writer(&mut data, &(v.turn, v.step, v.active, v.actor, decision)).unwrap();
        for p in &v.players {
            serde_json::to_writer(
                &mut data,
                &(
                    p.life,
                    p.poison_counters,
                    p.mana,
                    p.library_count,
                    p.hand_count,
                    p.spells_cast_this_turn,
                    p.lands_entered_this_turn,
                    p.cards_drawn_this_turn,
                    p.life_lost_this_turn,
                    p.extra_land_plays_remaining,
                    p.hexproof_until_end_turn,
                ),
            )
            .unwrap();
        }
        for o in &objects {
            self.sight(o.reference);
        }
        for o in &objects {
            let label = self.seen[&o.reference];
            let f = v
                .face_down_permanents
                .iter()
                .chain(&v.face_down_spells)
                .find(|x| x.object == o.reference);
            let face = f.map(|f| (f.cause, f.underlying));
            let row = (
                (
                    label,
                    o.owner,
                    o.controller,
                    o.zone,
                    o.card.index(),
                    o.kinds,
                    o.colors,
                    o.power,
                    o.toughness,
                    o.keywords,
                    o.damage,
                    &o.counters,
                    o.used_abilities,
                ),
                (
                    o.tapped,
                    o.summoning_sick,
                    o.attacking,
                    o.phased_out,
                    o.attached_to.and_then(|x| self.seen.get(&x).copied()),
                    o.attached_to_player,
                    face,
                    v.known_hand.contains(&o.reference),
                    o.token.is_some(),
                    o.modified,
                    o.class_level,
                    o.room_doors.as_ref(),
                ),
            );
            serde_json::to_writer(&mut data, &row).unwrap();
        }
        let top = v
            .known_library_top
            .map(|x| x.map(|c| (self.sight(c.object), c.card.index())));
        let reveal = v
            .last_library_reveal
            .as_ref()
            .map(|r| (r.player, r.revealed.card.index(), r.drawn.is_some()));
        serde_json::to_writer(&mut data, &(top, reveal)).unwrap();
        let mut look = Vec::new();
        macro_rules! cards {
            ($zone:expr,$tag:expr) => {{
                for o in $zone {
                    look.push(($tag, self.sight(o.reference), o.card.index()));
                }
            }};
        }
        if let Some(c) = &v.library_choice {
            cards!(&c.remaining, 1);
            cards!(&c.top, 2);
            cards!(&c.bottom, 3);
            cards!(&c.graveyard, 4);
        }
        if let Some(c) = &v.library_selection {
            cards!(&c.remaining, 5);
            cards!(&c.selected, 6);
            cards!(&c.bottom, 7);
        }
        if let Some(c) = &v.search_choice {
            let mut names: Vec<_> = c.cards.iter().collect();
            names.sort_by_key(|o| o.card.index());
            cards!(names, 8);
        }
        serde_json::to_writer(&mut data, &look).unwrap();
        for (i, s) in v.stack.iter().enumerate() {
            self.stack.insert(s.id, i as u32 + 1);
        }
        for s in &v.stack {
            let source = s
                .source_identity()
                .map(|(obj, c)| (self.seen.get(&obj).copied(), c.index()));
            let targets: Vec<_> = s
                .targets
                .iter()
                .map(|x| (x.group, self.target(x.target)))
                .collect();
            serde_json::to_writer(&mut data, &(s.controller, s.mode, source, targets)).unwrap();
        }
        let mut blocks: Vec<_> = v
            .blocks
            .iter()
            .map(|(a, b)| (self.current.get(a), self.current.get(b)))
            .collect();
        blocks.sort_unstable();
        serde_json::to_writer(&mut data, &blocks).unwrap();
        data
    }

    fn target(&self, t: Target) -> Option<(u8, u32)> {
        Some(match t {
            Target::Player(p) => (0, p.index() as u32),
            Target::Card(n) => (1, *self.current.get(&n)?),
            Target::Spell(n) => (2, *self.current.get(&n)?),
            Target::Stack(n) => (3, *self.stack.get(&n)?),
        })
    }
    fn reference(&self, x: &Value) -> Option<Value> {
        let label = if let Some(n) = x.as_u64() {
            *self.current.get(&u32::try_from(n).ok()?)?
        } else {
            *self.seen.get(&serde_json::from_value(x.clone()).ok()?)?
        };
        Some(json!(label))
    }
    /// A menu with an unfamiliar parameter ends expansion on this line.
    /// The complete policy still handles it and every subsequent choice.
    pub fn action(&self, a: &Action) -> Option<Vec<u8>> {
        let mut v = json!(a);
        for (key, x) in v.as_object_mut()? {
            match key.as_str() {
                "card" | "attacker" | "blocker" | "defender" | "source" | "object" | "grantor"
                | "graveyard" | "exiled" | "sacrifice"
                    if !x.is_null() =>
                {
                    *x = self.reference(x)?
                }
                "target" if !x.is_null() => {
                    *x = json!(self.target(serde_json::from_value(x.clone()).ok()?)?)
                }
                "kind" | "mode" | "cost" | "amount" | "face" | "door" | "counter"
                | "production" | "clause" | "half" | "destination" | "player" | "type_mask"
                | "color" | "payment" | "counter_payment" | "ability" | "pay" | "keep"
                | "flash_surcharge" | "permanent_type" | "value" | "put_counters" | "collect"
                | "graveyard_move" | "change" | "sneak" | "pile" => (),
                _ if x.is_null() => (),
                _ => return None,
            }
        }
        serde_json::to_vec(&v).ok()
    }
}
