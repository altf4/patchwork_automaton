//! Typed v6 sparse encoder for common priority and combat menus. Keep
//! static card features in catalogue order. A less common decision is
//! handled by the pinned Rust codec. The differential verifier checks
//! every index and floating-point feature, including the padded node.
use crate::{Result, net::json as read};
use rustmage::{Card, Observation, Target, Zone};
use serde::Deserialize;
use serde_json::{Value, json};
use std::{collections::HashMap, path::Path};

#[derive(Default)]
pub struct Graph {
    pub ints: [Vec<i32>; 19],
    pub floats: [Vec<f32>; 4],
}
impl Graph {
    fn append(&mut self, group: usize, row: &Sparse) {
        let i = group * 3;
        if self.ints[i].is_empty() {
            self.ints[i].push(0)
        }
        self.ints[i + 1].extend_from_slice(&row.indices);
        self.floats[group].extend_from_slice(&row.values);
        self.ints[i].push(self.floats[group].len() as i32);
    }
    // The v6 graph links to the last node with identical *base* features.
    // Reference weights and the identity path still use the actual node.
    fn role(&self, pos: i32) -> i32 {
        if pos == 0 {
            return 0;
        }
        let range = |j: usize| {
            let lo = self.ints[0][j] as usize;
            let hi = self.ints[0][j + 1] as usize;
            let cut = self.ints[1][lo..hi].partition_point(|&k| k < 521);
            lo..lo + cut
        };
        let a = range(pos as usize);
        for j in (pos as usize + 1..self.ints[0].len() - 1).rev() {
            let b = range(j);
            if self.ints[1][a.clone()] == self.ints[1][b.clone()]
                && self.floats[0][a.clone()] == self.floats[0][b]
            {
                return j as i32;
            }
        }
        pos
    }
}

#[derive(Default, Clone)]
struct Sparse {
    indices: Vec<i32>,
    values: Vec<f32>,
}
impl Sparse {
    fn add(&mut self, i: usize, f: f32) {
        if f != 0. {
            self.indices.push(i as i32);
            self.values.push(f);
        }
    }
    fn flag(&mut self, i: usize, b: bool) {
        if b {
            self.add(i, 1.)
        }
    }
    fn number(&mut self, i: usize, x: f64) {
        self.add(i, numeric(x));
        self.add(i + 1, 1.)
    }
    fn bits(&mut self, start: usize, mut bits: u64) {
        while bits > 0 {
            self.add(start + bits.trailing_zeros() as usize, 1.);
            bits &= bits - 1;
        }
    }
    fn clear(&mut self) {
        self.indices.clear();
        self.values.clear();
    }
}
fn numeric(n: f64) -> f32 {
    (n.abs().ln_1p().copysign(n) / 5.) as f32
}

#[derive(Deserialize)]
struct Schema {
    actions: Vec<(String, Vec<String>)>,
    aliases: HashMap<String, String>,
    mana_values: HashMap<String, f64>,
    traits: HashMap<String, Vec<f32>>,
    unknown_traits: Vec<f32>,
    encoder: Identity,
    local_flags: Vec<String>,
    local_numbers: Vec<String>,
    context_flags: Vec<String>,
    context_numbers: Vec<String>,
    node_counters: Vec<String>,
    decisions: Vec<String>,
    steps: Vec<String>,
    basics: Vec<String>,
    base_role: usize,
    base_local: usize,
    local_scalar_extra: usize,
}
#[derive(Deserialize)]
struct Identity {
    cards: Vec<String>,
}
struct Entry {
    id: i32,
    mv: Option<f64>,
    traits: Sparse,
}
pub struct Direct {
    cards: Vec<Entry>,
    spec: Schema,
    actions: HashMap<String, usize>,
    counter: HashMap<String, usize>,
}
fn flags(
    row: &mut Sparse,
    at: usize,
    data: &Value,
    flags: &[String],
    numbers: &[String],
    extra: Option<&str>,
) {
    for (i, k) in flags.iter().enumerate() {
        let on = match data.get(k) {
            None => extra == Some(k),
            Some(Value::Bool(b)) => *b,
            Some(x) => x.as_f64().is_some_and(|n| n != 0.),
        };
        row.flag(at + i, on)
    }
    for (j, k) in numbers.iter().enumerate() {
        if let Some(x) = data.get(k).and_then(Value::as_f64) {
            row.number(at + flags.len() + 2 * j, x);
        }
    }
}
const E: usize = 253;
fn base(r: &mut Sparse, k: usize, side: usize) {
    r.add(E + k, 1.);
    r.add(E + 8 + side, 1.);
    r.flag(E + 10, k == 0);
}
fn counters(r: &mut Sparse, values: [u64; 5]) {
    for (i, value) in values.into_iter().enumerate() {
        r.number(E + 111 + i * 2, value as f64)
    }
}
fn names(r: &mut Sparse) {
    // Live v6 flattens named counters *before* the base entity features.
    // The named numeric channels are known zero. Magnitudes are encoded
    // in the separate appended node-counter block.
    for i in 0..55 {
        r.add(E + 155 + i * 2, 1.)
    }
}
impl Direct {
    pub fn load(path: &Path) -> Result<Self> {
        let mut spec: Schema = read(path.join("encoder.json"))?;
        if spec.base_role != 521
            || spec.base_local != 1109
            || spec.local_scalar_extra != 162
            || spec.actions.len() != 200
            || spec.context_flags.len() != 71
            || spec.node_counters.len() != 216
            || spec.unknown_traits.len() != 252
            || spec.steps.len() + spec.decisions.len() != 108
        {
            return Err("direct feature schema".into());
        }
        let ids: HashMap<_, _> = spec
            .encoder
            .cards
            .iter()
            .enumerate()
            .map(|(i, k)| (k.as_str(), i as i32 + 1))
            .collect();
        let canonical =
            |name: &'static str| spec.aliases.get(name).map(String::as_str).unwrap_or(name);
        let mut cards: Vec<_> = Card::catalogue()
            .map(|_| Entry {
                id: 0,
                mv: None,
                traits: Sparse::default(),
            })
            .collect();
        for c in Card::catalogue() {
            let name = canonical(c.identity());
            let other = spec.aliases.get(name).map(String::as_str).unwrap_or(name);
            let mut traits = Sparse::default();
            traits.add(0, 1.);
            for (i, &x) in spec
                .traits
                .get(other)
                .unwrap_or(&spec.unknown_traits)
                .iter()
                .enumerate()
            {
                traits.add(i + 1, x)
            }
            cards[c.index()] = Entry {
                id: ids.get(other).copied().unwrap_or(0),
                mv: spec.mana_values.get(name).copied(),
                traits,
            };
        }
        spec.traits = HashMap::new();
        spec.aliases = HashMap::new();
        spec.mana_values = HashMap::new();
        spec.encoder.cards = vec![];
        let actions = spec
            .actions
            .iter()
            .enumerate()
            .map(|(i, x)| (x.0.clone(), i))
            .collect();
        let counter = spec
            .node_counters
            .iter()
            .enumerate()
            .map(|(i, x)| (x.clone(), 532 + i))
            .collect();
        Ok(Self {
            cards,
            spec,
            actions,
            counter,
        })
    }
    fn supported(v: &Observation) -> bool {
        matches!(
            v.decision,
            "priority"
                | "attackers"
                | "blockers"
                | "pay_costs"
                | "targets"
                | "additional_cost"
                | "mana_rollback"
                | "order_triggers"
                | "crew"
                | "cast_costs"
                | "mulligan"
                | "bottom"
                | "spell_mode"
                | "entry_life"
                | "bargain"
                | "kicker"
                | "optional_effect"
        ) && v.search_choice.is_none()
            && v.library_choice.is_none()
            && v.library_selection.is_none()
            && v.players.iter().all(|p| p.other_counters.is_empty())
            && v.step != rustmage::Step::Untap
    }

    /// Lossless key for this projection, prior to allocating a graph. Keep
    /// object ordering, resolved ability metadata, context and all parameters
    /// of the exact filtered menu. Omit revision and unused rules fields.
    /// A reference-only result is never stored under a projected key.
    pub fn key(v: &Observation, actions: &[rustmage::Action]) -> Option<Vec<u8>> {
        use rustmage::Action::*;
        if !Self::supported(v) {
            return None;
        }
        let mut bytes = Vec::with_capacity(768 + 96 * v.objects.len());
        bytes.push(1);
        // Includes every field of policy::metadata that can be populated
        // under supported(). The typed graph reads the remaining fields below.
        serde_json::to_writer(
            &mut bytes,
            &(
                (
                    v.schema,
                    v.viewer,
                    v.actor,
                    v.turn,
                    v.step,
                    v.active,
                    v.decision,
                    v.players.each_ref().map(|p| {
                        (
                            p.life,
                            p.hand_count,
                            p.library_count,
                            p.poison_counters,
                            p.spells_cast_this_turn,
                            p.cards_drawn_this_turn,
                            p.life_lost_this_turn,
                            p.extra_land_plays_remaining,
                            p.mana,
                            p.speed,
                            p.speed_triggered_this_turn,
                        )
                    }),
                ),
                (
                    &v.mana_lots,
                    &v.last_attempt_outcome,
                    &v.exiled_copy_grants,
                    &v.target_counter_removal,
                    &v.mode_choices,
                    &v.cost_choices,
                ),
                (
                    &v.announcing,
                    &v.resolving,
                    &v.mana_payment,
                    &v.attempt,
                    &v.targeting_group,
                    &v.announcing_payment,
                ),
                (
                    &v.stack,
                    &v.waiting_triggers,
                    &v.blocks,
                    actions,
                    v.objects.len(),
                ),
            ),
        )
        .ok()?;
        // Fixed-width scalars avoid formatting every visible permanent at
        // every priority pass. Append one self-delimiting JSON tuple only
        // when the optional cold fields are populated. Never hash padding.
        for o in &v.objects {
            bytes.extend_from_slice(&o.id.to_le_bytes());
            bytes.extend_from_slice(&o.card.index().to_le_bytes());
            bytes.extend_from_slice(&o.kinds.to_le_bytes());
            bytes.extend_from_slice(&o.power.to_le_bytes());
            bytes.extend_from_slice(&o.toughness.to_le_bytes());
            bytes.extend_from_slice(&o.damage.to_le_bytes());
            bytes.extend_from_slice(&[
                o.controller.index() as u8,
                o.zone as u8,
                o.colors,
                u8::from(o.tapped),
                u8::from(o.summoning_sick),
                u8::from(o.attacking),
                u8::from(o.damaged_this_turn),
                u8::from(o.dealt_damage_this_turn),
                u8::from(o.modified),
            ]);
            if o.keywords == rustmage::Keywords::NONE
                && o.counters.is_empty()
                && o.entry_choice.is_none()
                && o.attached_to.is_none()
            {
                bytes.push(0);
            } else {
                bytes.push(1);
                serde_json::to_writer(
                    &mut bytes,
                    &(o.keywords, &o.counters, &o.entry_choice, o.attached_to),
                )
                .ok()?;
            }
        }
        for action in actions {
            match action {
                TapMana { card, .. }
                | TapGrantedMana { card, .. }
                | AnnounceActivate { card, .. }
                | Activate { card, .. }
                | AnnounceMana { card, .. }
                | ActivateMana { card, .. } => {
                    let object = v.objects.iter().find(|o| o.id == *card);
                    serde_json::to_writer(
                        &mut bytes,
                        &object.map(|o| (&o.abilities, &o.granted_subtypes)),
                    )
                    .ok()?;
                }
                SelectTargetCounter { .. } => return None,
                _ => {}
            }
        }
        Some(bytes)
    }

    pub fn graph(&self, v: &Observation, req: &Value) -> Option<Box<Graph>> {
        if !Self::supported(v) {
            return None;
        }
        let choices = req["actions"].as_array()?;
        let mut graph = Box::<Graph>::default();
        let mut r = Sparse::default();
        graph.append(0, &r);
        let actor = v.viewer;
        let mut ids = vec![0i32; 3];
        for side in 0..2 {
            let p = &v.players[actor.index() ^ side];
            r.clear();
            r.add(0, 1.);
            base(&mut r, 0, side);
            counters(&mut r, [0; 5]);
            for (i, x) in [
                p.life as f64,
                p.hand_count as f64,
                p.library_count as f64,
                p.poison_counters as f64,
                p.spells_cast_this_turn as f64,
                p.cards_drawn_this_turn as f64,
                p.life_lost_this_turn as f64,
                p.extra_land_plays_remaining as f64,
            ]
            .into_iter()
            .enumerate()
            {
                r.number(E + 121 + i * 2, x);
            }
            for (i, k) in p.mana.into_iter().enumerate() {
                r.number(E + 137 + i * 2, k as f64);
            }
            names(&mut r);
            r.number(E + 264, p.speed as f64);
            r.number(E + 266, u8::from(p.speed_triggered_this_turn) as f64);
            r.add(
                *self.counter.get("poison")?,
                numeric(p.poison_counters as f64),
            );
            graph.append(0, &r);
        }
        let mut lookup = HashMap::with_capacity(v.objects.len());
        let mut edges = Vec::with_capacity(v.objects.len() + v.blocks.len());
        let mut counts = [
            v.turn as usize,
            v.stack.len(),
            v.waiting_triggers.len(),
            0,
            0,
            0,
            0,
            0,
        ];
        for (i, o) in v.objects.iter().enumerate() {
            let index = i as i32 + 3;
            if lookup.insert(o.id, index).is_some() {
                return None;
            }
            let k = match o.zone {
                Zone::Hand => 1,
                Zone::Battlefield => 2,
                Zone::Graveyard => 3,
                Zone::Exile => 4,
                Zone::Stack => 5,
                Zone::Command => 6,
                _ => return None,
            };
            let side = usize::from(o.controller != actor);
            let land = o.kinds & 2 != 0;
            if side == 0 {
                if k == 1 {
                    counts[3] += 1;
                    counts[4] += usize::from(land);
                    counts[7] += usize::from(o.kinds & 1 != 0);
                }
                if k == 2 {
                    counts[5] += usize::from(land && !o.tapped);
                    counts[6] += usize::from(!land);
                }
            }
            let card = &self.cards[o.card.index()];
            ids.push(card.id);
            r.indices.clone_from(&card.traits.indices);
            r.values.clone_from(&card.traits.values);
            base(&mut r, k, side);
            for (j, on) in [
                o.tapped,
                o.summoning_sick,
                o.attacking,
                o.damaged_this_turn,
                o.dealt_damage_this_turn,
                o.modified,
            ]
            .into_iter()
            .enumerate()
            {
                r.flag(E + 11 + j, on);
            }
            r.bits(E + 17, o.kinds as u64);
            r.bits(E + 33, (o.colors & 63) as u64);
            if o.keywords != rustmage::Keywords::NONE {
                r.bits(E + 39, json!(o.keywords).as_u64()?);
            }
            r.number(E + 103, o.power as f64);
            r.number(E + 105, o.toughness as f64);
            r.number(E + 107, o.damage as f64);
            if let Some(mv) = card.mv {
                r.number(E + 109, mv);
            }
            let c = &o.counters;
            counters(&mut r, [c.plus_one, c.minus_one, c.stun, c.loyalty, c.lore]);
            for j in 0..6 {
                r.add(E + 138 + j * 2, 1.)
            }
            if let Some(choice) = &o.entry_choice
                && let Some(kind) = json!(choice)["BasicLandType"].as_str()
                && let Some(j) = self.spec.basics.iter().position(|s| s == kind)
            {
                r.add(E + 149 + j, 1.);
            }
            names(&mut r);
            r.flag(521 + 7, card.id == 0);
            if !c.is_empty() {
                let mut extra = vec![];
                for pair in json!(c)["named"].as_array().into_iter().flatten() {
                    let mut name = String::new();
                    for (i, ch) in pair[0].as_str()?.chars().enumerate() {
                        if i > 0 && ch.is_uppercase() {
                            name.push('_');
                        }
                        name.extend(ch.to_lowercase());
                    }
                    if let Some(&col) = self.counter.get(&name) {
                        extra.push((col, pair[1].as_f64()?));
                    }
                }
                extra.sort_by_key(|x| x.0);
                for (col, n) in extra {
                    r.add(col, numeric(n));
                }
            }
            graph.append(0, &r);
            edges.push([index, side as i32 + 1, 0]);
        }

        let lookup_id = |id: u32| lookup.get(&id).copied();
        let stack = || v.stack.iter().chain(&v.waiting_triggers);
        for (j, o) in v.objects.iter().enumerate() {
            if let Some(i) = o.attached_to.and_then(|o| lookup_id(o.card)) {
                edges.push([j as i32 + 3, i, 1]);
            }
        }
        let resolve = |target| match target {
            Target::Player(p) => Some(1 + i32::from(p != actor)),
            Target::Card(c) | Target::Spell(c) => lookup_id(c),
            Target::Stack(k) => stack()
                .find(|t| t.id == k)
                .and_then(|p| p.source_identity())
                .and_then(|(o, _)| lookup_id(o.card)),
        };
        // A spell or ability during a staged action supplies default
        // source roles and a separate context identity. A missing source
        // can introduce a new node, which requires the reference codec.
        let pending = v.announcing.as_ref().or(v.resolving.as_ref());
        let mut context_source = 0;
        let mut context_card = None;
        if let Some((src, name)) = pending.and_then(|p| p.source_identity()) {
            context_source = lookup_id(src.card)?;
            context_card = Some(&self.cards[name.index()]);
        }
        for s in stack().chain(pending) {
            let Some(i) = s.source_identity().and_then(|(o, _)| lookup_id(o.card)) else {
                continue;
            };
            for t in &s.targets {
                if let Some(j) = resolve(t.target) {
                    edges.push([i, j, 2]);
                }
            }
        }
        for p in v.stack.windows(2) {
            if let (Some((a, _)), Some((b, _))) = (p[0].source_identity(), p[1].source_identity())
                && let (Some(i), Some(j)) = (lookup_id(a.card), lookup_id(b.card))
            {
                edges.push([i, j, 3]);
            }
        }
        for &(a, b) in &v.blocks {
            if let (Some(i), Some(j)) = (lookup_id(a), lookup_id(b)) {
                edges.push([i, j, 1]);
            }
        }
        edges.sort_unstable();
        edges.dedup();
        graph.ints[10] = edges.into_iter().flatten().collect();
        graph.ints[14] = (0..ids.len() as i32).collect();
        graph.ints[13] = ids;
        graph.ints[18] = vec![v.objects.len() as i32 + 2, 0, 0, context_source];
        let mut roles = vec![-1; v.objects.len() + 3];
        roles[0] = 0;
        for (ci, a) in choices.iter().enumerate() {
            let kind = a["kind"].as_str()?;
            let ki = *self.actions.get(kind)?;
            let fields = &self.spec.actions[ki].1;
            if a.as_object()?.len() != fields.len() + 1
                || !fields.iter().all(|f| a.get(f).is_some())
            {
                return None;
            }
            let id =
                |field: &str| -> Option<i32> { lookup_id(a[field].as_u64()?.try_into().ok()?) };
            let object = |field: &str| -> Option<i32> {
                lookup_id(a[field]["card"].as_u64()?.try_into().ok()?)
            };
            let role = match kind {
                _ if fields.is_empty() => [context_source, 0, 0],
                "PayCosts" | "ChooseOptional" | "ChooseEntryLife" | "ChooseMana"
                | "ChooseManaRollback" | "ChooseMode" | "ChooseCastCost" | "ChooseKicker" => {
                    [context_source, 0, 0]
                }
                "ChooseCrewer" | "ChooseAdditionalCost" | "ChooseHandCard" | "Sacrifice" => [
                    if a["object"].is_null() {
                        context_source
                    } else {
                        object("object")?
                    },
                    0,
                    0,
                ],
                "PutTrigger" => {
                    let k = a["id"].as_u64()?;
                    let (src, _) = stack().find(|t| t.id == k)?.source_identity()?;
                    [lookup_id(src.card)?, 0, 0]
                }
                "ChooseTarget" => [
                    context_source,
                    resolve(Target::deserialize(&a["target"]).ok()?)?,
                    0,
                ],
                "Bottom" => [id("card")?, 0, 0],
                "PlayLand" | "Attack" | "AnnounceCast" | "AnnounceDisguise" | "AnnouncePlot"
                | "AnnounceBack" | "AnnounceAdventure" | "AnnounceFlashback"
                | "AnnounceHarmonize" | "AnnounceMayhem" | "AnnounceOmen" | "AnnouncePlotted"
                | "TapMana" => [id("card")?, 0, 0],
                "AnnounceActivate" | "AnnounceMana" if a["ability"].is_null() => {
                    [id("card")?, 0, 0]
                }
                "TapGrantedMana" => [id("card")?, 0, object("grantor")?],
                "AnnouncePlaneswalkerGrant" => [object("source")?, 0, object("grantor")?],
                "Activate" | "Cast" | "ActivateMana" => {
                    let target = if a["target"].is_null() {
                        0
                    } else {
                        resolve(Target::deserialize(&a["target"]).ok()?)?
                    };
                    [id("card")?, target, 0]
                }
                "Block" => [id("blocker")?, 0, id("attacker")?],
                _ => return None,
            };
            graph.ints[15].extend(role);
            for j in role {
                let code = &mut roles[j as usize];
                if *code < 0 {
                    *code = graph.role(j);
                }
                graph.ints[9].push(*code);
            }
            // The same object can be source, target or grantor. The codec
            // coalesces reference edges and normalizes by the total roles.
            let mut refs = role;
            refs.sort_unstable();
            let live = &refs[refs.partition_point(|&j| j == 0)..];
            for group in live.chunk_by(|a, b| a == b) {
                graph.ints[11].extend([ci as i32, group[0] - 1]);
                graph.floats[3].push(group.len() as f32 / live.len() as f32);
            }
            if ci == 0 {
                graph.ints[18][2] = ki as i32;
            }
            r.clear();
            r.add(ki, 1.);
            if !a["ability"].is_null() {
                r.number(200, a["ability"].as_f64()?);
            }
            if let Some(payment) = a.get("payment") {
                let units = payment.as_array()?;
                if units.len() != 6 {
                    return None;
                }
                for (j, x) in units.iter().enumerate() {
                    r.number(204 + 2 * j, x.as_f64()?);
                }
            }
            for (j, field) in ["pay", "accept"].into_iter().enumerate() {
                if let Some(on) = a.get(field) {
                    r.number(216 + 2 * j, u8::from(on.as_bool()?) as f64);
                }
            }
            for (i, k) in ["plus_one", "minus_one", "stun", "loyalty", "lore"]
                .into_iter()
                .enumerate()
            {
                r.number(220 + i * 2, a["counter_payment"][k].as_f64().unwrap_or(0.));
            }
            if let Some(production) = a["production"].as_array() {
                if production.len() != 6 {
                    return None;
                }
                for (j, x) in production.iter().enumerate() {
                    if let Some(n) = x.as_f64() {
                        r.number(230 + 2 * j, n)
                    }
                }
            }
            if let Some(n) = a["mode"].as_f64() {
                r.number(242, n)
            }
            if let Some(n) = a["clause"].as_f64() {
                r.number(246, n)
            }
            if let Some(keep) = a["keep"].as_bool() {
                r.number(272, u8::from(keep) as f64)
            }
            let pay = a["counter_payment"].get("named");
            if pay.is_some() {
                return None;
            }
            for j in 0..55 {
                r.add(1000 + j * 2, 1.)
            }
            let f = kind.starts_with("Finish").then_some("finish");
            flags(
                &mut r,
                1109,
                &req["extras"][ci],
                &self.spec.local_flags,
                &self.spec.local_numbers,
                f,
            );
            for p in req["semantics"][ci].as_array()? {
                r.add(1271 + p[0].as_u64()? as usize, p[1].as_f64()? as f32);
            }
            graph.append(1, &r);
        }
        r.clear();
        let step = v.step as usize;
        r.add(if step == 0 { 0 } else { step - 1 }, 1.);
        let tag = req["raw_projection"]["decision"]
            .as_str()
            .unwrap_or(v.decision);
        r.add(13 + self.spec.decisions.iter().position(|k| k == tag)?, 1.);
        r.flag(108, actor == v.active);
        r.flag(109, pending.is_some());
        r.flag(110, v.announcing_payment.is_some());
        for (i, val) in counts.into_iter().enumerate() {
            r.number(111 + i * 2, val as f64);
        }
        if let Some(card) = context_card {
            // Entity records have a leading presence flag. The context
            // contains just the 252 static columns without that flag.
            for (&j, &x) in card.traits.indices[1..]
                .iter()
                .zip(&card.traits.values[1..])
            {
                r.add(126 + j as usize, x)
            }
        }
        if let Some(group) = v.targeting_group {
            r.number(379, group as f64)
        }
        if let Some(x) = pending.and_then(|s| s.x) {
            r.number(381, x as f64)
        }
        let kicker = pending
            .and_then(|s| s.cast.as_ref())
            .and_then(|c| c.kicker)
            .unwrap_or(false);
        r.number(383, u8::from(kicker) as f64);
        if let Some(p) = &v.mana_payment {
            for (i, &n) in p.required.iter().chain(&p.available).enumerate() {
                r.number(385 + 2 * i, n as f64);
            }
        }
        flags(
            &mut r,
            409,
            &req["context"],
            &self.spec.context_flags,
            &self.spec.context_numbers,
            Some("state_complete"),
        );
        graph.append(2, &r);
        Some(graph)
    }
}

pub fn compare(a: &crate::encoder::Record, b: &crate::encoder::Record) -> Result<()> {
    for k in [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 18] {
        if matches!(k, 2 | 5 | 8 | 12) {
            let (x, y) = (a.f(k), b.f(k));
            if x != y {
                let i = x
                    .iter()
                    .zip(y)
                    .position(|(u, v)| u != v)
                    .unwrap_or(x.len().min(y.len()));
                return Err(format!(
                    "float buffer {k} at {i}, {:?} vs {:?} column {:?}",
                    x.get(i),
                    y.get(i),
                    if k == 12 { None } else { a.i(k - 1).get(i) }
                ));
            }
        } else {
            let (x, y) = (a.i(k), b.i(k));
            if x != y {
                let i = x
                    .iter()
                    .zip(y)
                    .position(|(u, v)| u != v)
                    .unwrap_or(x.len().min(y.len()));
                return Err(format!(
                    "index buffer {k} at {i}, {:?} vs {:?}",
                    &x[i..(i + 10).min(x.len())],
                    &y[i..(i + 10).min(y.len())]
                ));
            }
        }
    }
    Ok(())
}
