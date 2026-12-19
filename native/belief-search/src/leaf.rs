//! Seat-relative outcome features. Only outcome collection and simulated
//! leaves may join both views. No action selector consumes this type.
use crate::{
    Result,
    net::{Weights, json},
    policy::Policy,
    schedule::seat,
};
use rustmage::{Card, Game, Keywords as K, Observation, Step, Zone};
use serde::Deserialize;
use std::{collections::HashMap, path::Path};

const TRAITS: [&str; 24] = [
    "type.land",
    "type.creature",
    "type.instant",
    "type.sorcery",
    "type.artifact",
    "type.enchantment",
    "type.planeswalker",
    "effect.damage",
    "effect.draw",
    "effect.destroy",
    "effect.exile",
    "effect.bounce",
    "effect.counter_spell",
    "effect.token",
    "effect.buff",
    "effect.gain_life",
    "effect.mana",
    "keyword.flying",
    "keyword.haste",
    "keyword.flash",
    "keyword.lifelink",
    "mana_value_scaled",
    "effect.discard",
    "effect.tap",
];
const GROUP: usize = 40;
const BOARD: usize = 64;
const STACK: usize = BOARD + GROUP;
pub const HAND: usize = STACK + GROUP;
pub const WIDTH: usize = HAND + GROUP;
pub type Pair = [[f32; WIDTH]; 2];

#[derive(Deserialize)]
struct Features {
    names: Vec<String>,
    traits: Vec<String>,
}
#[derive(Deserialize)]
struct Codec {
    encoder: Identities,
    aliases: HashMap<String, String>,
}
#[derive(Deserialize)]
struct Identities {
    cards: Vec<String>,
}

pub struct Projection {
    table: Vec<[f32; GROUP]>,
}

fn flag(x: bool) -> f32 {
    u8::from(x) as f32
}

pub fn boundary(v: &Observation) -> bool {
    v.outcome.is_none()
        && v.decision == "priority"
        && v.attempt.is_none()
        && v.announcing.is_none()
        && v.waiting_triggers.is_empty()
        && v.resolving.is_none()
        && v.player_control.is_none()
}

impl Projection {
    pub fn load(dir: &Path, w: &mut Weights, p: &Policy) -> Result<Self> {
        let features: Features = json(dir.join("bank.json"))?;
        let codec: Codec = json(dir.join("encoder.json"))?;
        let ids: HashMap<_, _> = codec
            .encoder
            .cards
            .iter()
            .enumerate()
            .map(|(i, s)| (s.as_str(), i + 1))
            .collect();
        let bank: HashMap<_, _> = features
            .names
            .iter()
            .enumerate()
            .map(|(i, s)| (s.as_str(), i))
            .collect();
        let cols = TRAITS
            .iter()
            .map(|&k| {
                features
                    .traits
                    .iter()
                    .position(|s| s == k)
                    .ok_or_else(|| format!("trait {k}"))
            })
            .collect::<Result<Vec<_>>>()?;
        let rows = w.rows::<253>("traits")?;
        if rows.len() != bank.len() || p.actor.identity.len() != ids.len() + 1 {
            return Err("leaf table shape".into());
        }
        // Children train the actor's lookup table independently. The value
        // model must continue seeing the embeddings it was fitted with.
        let frozen = dir.join("leaf-identity.f32");
        let manifest: serde_json::Value = json(dir.join("manifest.json"))?;
        let rows_id;
        let identity = if manifest.get("rl").is_some() {
            if crate::assets::digest(&frozen)?
                != "5f56ce3eb580486a2705c5bfe1174ea15fc7a7898833a40d4412d8a71dff852c"
            {
                return Err("wrong Control evaluator embedding table".into());
            }
            let bytes = std::fs::read(&frozen).map_err(crate::io)?;
            if bytes.len() != p.actor.identity.len() * 64 {
                return Err("invalid leaf embeddings".into());
            }
            rows_id = bytes
                .as_chunks::<64>()
                .0
                .iter()
                .map(|row| {
                    std::array::from_fn(|j| {
                        f32::from_le_bytes(row[j * 4..j * 4 + 4].try_into().unwrap())
                    })
                })
                .collect::<Vec<[f32; 16]>>();
            &rows_id
        } else {
            &p.actor.identity
        };
        let mut table = vec![[0.; GROUP]; Card::catalogue().len()];
        for c in Card::catalogue() {
            let o = &mut table[c.index()];
            let canon = codec
                .aliases
                .get(c.identity())
                .map_or(c.identity(), String::as_str);
            if let Some(row) = bank.get(c.name()).or_else(|| bank.get(canon)) {
                for (i, &j) in cols.iter().enumerate() {
                    o[i] = rows[*row][j];
                }
            }
            if let Some(id) = ids.get(canon) {
                o[TRAITS.len()..].copy_from_slice(&identity[*id]);
            }
        }
        Ok(Self { table })
    }
    fn add(&self, v: &mut [f32; WIDTH], group: usize, c: Card) {
        for (x, t) in v[group..group + GROUP]
            .iter_mut()
            .zip(&self.table[c.index()])
        {
            *x += t;
        }
    }

    /// Natural outcomes for fitting, or a completed hypothetical world. No
    /// library identities are ever used. The visible model masks one hand.
    pub fn pair(&self, g: &Game, v: &Observation) -> Pair {
        let other = g.observe(v.viewer.other());
        let mut x = [[0f32; WIDTH]; 2];
        for view in [v, &other] {
            for o in &view.objects {
                if o.owner == view.viewer && o.zone == Zone::Hand {
                    self.add(&mut x[o.owner.index()], HAND, o.card);
                }
            }
        }
        for o in &v.objects {
            if o.zone == Zone::Graveyard {
                x[o.owner.index()][11] += 1.;
                continue;
            }
            if o.zone != Zone::Battlefield {
                continue;
            }
            let a = &mut x[o.controller.index()];
            if !v
                .face_down_permanents
                .iter()
                .any(|p| p.object == o.reference)
            {
                self.add(a, BOARD, o.card);
            }
            let up = !o.tapped;
            if o.kinds & 2 != 0 {
                a[2] += 1.;
                a[7] += flag(up);
            }
            if o.kinds & 1 == 0 {
                a[8] += flag(o.kinds & 2 == 0);
                continue;
            }
            let kw = |k| o.keywords.contains(k);
            let power = (o.power as f32).max(0.) * (1. + flag(kw(K::DOUBLE_STRIKE)));
            let tough = (o.toughness as f32).max(0.);
            let ready = up && (!o.summoning_sick || kw(K::HASTE)) && !kw(K::DEFENDER);
            let block = up && !kw(K::CANT_BLOCK);
            a[3] += 1.;
            a[4] += power;
            a[5] += tough;
            a[6] += power * flag(o.attacking);
            a[14] += power * flag(kw(K::FLYING));
            a[15] += power * flag(kw(K::HASTE));
            a[16] += power * flag(kw(K::LIFELINK));
            a[17] += power * flag(kw(K::TRAMPLE));
            a[18] += flag(kw(K::DEATHTOUCH));
            a[19] += power * flag(kw(K::FLYING) || kw(K::CANT_BE_BLOCKED) || kw(K::MENACE));
            a[20] += power * flag(up);
            a[21] += power * flag(ready);
            a[22] += flag(ready);
            a[23] += flag(block);
            a[24] += flag(block && (kw(K::FLYING) || kw(K::REACH)));
            a[25] += flag(o.attacking);
            a[26] += o.damage as f32;
            a[27] = a[27].max(power);
            a[28] = a[28].max(tough);
            a[29] += o.counters.plus_one as f32;
            a[57] += flag(kw(K::INDESTRUCTIBLE));
            a[58] += power * flag(kw(K::CANT_BE_BLOCKED));
            a[59] += power
                * flag(o.attacking && !v.blocks.iter().any(|&(_, attacker)| attacker == o.id));
            a[60] += power * flag(block);
            a[61] += tough * flag(block);
            a[62] += flag(kw(K::VIGILANCE));
        }
        for packet in &v.stack {
            let a = &mut x[packet.controller.index()];
            a[30] += 1.;
            if let Some((id, c)) = packet.source_identity()
                && !v.face_down_spells.iter().any(|p| p.object == id)
            {
                self.add(a, STACK, c);
            }
        }
        for i in 0..2 {
            let p = &v.players[i];
            let rival = v.players[1 - i].life as f32;
            let blocks = x[1 - i][23];
            let reach = x[1 - i][24];
            let a = &mut x[i];
            a[0] = p.life as f32;
            a[1] = p.hand_count as f32;
            a[9] = p.mana.iter().map(|&k| k as f32).sum();
            a[10] = p.library_count as f32;
            a[12] = p.poison_counters as f32;
            a[13] = flag(p.lands_entered_this_turn == 0);
            a[31] = flag(v.active == seat(i));
            a[32] = flag(v.actor == Some(seat(i)));
            a[33] = v.turn as f32;
            a[34] = p.lands_entered_this_turn as f32;
            a[35] = p.spells_cast_this_turn as f32;
            a[36] = p.life_lost_this_turn as f32;
            a[37] = flag(p.life <= 5);
            a[38] = flag(p.life <= 10);
            a[39] = flag(p.library_count <= 5);
            a[40] = flag(a[21] >= rival && blocks == 0.);
            a[41] = flag(a[14] >= rival && reach == 0.);
            a[42] = flag(a[4] >= rival);
            a[43 + v.step as usize] = 1.;
            a[63] =
                flag(a[59] >= rival && matches!(v.step, Step::Blockers | Step::FirstStrikeDamage));
            for n in a {
                *n = n.clamp(-100., 250.);
            }
        }
        x
    }
}
