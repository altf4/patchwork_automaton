//! Weighted families, uniform captured variants within a family, then a
//! matched four-game block. Policy seat and starting player vary independently.
//! The schedule belongs to the harness and is never passed to search.
use crate::{
    Result,
    net::json,
    rng::{Rng, stream},
};
use rustmage::{Card, Config, DeckRules, Game, Player};
use serde::{Deserialize, Serialize};
use std::path::Path;

#[derive(Deserialize)]
struct Entry {
    name: Card,
    quantity: usize,
}
#[derive(Deserialize)]
struct Variant {
    id: String,
    mainboard: Vec<Entry>,
}
#[derive(Deserialize)]
struct Family {
    id: String,
    weight: u64,
    variants: Vec<Variant>,
}
#[derive(Deserialize)]
pub struct Catalog {
    #[serde(default)]
    pub unseen_game_one: bool,
    families: Vec<Family>,
}

#[derive(Clone, Serialize, Deserialize)]
pub struct Deal {
    pub seed: u64,
    pub starting_player: Player,
    pub deck_variants: [String; 2],
    pub decks: [String; 2],
    pub learner_seat: usize,
    pub index: usize,
    pub block_id: usize,
}

pub fn seat(i: usize) -> Player {
    [Player::P0, Player::P1][i]
}

impl Catalog {
    pub fn recipe(&self) -> &'static str {
        if self.unseen_game_one {
            "held-out game-one registrations outside the bank, frequency-weighted, two seats by both starters"
        } else {
            "weighted families, uniform recorded variants, two seats by both starters"
        }
    }
    pub fn read(path: &Path) -> Result<Self> {
        let c: Self = json(path)?;
        if c.families.is_empty()
            || c.families
                .iter()
                .any(|f| f.variants.is_empty() || f.weight == 0)
        {
            return Err("invalid catalog".into());
        }
        Ok(c)
    }
    pub(crate) fn deck(&self, f: &str, id: &str) -> Result<Vec<Card>> {
        let v = self
            .families
            .iter()
            .find(|x| x.id == f)
            .ok_or("unknown family")?
            .variants
            .iter()
            .find(|x| x.id == id)
            .ok_or("unknown variant")?;
        Ok(v.mainboard
            .iter()
            .flat_map(|e| std::iter::repeat_n(e.name, e.quantity))
            .collect())
    }
    // Offline only. Include every registered variant, even those that did
    // not happen to be sampled. The schedule itself never consults the bank.
    pub(crate) fn coverage(
        &self,
        bank: &crate::bank::Bank,
        lists: &std::collections::HashSet<Vec<crate::reader::Id>>,
    ) -> Result<serde_json::Value> {
        use std::collections::HashSet;
        let mut names = HashSet::new();
        let mut distinct = HashSet::new();
        let mut variants = 0usize;
        let mut covered = 0usize;
        let mut unknown_names = 0usize;
        let mut weight = 0.0;
        let mut in_bank = 0.0;
        for family in &self.families {
            if !names.insert(&family.id) {
                return Err("ambiguous family id".into());
            }
            let mut ids = HashSet::new();
            let mut hits = 0;
            for variant in &family.variants {
                if !ids.insert(&variant.id) {
                    return Err("ambiguous main id within family".into());
                }
                let mut key: Vec<_> = variant
                    .mainboard
                    .iter()
                    .flat_map(|entry| {
                        std::iter::repeat_n(bank.physical(entry.name), entry.quantity)
                    })
                    .collect();
                key.sort_unstable();
                unknown_names += usize::from(key.iter().any(|&id| id < 4));
                hits += usize::from(lists.contains(&key));
                distinct.insert(key);
            }
            variants += family.variants.len();
            covered += hits;
            weight += family.weight as f64;
            in_bank += family.weight as f64 * (hits as f64 / family.variants.len() as f64);
        }
        Ok(serde_json::json!({
            "families":names.len(), "variants":variants, "exact_matches":covered,
            "variants_with_unsupported_names":unknown_names,
            "distinct_reader_inventories":distinct.len(),
            "registration_probability_in_bank":in_bank / weight
        }))
    }
    pub fn start(&self, d: &Deal) -> Result<(Game, [Vec<Card>; 2])> {
        let decks = [
            self.deck(&d.decks[0], &d.deck_variants[0])?,
            self.deck(&d.decks[1], &d.deck_variants[1])?,
        ];
        let config = Config {
            decks: decks.clone(),
            seed: d.seed,
            starting_player: d.starting_player,
            deck_rules: DeckRules::Constructed,
        };
        let g = Game::new_with_proposal_affordability(config)
            .map_err(|e| format!("initial game {e:?}"))?;
        Ok((g, decks))
    }
    pub fn sample(&self, experiment: u64, n: usize) -> Vec<Deal> {
        let total = self.families.iter().map(|x| x.weight).sum::<u64>();
        let mut out = Vec::with_capacity(n * 4);
        for block in 0..n {
            let seed = stream(experiment, block as u64);
            let pair = [0, 1].map(|i| {
                let mut rng = Rng::seeded(stream(seed, 0x6465636b + i) as u128);
                let mut ticket = rng.index(total as usize) as u64;
                let f = self
                    .families
                    .iter()
                    .find(|f| {
                        if ticket < f.weight {
                            true
                        } else {
                            ticket -= f.weight;
                            false
                        }
                    })
                    .unwrap();
                (
                    f.id.clone(),
                    f.variants[rng.index(f.variants.len())].id.clone(),
                )
            });
            for starter in [0, 1] {
                for learner_seat in [0, 1] {
                    out.push(Deal {
                        index: out.len(),
                        block_id: block,
                        seed,
                        starting_player: seat(starter),
                        learner_seat,
                        decks: pair.each_ref().map(|p| p.0.clone()),
                        deck_variants: pair.each_ref().map(|p| p.1.clone()),
                    });
                }
            }
        }
        out
    }
}
