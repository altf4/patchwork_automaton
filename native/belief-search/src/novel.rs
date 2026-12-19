//! Construct a *second*, out-of-bank evaluation population. Only the
//! offline scheduler receives these lists. Never expand the belief bank.
//! Keep anonymous game-one roster frequencies and discard recording IDs.
use crate::{
    Result,
    assets::{digest, manifest},
    bank::Bank,
    calibration::Matrix,
    io,
    net::json as read,
    reader::{Id, VOCAB},
    schedule::Catalog,
};
use rustmage::{Config, DeckRules, Game, Player};
use serde_json::{Value, json};
use std::{
    collections::{BTreeMap, HashSet},
    fs,
    path::Path,
};

const PARTITION: &str = "7951be75eb95926bdfdfbdb43a54f4fc0f9004d0e5b4be9fa06ee42c8a24f181";

pub fn catalog(dir: &Path, pack: &Path, out: &Path) -> Result<()> {
    let receipt: Value = read(pack.join("packed.json"))?;
    let meta = manifest(dir)?;
    if receipt["version"] != 2
        || receipt["split_sha256"] != PARTITION
        || meta["training_signature"]["vocab"] != receipt["vocab_sha256"]
        || receipt["hashes"]["games"] != digest(&pack.join("games.npy"))?
        || receipt["hashes"]["decks"] != digest(&pack.join("decks.npy"))?
    {
        return Err("wrong inventory pack, vocabulary or match partition".into());
    }
    let bank = Bank::load(dir)?;
    let blocked: HashSet<Vec<_>> = bank
        .decks
        .iter()
        .map(|d| {
            let mut key = d.items.clone();
            key.sort_unstable();
            key
        })
        .collect();
    let games = Matrix::<7>::open(pack, "games", 4)?.all()?;
    let decks = Matrix::<2>::open(pack, "decks", 2)?.all()?;
    let mut seen = HashSet::new();
    let mut holdout = BTreeMap::<Vec<(Id, u16)>, u64>::new();
    let mut at = 0;
    for [_, _, split, game, _, _, len] in games {
        if !(0..=2).contains(&split) || len <= 0 || at + len as usize > decks.len() {
            return Err("bad inventory span".into());
        }
        let mut key = Vec::with_capacity(len as usize);
        for &[id, n] in &decks[at..at + len as usize] {
            if id < 4 || id as usize >= VOCAB || !(1..=256).contains(&n) {
                return Err("bad physical copy count".into());
            }
            key.push((id as Id, n as u16));
        }
        at += len as usize;
        key.sort_unstable();
        if key.windows(2).any(|w| w[0].0 == w[1].0) {
            return Err("duplicate inventory item".into());
        }
        if split != 2 {
            seen.insert(key);
        } else if game == 1 {
            *holdout.entry(key).or_default() += 1;
        }
    }
    if at != decks.len() {
        return Err("trailing inventory rows".into());
    }
    let mut families = Vec::new();
    let mut counts = BTreeMap::<&str, u64>::new();
    let mut sizes = BTreeMap::<usize, u64>::new();
    let unique = holdout.len();
    let total: u64 = holdout.values().sum();
    for (key, weight) in holdout {
        if blocked.contains(&key) {
            *counts.entry("in_bank").or_default() += weight;
            continue;
        }
        if seen.contains(&key) {
            *counts.entry("other_fit_or_validation").or_default() += weight;
            continue;
        }
        let mut cards = Vec::new();
        let mut mainboard = Vec::new();
        for &(id, amount) in &key {
            let card = bank.card(id)?;
            if bank.physical(card) != id {
                return Err("ambiguous name in physical inventory".into());
            }
            cards.extend(std::iter::repeat_n(card, usize::from(amount)));
            mainboard.push(json!({"name":card,"quantity":amount}));
        }
        let size = cards.len();
        if Game::new_with_proposal_affordability(Config {
            decks: [cards.clone(), cards],
            seed: 42,
            starting_player: Player::P0,
            deck_rules: DeckRules::Standard,
        })
        .is_err()
        {
            *counts.entry("not_admitted").or_default() += weight;
            continue;
        }
        *sizes.entry(size).or_default() += weight;
        *counts.entry("retained").or_default() += weight;
        let id = format!("main-{:05}", families.len());
        families
            .push(json!({"id":id,"weight":weight,"variants":[{"id":id,"mainboard":mainboard}]}));
    }
    if families.is_empty() || counts.values().sum::<u64>() != total {
        return Err("empty or incomplete out-of-bank panel".into());
    }
    fs::create_dir(out).map_err(io)?;
    let path = out.join("catalog.json");
    fs::write(
        &path,
        serde_json::to_vec(&json!({"unseen_game_one":true,"families":families})).unwrap(),
    )
    .map_err(io)?;
    let sets = Catalog::read(&path)?;
    let result = json!({
        "pack":digest(&pack.join("packed.json"))?, "bank":meta["files"]["bank.json"],
        "catalog":digest(&path)?, "partition":PARTITION, "policy":sets.recipe(),
        "test_game_ones":total, "distinct_before_filter":unique, "counts":counts,
        "distinct":families.len(), "sizes":sizes, "rules":"Standard",
        "exclusions":"Exact reader main, any training or validation roster in the pack, then failed Standard admission"
    });
    fs::write(
        out.join("result.json"),
        serde_json::to_vec_pretty(&result).unwrap(),
    )
    .map_err(io)?;
    println!("{result}");
    Ok(())
}
