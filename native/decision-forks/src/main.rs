//! Trusted audit. Search receives the actor projection and an independent prior.
//! The live match follows an identical deterministic baseline regardless of score.

use patchwork_decision_forks::{Sampler, search};
use rustmage::{
    Action, Card, Config, DecisionKind, DeckRules, Error, Game, OBSERVATION_SCHEMA, Player,
    SEARCH_POSITION_VERSION, SearchGame, policy,
};
use serde::Deserialize;
use serde_json::{Value, json};
use std::collections::BTreeMap;

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Scenario {
    live: Config,
    /// Public, independent deck hypotheses indexed by the owner of the deck.
    priors: [Vec<Card>; 2],
}

fn fixture() -> Scenario {
    let plains = [vec![Card::Plains; 4], vec![Card::Forest; 4]].concat();
    let islands = [vec![Card::Island; 4], vec![Card::Mountain; 4]].concat();
    let priors = [plains, islands];
    let live = Config {
        decks: priors.clone().map(|mut cards| {
            cards.reverse();
            cards
        }),
        seed: 42,
        starting_player: Player::P0,
        deck_rules: DeckRules::Freeform,
    };
    Scenario { live, priors }
}

fn verify(scenario: Scenario) -> Result<Value, String> {
    let mut baseline = Game::new(scenario.live.clone()).map_err(|e| e.to_string())?;
    let mut live = SearchGame::new(scenario.live).map_err(|e| e.to_string())?;
    let mut counts = BTreeMap::<DecisionKind, usize>::new();
    let mut seats = [0_usize; 2];
    let mut forced = 0;
    let mut worlds = 0;
    while let Some(actor) = baseline.actor() {
        let revision = baseline.revision();
        if revision >= 10_000 {
            return Err("decision limit reached before terminal".into());
        }
        let kind = baseline.decision_kind().ok_or("terminal at a decision")?;
        let context = || format!("revision {revision}, {actor:?}, {kind:?}");
        let before = live.snapshot();
        let root = live
            .search_position(actor, revision)
            .map_err(|e| format!("{} projection failed: {e:?}", context()))?;
        let sampler = Sampler::new(&root, &scenario.priors[actor.other().index()])
            .map_err(|e| format!("{} sampling failed: {e}", context()))?;
        let advice = search(&root, [101, 202].map(|seed| sampler.propose(seed)), &[], 2)
            .map_err(|e| format!("{} search failed: {e}", context()))?;
        if live.snapshot() != before {
            return Err(format!("{} search changed live state", context()));
        }

        let actions = baseline.legal_actions();
        let index = policy::smoke_index(&baseline, &actions);
        let action = actions[index].clone();
        baseline.apply(actor, action).map_err(|e| e.to_string())?;
        live.apply_index(actor, revision, index)
            .map_err(|e| e.to_string())?;
        if [Player::P0, Player::P1]
            .into_iter()
            .any(|p| json!(live.game().observe(p)) != json!(baseline.observe(p)))
            || json!(live.game().legal_action_space()) != json!(baseline.legal_action_space())
        {
            return Err(format!("{} raw and indexed dispatch diverged", context()));
        }
        let after = live.snapshot();
        if advice.submit(&mut live) != Err(Error::StaleRevision) || live.snapshot() != after {
            return Err(format!(
                "{} stale advice was not rejected atomically",
                context()
            ));
        }
        *counts.entry(kind).or_default() += 1;
        seats[actor.index()] += 1;
        forced += usize::from(actions.iter().filter(|a| **a != Action::Concede).count() == 1);
        worlds += advice.worlds();
    }
    Ok(json!({
        "search_position_version": SEARCH_POSITION_VERSION,
        "observation_schema": OBSERVATION_SCHEMA,
        "decisions": baseline.revision(),
        "by_seat": seats,
        "by_kind": counts,
        "forced": forced,
        "worlds": worlds,
        "outcome": baseline.outcome(),
    }))
}

fn main() -> Result<(), String> {
    let scenario = match std::env::args_os().nth(1) {
        None => fixture(),
        Some(path) => serde_json::from_slice(&std::fs::read(path).map_err(|e| e.to_string())?)
            .map_err(|e| e.to_string())?,
    };
    println!("{}", verify(scenario)?);
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn shadow_every_revision() {
        let result = verify(fixture()).unwrap();
        assert!(result["forced"].as_u64().unwrap() > 0);
        for i in 0..2 {
            assert!(result["by_seat"][i].as_u64().unwrap() > 0);
        }
        assert_eq!(result["worlds"], result["decisions"].as_u64().unwrap() * 2);
        assert!(!result["outcome"].is_null());
    }
}
