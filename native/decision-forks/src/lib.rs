//! Patchwork's rules-only search adapter for RustMage decision forks v1.
//! Only the host and Recommendation::submit touch a live SearchGame.

mod sample;

use rustmage::{
    Action, Error, Game, Hypothesis, OBSERVATION_SCHEMA, Outcome, Player, SEARCH_POSITION_VERSION,
    SearchGame, SearchPosition, policy,
};
pub use sample::Sampler;

const _: () = assert!(SEARCH_POSITION_VERSION == 1 && OBSERVATION_SCHEMA == 256);

/// A selected raw action bound to the complete evidence at search time.
pub struct Recommendation {
    position: SearchPosition,
    action: Action,
    total: i128,
    worlds: usize,
}

impl Recommendation {
    pub fn action(&self) -> &Action {
        &self.action
    }

    pub fn total(&self) -> i128 {
        self.total
    }

    pub fn worlds(&self) -> usize {
        self.worlds
    }

    /// Validate the actor, revision and evidence again, even for singleton menus.
    pub fn submit(&self, live: &mut SearchGame) -> Result<(), Error> {
        live.apply_at(&self.position, self.action.clone())
    }
}

/// Score every indexed non-concession choice and any extra raw actions, such as
/// unlisted X values. The caller chooses the hypotheses and simulation seeds.
/// Return an error on any import or dispatch mismatch, without a policy fallback.
pub fn search(
    position: &SearchPosition,
    samples: impl IntoIterator<Item = (Hypothesis, u64)>,
    extra: &[Action],
    horizon: usize,
) -> Result<Recommendation, String> {
    let actor = position.viewer();
    let mut moves = Vec::new();
    let mut worlds = 0;
    for (hypothesis, seed) in samples {
        let world = SearchGame::from_hypothesis(position, hypothesis, seed)
            .map_err(|e| format!("import world {worlds} failed: {e:?}"))?;
        let game = world.game();
        if worlds == 0 {
            let mut actions = game.legal_actions();
            // Put the smoke policy's move first to break ties deterministically.
            if actions.is_empty() {
                return Err("no indexed action at a decision".into());
            }
            let preferred = policy::smoke_index(game, &actions);
            actions.swap(0, preferred);
            for action in extra {
                if !actions.contains(action) {
                    actions.push(action.clone());
                }
            }
            let forced_concession = actions.len() == 1;
            moves.extend(
                actions
                    .into_iter()
                    .filter(|x| forced_concession || *x != Action::Concede)
                    .map(|action| (action, 0_i128)),
            );
        }
        for (action, total) in &mut moves {
            let mut child = game.clone();
            child
                .apply(actor, action.clone())
                .map_err(|e| format!("root dispatch failed: {e}"))?;
            *total += rollout(child, actor, horizon).map_err(|e| format!("rollout failed: {e}"))?;
        }
        worlds += 1;
    }
    let (action, total) = moves
        .into_iter()
        .rev()
        .max_by_key(|(_, total)| *total)
        .ok_or("search requires at least one sampled world and action")?;
    Ok(Recommendation {
        position: position.clone(),
        action,
        total,
        worlds,
    })
}

fn rollout(mut child: Game, viewer: Player, horizon: usize) -> Result<i128, Error> {
    let mut actions = Vec::new();
    for _ in 0..horizon {
        let Some(actor) = child.actor() else { break };
        child.legal_actions_into(&mut actions);
        let index = policy::smoke_index(&child, &actions);
        child.apply(actor, actions[index].clone())?;
    }
    Ok(match child.outcome() {
        Some(Outcome::Winner(p)) if p == viewer => 1000,
        Some(Outcome::Winner(_)) => -1000,
        Some(Outcome::Draw) => 0,
        None => {
            let players = child.observe(viewer).players;
            players[viewer.index()]
                .life
                .saturating_sub(players[viewer.other().index()].life)
                .clamp(-999, 999)
        }
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use rustmage::{Card, Config, DeckRules};

    fn game(opponent: Vec<Card>) -> SearchGame {
        SearchGame::new(Config {
            decks: [vec![Card::Forest; 8], opponent],
            seed: 99,
            starting_player: Player::P0,
            deck_rules: DeckRules::Freeform,
        })
        .unwrap()
    }

    #[test]
    fn hidden_deal_does_not_select_a_move_and_restore_invalidates_it() {
        let mut live = game(vec![Card::Swamp; 8]);
        let other = game(vec![Card::Plains; 8]);
        let first = live.search_position(Player::P0, 0).unwrap();
        let second = other.search_position(Player::P0, 0).unwrap();
        assert!(first == second);
        let prior = [vec![Card::Mountain; 4], vec![Card::Island; 4]].concat();
        let plan = |root: &SearchPosition| {
            let sampler = Sampler::new(root, &prior).unwrap();
            search(root, [101, 202].map(|seed| sampler.propose(seed)), &[], 4).unwrap()
        };
        let a = plan(&first);
        let b = plan(&second);
        assert_eq!(a.action(), b.action());
        assert_eq!(a.total(), b.total());
        let saved = live.snapshot();
        a.submit(&mut live).unwrap();
        live.restore(&saved).unwrap();
        let before = live.game().snapshot();
        assert_eq!(a.submit(&mut live), Err(Error::StaleRevision));
        assert_eq!(live.game().snapshot(), before);
    }

    #[test]
    fn sampled_private_hands_vary_at_the_same_root() {
        let root = game(vec![Card::Swamp; 8])
            .search_position(Player::P0, 0)
            .unwrap();
        let prior = [vec![Card::Mountain; 4], vec![Card::Island; 4]].concat();
        assert!(Sampler::new(&root, &prior[..7]).is_err());
        let sampler = Sampler::new(&root, &prior).unwrap();
        let [a, b] = [101, 202].map(|seed| {
            let (hypothesis, simulation) = sampler.propose(seed);
            let world = SearchGame::from_hypothesis(&root, hypothesis, simulation).unwrap();
            world
                .game()
                .observe(Player::P1)
                .objects
                .into_iter()
                .map(|o| (o.id, o.card))
                .collect::<Vec<_>>()
        });
        assert_ne!(a, b);
        assert!(a.iter().chain(&b).all(|(_, card)| prior.contains(card)));
    }
}
