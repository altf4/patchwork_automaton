//! A Servo choice, expanded into ordinary RustMage declarations. Only the
//! acting seat's legal attacks on the defending player are candidates.
use crate::{Result, direct::Graph, encoder::Record};
use rustmage::{Action, CardId, Game, Observation, Player};
use std::collections::HashMap;

#[derive(Clone)]
pub(crate) struct AttackAll {
    pub cards: Vec<CardId>,
    pub first: usize,
}

impl AttackAll {
    pub fn plan(g: &Game, v: &Observation, actions: &[Action], remaining: u32) -> Option<Self> {
        if v.decision != "attackers"
            || !v.attackers.is_empty()
            || v.actor != Some(v.viewer)
            || v.active != v.viewer
            || g.revision() != v.revision
        {
            return None;
        }
        let mut attacks = actions.iter().enumerate().filter_map(|(j, a)| match a {
            Action::Attack { .. } => Some(j),
            _ => None,
        });
        let first = attacks.next()?;
        attacks.next()?;
        // A legal first attacker doesn't imply that the whole group is
        // legal. Stage the full draft on a disposable copy. Large boards
        // can expose further attackers only after the first page is used.
        let mut draft = g.clone();
        let mut cards = Vec::new();
        let mut page = Vec::new();
        let mut options = actions;
        loop {
            let before = cards.len();
            for a in options {
                if let Action::Attack { card } = a {
                    if cards.len() + 2 > remaining as usize {
                        return None;
                    }
                    draft.apply(v.viewer, a.clone()).ok()?;
                    cards.push(*card);
                }
            }
            if cards.len() == before {
                return options
                    .contains(&Action::FinishAttackers)
                    .then_some(Self { cards, first });
            }
            draft.legal_actions_into(&mut page);
            options = &page;
        }
    }

    // The last row is a separately scored group. Preserve its count and
    // the native attack indices in the graph for exact proposal replay.
    pub fn encode<'a>(
        &self,
        v: &Observation,
        actions: &[Action],
        record: Record<'a>,
    ) -> Result<Record<'a>> {
        let mut graph = match record {
            Record::Direct(g) => g,
            Record::Reference(r) => {
                let mut g = Box::<Graph>::default();
                for k in [0, 1, 3, 4, 6, 7, 9, 10, 11, 13, 14, 15, 18] {
                    g.ints[k].extend_from_slice(r.i(k));
                }
                for (dst, k) in g.floats.iter_mut().zip([2, 5, 8, 12]) {
                    dst.extend_from_slice(r.f(k));
                }
                g
            }
        };
        let ci = (graph.ints[9].len() / 3) as i32;
        // v6 edge destinations are zero-based, with the players first.
        let nodes: HashMap<_, _> = v
            .objects
            .iter()
            .enumerate()
            .map(|(i, o)| (o.id, i as i32 + 2))
            .collect();
        let weight = 1. / self.cards.len() as f32;
        for id in &self.cards {
            let node = *nodes.get(id).ok_or("missing_attack_all_node")?;
            graph.ints[11].extend([ci, node]);
            graph.floats[3].push(weight);
        }
        graph.ints[9].extend([0; 3]);
        graph.ints[15].extend([0; 3]);
        // Empty local bag and role placeholders keep one row per choice.
        graph.ints[3].push(graph.ints[4].len() as i32);
        if actions.len() != ci as usize {
            return Err("attack_all_menu_size".into());
        }
        graph.ints[18].extend([crate::actor::ATTACK_ALL_TAG, self.cards.len() as i32]);
        graph.ints[18].extend(
            actions
                .iter()
                .enumerate()
                .filter_map(|(i, a)| matches!(a, Action::Attack { .. }).then_some(i as i32)),
        );
        crate::actor::attack_group(&graph.ints[18], actions.len() + 1)?;
        Ok(Record::Direct(graph))
    }

    pub fn after_first(&self, actor: Player, revision: u64) -> PendingAttack {
        PendingAttack {
            actor,
            revision: revision + 1,
            cards: self.cards.clone(),
            next: 1,
        }
    }
}

#[derive(Clone)]
pub(crate) struct PendingAttack {
    actor: Player,
    revision: u64,
    cards: Vec<CardId>,
    next: usize,
}

impl PendingAttack {
    // An unexpected revision or a changed legal menu must never silently
    // turn the finish into a synthetic cancel or dispatch a stale attack.
    pub fn advance(&mut self, v: &Observation, actions: &mut Vec<Action>) -> Result<bool> {
        let action = self
            .cards
            .get(self.next)
            .map_or(Action::FinishAttackers, |&card| Action::Attack { card });
        if v.viewer != self.actor
            || v.revision != self.revision
            || v.decision != "attackers"
            || !v.actions.contains(&action)
            || !actions.contains(&action)
        {
            return Err("attack_all_continuation".into());
        }
        actions.clear();
        actions.push(action);
        self.next += 1;
        self.revision += 1;
        Ok(self.next > self.cards.len())
    }
}
#[cfg(test)]
mod tests {
    use super::*;
    use rustmage::{Action::*, Card, Config, DeckRules, Player::P0};

    // Freeform guarantees a land and a Gingerbrute in the opener, then
    // two more hasty attackers on the next turn, regardless of shuffle.
    fn attackers(count: usize) -> (Game, Observation) {
        let land = Card::from_name("Plains").unwrap();
        let mut deck = vec![land; 8];
        deck[..4].fill(Card::from_name("Gingerbrute").unwrap());
        let mut g = Game::new_with_proposal_affordability(Config {
            decks: [deck, vec![land; 8]],
            seed: 42,
            starting_player: P0,
            deck_rules: DeckRules::Freeform,
        })
        .unwrap();
        for _ in 0..128 {
            let actor = g.actor().unwrap();
            let actions = g.legal_actions();
            if actions
                .iter()
                .filter(|a| matches!(a, Attack { .. }))
                .count()
                == count
            {
                assert_eq!(actor, P0);
                let v = g.observe(actor);
                return (g, v);
            }
            let action = actions
                .into_iter()
                .min_by_key(|a| match a {
                    Keep | FinishOpeningHand | FinishAttackers | FinishBlockers => 0,
                    PlayLand { .. } | PayCosts { .. } => 1,
                    AnnounceCast { .. } | FinishTargets => 2,
                    Pass => 3,
                    TapMana { .. } => 4,
                    _ => 5,
                })
                .unwrap();
            g.apply(actor, action).unwrap();
        }
        panic!("did not reach {count} legal attackers");
    }

    #[test]
    fn plans_all_attackers_and_budgets_the_finish() {
        let (mut g, v) = attackers(3);
        assert!(AttackAll::plan(&g, &v, &v.actions, 3).is_none());
        let plan = AttackAll::plan(&g, &v, &v.actions, 4).unwrap();
        assert_eq!(g.revision(), v.revision);
        let expected: Vec<_> = v
            .actions
            .iter()
            .filter_map(|a| match a {
                Attack { card } => Some(*card),
                _ => None,
            })
            .collect();
        assert_eq!(plan.cards, expected);
        assert_eq!(v.actions[plan.first], Attack { card: expected[0] });
        // A bounded first menu may leave another legal attacker for the next one.
        let page = [Attack { card: expected[0] }, Attack { card: expected[1] }];
        assert_eq!(AttackAll::plan(&g, &v, &page, 4).unwrap().cards, expected);
        for card in plan.cards {
            g.apply(P0, Attack { card }).unwrap();
        }
        g.apply(P0, FinishAttackers).unwrap();
        assert_eq!(g.revision(), v.revision + 4);
        assert_eq!(g.observe(P0).attackers, expected);
    }

    #[test]
    fn leaves_single_attackers_and_partial_drafts_to_the_player() {
        let (g, v) = attackers(1);
        assert!(AttackAll::plan(&g, &v, &v.actions, 64).is_none());

        let (mut g, v) = attackers(3);
        let plan = AttackAll::plan(&g, &v, &v.actions, 64).unwrap();
        g.apply(P0, v.actions[plan.first].clone()).unwrap();
        assert!(AttackAll::plan(&g, &v, &v.actions, 64).is_none());
        let draft = g.observe(P0);
        assert_eq!(draft.attackers, [plan.cards[0]]);
        assert!(AttackAll::plan(&g, &draft, &draft.actions, 64).is_none());
    }

    #[test]
    fn archived_search_settings_keep_the_primitive_menu() {
        let mut new = serde_json::to_value(crate::SearchConfig::default()).unwrap();
        assert_eq!(
            new.as_object_mut().unwrap().remove("attack_all"),
            Some(serde_json::json!(true))
        );
        let old: crate::SearchConfig = serde_json::from_value(new.clone()).unwrap();
        assert!(!old.attack_all);
        assert_eq!(serde_json::to_value(old).unwrap(), new);
    }

    #[test]
    fn all_is_distinct_from_first_attack_and_respects_search_width() {
        let (g, v) = attackers(3);
        let plan = AttackAll::plan(&g, &v, &v.actions, 4).unwrap();
        let mut m = crate::play::Menu {
            actions: vec![
                Attack {
                    card: plan.cards[0],
                },
                Attack {
                    card: plan.cards[1],
                },
                Attack {
                    card: plan.cards[2],
                },
                FinishAttackers,
            ],
            expanded: true,
            attack_all: Some(AttackAll { first: 0, ..plan }),
            actor: P0,
            revision: v.revision,
            prior: vec![0.5, 0.3, 0.1, 0.1, 0.],
            base: 0,
            factored: false,
        };
        assert_eq!(crate::candidates::top(&m, 3), [0, 3, 4]);
        assert_eq!(
            crate::candidates::within_steps(&m, 3, 0).unwrap(),
            [0, 3, 4]
        );
        assert_eq!(crate::candidates::top(&m, 2), [0, 3]);
        assert_eq!(
            crate::candidates::within_steps(&m, 3, 3).unwrap(),
            [0, 3, 1]
        );
        assert_eq!(m.primitive(0), m.primitive(4));
        assert!(!m.is_all(0) && m.is_all(4));
        m.base = 4;
        assert_eq!(crate::candidates::within_steps(&m, 3, 0).unwrap()[0], 4);
        assert!(crate::candidates::within_steps(&m, 3, 3).is_err());
        assert_eq!(crate::candidates::top(&m, 3), [4, 3, 0]);
        let cfg = crate::Settings::default();
        let mut player = crate::player::PlayerSearch::new(P0, &cfg, 0);
        player.record_choice(&v, &m, 0);
        assert_eq!(player.stats.changes_by_kind["AttackAll to Attack"], 1);
        assert_eq!(player.stats.attack_all.unwrap().selected, 0);
    }
}
