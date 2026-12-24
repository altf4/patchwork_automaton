//! Asset-free checks for the library build. The CLI cases exercise the
//! same code with the frozen models and archived codec.
use crate::{
    Gate, Mode, SearchConfig, Settings, bank, candidates, domains,
    planner::decide,
    play::{Menu, Pilot},
    report,
    rng::{self, Rng},
    tree::{Edge, puct},
};
use rustmage::{Action, Player};

#[test]
fn frozen_sampled_policy_stream() {
    rng::verify().unwrap();
    let mut r = Rng::seeded(42);
    let before = r;
    let (j, p) = domains::select(&mut r, &[0., 1., 1.], true);
    assert_eq!(before, r);
    assert_eq!(j, 1);
    assert!((p[1] / p[0] - 2f64.exp()).abs() < 1e-10);
    let _ = domains::select(&mut r, &[0., 1., 1.], false);
    assert_ne!(before, r);
}

#[test]
fn branches_have_separate_draws() {
    let live = Pilot::new(42);
    let before = live.probe();
    let mut a = live.simulation(Player::P0, 1);
    let b = live.simulation(Player::P0, 1);
    assert_eq!(a.probe(), b.probe());
    a.reseed(2);
    assert_ne!(a.probe(), b.probe());
    assert_eq!(before, live.probe());
}

#[test]
fn hidden_slot_assignment_needs_a_whole_matching() {
    let slots: &[&[u16]] = &[&[4, 5], &[4], &[4]];
    assert!(bank::feasible(&[(4, 2), (5, 1)], slots));
    assert!(!bank::feasible(&[(4, 1), (5, 2)], slots));
    assert!(!bank::feasible(&[(4, 0), (5, 0)], &[&[4]]));
}

#[test]
fn candidate_contract_includes_baseline_and_pass() {
    use Action::*;
    let m = Menu {
        actions: vec![
            AnnounceCast { card: 3 },
            Pass,
            AnnounceCast { card: 1 },
            AnnounceCast { card: 2 },
        ],
        prior: vec![0.6, 0.01, 0.38, 0.01],
        base: 3,
        actor: Player::P0,
        revision: 42,
        factored: false,
        attack_all: None,
        expanded: false,
    };
    assert_eq!(candidates::top(&m, 3), [3, 1, 0]);
    assert_eq!(candidates::top(&m, 2), [3, 1]);
    let selected = m.find(&AnnounceCast { card: 1 }).unwrap();
    assert_eq!(selected, 2);
    assert!(m.find(&AnnounceCast { card: 0 }).is_err());
}

#[test]
fn choose_expected_result_over_world_votes() {
    let base = [0.5; 8];
    let play = [0.55, 0.55, 0.55, 0.55, 0.55, 0.55, 0.20, 0.20];
    let c = SearchConfig::default();
    let ask = |n| decide(&c, &[0.2, 0.8], &[&base, &play], n);
    assert_eq!(ask(6).unwrap().chosen, 1);
    assert_eq!(ask(8).unwrap().chosen, 0);
    assert!(ask(9).is_err());
    assert!(ask(0).is_err());
}

#[test]
fn uncertainty_uses_paired_differences() {
    let c = SearchConfig {
        margin: 0.04,
        uncertainty: 2.,
        ..Default::default()
    };
    let base = [0., 0.8];
    let choose = |arm: &[f64]| decide(&c, &[0.1, 0.9], &[&base, arm], 2).unwrap().chosen;
    assert_eq!(choose(&[0.1, 0.9]), 1);
    assert_eq!(choose(&[0.9, 0.1]), 0);
    assert_eq!(choose(&[0.01, 0.81]), 0);
    assert_eq!(candidates::best(&[0.7, 0.7], &[0.4, 0.6]), 0);
    assert_eq!(candidates::best(&[0., 0.7, 0.7], &[0.1, 0.4, 0.5]), 2);
}

#[test]
fn puct_visits_all_retained_edges() {
    let mut e = [Edge::new(0.99), Edge::new(0.01)];
    assert_eq!(puct(&e, 0.65), 0);
    e[0].update(0.1);
    assert_eq!(puct(&e, 0.65), 1);
    e[1].update(0.9);
    assert_eq!(puct(&e, 0.65), 1);
}

#[test]
fn policy_is_default_and_invalid_limits_are_rejected() {
    let mut cfg = Settings::default();
    assert!(matches!(cfg.mode, Mode::Policy));
    assert!(matches!(cfg.gate, Gate::All));
    assert!(cfg.validate().is_ok());
    assert!(serde_json::from_str::<Settings>(r#"{"automatic_payment":false}"#).is_err());
    assert!(serde_json::from_str::<Settings>(r#"{"search":{"tree_rouns":4}}"#).is_err());
    cfg.search.scoring_threads = 0;
    assert!(cfg.validate().is_err());
    cfg.search.scoring_threads = 4;
    cfg.search.extra_per_action = 1;
    assert!(cfg.validate().is_err());
    cfg.search.tree_rounds = 3;
    assert!(cfg.validate().is_ok());
    cfg.max_pass_prior = f64::NAN;
    assert!(cfg.validate().is_err());
}

#[test]
fn bootstrap_respects_block_sizes_and_missing_games() {
    assert_eq!(report::interval(&[0.5, 0.5, 0.5], 42), [0.5; 3]);
    assert!(report::resolved_interval(&[(0., 0)]).is_none());
    let ci = report::resolved_interval(&[(2., 4), (0., 1), (0., 0)]).unwrap();
    assert_eq!(ci[0], 0.4);
    assert!(ci[1] <= ci[0] && ci[2] >= ci[0]);
}

#[test]
fn hypothetical_import_hides_both_real_decks_and_chance() {
    crate::verify::engine().unwrap();
}

#[test]
fn control_opponent_is_explicit_and_exclusive() {
    use crate::panel::Protocol;
    let mut cfg = Protocol::default();
    assert!(cfg.control_opponent.is_none());
    assert!(
        serde_json::to_value(&cfg)
            .unwrap()
            .get("control_opponent")
            .is_none()
    );
    cfg.control_opponent = Some("control".into());
    cfg.validate().unwrap();
    cfg.opponent = Some("assets30".into());
    assert!(cfg.validate().is_err());
}

#[test]
fn vulcan_mind_meld_preserves_search_at_priority() {
    use rustmage::{Action::*, AutoTapOptions, Card, Config, DeckRules, Game, Step, Target, Zone};

    let island = Card::from_name("Island").unwrap();
    let meld = Card::from_name("Vulcan Mind-Meld").unwrap();
    for caster in [Player::P0, Player::P1] {
        let opponent = caster.other();
        // Any seven contain both the spell and an Island, with five cards
        // left in each library. No fixture-only state or shuffle is needed.
        let mut decks = [vec![island; 12], vec![island; 12]];
        decks[caster.index()][..6].fill(meld);
        let mut game = Game::new_with_proposal_affordability(Config {
            decks,
            seed: 42,
            starting_player: caster,
            deck_rules: DeckRules::Freeform,
        })
        .unwrap();

        for resolved in [false, true] {
            if resolved {
                let cast = game
                    .legal_actions()
                    .into_iter()
                    .find(|a| matches!(a, AnnounceCast { .. }))
                    .unwrap();
                game.apply(caster, cast).unwrap();
            }
            // Reach the same empty-stack priority after playing the land
            // and again after targeting, paying for and resolving the spell.
            for _ in 0..32 {
                let actor = game.actor().unwrap();
                let v = game.observe(actor);
                if v.decision == "priority"
                    && v.step == Step::Main1
                    && v.stack.is_empty()
                    && v.objects.iter().any(|o| o.zone == Zone::Battlefield)
                {
                    break;
                }
                if v.decision == "pay_costs" {
                    let attempt = v.attempt.as_ref().unwrap().attempt_id;
                    let paid = game
                        .auto_pay_mana(actor, v.revision, attempt, &AutoTapOptions::default())
                        .unwrap();
                    assert!(!paid.actions.is_empty());
                    continue;
                }
                let action = [
                    Keep,
                    FinishOpeningHand,
                    ChooseTarget {
                        target: Target::Player(opponent),
                    },
                    FinishTargets,
                ]
                .into_iter()
                .find(|a| v.actions.contains(a))
                .or_else(|| {
                    v.actions
                        .iter()
                        .find(|a| matches!(a, PlayLand { .. }))
                        .cloned()
                })
                .unwrap_or(Pass);
                game.apply(actor, action).unwrap();
            }

            // Pass on a clone so checking the nonactive player leaves the
            // original caster free to announce Mind-Meld at this priority.
            let mut branch = game.clone();
            for actor in [caster, opponent] {
                assert_eq!(branch.actor(), Some(actor));
                let v = branch.observe(actor);
                assert_eq!(v.decision, "priority");
                assert_eq!(v.step, Step::Main1);
                assert!(v.stack.is_empty());
                let saved = branch.snapshot();
                let result = branch.search_position(actor, v.revision);
                assert_eq!(branch.snapshot(), saved);
                assert_eq!(branch.revision(), v.revision);
                let position = result
                    .unwrap_or_else(|e| panic!("{caster:?} {actor:?} resolved={resolved}: {e}"));
                assert_eq!(position.exiles().len(), if resolved { 3 } else { 0 });
                if resolved {
                    for row in position.exiles() {
                        assert_eq!(row.visible.is_some(), row.owner != actor);
                    }
                    assert_eq!(
                        position
                            .exiles()
                            .iter()
                            .filter(|x| x.owner == caster)
                            .count(),
                        1
                    );
                }
                if actor == caster {
                    branch.apply(caster, Pass).unwrap();
                }
            }
        }
    }
}

#[test]
fn optional_live_limits_preserve_untimed_profiles_and_reject_bad_fallbacks() {
    let legacy: SearchConfig = serde_json::from_str(r#"{"depth":8,"time_ms":0}"#).unwrap();
    let v = serde_json::to_value(&legacy).unwrap();
    assert!(v.get("insurance_depth").is_none() && v.get("turn_time_ms").is_none());
    assert!(legacy.validate().is_ok());
    let mut c = SearchConfig {
        depth: 64,
        insurance_depth: Some(8),
        turn_time_ms: Some(45_000),
        time_ms: 30_000,
        ..legacy
    };
    assert!(c.validate().is_ok());
    for d in [0, 64, 65] {
        c.insurance_depth = Some(d);
        assert!(c.validate().is_err());
    }
    c.insurance_depth = Some(8);
    for t in [0, 3_600_001] {
        c.turn_time_ms = Some(t);
        assert!(c.validate().is_err());
    }
    c.turn_time_ms = None;
    c.time_ms = 0;
    assert!(c.validate().is_err());
    c.insurance_depth = None;
    c.turn_time_ms = Some(45_000);
    assert!(c.validate().is_err());
}

#[test]
fn named_presets_keep_spell_funding_atomic_and_other_choices_searchable() {
    use crate::SearchEffort::{self, High, Low, Max, Normal};
    assert_eq!(SearchEffort::default(), Normal);
    for (level, n, m, k) in [
        (Low, 4, 6, 4),
        (Normal, 6, 8, 6),
        (High, 8, 12, 7),
        (Max, 8, 64, 12),
    ] {
        let mut profile = level.settings().unwrap();
        assert!(profile.expanded() && profile.automatic_spells());
        assert_eq!(profile.confidence_threshold, Some(0.95));
        let c = &profile.search;
        assert_eq!((c.width, c.depth, c.worlds, c.max_worlds), (n, m, k, k));
        assert_eq!((c.tree_rounds, c.steps), (2, 400));
        let clock = (
            c.time_ms,
            c.turn_time_ms,
            c.insurance_depth,
            c.scoring_threads,
        );
        if level == Max {
            assert_eq!(clock, (30_000, Some(45_000), Some(8), 6));
        } else {
            assert_eq!(clock, (0, None, None, 1));
        }
        profile.use_uncapped_search();
        assert!(profile.expanded() && profile.automatic_spells());
    }
    let legacy = Settings {
        mode: Mode::Search,
        gate: Gate::All,
        ..Default::default()
    };
    assert!(legacy.expanded() && !legacy.automatic_spells());
}
