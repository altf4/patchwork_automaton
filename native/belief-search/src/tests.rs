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
