//! Small deterministic example for a Rust host. Supports a second search
//! seat by replacing the second settings argument. The benchmark CLI uses
//! the same Table interface with weighted, recorded decklists.
use belief_search::{
    Mode, Models, Result, Seat, Settings, Table, Transition,
    engine::{Card, Config, DeckRules, Player},
};
use std::path::Path;

fn main_deck(land: &str, names: &[&str]) -> Result<Vec<Card>> {
    let find = |name: &str| Card::from_name(name).ok_or_else(|| format!("unknown card {name}"));
    let mut main = Vec::with_capacity(60);
    for &name in names {
        main.extend([find(name)?; 4]);
    }
    main.resize(60, find(land)?);
    Ok(main)
}
fn main() -> Result<()> {
    let input = std::env::args_os()
        .nth(1)
        .ok_or("expected the unpacked models directory")?;
    let root = Path::new(&input);
    let models = Models::load(&root.join("assets"), &root.join("outcome-v1"))?;
    let control = Settings::default();
    let mut player = Settings {
        mode: Mode::Search,
        from_turn: 3,
        max_attempts: 6,
        per_turn: 2,
        ..Default::default()
    };
    player.search.tree_rounds = 3;
    player.search.extra_per_action = 1;
    player.search.margin = 0.04;
    let config = Config {
        decks: [
            main_deck(
                "Plains",
                &[
                    "Savannah Lions",
                    "Shardmage's Rescue",
                    "Hop to It",
                    "Day of Judgment",
                ],
            )?,
            main_deck(
                "Mountain",
                &[
                    "Hired Claw",
                    "Burst Lightning",
                    "Lightning Strike",
                    "Boltwave",
                ],
            )?,
        ],
        seed: 42,
        starting_player: Player::P0,
        deck_rules: DeckRules::Constructed,
    };
    let mut table = Table::new(
        config,
        [Seat::new(&models, &player), Seat::new(&models, &control)],
        9308,
        1,
    )?;
    let mut payments = 0;
    while let Some(seat) = table.actor() {
        let rev = table.revision();
        if let Transition::Paid {
            steps,
            native: true,
        } = table.step(seat, rev, None)?
        {
            assert_eq!(table.revision(), rev + u64::from(steps));
            payments += 1;
        }
    }
    let s = table.stats(Player::P0).unwrap();
    let completed = s.attempts.iter().filter(|a| a.failure.is_none()).count();
    println!(
        "Outcome {:?}, {payments} native payments, {completed} searches, {} changed actions",
        table.outcome(),
        s.changed
    );
    Ok(())
}
