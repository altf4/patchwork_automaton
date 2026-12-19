//! Advance forced actions inside Rust, retaining normal legality and history.
use crate::{actions, guard, Session, ENCODER};
use rustmage::Player;
use std::time::Instant;

const LIMIT: usize = 32;

#[repr(C)]
#[derive(Clone, Copy, Default)]
pub struct ForcedStep {
    actor: u32,
    kind: u32,
}

#[repr(C)]
#[derive(Default)]
pub struct ForcedBatch {
    steps: u32,
    events: [ForcedStep; LIMIT],
}

/// Excludes concede, matching ds_prepare(..., false). Does not choose between
/// numeric representatives. Every action goes through Game::apply, and every
/// requested history receives exactly the same intermediate private views as
/// the ordinary playback loop. A bounded batch preserves rollout guard checks.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn ds_advance_forced(
    session: *mut Session,
    limit: u32,
    max_turns: u32,
    history_mask: u32,
    remaining_seconds: f64,
    output: *mut ForcedBatch,
) -> bool {
    guard(|| {
        let session = unsafe { session.as_mut() }.ok_or("null game")?;
        let output = unsafe { output.as_mut() }.ok_or("null forced output")?;
        if limit as usize > LIMIT || history_mask > 3 || remaining_seconds.is_nan()
            || remaining_seconds < 0.0 {
            return Err("invalid forced advancement limits".into());
        }
        *output = ForcedBatch::default();
        let encoder = ENCODER.get().ok_or("encoder not configured")?;
        let started = Instant::now();
        while output.steps < limit && session.game.turn_number() <= max_turns
            && started.elapsed().as_secs_f64() < remaining_seconds {
            let Some(actor) = session.game.actor() else { break; };
            let Some(action) = session.game.forced_action() else { break; };
            let kind = actions::project(&action)?.kind;
            let kind = encoder.actions.iter().position(|name| name == kind)
                .ok_or("forced action is absent from the encoder vocabulary")?;
            for player in [Player::P0, Player::P1] {
                if history_mask & (1 << player.index()) != 0 {
                    session.histories[player.index()].observe(&session.game.observe(player), encoder)?;
                }
            }
            session.game.apply(actor, action).map_err(|e| e.to_string())?;
            output.events[output.steps as usize] = ForcedStep { actor: actor.index() as u32, kind: kind as u32 };
            output.steps += 1;
        }
        Ok(true)
    })
}

#[cfg(test)]
mod tests {
    use rustmage::{Action, Card, Config, DeckRules, Game, Player};

    fn game() -> Game {
        Game::new(Config {
            decks: [vec![Card::Mountain; 60], vec![Card::Mountain; 60]],
            seed: 91,
            starting_player: Player::P0,
            deck_rules: DeckRules::Freeform,
        }).unwrap()
    }

    #[test]
    fn genuine_choices_and_terminal_states_are_not_forced() {
        let mut game = game();
        assert!(game.legal_actions().contains(&Action::Keep));
        assert!(game.legal_actions().contains(&Action::Mulligan));
        assert_eq!(game.forced_action(), None);
        game.apply(Player::P0, Action::Concede).unwrap();
        assert_eq!(game.forced_action(), None);
    }

    #[test]
    fn forced_actions_match_manual_index_execution_and_owned_restore() {
        let mut game = game();
        game.apply(Player::P0, Action::Keep).unwrap();
        game.apply(Player::P1, Action::Keep).unwrap();
        let mut forced = 0;
        for _ in 0..100 {
            let actions = game.legal_actions();
            let actor = game.actor().unwrap();
            let action = game.forced_action().unwrap_or_else(|| {
                actions.iter().find(|a| matches!(a, Action::PlayLand { .. }))
                    .or_else(|| actions.iter().find(|a| matches!(a, Action::Pass)))
                    .or_else(|| actions.iter().find(|a| **a != Action::Concede)).unwrap().clone()
            });
            if game.forced_action().is_some() {
                forced += 1;
                assert!(actions.iter().filter(|a| **a != Action::Concede).all(|a| *a == action));
            }
            let saved = game.snapshot();
            let mut manual = game.clone();
            let index = actions.iter().position(|a| *a == action).unwrap();
            manual.apply_index(actor, manual.revision(), index).unwrap();
            game.apply(actor, action).unwrap();
            for viewer in [Player::P0, Player::P1] {
                assert_eq!(serde_json::to_value(game.observe(viewer)).unwrap(),
                           serde_json::to_value(manual.observe(viewer)).unwrap());
            }
            manual.restore(&saved).unwrap();
            assert_eq!(manual.legal_actions(), actions);
            assert_eq!(game.turn_number(), game.observe(Player::P0).turn);
        }
        assert!(forced > 0);
    }
}
