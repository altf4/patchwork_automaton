//! Native player, belief-guided search and evaluation on the pinned RustMage rules.
//!
//! Load immutable [Models] once, create a [Seat] per player and call [Table::step]
//! for the current seat and revision. The table advances both knowledge ledgers.
//! A [Transition::Paid] spans a single automatic payment transaction.
#![recursion_limit = "512"]
mod actor;
mod analyze;
mod assets;
mod attack_all;
#[cfg(feature = "attack-audit")]
pub mod attack_audit;
mod bank;
mod belief_rl;
mod calibration;
mod candidates;
mod cases;
mod cli;
mod collect;
mod combat;
mod control;
mod deadline;
mod direct;
mod domains;
#[cfg(feature = "fleet")]
mod effort;
mod encoder;
#[cfg(feature = "fleet")]
mod fleet;
#[cfg(feature = "fleet")]
mod fleet_wire;
mod guard;
mod history;
mod knowledge;
mod leaf;
mod live;
mod memory;
mod naming;
mod net;
mod panel;
mod payment;
mod planner;
mod play;
mod player;
mod policy;
mod pool;
mod profile;
mod rank;
mod reader;
mod report;
mod retrace;
mod revisit;
mod rl;
mod rl_health;
mod rl_report;
mod rng;
mod rollout;
mod sample;
mod schedule;
#[cfg(all(feature = "fleet", target_os = "linux"))]
mod scoring_slots;
mod shadow;
mod tape;
#[cfg(test)]
mod tests;
mod trace_rl;
mod tree;
mod value;
mod verify;
mod world;

pub use cli::run;
pub use control::Control;
pub type Result<T> = std::result::Result<T, String>;

pub use live::{Models, Seat, Table, Transition};
pub use planner::{Choice, Config as SearchConfig, Estimate, Report, Response, Work};
pub use play::Stats as ControllerStats;
pub use player::{
    AttackAllStats, Decision, Gate, Mode, OpenAttacks, SearchEffort, Settings, Stats,
};
pub use rollout::Horizon;
pub use rustmage as engine;
pub use value::Kind as ValueModel;

fn io(e: std::io::Error) -> String {
    e.to_string()
}
