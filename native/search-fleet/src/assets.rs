//! Only inference files named by the trainer may appear in a worker tree.
use std::path::{Component, Path};
pub fn safe_path(name: &str) -> bool {
    let path = Path::new(name);
    path.components().all(|c| matches!(c, Component::Normal(_)))
        && (matches!(
            name,
            "bin/belief-search"
                | "bin/libpatchwork_replay_converter.so"
                | "catalog.json"
                | "candidate.json"
                | "reference.jsonl"
                | "right/control.json"
                | "right/evaluation-protocol.json"
        ) || name
            .strip_prefix("left/")
            .or_else(|| name.strip_prefix("right/"))
            .is_some_and(|p| {
                matches!(
                    p,
                    "assets/bank.json"
                        | "assets/tables.json"
                        | "assets/manifest.json"
                        | "assets/semantics.json"
                        | "assets/encoder.json"
                        | "assets/weights.f32"
                        | "assets/leaf-identity.f32"
                        | "outcome-v1/protocol.json"
                        | "outcome-v1/board.json"
                        | "outcome-v1/visible.json"
                        | "outcome-v1/sampled.json"
                )
            }))
}
