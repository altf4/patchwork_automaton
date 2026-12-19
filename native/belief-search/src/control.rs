//! Load the promoted opponent once per process. Its actor, belief bank,
//! leaf model and search budget all belong to the same evaluated release.
use crate::{
    Models, Result, Seat, Settings,
    assets::{digest, manifest},
    net::json as read,
    panel::value_hashes,
};
use serde_json::{Value, json};
use std::path::Path;

// Preserve the old receipt for sealed matches and for renamed fleet directories.
const IMITATION: &str = "7988774fd11afbe80cc0a8f095fa846336bacf23f85c9c8012689a07b156b579";
const RL_100K: &str = "a6b980795dafc21985824a65489c99f6af62008aea87bd9df002ad1318d7d257";

fn release(protocol: &str) -> Result<&'static str> {
    match protocol {
        RL_100K => Ok("belief-search-rl-100k-2026-12-18"),
        IMITATION => Ok("belief-search-150k-2026-12-17"),
        _ => Err("unrecognized Control evaluation protocol".into()),
    }
}

pub struct Control {
    models: Models,
    settings: Settings,
    release: &'static str,
}

impl Control {
    pub fn load(root: &Path) -> Result<Self> {
        let dir = root.canonicalize().map_err(crate::io)?;
        let (release, info) = checked_identity(&dir)?;
        let settings: Settings =
            serde_json::from_value(info["settings"].clone()).map_err(|e| e.to_string())?;
        settings.validate()?;
        let models = Models::load(&dir.join("assets"), &dir.join("outcome-v1"))?;
        Ok(Self {
            models,
            settings,
            release,
        })
    }

    /// Immutable release selected by the validated receipt, even through an alias.
    pub fn release(&self) -> &'static str {
        self.release
    }

    pub fn seat(&self) -> Seat<'_> {
        Seat::new(&self.models, &self.settings)
    }
}

// Pin the evaluation receipt, not a mutable alias or a checkpoint name.
// The opponent's source catalog and schedule do not constrain new matches.
pub(crate) fn identity(root: &Path) -> Result<Value> {
    Ok(checked_identity(root)?.1)
}

fn checked_identity(root: &Path) -> Result<(&'static str, Value)> {
    let path = root.join("evaluation-protocol.json");
    let protocol = digest(&path)?;
    let name = release(&protocol)?;
    let receipt: Value = read(path)?;
    let config: Value = read(root.join("control.json"))?;
    // The final RL panel records the old opponent's absolute path. Do not
    // select that opponent in a new match or require its files on a worker.
    let mut expected = receipt["config"].clone();
    if protocol == RL_100K {
        expected
            .as_object_mut()
            .ok_or("invalid Control profile")?
            .remove("control_opponent")
            .ok_or("missing evaluation opponent")?;
    }
    if config != expected
        || manifest(&root.join("assets"))? != receipt["player"]
        || json!(value_hashes(&root.join("outcome-v1"))?) != receipt["values"]
    {
        return Err("Control settings or model files differ from the evaluated release".into());
    }
    Ok((
        name,
        json!({
            "release": name, "evaluation_protocol_sha256": protocol,
            "settings": config["player"], "player": receipt["player"], "values": receipt["values"]
        }),
    ))
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn only_evaluated_players_are_recognized() {
        assert_eq!(release(IMITATION).unwrap(), "belief-search-150k-2026-12-17");
        assert_eq!(
            release(RL_100K).unwrap(),
            "belief-search-rl-100k-2026-12-18"
        );
        assert!(release("control").is_err());
        // The follow-up policy-only opponent is evidence, not a third player.
        assert!(
            release("2fe040e0ffd6505893c6c2eca7ee9fe9a77eaf9b9fefc19d1ca1578b55ab0435").is_err()
        );
    }
}
