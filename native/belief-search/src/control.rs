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

const RELEASE: &str = "belief-search-150k-2026-12-17";
const PROTOCOL: &str = "7988774fd11afbe80cc0a8f095fa846336bacf23f85c9c8012689a07b156b579";

pub struct Control {
    models: Models,
    settings: Settings,
}

impl Control {
    pub fn load(root: &Path) -> Result<Self> {
        let dir = root.canonicalize().map_err(crate::io)?;
        let info = identity(&dir)?;
        let settings: Settings =
            serde_json::from_value(info["settings"].clone()).map_err(|e| e.to_string())?;
        settings.validate()?;
        let models = Models::load(&dir.join("assets"), &dir.join("outcome-v1"))?;
        Ok(Self { models, settings })
    }

    pub fn seat(&self) -> Seat<'_> {
        Seat::new(&self.models, &self.settings)
    }
}

// Pin the evaluation receipt, not a mutable alias or a checkpoint name.
// The opponent's source catalog and schedule do not constrain new matches.
pub(crate) fn identity(root: &Path) -> Result<Value> {
    let path = root.join("evaluation-protocol.json");
    if digest(&path)? != PROTOCOL {
        return Err(format!("expected Control release {RELEASE}"));
    }
    let receipt: Value = read(path)?;
    let config: Value = read(root.join("control.json"))?;
    if config != receipt["config"]
        || manifest(&root.join("assets"))? != receipt["player"]
        || json!(value_hashes(&root.join("outcome-v1"))?) != receipt["values"]
    {
        return Err("Control settings or model files differ from the evaluated release".into());
    }
    Ok(json!({
        "release": RELEASE, "evaluation_protocol_sha256": PROTOCOL,
        "settings": config["player"], "player": receipt["player"], "values": receipt["values"]
    }))
}
