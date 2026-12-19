//! Frozen policy, value and belief parameters shared by the Rust player.
//! Load once before starting matches or workers.
use crate::{
    Result, io,
    leaf::Projection,
    net::{Weights, json as read},
    policy::Policy,
    rollout::Models,
    sample::Belief,
};
use serde_json::Value;
use std::{path::Path, process::Command};

pub struct Core {
    pub policy: Policy,
    pub projection: Projection,
}
impl Core {
    pub fn load(dir: &Path, w: &mut Weights) -> Result<Self> {
        let policy = Policy::load(dir, w)?;
        let projection = Projection::load(dir, w, &policy)?;
        Ok(Self { policy, projection })
    }
}

pub struct Loaded {
    pub core: Core,
    pub belief: Belief,
    pub models: Models,
}
impl Loaded {
    pub fn new(dir: &Path, models: &Path) -> Result<Self> {
        let mut w = Weights::read(dir)?;
        let core = Core::load(dir, &mut w)?;
        let belief = Belief::load(dir, &mut w)?;
        w.check_empty()?;
        Ok(Self {
            core,
            belief,
            models: Models::load(models)?,
        })
    }
}

pub fn digest(path: &Path) -> Result<String> {
    let answer = Command::new("sha256sum")
        .arg("--")
        .arg(path)
        .output()
        .map_err(io)?;
    if !answer.status.success() || answer.stdout.len() < 64 {
        return Err(format!("failed to hash {}", path.display()));
    }
    Ok(String::from_utf8_lossy(&answer.stdout[..64]).to_string())
}
pub fn manifest(dir: &Path) -> Result<Value> {
    let file = dir.join("manifest.json");
    let meta: Value = read(file)?;
    if meta.get("rl").is_some()
        && meta["files"]["leaf-identity.f32"] != digest(&dir.join("leaf-identity.f32"))?
    {
        return Err("model file mismatch leaf-identity.f32".into());
    }
    for name in [
        "encoder.json",
        "bank.json",
        "semantics.json",
        "tables.json",
        "weights.f32",
    ] {
        if meta["files"][name] != digest(&dir.join(name))? {
            return Err(format!("model file mismatch {name}"));
        }
    }
    Ok(meta)
}
