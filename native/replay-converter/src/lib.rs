pub mod build;
pub mod features;
mod ffi;
pub mod live;
pub mod pack;
pub mod project;
pub mod semantics;
pub mod state;
pub mod util;
use serde_json::Value;
use std::{collections::HashMap, sync::OnceLock};
static CONFIG: OnceLock<Value> = OnceLock::new();
pub fn c() -> &'static Value {
    CONFIG.get().expect("Static encoder configuration required")
}
pub struct Lookups {
    pub semantics: HashMap<String, u32>,
    pub abilities: HashMap<(String, i64, String), String>,
    pub actions: HashMap<String, usize>,
    pub identities: HashMap<String, i32>,
    pub traits: HashMap<String, Vec<f32>>,
}
static LOOKUPS: OnceLock<Lookups> = OnceLock::new();
pub fn lookups() -> &'static Lookups {
    LOOKUPS.get_or_init(|| make_lookups(c()))
}

pub fn configure(value: Value) -> anyhow::Result<()> {
    if let Some(old) = CONFIG.get() {
        anyhow::ensure!(
            *old == value,
            "Native encoder already configured with a different contract"
        );
    } else {
        CONFIG
            .set(value)
            .map_err(|_| anyhow::anyhow!("Concurrent encoder configuration"))?;
    }
    let _ = lookups();
    Ok(())
}

pub fn make_lookups(config: &Value) -> Lookups {
    let semantics = util::arr(&config["encoder"]["action_semantics"]["keys"])
        .iter()
        .enumerate()
        .map(|(i, v)| (util::s(v).into(), i as u32))
        .collect();
    let abilities = util::arr(&config["verified_abilities"])
        .iter()
        .map(|v| {
            (
                (util::s(&v[0]).into(), util::n(&v[1]), util::s(&v[2]).into()),
                util::s(&v[3]).into(),
            )
        })
        .collect();
    let actions = util::arr(&config["actions"])
        .iter()
        .enumerate()
        .map(|(i, v)| (util::s(&v[0]).into(), i))
        .collect();
    let identities = util::arr(&config["encoder"]["cards"])
        .iter()
        .enumerate()
        .map(|(i, v)| (util::s(v).into(), i as i32 + 1))
        .collect();
    let traits = config["traits"]
        .as_object()
        .unwrap()
        .iter()
        .map(|(name, row)| {
            (
                name.clone(),
                util::arr(row)
                    .iter()
                    .map(|v| v.as_f64().unwrap() as f32)
                    .collect(),
            )
        })
        .collect();
    Lookups {
        semantics,
        abilities,
        actions,
        identities,
        traits,
    }
}
