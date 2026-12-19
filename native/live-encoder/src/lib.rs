//! Live Hartford feature encoding for the Python game controller.
mod features;
mod ffi;
mod live;
mod util;

use serde_json::Value;
use std::collections::HashMap;

struct Lookups {
    actions: HashMap<String, usize>,
    identities: HashMap<String, i32>,
    traits: HashMap<String, Vec<f32>>,
}

fn make_lookups(config: &Value) -> Lookups {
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
        actions,
        identities,
        traits,
    }
}
