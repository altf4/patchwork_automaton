//! Live sparse encoding reuses the byte-verified replay encoder. Action meaning
//! normalization is shared with Python; numerical construction stays in Rust.
use crate::{features, project::Atom, util::*};
use anyhow::{Result, ensure};
use serde_json::{Value, json};
use std::collections::HashSet;

fn counters(obj: &mut Value) {
    if !obj.is_object() {
        return;
    }
    let mut value = obj["counters"].as_object().cloned().unwrap_or_default();
    let named = value.remove("named").unwrap_or(Value::Null);
    match named {
        Value::Array(rows) => {
            for row in rows {
                value.insert(counter_name(s(&row[0])), row[1].clone());
            }
        }
        Value::Object(rows) => {
            for (name, count) in rows {
                value.insert(counter_name(&name), count);
            }
        }
        _ => (),
    }
    obj["counters"] = Value::Object(value);
}
fn packet(value: &mut Value) {
    if !value.is_object() || value.get("source").is_none() {
        return;
    }
    let source = value["source"].clone();
    value["card"] = source["object"]["card"].clone();
    value["source_card"] = source["card"].clone();
    let hidden = [&*value, &source, &source["object"]].iter().any(|p| {
        ["hideInfo", "faceDown", "face_down"]
            .iter()
            .any(|k| truth(&p[*k]))
    });
    value["_identity_source_card"] = if hidden {
        Value::Null
    } else {
        source["card"].clone()
    };
}
pub fn encode(
    mut input: Value,
    config: &Value,
    lookup: &crate::Lookups,
) -> Result<features::Record> {
    let mut raw = input["raw"].take();
    ensure!(
        raw["schema"] == 198,
        "Live input must use the shared schema projection"
    );
    ensure!(
        raw["actor"] == "P0" || raw["actor"] == "P1",
        "Live actor required"
    );
    ensure!(
        arr(&raw["players"]).len() == 2,
        "Two private player views required"
    );
    let actions = arr(&input["actions"]).to_vec();
    ensure!(!actions.is_empty(), "No legal choices");
    let extras = arr(&input["extras"]).to_vec();
    ensure!(
        extras.len() == actions.len() && arr(&input["semantics"]).len() == actions.len(),
        "Candidate contract differs"
    );
    let mut objects = arr(&raw["objects"]).to_vec();
    let mut seen: HashSet<Value> = objects.iter().map(|o| o["id"].clone()).collect();
    let legal: HashSet<Value> = actions
        .iter()
        .filter(|a| {
            matches!(
                s(&a["kind"]),
                "ChooseSearch"
                    | "ChooseSearchBattlefield"
                    | "SelectLibrary"
                    | "OrderLibraryBottom"
                    | "ArrangeLibrary"
            )
        })
        .filter(|a| a["card"].is_i64() || a["card"].is_u64())
        .map(|a| a["card"].clone())
        .collect();
    for (pool, field) in [
        ("search_choice", "cards"),
        ("library_choice", "remaining"),
        ("library_selection", "remaining"),
    ] {
        for obj in arr(&raw[pool][field]) {
            let name = if obj["card"].is_string() {
                &obj["card"]
            } else {
                &obj["name"]
            };
            if legal.contains(&obj["id"])
                && !seen.contains(&obj["id"])
                && name.is_string()
                && (obj["controller"] == "P0" || obj["controller"] == "P1")
                && obj["zone"].is_string()
                && !["hideInfo", "faceDown", "face_down"]
                    .iter()
                    .any(|k| truth(&obj[*k]))
            {
                objects.push(obj.clone());
                seen.insert(obj["id"].clone());
            }
        }
    }
    for obj in &mut objects {
        counters(obj);
    }
    raw["objects"] = json!(objects);
    for p in raw["players"].as_array_mut().unwrap() {
        counters(p);
    }
    for key in ["stack", "waiting_triggers"] {
        if let Some(rows) = raw[key].as_array_mut() {
            for p in rows {
                packet(p);
            }
        }
    }
    for key in ["announcing", "resolving"] {
        packet(&mut raw[key]);
    }
    if let Some(alias) = config["decision_aliases"].get(s(&raw["decision"])) {
        raw["decision"] = alias.clone();
    }
    raw["_playback_prepared"] = json!(true);
    raw["_playback_semantics"] = input["semantics"].take();
    raw["_playback_audits"] = input["audits"].take();
    let mut record = features::Encoder { config, lookup }.encode(&Atom {
        raw,
        actions,
        positives: vec![0],
        context: input["context"].take(),
        extras,
    })?;
    record.source_group = arr(&input["ability_groups"]).iter().map(n).collect();
    record.source_unique = arr(&input["ability_unique"]).iter().map(n).collect();
    ensure!(
        record.source_group.len() == record.roles.len()
            && record.source_unique.len() == record.roles.len(),
        "Ability provenance differs"
    );
    Ok(record)
}
