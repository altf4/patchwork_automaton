use crate::{c, lookups, util::*};
use anyhow::{Result, ensure};
use regex::Regex;
use serde_json::{Value, json};

fn source(raw: &Value, action: &Value) -> String {
    let id = action
        .get("card")
        .or_else(|| action.get("source"))
        .unwrap_or(&action["object"]);
    let id = if id.is_object() {
        fallback(id, "card", "id")
    } else {
        id
    };
    let Some(o) = arr(&raw["objects"]).iter().find(|o| o["id"] == *id) else {
        return String::new();
    };
    if ["hideInfo", "faceDown", "face_down"]
        .iter()
        .any(|k| truth(&o[*k]))
    {
        String::new()
    } else {
        s(fallback(o, "card", "name")).into()
    }
}
pub fn counter(typ: &Value) -> Value {
    let name = if typ.is_number() {
        s(&c()["counter_types"][typ.to_string()]).to_string()
    } else {
        s(typ).trim_start_matches("CounterType_").to_string()
    };
    let known = c()["counter_types"]
        .as_object()
        .unwrap()
        .values()
        .any(|v| v == &name);
    let kind = if known {
        counter_name(&name)
    } else {
        String::new()
    };
    let key = format!("counter:{kind}");
    let key = if lookups().semantics.contains_key(&key) {
        json!(key)
    } else {
        Value::Null
    };
    json!({"family":"counter","key":key,"status":if key.is_null(){"unknown"}else{"mapped"},"counter":if key.is_null(){Value::Null}else{json!(kind)}})
}
fn mode_cost(costs: &Value) -> Value {
    let Some(costs) = costs.as_array() else {
        return Value::Null;
    };
    let mut out = [0i64; 7];
    for cost in costs {
        if ![json!(1), json!("CostType_Mana"), json!("Mana")].contains(&cost["type"])
            || !cost["manaCost"].is_object()
        {
            return Value::Null;
        }
        let m = &cost["manaCost"];
        let colors = arr(&m["color"]);
        let count = m.get("count").unwrap_or(&Value::Null);
        let amount = if count.is_null() {
            0
        } else if let Some(x) = count.as_i64().filter(|x| *x >= 0) {
            x
        } else {
            return Value::Null;
        };
        if colors.len() != 1 {
            return Value::Null;
        }
        let color = if let Some(i) = colors[0].as_i64() {
            match i {
                1 => "White",
                2 => "Blue",
                3 => "Black",
                4 => "Red",
                5 => "Green",
                7 => "Generic",
                12 => "Colorless",
                _ => return Value::Null,
            }
        } else {
            s(&colors[0]).trim_start_matches("ManaColor_")
        };
        let Some(index) = [
            "Generic",
            "White",
            "Blue",
            "Black",
            "Red",
            "Green",
            "Colorless",
        ]
        .iter()
        .position(|v| *v == color) else {
            return Value::Null;
        };
        out[index] += amount;
    }
    json!(out)
}
pub fn mode(group: &Value, source_name: &str, costs: &Value) -> Value {
    let base = &c()["modes"][group.to_string()];
    let mut text = s(&base["text"]).to_string();
    if !source_name.is_empty() {
        text = text.replace(&source_name.to_lowercase(), "~");
        if let Some((first, _)) = source_name.split_once(',') {
            let regex =
                Regex::new(&format!(r"\b{}\b", regex::escape(&first.to_lowercase()))).unwrap();
            text = regex.replace_all(&text, "~").into_owned();
        }
    }
    let key = format!("mode:{text}");
    let key = if lookups().semantics.contains_key(&key) {
        json!(key)
    } else {
        Value::Null
    };
    let displayed = &base["displayed_mana"];
    let mut mana = if costs.is_null() {
        if truth(&base["has_cost"]) {
            displayed.clone()
        } else {
            json!([0, 0, 0, 0, 0, 0, 0])
        }
    } else {
        mode_cost(costs)
    };
    if truth(&base["has_cost"]) && (displayed.is_null() || (!mana.is_null() && mana != *displayed))
    {
        mana = Value::Null;
    }
    json!({"family":"mode","key":key,"status":if key.is_null(){"unknown"}else{"text_only"},"additional_mana":mana})
}
pub fn normalize(
    raw: &Value,
    original: &Value,
    extras: &Value,
) -> Result<(Value, Value, Option<(u32, f32)>, Option<Value>)> {
    let mut action = original.clone();
    let mut local = if extras.is_object() {
        extras.clone()
    } else {
        json!({})
    };
    let mut semantic = action.as_object_mut().unwrap().remove("_choice_semantics");
    let ability = action["ability"].clone();
    let arena = ability["namespace"] == "arena";
    if semantic.is_none() && arena {
        let group = &ability["group_id"];
        let name = source(raw, &action);
        let kind = s(&action["kind"]);
        let intrinsic = if ["TapMana", "AnnounceMana", "ActivateMana"].contains(&kind) {
            match n(group) {
                1001..=1005 => Some((n(group) - 1001) as usize),
                1152 => Some(5),
                _ => None,
            }
        } else {
            None
        };
        semantic = Some(if let Some(i) = intrinsic {
            c()["intrinsic"][i].clone()
        } else {
            let verified = lookups().abilities.get(&(name, n(group), kind.into()));
            let key = verified
                .map(|x| json!(x))
                .unwrap_or_else(|| c()["ability_keys"][group.to_string()].clone());
            let status = if verified.is_some() {
                "verified"
            } else if !key.is_null() {
                "text_only"
            } else {
                "unmapped"
            };
            json!({"family":"ability","key":key,"status":status,"production":c()["fixed_productions"][s(&key)]})
        });
    }
    if semantic.is_none() && action["kind"] == "ChooseMode" {
        semantic =
            Some(json!({"family":"mode","key":null,"status":"unknown","additional_mana":null}));
    }
    if semantic.is_none()
        && [
            "AnnounceActivate",
            "Activate",
            "AnnounceMana",
            "ActivateMana",
            "TapMana",
        ]
        .contains(&s(&action["kind"]))
    {
        semantic =
            Some(json!({"family":"ability","key":null,"status":"unmapped","production":null}));
    }
    let Some(semantic) = semantic else {
        return Ok((action, local, None, None));
    };
    let family = s(&semantic["family"]);
    let key = &semantic["key"];
    let known = !key.is_null();
    local[format!("semantic_{family}")] = json!(true);
    local["semantic_known"] = json!(known);
    local["semantic_unknown"] = json!(!known);
    match family {
        "ability" => {
            local["ability_unmapped"] = json!(!known);
            if ["TapMana", "AnnounceMana", "ActivateMana"].contains(&s(&action["kind"])) {
                action = json!({"kind":"AnnounceMana","card":action["card"],"ability":action["ability"],"counter_payment":get(&action,"counter_payment",&json!({})),"production":get(&action,"production",&json!([null,null,null,null,null,null]))});
                if !semantic["production"].is_null() {
                    action["production"] = semantic["production"].clone();
                }
            }
            if known {
                action["ability"] = Value::Null;
                local.as_object_mut().unwrap().remove("ordinal");
            }
        }
        "mode" => {
            if known {
                action["mode"] = Value::Null;
                local.as_object_mut().unwrap().remove("ordinal");
            }
            let cost = &semantic["additional_mana"];
            local["semantic_cost_unknown"] = json!(cost.is_null());
            if !cost.is_null() {
                ensure!(arr(cost).len() == 7, "Invalid canonical mode cost");
                for (i, name) in [
                    "generic",
                    "white",
                    "blue",
                    "black",
                    "red",
                    "green",
                    "colorless",
                ]
                .iter()
                .enumerate()
                {
                    local[format!("mode_mana_{name}")] = cost[i].clone();
                }
            }
        }
        "counter" => {
            if known {
                local.as_object_mut().unwrap().remove("ordinal");
            }
            if !semantic["available_count"].is_null() {
                local["counter_available"] = semantic["available_count"].clone();
            }
        }
        _ => anyhow::bail!("Unsupported semantic family {family}"),
    }
    if action["ability"].is_object() {
        action["ability"] = Value::Null;
    }
    if local.get("ability_unmapped").is_none() {
        local["ability_unmapped"] = json!(arena && action["ability"].is_null());
    }
    let sparse = if known {
        Some((
            *lookups()
                .semantics
                .get(s(key))
                .ok_or_else(|| anyhow::anyhow!("Semantic key outside frozen vocabulary"))?,
            1.,
        ))
    } else {
        None
    };
    Ok((action, local, sparse, Some(semantic)))
}
