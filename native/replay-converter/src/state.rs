use crate::{c, util::*};
use anyhow::{Result, ensure};
use serde_json::{Value, json};
use std::collections::{HashMap, HashSet};

pub const COLORS: [&str; 6] = ["White", "Blue", "Black", "Red", "Green", "Colorless"];
pub fn mana(units: &Value) -> Value {
    let mut out = [0i64; 6];
    for u in arr(units) {
        if let Some(i) = COLORS
            .iter()
            .position(|x| *x == s(&u["color"]).trim_start_matches("ManaColor_"))
        {
            out[i] += n(&u["count"]);
        }
    }
    json!(out)
}
fn bits(values: &Value, prefix: &str, vocabulary: &[&str]) -> u64 {
    arr(values).iter().fold(0, |mask, v| {
        mask | vocabulary
            .iter()
            .position(|x| *x == s(v).trim_start_matches(prefix))
            .map_or(0, |i| 1 << i)
    })
}
fn number(v: &Value, key: &str) -> Value {
    if v[key].is_object() {
        get(&v[key], "value", &json!(0)).clone()
    } else {
        v[key].clone()
    }
}
fn detail<'a>(a: &'a Value, key: &str) -> &'a Value {
    for d in arr(&a["details"]) {
        if d["key"] == key {
            for f in ["valueInt32", "valueUint32", "valueString"] {
                if let Some(x) = d.get(f) {
                    return x;
                }
            }
        }
    }
    &Value::Null
}
fn has_type(a: &Value, typ: &str) -> bool {
    arr(&a["type"]).iter().any(|x| x == typ)
}
pub fn ability(offer: &Value, obj: &Value) -> Value {
    let mut group = offer["abilityGrpId"].clone();
    let unique = &offer["uniqueAbilityId"];
    if group.is_null() && !unique.is_null() {
        let matches: Vec<_> = arr(&obj["uniqueAbilities"])
            .iter()
            .filter(|x| x["id"] == *unique)
            .collect();
        if matches.len() == 1 {
            group = matches[0]["grpId"].clone()
        }
    }
    if group.is_null() && unique.is_null() {
        Value::Null
    } else {
        json!({"namespace":"arena","group_id":group,"unique_id":unique,"engine_slot":null})
    }
}
fn source_identity(obj: &Value, objects: &HashMap<String, &Value>, mapping: &Value) -> Value {
    if obj["type"] != "GameObjectType_Ability" {
        return mapping[obj["grpId"].to_string()].clone();
    }
    let parent = objects
        .get(&obj["parentId"].to_string())
        .copied()
        .unwrap_or(&Value::Null);
    if truth(&parent["isFacedown"]) && !truth(&parent["grpId"]) {
        return Value::Null;
    }
    let group = if truth(&obj["objectSourceGrpId"]) {
        &obj["objectSourceGrpId"]
    } else {
        &parent["grpId"]
    };
    mapping[group.to_string()].clone()
}
fn counters(observation: &Value, ids: &[Value]) -> HashMap<String, Value> {
    let complete = truth(&observation["stateComplete"]);
    let mut out = HashMap::new();
    for obj in ids {
        out.insert(
            obj["instanceId"]
                .as_i64()
                .map(|x| x.to_string())
                .unwrap_or_else(|| obj["systemSeatNumber"].to_string()),
            if complete {
                json!({})
            } else {
                json!({"plus_one":null,"minus_one":null,"stun":null,"loyalty":null,"lore":null})
            },
        );
    }
    let mut seen = HashSet::new();
    for a in arr(&observation["persistentAnnotations"])
        .iter()
        .chain(arr(&observation["annotations"]))
    {
        if !has_type(a, "AnnotationType_Counter") {
            continue;
        }
        if !a["id"].is_null() && !seen.insert(a["id"].to_string()) {
            continue;
        }
        let kinds = arr(detail(a, "counter_type"));
        let amounts = arr(detail(a, "count"));
        if kinds.len() != 1 || amounts.len() != 1 || amounts[0].as_i64().is_none_or(|n| n < 0) {
            continue;
        }
        let enum_name = &c()["counter_types"][kinds[0].to_string()];
        let name = if enum_name.is_string() {
            counter_name(s(enum_name))
        } else {
            format!("arena_counter_{}", kinds[0])
        };
        for id in arr(&a["affectedIds"]) {
            if let Some(row) = out.get_mut(&id.to_string()) {
                row[&name] = amounts[0].clone();
            }
        }
    }
    for obj in ids {
        if let Some(loyalty) = obj.get("loyalty") {
            let key = obj["instanceId"]
                .as_i64()
                .map(|x| x.to_string())
                .unwrap_or_else(|| obj["systemSeatNumber"].to_string());
            if let Some(row) = out.get_mut(&key) {
                row["loyalty"] = if loyalty.is_object() {
                    get(loyalty, "value", &json!(0)).clone()
                } else {
                    loyalty.clone()
                };
            }
        }
    }
    out
}
fn stack_packets(
    observation: &Value,
    objects: &HashMap<String, &Value>,
    mapping: &Value,
) -> Vec<Value> {
    let ids: Vec<Value> = arr(&observation["zones"])
        .iter()
        .filter(|z| z["type"] == "ZoneType_Stack")
        .flat_map(|z| arr(&z["objectInstanceIds"]))
        .filter(|id| objects.contains_key(&id.to_string()))
        .cloned()
        .collect();
    let mut targets: HashMap<String, Vec<Value>> =
        ids.iter().map(|id| (id.to_string(), Vec::new())).collect();
    let mut unknown = HashSet::new();
    let mut seen = HashSet::new();
    let persistent = arr(&observation["persistentAnnotations"]);
    let keys: HashSet<_> = persistent
        .iter()
        .filter(|a| has_type(a, "AnnotationType_TargetSpec"))
        .map(|a| (a["affectorId"].to_string(), detail(a, "index").to_string()))
        .collect();
    let annotations = persistent
        .iter()
        .chain(arr(&observation["annotations"]).iter().filter(|a| {
            !keys.contains(&(a["affectorId"].to_string(), detail(a, "index").to_string()))
        }));
    for a in annotations {
        let source = a["affectorId"].to_string();
        if !targets.contains_key(&source) || !has_type(a, "AnnotationType_TargetSpec") {
            continue;
        }
        let indices = arr(detail(a, "index"));
        let index = if indices.len() == 1 {
            indices[0].clone()
        } else {
            Value::Null
        };
        for id in arr(&a["affectedIds"]) {
            let target = if !player(id).is_null() {
                json!({"Player":player(id)})
            } else if ids.contains(id) {
                json!({"Stack":id})
            } else if objects.contains_key(&id.to_string()) {
                json!({"Card":id})
            } else {
                unknown.insert(source.clone());
                continue;
            };
            if seen.insert((source.clone(), index.to_string(), target.to_string())) {
                targets
                    .get_mut(&source)
                    .unwrap()
                    .push(json!({"group":index,"target":target}));
            }
        }
        if arr(&a["affectedIds"]).is_empty() || truth(&a["_redacted_references"]) {
            unknown.insert(source);
        }
    }
    ids.iter().map(|id|{let o=objects[&id.to_string()];json!({"id":id,"card":id,"source_card":source_identity(o,objects,mapping),"targets":targets[&id.to_string()],"targets_known":truth(&observation["stateComplete"])&&truth(&observation["_target_visibility_checked"])&&!unknown.contains(&id.to_string()),"arena_source_id":if objects.contains_key(&o["parentId"].to_string()){o["parentId"].clone()}else{Value::Null}})}).collect()
}
pub fn raw(observation: &Value, row: &Value, prompt: &Value, mapping: &Value) -> Result<Value> {
    let seat = &row["seat"];
    ensure!(!player(seat).is_null(), "source_gap:unknown_recording_seat");
    let objects = arr(&observation["gameObjects"]);
    let native: HashMap<String, &Value> = objects
        .iter()
        .map(|o| (o["instanceId"].to_string(), o))
        .collect();
    let counts = counters(observation, objects);
    let player_counts = counters(observation, arr(&observation["players"]));
    let zones: HashMap<String, &Value> = arr(&observation["zones"])
        .iter()
        .map(|z| (z["zoneId"].to_string(), z))
        .collect();
    let mut out = Vec::new();
    let known_mask = c()["keyword_groups"]
        .as_object()
        .unwrap()
        .values()
        .fold(0u64, |mask, v| mask | (1 << n(v)));
    for o in objects {
        let zone = if truth(&o["_native_zone"]) {
            s(&o["_native_zone"])
        } else {
            s(&zones
                .get(&o["zoneId"].to_string())
                .copied()
                .unwrap_or(&Value::Null)["type"])
            .trim_start_matches("ZoneType_")
        };
        let facedown = truth(&o["isFacedown"]) && !truth(&o["grpId"]);
        let name = if facedown {
            Value::Null
        } else {
            source_identity(o, &native, mapping)
        };
        let mut keyword = 0u64;
        for a in arr(&o["uniqueAbilities"]) {
            if let Some(bit) = c()["keyword_groups"][a["grpId"].to_string()].as_u64() {
                keyword |= 1 << bit;
            }
        }
        let known = if o.get("uniqueAbilities").is_some() {
            known_mask
        } else {
            0
        };
        let controller = player(&o["controllerSeatId"]);
        out.push(json!({"id":o["instanceId"],"card":name,"name":if name.is_null(){json!("")}else{name},"zone":zone,"controller":if controller.is_null(){player(seat)}else{controller},"kinds":bits(&o["cardTypes"],"CardType_",&["Creature","Land","Sorcery","Instant","Artifact","Enchantment","Planeswalker","Kindred","Battle"]),"colors":bits(&o["color"],"CardColor_",&COLORS),"keywords":keyword,"_keyword_known_mask":known,"power":number(o,"power"),"toughness":number(o,"toughness"),"damage":number(o,"damage"),"tapped":truth(&o["isTapped"]),"summoning_sick":truth(&o["hasSummoningSickness"]),"attacking":truth(&o["attackState"])&&!s(&o["attackState"]).ends_with("_None"),"counters":counts[&o["instanceId"].to_string()],"faceDown":facedown,"_native_flags":{"zone.sideboard":zone=="Sideboard","face_down":facedown,"token":o["type"]=="GameObjectType_Token","ability":o["type"]=="GameObjectType_Ability"||o["type"]=="GameObjectType_Emblem","controller_unknown":player(&o["controllerSeatId"]).is_null(),"keywords_unknown":known==0,"counters_unknown":!truth(&observation["stateComplete"])}}));
    }
    let mut players = Vec::new();
    for seat in [1, 2] {
        let p = arr(&observation["players"])
            .iter()
            .find(|p| p["systemSeatNumber"] == seat)
            .unwrap_or(&Value::Null);
        let mut counts = HashMap::new();
        for z in arr(&observation["zones"]) {
            if z["ownerSeatId"] == seat {
                counts.insert(s(&z["type"]), z["objectCount"].clone());
            }
        }
        let counters = player_counts
            .get(&seat.to_string())
            .cloned()
            .unwrap_or(json!({}));
        let poison = counters
            .get("poison")
            .or_else(|| p.get("poisonCount"))
            .or_else(|| p.get("poisonCounters"))
            .cloned()
            .unwrap_or(if truth(&observation["stateComplete"]) {
                json!(0)
            } else {
                Value::Null
            });
        players.push(json!({"life":p["lifeTotal"],"hand_count":counts.get("ZoneType_Hand"),"library_count":counts.get("ZoneType_Library"),"poison_counters":poison,"counters":counters,"_native_flags":{"counters_unknown":!truth(&observation["stateComplete"])},"mana":if truth(p){mana(&p["manaPool"])}else{json!([null,null,null,null,null,null])}}));
    }
    let turn = &observation["turnInfo"];
    let mut step = s(&turn["step"]).trim_start_matches("Step_");
    if !arr(&c()["steps"]).iter().any(|x| x == step) {
        step = s(&turn["phase"]).trim_start_matches("Phase_")
    };
    let known = arr(&c()["steps"]).iter().any(|x| x == step);
    let stack = stack_packets(observation, &native, mapping);
    let mut blocks = Vec::new();
    for o in objects {
        let infos = if o["blockInfo"].is_array() {
            arr(&o["blockInfo"]).to_vec()
        } else {
            vec![o["blockInfo"].clone()]
        };
        for info in infos {
            for a in arr(&info["attackerIds"]) {
                blocks.push(json!([o["instanceId"], a]));
            }
        }
    }
    let mut raw = json!({"schema":198,"revision":row["index"],"actor":player(seat),"viewer":player(seat),"active":if player(&turn["activePlayer"]).is_null(){player(seat)}else{player(&turn["activePlayer"])},"decision":"priority","turn":turn["turnNumber"],"step":if known{step}else{"Pregame"},"players":players,"objects":out,"stack":stack,"waiting_triggers":[],"blocks":blocks,"outcome":null,"actions":[],"_unknown_step":!known,"_native_context":{"state_complete":truth(&observation["stateComplete"]),"state_partial":!truth(&observation["stateComplete"]),"stack_targets_unknown":stack.iter().any(|p|!truth(&p["targets_known"]))}});
    let mut source = Value::Null;
    if let Some(fields) = prompt.as_object() {
        for value in fields.values() {
            if truth(&value["sourceId"]) {
                source = value["sourceId"].clone();
                break;
            }
        }
    }
    if source.is_null() {
        for p in arr(&prompt["prompt"]["parameters"]) {
            if p["parameterName"] == "CardId" && truth(&p["numberValue"]) {
                source = p["numberValue"].clone();
                break;
            }
        }
    }
    if let Some(o) = arr(&raw["objects"]).iter().find(|o| o["id"] == source) {
        raw["announcing"] = json!({"card":source,"source_card":o["card"]});
    }
    Ok(raw)
}
pub fn ensure(raw: &mut Value, id: &Value, name: &Value, zone: &str) {
    if id.is_null() || !player(id).is_null() || arr(&raw["objects"]).iter().any(|o| o["id"] == *id)
    {
        return;
    }
    let obj = json!({"id":id,"name":if name.is_null(){json!("")}else{name.clone()},"card":name,"zone":zone,"controller":raw["actor"],"power":null,"toughness":null,"damage":null,"_native_flags":{"controller_unknown":true,"selected":false,"zone.deck":zone=="Deck","zone.sideboard":zone=="Sideboard"}});
    raw["objects"].as_array_mut().unwrap().push(obj);
    raw["_native_context"]["state_partial"] = json!(true);
}
