use crate::{c, lookups, project::Atom, semantics, util::*};
use anyhow::{Result, ensure};
use serde_json::{Value, json};
use std::collections::{BTreeSet, HashMap};

pub type Sparse = Vec<(u32, f32)>;
#[derive(Clone, Default, serde::Serialize)]
pub struct Record {
    pub nodes: Vec<Sparse>,
    pub local: Vec<Sparse>,
    pub context: Vec<Sparse>,
    pub roles: Vec<[i32; 3]>,
    pub edges: Vec<[i32; 3]>,
    pub refs: Vec<[i32; 2]>,
    pub ref_values: Vec<f32>,
    pub board_nodes: usize,
    pub action: i32,
    pub kind: i32,
    pub identity_ids: Vec<i32>,
    pub identity_base_nodes: Vec<i32>,
    pub identity_roles: Vec<[i32; 3]>,
    pub identity_context: i32,
    pub source_group: Vec<i64>,
    pub source_unique: Vec<i64>,
    pub audits: Vec<Option<Value>>,
}
pub struct Encoder<'a> {
    pub config: &'a Value,
    pub lookup: &'a crate::Lookups,
}
impl Encoder<'_> {
    fn hot(&self, row: &mut Vec<f32>, value: &Value, vocab: &Value) {
        row.extend(arr(vocab).iter().map(|v| f32::from(v == value)));
    }
    fn num(&self, row: &mut Vec<f32>, v: &Value) {
        row.extend(numeric(v));
    }
    fn nums(&self, row: &mut Vec<f32>, obj: &Value, keys: &Value, default: &Value) {
        for k in arr(keys) {
            self.num(row, get(obj, s(k), default));
        }
    }
    fn trait_row(&self, name: &Value) -> Vec<f32> {
        let name = s(name);
        let canonical = self.config["aliases"][name].as_str().unwrap_or(name);
        if let Some(row) = self.lookup.traits.get(canonical) {
            return row.clone();
        }
        arr(&self.config["unknown_traits"])
            .iter()
            .map(|v| v.as_f64().unwrap() as f32)
            .collect()
    }
    fn identity(&self, obj: &Value) -> Value {
        if ["hideInfo", "faceDown", "face_down"]
            .iter()
            .any(|k| truth(&obj[*k]))
        {
            return Value::Null;
        }
        let name = if obj["card"].is_string() {
            &obj["card"]
        } else {
            &obj["name"]
        };
        self.config["aliases"]
            .get(s(name))
            .cloned()
            .unwrap_or(name.clone())
    }
    fn id(&self, name: &Value) -> i32 {
        self.lookup
            .identities
            .get(
                self.config["aliases"]
                    .get(s(name))
                    .and_then(Value::as_str)
                    .unwrap_or(s(name)),
            )
            .copied()
            .unwrap_or(0)
    }
    fn entity(&self, obj: &Value, side: usize, player: bool) -> Vec<f32> {
        let mut row = Vec::new();
        self.hot(
            &mut row,
            &json!(if player {
                "player".to_string()
            } else {
                s(&obj["zone"]).to_lowercase()
            }),
            &self.config["zones"],
        );
        row.extend([
            f32::from(side == 0),
            f32::from(side == 1),
            f32::from(player),
        ]);
        for flag in arr(&self.config["flags"]) {
            row.push(f32::from(truth(&obj[s(flag)])));
        }
        for (field, bits) in [("kinds", 16), ("colors", 6), ("keywords", 64)] {
            let value = obj[field].as_u64().unwrap_or(0);
            row.extend((0..bits).map(|i| f32::from(value & (1 << i) != 0)));
        }
        for key in ["power", "toughness", "damage"] {
            self.num(&mut row, &obj[key]);
        }
        let name = self.identity(obj);
        self.num(&mut row, &self.config["mana_values"][s(&name)]);
        self.nums(
            &mut row,
            &obj["counters"],
            &self.config["base_counters"],
            zero(),
        );
        for key in arr(&self.config["player_stats"]) {
            self.num(&mut row, if player { &obj[s(key)] } else { &Value::Null });
        }
        for i in 0..6 {
            self.num(
                &mut row,
                if player {
                    obj.get("mana").map(|v| &v[i]).unwrap_or(zero())
                } else {
                    zero()
                },
            );
        }
        self.hot(
            &mut row,
            &obj["entry_choice"]["BasicLandType"],
            &self.config["basics"],
        );
        let named = &obj["counters"]["named"];
        for key in arr(&self.config["named_counters"]) {
            let count = arr(named)
                .iter()
                .find(|r| r[0] == *key)
                .map(|r| &r[1])
                .unwrap_or(zero());
            self.num(&mut row, count);
        }
        for key in arr(&self.config["standard_player_stats"]) {
            let value = if player {
                json!(
                    obj[s(key)]
                        .as_i64()
                        .unwrap_or_else(|| i64::from(obj[s(key)] == true))
                )
            } else {
                Value::Null
            };
            self.num(&mut row, &value);
        }
        if truth(&obj["_native_flags"]["controller_unknown"]) {
            let start = arr(&self.config["zones"]).len();
            row[start] = 0.;
            row[start + 1] = 0.;
        }
        row
    }
    fn extras(&self, action: &Value) -> Vec<f32> {
        let mut row = Vec::new();
        let value = &action["value"];
        let entry = if value.is_object() {
            value
        } else {
            &Value::Null
        };
        let effect = &action["effect"];
        let nested = &effect["ExileReflexive"];
        let destination = &action["destination"];
        for i in 0..6 {
            self.num(
                &mut row,
                action
                    .get("production")
                    .map(|v| &v[i])
                    .unwrap_or(&Value::Null),
            );
        }
        for name in arr(&self.config["number_fields"]) {
            let key = s(name);
            let number = match key {
                "destination_count" => &destination["BattlefieldThenHand"]["battlefield"],
                "replacement_ability" => &nested["ability"],
                _ => &action[key],
            };
            self.num(
                &mut row,
                if number.is_number() {
                    number
                } else {
                    &Value::Null
                },
            );
        }
        self.num(&mut row, if truth(entry) { &Value::Null } else { value });
        self.hot(&mut row, &entry["BasicLandType"], &self.config["basics"]);
        self.hot(
            &mut row,
            if destination.is_string() {
                destination
            } else {
                &Value::Null
            },
            &self.config["destinations"],
        );
        for name in arr(&self.config["bool_fields"]) {
            let v = &action[s(name)];
            let value = if v.is_boolean() {
                json!(i32::from(truth(v)))
            } else {
                Value::Null
            };
            self.num(&mut row, &value);
        }
        self.hot(&mut row, &action["face"], &self.config["faces"]);
        for i in 0..6 {
            self.num(&mut row, &action["cost"]["colored"][i]);
        }
        self.num(&mut row, &action["cost"]["generic"]);
        let permission = &action["permission"];
        self.hot(
            &mut row,
            if permission.is_array() {
                &permission[1]
            } else {
                &action["permanent_type"]
            },
            &self.config["permanent_types"],
        );
        for category in arr(&self.config["categories"]) {
            let key = s(&category[0]);
            let first = |v: &Value| {
                v.as_object()
                    .and_then(|o| o.keys().next())
                    .map(|s| json!(s))
                    .unwrap_or(Value::Null)
            };
            let selected = match key {
                "effect_kind" => {
                    if effect.is_object() {
                        first(effect)
                    } else if effect.is_string() {
                        effect.clone()
                    } else {
                        Value::Null
                    }
                }
                "creature_type" => {
                    if truth(&action["creature_type"]) {
                        action["creature_type"].clone()
                    } else {
                        entry["CreatureType"].clone()
                    }
                }
                "entry_kind" => first(entry),
                "entry_color" => entry["Color"].clone(),
                "entry_parity" => entry["ManaValueParity"].clone(),
                "destination_kind" => {
                    if destination.is_object() {
                        first(destination)
                    } else {
                        destination.clone()
                    }
                }
                "defender_kind" => {
                    let d = &action["defender"];
                    if !truth(d) {
                        Value::Null
                    } else if d.get("card").is_some() {
                        json!(if action["kind"] == "AttackBattle" {
                            "Battle"
                        } else {
                            "Planeswalker"
                        })
                    } else {
                        first(d)
                    }
                }
                _ => action[key].clone(),
            };
            self.hot(&mut row, &selected, &category[1]);
        }
        let choice = if truth(&action["token"]) {
            &action["token"]
        } else if truth(&entry["CardName"]) {
            &entry["CardName"]
        } else if action["card"].is_string() {
            &action["card"]
        } else {
            &Value::Null
        };
        row.push(f32::from(!choice.is_null()));
        row.extend(if choice.is_null() {
            vec![0.; arr(&self.config["unknown_traits"]).len()]
        } else {
            self.trait_row(choice)
        });
        for name in arr(&self.config["named_counters"]) {
            let count = arr(&action["counter_payment"]["named"])
                .iter()
                .find(|r| r[0] == *name)
                .map(|r| &r[1])
                .unwrap_or(zero());
            self.num(&mut row, count);
        }
        row
    }
    fn roles(&self, action: &Value) -> Value {
        let mut roles = action.clone();
        let nested = &action["effect"]["ExileReflexive"];
        let obj = [
            &action["object"],
            &action["sacrifice"],
            &action["source"],
            &action["equipment"],
            &nested["source"],
        ]
        .into_iter()
        .find(|v| truth(v));
        if let Some(obj) = obj {
            roles["card"] = obj["card"].clone();
        } else if !action["grantor"].is_null() && action.get("card").is_none() {
            roles["card"] = action["grantor"]["card"].clone();
        }
        if !action["beneficiary"].is_null() {
            roles["target"] = json!({"Player":action["beneficiary"]});
        }
        if !action["player"].is_null() {
            roles["target"] = json!({"Player":action["player"]});
        }
        let defender = &action["defender"];
        if !defender.is_null() {
            roles["target"] = if defender.get("card").is_some() {
                json!({"Card":defender["card"]})
            } else if defender.get("Player").is_some() {
                defender.clone()
            } else {
                json!({"Card":defender.as_object().unwrap().values().next().unwrap()["card"]})
            };
        }
        let mut other = if truth(&action["permission"]) {
            &action["permission"]
        } else {
            &action["exiled"]
        };
        if action["graveyard"].is_object() {
            other = &action["graveyard"]
        }
        if other.is_null()
            && !action["grantor"].is_null()
            && (action.get("card").is_some() || obj.is_some())
        {
            other = &action["grantor"]
        }
        if other.is_array() {
            other = &other[0]
        }
        if !other.is_null() {
            roles["attacker"] = other["card"].clone();
        }
        roles
    }
    fn sparse(&self, row: &[f32]) -> Sparse {
        row.iter()
            .enumerate()
            .filter(|(_, v)| **v != 0.)
            .map(|(i, v)| (i as u32, *v))
            .collect()
    }
    fn append(&self, out: &mut Sparse, row: &[f32], offset: usize) {
        out.extend(
            row.iter()
                .enumerate()
                .filter(|(_, v)| **v != 0.)
                .map(|(i, v)| ((offset + i) as u32, *v)),
        );
    }
    fn flags(&self, values: &Value, flags: &Value, numbers: &Value) -> Vec<f32> {
        let mut out = arr(flags)
            .iter()
            .map(|k| f32::from(truth(&values[s(k)])))
            .collect::<Vec<_>>();
        for k in arr(numbers) {
            self.num(&mut out, &values[s(k)]);
        }
        out
    }
    fn row_key(&self, row: &[f32]) -> Vec<u8> {
        row.iter().flat_map(|x| x.to_le_bytes()).collect()
    }
    fn resolve(
        &self,
        target: &Value,
        lookup: &HashMap<String, usize>,
        stack: &HashMap<String, Value>,
    ) -> Option<usize> {
        if !truth(target) {
            return None;
        }
        for key in ["Player", "Card", "Spell"] {
            if let Some(v) = target.get(key) {
                return lookup.get(&v.to_string()).copied();
            }
        }
        if let Some(v) = target.get("Stack") {
            return stack
                .get(&v.to_string())
                .and_then(|p| lookup.get(&p["card"].to_string()))
                .copied();
        }
        None
    }
    fn named_id(
        &self,
        name: &Value,
        base: i32,
        ids: &mut Vec<i32>,
        nodes: &mut Vec<i32>,
        lookup: &mut HashMap<(i32, i32), i32>,
    ) -> i32 {
        let id = self.id(name);
        if id == 0 {
            return 0;
        }
        *lookup.entry((id, base)).or_insert_with(|| {
            let index = ids.len() as i32;
            ids.push(id);
            nodes.push(base);
            index
        })
    }

    pub fn encode(&self, atom: &Atom) -> Result<Record> {
        let raw = &atom.raw;
        let viewer = n(&json!(if raw["actor"] == "P0" { 0 } else { 1 })) as usize;
        let me = &raw["actor"];
        let mut record = Record::default();
        let mut choices = Vec::new();
        let mut locals = Vec::new();
        let mut semantic_columns = Vec::new();
        for (i, action) in atom.actions.iter().enumerate() {
            let ability = &action["ability"];
            record.source_group.push(n(&ability["group_id"]));
            record.source_unique.push(n(&ability["unique_id"]));
            let (a, local, column, audit) = if raw["_playback_prepared"] == true {
                (
                    action.clone(),
                    atom.extras[i].clone(),
                    None,
                    Some(raw["_playback_audits"][i].clone()),
                )
            } else {
                semantics::normalize(raw, action, atom.extras.get(i).unwrap_or(&Value::Null))?
            };
            choices.push(a);
            locals.push(local);
            semantic_columns.push(column);
            record.audits.push(audit);
        }
        let mut objects = arr(&raw["objects"]).to_vec();
        let mut seen = HashMap::new();
        let mut dedup = Vec::new();
        for o in objects {
            if let Some(index) = seen.get(&o["id"].to_string()).copied() {
                dedup[index] = o
            } else {
                seen.insert(o["id"].to_string(), dedup.len());
                dedup.push(o)
            }
        }
        objects = dedup;
        let players = vec![
            raw["players"][viewer].clone(),
            raw["players"][1 - viewer].clone(),
        ];
        let mut rows = Vec::new();
        let mut traits = vec![vec![0.; arr(&self.config["unknown_traits"]).len()]; 2];
        let mut lookup = HashMap::new();
        lookup.insert(json!(format!("P{viewer}")).to_string(), 0);
        lookup.insert(json!(format!("P{}", 1 - viewer)).to_string(), 1);
        for (i, p) in players.iter().enumerate() {
            rows.push(self.entity(p, i, true));
        }
        for (i, o) in objects.iter().enumerate() {
            rows.push(self.entity(o, usize::from(o["controller"] != *me), false));
            traits.push(self.trait_row(&self.identity(o)));
            lookup.insert(o["id"].to_string(), i + 2);
        }
        let board_count = rows.len();
        ensure!(
            rows.iter()
                .all(|r| r.len() == n(&self.config["base_spec"]["entities"]) as usize),
            "Entity width mismatch"
        );
        let stack: Vec<_> = arr(&raw["stack"])
            .iter()
            .chain(arr(&raw["waiting_triggers"]))
            .cloned()
            .collect();
        let stack_by_id: HashMap<_, _> = stack
            .iter()
            .map(|p| (p["id"].to_string(), p.clone()))
            .collect();
        let pending = if truth(&raw["announcing"]) {
            &raw["announcing"]
        } else if truth(&raw["resolving"]) {
            &raw["resolving"]
        } else {
            &Value::Null
        };
        let mut edge = BTreeSet::new();
        for (i, o) in objects.iter().enumerate() {
            if !truth(&o["_native_flags"]["controller_unknown"]) {
                if let Some(j) = lookup.get(&o["controller"].to_string()) {
                    edge.insert(((i + 3) as i32, (*j + 1) as i32, 0));
                }
            }
            if let Some(j) = lookup.get(&o["attached_to"]["card"].to_string()) {
                edge.insert(((i + 3) as i32, (*j + 1) as i32, 1));
            }
        }
        for packet in stack.iter().chain(std::iter::once(pending)) {
            if let Some(i) = lookup.get(&packet["card"].to_string()) {
                for t in arr(&packet["targets"]) {
                    if let Some(j) = self.resolve(&t["target"], &lookup, &stack_by_id) {
                        edge.insert(((*i + 1) as i32, (j + 1) as i32, 2));
                    }
                }
            }
        }
        for pair in arr(&raw["stack"]).windows(2) {
            if let (Some(i), Some(j)) = (
                lookup.get(&pair[0]["card"].to_string()),
                lookup.get(&pair[1]["card"].to_string()),
            ) {
                edge.insert(((*i + 1) as i32, (*j + 1) as i32, 3));
            }
        }
        for pair in arr(&raw["blocks"]) {
            if let (Some(i), Some(j)) = (
                lookup.get(&pair[0].to_string()),
                lookup.get(&pair[1].to_string()),
            ) {
                edge.insert(((*i + 1) as i32, (*j + 1) as i32, 1));
            }
        }
        record.edges = edge.into_iter().map(|(a, b, c)| [a, b, c]).collect();
        let base_role = n(&self.config["base_role"]) as usize;
        let mut dense_nodes = vec![vec![0.; base_role]];
        for i in 0..board_count {
            let mut row = vec![1.];
            row.extend(&traits[i]);
            row.extend(&rows[i]);
            dense_nodes.push(row);
        }
        let mut row_lookup = HashMap::new();
        for (i, r) in dense_nodes.iter().enumerate() {
            row_lookup.insert(self.row_key(r), i as i32);
        }
        let mut identity_ids = vec![0; 3];
        identity_ids.extend(objects.iter().map(|o| self.id(&self.identity(o))));
        let mut identity_nodes = (0..identity_ids.len() as i32).collect::<Vec<_>>();
        let mut named = HashMap::new();
        for (ci, a) in choices.iter().enumerate() {
            let kind = s(&a["kind"]);
            let ki = *self
                .lookup
                .actions
                .get(kind)
                .ok_or_else(|| anyhow::anyhow!("Unknown action kind {kind}"))?;
            let expected = &self.config["actions"][ki][1];
            ensure!(
                a.as_object().unwrap().len() == arr(expected).len() + 1
                    && arr(expected).iter().all(|k| a.get(s(k)).is_some()),
                "Invalid action fields: {a}"
            );
            let r = self.roles(a);
            let packet = if kind == "PutTrigger" {
                stack_by_id
                    .get(&a["id"].to_string())
                    .unwrap_or(&Value::Null)
            } else {
                pending
            };
            let source = lookup
                .get(
                    &r.get("card")
                        .or_else(|| r.get("blocker"))
                        .unwrap_or(&packet["card"])
                        .to_string(),
                )
                .copied();
            let target = self.resolve(&r["target"], &lookup, &stack_by_id);
            let other = lookup.get(&r["attacker"].to_string()).copied();
            let mut role_ids = [0; 3];
            for (role, index) in [source, target, other].into_iter().enumerate() {
                let name = if role == 0 {
                    &packet["source_card"]
                } else {
                    &Value::Null
                };
                let row = if let Some(index) = index {
                    dense_nodes[index + 1].clone()
                } else {
                    let mut row = vec![f32::from(!name.is_null())];
                    row.extend(if name.is_null() {
                        vec![0.; traits[0].len()]
                    } else {
                        self.trait_row(name)
                    });
                    row.resize(base_role, 0.);
                    row
                };
                let key = self.row_key(&row);
                let node = if let Some(i) = row_lookup.get(&key) {
                    *i
                } else {
                    let i = dense_nodes.len() as i32;
                    dense_nodes.push(row);
                    row_lookup.insert(key, i);
                    i
                };
                role_ids[role] = node;
            }
            record.roles.push(role_ids);
            let mut row = vec![0.; arr(&self.config["actions"]).len()];
            row[ki] = 1.;
            self.num(&mut row, &a["ability"]);
            self.num(&mut row, &a["amount"]);
            for i in 0..6 {
                self.num(
                    &mut row,
                    a.get("payment").map(|v| &v[i]).unwrap_or(&Value::Null),
                );
            }
            for key in ["pay", "accept"] {
                let value = if a.get(key).is_some() {
                    json!(i32::from(truth(&a[key])))
                } else {
                    Value::Null
                };
                self.num(&mut row, &value);
            }
            self.nums(
                &mut row,
                &a["counter_payment"],
                &self.config["base_counters"],
                zero(),
            );
            row.extend(self.extras(a));
            ensure!(
                row.len() == n(&self.config["base_local"]) as usize,
                "Local width mismatch {} vs {} ({kind})",
                row.len(),
                self.config["base_local"]
            );
            let mut sparse = self.sparse(&row);
            let mut local = locals[ci].clone();
            if local.get("finish").is_none() {
                local["finish"] = json!(kind.starts_with("Finish"));
            }
            self.append(
                &mut sparse,
                &self.flags(
                    &local,
                    &self.config["local_flags"],
                    &self.config["local_numbers"],
                ),
                n(&self.config["base_local"]) as usize,
            );
            if let Some((key, value)) = semantic_columns[ci] {
                sparse.push((
                    (n(&self.config["base_local"]) + n(&self.config["local_scalar_extra"])) as u32
                        + key,
                    value,
                ));
            }
            if raw["_playback_prepared"] == true {
                for pair in arr(&raw["_playback_semantics"][ci]) {
                    sparse.push((
                        (n(&self.config["base_local"]) + n(&self.config["local_scalar_extra"]))
                            as u32
                            + n(&pair[0]) as u32,
                        pair[1].as_f64().unwrap() as f32,
                    ));
                }
            }
            record.local.push(sparse);
            let linked: Vec<_> = [source, target, other].into_iter().flatten().collect();
            let mut refs = vec![0f32; board_count];
            for i in &linked {
                refs[*i] += 1.;
            }
            for (i, value) in refs.iter().enumerate() {
                if *value != 0. {
                    record.refs.push([ci as i32, i as i32]);
                    record.ref_values.push(*value / linked.len().max(1) as f32);
                }
            }
            let source_id = source.map(|i| (i + 1) as i32).unwrap_or_else(|| {
                self.named_id(
                    packet
                        .get("_identity_source_card")
                        .unwrap_or(&packet["source_card"]),
                    role_ids[0],
                    &mut identity_ids,
                    &mut identity_nodes,
                    &mut named,
                )
            });
            let target_id = if let Some(i) = target {
                (i + 1) as i32
            } else if r["target"].get("Stack").is_some() {
                let packet = stack_by_id
                    .get(&r["target"]["Stack"].to_string())
                    .unwrap_or(&Value::Null);
                self.named_id(
                    packet
                        .get("_identity_source_card")
                        .unwrap_or(&packet["source_card"]),
                    role_ids[1],
                    &mut identity_ids,
                    &mut identity_nodes,
                    &mut named,
                )
            } else {
                0
            };
            record
                .identity_roles
                .push([source_id, target_id, other.map_or(0, |i| (i + 1) as i32)]);
        }
        record.identity_context = lookup
            .get(&pending["card"].to_string())
            .map(|i| (i + 1) as i32)
            .unwrap_or_else(|| {
                self.named_id(
                    pending
                        .get("_identity_source_card")
                        .unwrap_or(&pending["source_card"]),
                    0,
                    &mut identity_ids,
                    &mut identity_nodes,
                    &mut named,
                )
            });
        record.identity_ids = identity_ids;
        record.identity_base_nodes = identity_nodes;
        record.nodes = dense_nodes.iter().map(|r| self.sparse(r)).collect();
        for (i, p) in players.iter().enumerate() {
            let mut counts = p["counters"].clone();
            if !counts.is_object() {
                counts = json!({});
            }
            for r in arr(&p["other_counters"]) {
                counts[s(&r["kind"]).to_lowercase()] = r["count"].clone();
            }
            if counts.get("poison").is_none() {
                counts["poison"] = p["poison_counters"].clone();
            }
            let mut row = self.flags(
                &p["_native_flags"],
                &self.config["node_flags"],
                &Value::Null,
            );
            for key in arr(&self.config["node_counters"]) {
                row.push(numeric(&counts[s(key)])[0]);
            }
            self.append(&mut record.nodes[i + 1], &row, base_role);
        }
        for (i, o) in objects.iter().enumerate() {
            let mut values = if o["_native_flags"].is_object() {
                o["_native_flags"].clone()
            } else {
                json!({})
            };
            values["unknown_identity"] = json!(self.id(&self.identity(o)) == 0);
            values["face_down"] = json!(truth(&o["hideInfo"]) || truth(&o["faceDown"]));
            let mut row = self.flags(&values, &self.config["node_flags"], &Value::Null);
            for key in arr(&self.config["node_counters"]) {
                row.push(numeric(&o["counters"][s(key)])[0]);
            }
            self.append(&mut record.nodes[i + 3], &row, base_role);
        }
        let own: Vec<_> = objects.iter().filter(|o| o["controller"] == *me).collect();
        let hand: Vec<_> = own
            .iter()
            .filter(|o| s(&o["zone"]).eq_ignore_ascii_case("hand"))
            .collect();
        let battlefield: Vec<_> = own
            .iter()
            .filter(|o| s(&o["zone"]).eq_ignore_ascii_case("battlefield"))
            .collect();
        let mut context = Vec::new();
        self.hot(&mut context, &raw["step"], &self.config["steps"]);
        self.hot(&mut context, &raw["decision"], &self.config["decisions"]);
        context.extend([
            f32::from(raw["active"] == *me),
            f32::from(truth(pending)),
            f32::from(truth(&raw["announcing_payment"])),
        ]);
        for v in [
            raw["turn"].clone(),
            json!(arr(&raw["stack"]).len()),
            json!(arr(&raw["waiting_triggers"]).len()),
            json!(hand.len()),
            json!(hand.iter().filter(|o| n(&o["kinds"]) & 2 != 0).count()),
            json!(
                battlefield
                    .iter()
                    .filter(|o| n(&o["kinds"]) & 2 != 0 && !truth(&o["tapped"]))
                    .count()
            ),
            json!(
                battlefield
                    .iter()
                    .filter(|o| n(&o["kinds"]) & 2 == 0)
                    .count()
            ),
            json!(hand.iter().filter(|o| n(&o["kinds"]) & 1 != 0).count()),
        ] {
            self.num(&mut context, &v);
        }
        context.extend(if pending["source_card"].is_null() {
            vec![0.; traits[0].len()]
        } else {
            self.trait_row(&pending["source_card"])
        });
        self.num(&mut context, &raw["targeting_group"]);
        self.num(&mut context, &pending["x"]);
        self.num(
            &mut context,
            &json!(i32::from(truth(&pending["cast"]["kicker"]))),
        );
        for key in ["required", "available"] {
            for i in 0..6 {
                self.num(&mut context, &raw["mana_payment"][key][i]);
            }
        }
        ensure!(
            context.len() == n(&self.config["base_spec"]["context"]) as usize,
            "Context width mismatch"
        );
        let mut sparse = self.sparse(&context);
        let mut extra = merged(&json!({"state_complete":true}), &raw["_native_context"]);
        extra = merged(&extra, &atom.context);
        extra = crate::project::canonical(s(&raw["decision"]), &extra);
        self.append(
            &mut sparse,
            &self.flags(
                &extra,
                &self.config["context_flags"],
                &self.config["context_numbers"],
            ),
            context.len(),
        );
        if truth(&raw["_unknown_step"]) {
            sparse.retain(|(i, _)| *i >= arr(&self.config["steps"]).len() as u32);
        }
        record.context = vec![sparse];
        record.board_nodes = board_count;
        record.action = atom.positives[0] as i32;
        record.kind = *self
            .lookup
            .actions
            .get(s(&atom.actions[record.action as usize]["kind"]))
            .ok_or_else(|| anyhow::anyhow!("Original action kind unknown"))?
            as i32;
        Ok(record)
    }
}

pub fn encode(atom: &Atom) -> Result<Record> {
    Encoder {
        config: c(),
        lookup: lookups(),
    }
    .encode(atom)
}
