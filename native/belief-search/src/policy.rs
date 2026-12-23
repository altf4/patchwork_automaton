//! Map *legal* actions to the frozen schema-198 policy feature vocabulary.
//! The projected actions never go back to the simulator. Keep the original
//! Action, including generation, permission, payment and target, for dispatch.
use crate::{
    Result,
    actor::{Actor, Scratch},
    encoder::Encoder,
    net::{Weights, json as read},
    play::Menu,
};
use rustmage::{Action, Observation};
use serde::Deserialize;
use serde_json::{Value as V, json};
use std::{
    collections::{HashMap, HashSet},
    fs,
    path::Path,
};

const COLORS: [&str; 6] = ["white", "blue", "black", "red", "green", "colorless"];
const TAGS: [&str; 5] = [
    "treasure",
    "InstantSorcery",
    "ArtifactSpell",
    "AbilityActivation",
    "other_restriction",
];
fn a(v: &V) -> &[V] {
    v.as_array().map(Vec::as_slice).unwrap_or_default()
}
fn s(v: &V) -> &str {
    v.as_str().unwrap_or_default()
}
fn num(v: &V) -> u64 {
    v.as_u64().unwrap_or_default()
}
fn yes(v: &V) -> bool {
    v.as_bool().unwrap_or_default()
}
fn card(v: &V) -> &V {
    if v.is_object() {
        v.get("card").unwrap_or(&v["id"])
    } else {
        v
    }
}
fn obj<'a>(r: &'a V, id: &V) -> &'a V {
    a(&r["objects"])
        .iter()
        .find(|o| &o["id"] == id)
        .unwrap_or(&V::Null)
}
fn flags(e: &mut V, name: &str, known: bool) {
    e[format!("semantic_{name}")] = V::Bool(true);
    e["semantic_known"] = V::Bool(known);
    e["semantic_unknown"] = V::Bool(!known);
}

#[derive(Deserialize)]
struct Vocabulary {
    fields: HashSet<String>,
    new: HashMap<String, Vec<String>>,
    decisions: HashSet<String>,
    categories: HashSet<String>,
    intrinsic: HashMap<String, V>,
    basic: [usize; 6],
    abilities: Vec<(String, u64, String, usize)>,
    productions: HashMap<usize, [u32; 6]>,
    keys: HashMap<String, usize>,
}

pub struct Features {
    v: Vocabulary,
    sources: HashMap<String, HashMap<String, HashMap<u64, usize>>>,
    zeros: V,
}
pub struct Policy {
    pub features: Features,
    pub codec: Encoder,
    pub actor: Actor,
    pub direct: crate::direct::Direct,
    pub audit: bool,
    pub pinned: bool,
    pub fast_calls: std::sync::atomic::AtomicU64,
}

impl Policy {
    pub fn load(dir: &Path, w: &mut Weights) -> Result<Self> {
        Ok(Self {
            actor: Actor::load(w)?,
            direct: crate::direct::Direct::load(dir)?,
            audit: false,
            pinned: false,
            fast_calls: std::sync::atomic::AtomicU64::new(0),
            features: Features::load(dir)?,
            codec: Encoder::new(&fs::read(dir.join("encoder.json")).map_err(|e| e.to_string())?)?,
        })
    }
    pub(crate) fn record<'a>(
        &'a self,
        v: &Observation,
        obs: &[u8],
        actions: &[Action],
    ) -> Result<crate::encoder::Record<'a>> {
        let q: Vec<V> = actions
            .iter()
            .map(|x| serde_json::to_value(x).unwrap())
            .collect();
        let request = self.features.make(&metadata(v, &q), &q)?;
        if !self.pinned
            && let Some(g) = self.direct.graph(v, &request)
        {
            let graph = crate::encoder::Record::Direct(g);
            self.fast_calls
                .fetch_add(1, std::sync::atomic::Ordering::Relaxed);
            if self.audit {
                let raw = serde_json::to_vec(v).map_err(|e| e.to_string())?;
                let ref_graph = self
                    .codec
                    .encode(&raw, &serde_json::to_vec(&request).unwrap())?;
                crate::direct::compare(&graph, &ref_graph).map_err(|e| {
                    format!(
                        "feature mismatch turn {} revision {} {} {e}",
                        v.turn, v.revision, v.decision
                    )
                })?;
            }
            return Ok(graph);
        }
        let req = serde_json::to_vec(&request).map_err(|e| e.to_string())?;
        let raw;
        let obs = if obs.is_empty() {
            raw = serde_json::to_vec(v).map_err(|e| e.to_string())?;
            &raw[..]
        } else {
            obs
        };
        self.codec.encode(obs, &req)
    }
    pub(crate) fn menu_record<'a>(
        &'a self,
        v: &Observation,
        obs: &[u8],
        m: &Menu,
    ) -> Result<crate::encoder::Record<'a>> {
        let record = self.record(v, obs, &m.actions)?;
        match &m.attack_all {
            Some(plan) => plan.encode(v, &m.actions, record),
            None => Ok(record),
        }
    }
    pub fn logits(&self, v: &Observation, menu: &Menu, scratch: &mut Scratch) -> Result<Vec<f32>> {
        let record = self.menu_record(v, &[], menu)?;
        let y = self.actor.forward(&record, scratch);
        if y.len() != menu.len() || y.iter().any(|x| !x.is_finite()) {
            return Err("invalid policy scores".into());
        }
        Ok(y)
    }
}

// Avoid allocating a second copy of the entire observation just for metadata.
pub(crate) fn metadata(v: &Observation, actions: &[V]) -> V {
    let mut r = json!({"schema":v.schema,"decision":v.decision,"turn":v.turn,"actor":v.actor,"mana_lots":v.mana_lots,
        "attempt":v.attempt,"last_attempt_outcome":v.last_attempt_outcome,"exiled_copy_grants":v.exiled_copy_grants,
        "target_counter_removal":v.target_counter_removal,"mode_choices":v.mode_choices,"cost_choices":v.cost_choices});
    if !v.mode_choices.is_empty() {
        r["announcing"] = json!(v.announcing)
    }
    let mut visible = Vec::new();
    for act in actions {
        let id = match s(&act["kind"]) {
            "TapGrantedMana" | "TapMana" | "AnnounceActivate" | "Activate" | "AnnounceMana"
            | "ActivateMana" => &act["card"],
            "SelectTargetCounter" => card(&r["target_counter_removal"]["target"]),
            _ => continue,
        };
        if visible.iter().any(|o: &V| &o["id"] == id) {
            continue;
        }
        if let Some(o) = v
            .objects
            .iter()
            .find(|o| id.as_u64() == Some(u64::from(o.id)))
        {
            visible.push(json!({"id":o.id,"card":o.card,"kinds":o.kinds,
                "abilities":o.abilities,"granted_subtypes":o.granted_subtypes,"counters":o.counters}));
        }
    }
    r["objects"] = V::Array(visible);
    r
}

impl Features {
    pub fn load(dir: &Path) -> Result<Self> {
        let mut v: Vocabulary = read(dir.join("semantics.json"))?;
        let mut sources: HashMap<String, HashMap<String, HashMap<u64, usize>>> = HashMap::new();
        for (name, slot, kind, key) in v.abilities.drain(..) {
            sources
                .entry(name)
                .or_default()
                .entry(kind)
                .or_default()
                .insert(slot, key);
        }
        let mut zeros = json!({"staged.known":true});
        for tag in TAGS {
            for seat in ["self", "opponent"] {
                for color in COLORS {
                    zeros[format!("mana.{seat}.{tag}.{color}")] = json!(0);
                }
            }
        }
        Ok(Self { v, sources, zeros })
    }
    fn context(&self, r: &V) -> Result<V> {
        if r["schema"] != 227 || !a(&r["exiled_copy_grants"]).is_empty() {
            return Err("unsupported_227_observation".into());
        }
        let mut c = self.zeros.clone();
        let actor = &r["actor"];
        for lot in a(&r["mana_lots"]) {
            let side = if &lot["player"] == actor {
                "self"
            } else {
                "opponent"
            };
            let group = match lot.get("restriction") {
                None => "",
                Some(value) => match value.as_str() {
                    Some("Unrestricted") => "",
                    Some(kind @ ("InstantSorcery" | "ArtifactSpell" | "AbilityActivation")) => kind,
                    // Parameterized restrictions serialize as objects, e.g.
                    // {"SpellManaValueAtLeast":4}. They are restricted too.
                    _ => TAGS[4],
                },
            };
            for tag in [
                if yes(&lot["treasure_source"]) {
                    TAGS[0]
                } else {
                    ""
                },
                group,
            ] {
                if tag.is_empty() {
                    continue;
                }
                for (color, x) in COLORS.into_iter().zip(a(&lot["amounts"])) {
                    let f = &mut c[format!("mana.{side}.{tag}.{color}")];
                    *f = json!(num(f) + num(x));
                }
            }
        }
        let t = &r["attempt"];
        if !t.is_null() {
            c["staged.present"] = V::Bool(true);
            c["staged.own"] = V::Bool(&t["player"] == actor);
            c["staged.nested"] = V::Bool(!t["parent_attempt_id"].is_null());
            c[format!("staged.stage.{}", s(&t["stage"]))] = V::Bool(true);
            for field in [
                "mana_window_closed",
                "contributions_sealed",
                "can_end_mana_window",
                "can_submit",
                "can_reset_selection",
            ] {
                c[format!("staged.{field}")] = t[field].clone();
            }
            if !t["locked_cost"].is_null() {
                cost(&mut c, &t["locked_cost"], "staged.cost.")
            }
            if let Some(f) = t["failure"].as_str() {
                c[format!("staged.failure.{f}")] = V::Bool(true);
            }
        }
        let last = &r["last_attempt_outcome"];
        if !last.is_null() {
            c["staged.last_present"] = V::Bool(true);
            c["staged.last_own"] = V::Bool(&last["player"] == actor);
            c["staged.last_same_turn"] = V::Bool(last["turn"] == r["turn"]);
            c[format!("staged.last.{}", s(&last["outcome"]))] = V::Bool(true);
        }
        Ok(c)
    }

    pub fn make(&self, r: &V, choices: &[V]) -> Result<V> {
        let mut ctx = self.context(r)?;
        let mut projection = json!({"schema":198,"_source_schema":227});
        let decision = s(&r["decision"]);
        if self.v.decisions.contains(decision) {
            projection["decision"] = json!("effect_choice");
            ctx[format!("runtime.{decision}")] = V::Bool(true);
        }
        let n = choices.len();
        let (mut actions, mut extras, mut rows) = (
            Vec::with_capacity(n),
            Vec::with_capacity(n),
            Vec::with_capacity(n),
        );
        let last = &r["last_attempt_outcome"];
        for action in choices {
            let id = card(
                action
                    .get("card")
                    .or_else(|| action.get("source"))
                    .unwrap_or(&action["object"]),
            );
            let retry = last["outcome"] == "failed"
                && last["player"] == r["actor"]
                && last["turn"] == r["turn"]
                && !id.is_null()
                && *id == last["source"]["card"]
                && action["ability"] == last["ability"];
            let mut e = json!({"staged.failed_source_retry":retry,"ability_unmapped":false});
            let mut v = action.clone();
            rows.push(self.semantic(r, &mut v, &mut e)?);
            let mut p = self.project(v, &mut e)?;
            if self.v.categories.contains(s(&p["creature_type"])) {
                p["creature_type"] = V::Null;
            }
            if self.v.categories.contains(s(&p["value"]["CreatureType"])) {
                p["value"]["CreatureType"] = V::Null;
            }
            if p["kind"] == "AnnounceSneak" && p.get("permission").is_none() {
                p["permission"] = V::Null;
            }
            actions.push(p);
            extras.push(e);
        }
        let mut req = json!({});
        req["actions"] = V::Array(actions);
        req["extras"] = V::Array(extras);
        req["context"] = ctx;
        req["semantics"] = V::Array(rows);
        req["audits"] = V::Array(vec![V::Null; n]);
        req["ability_groups"] = V::Array(vec![json!(0); n]);
        req["ability_unique"] = V::Array(vec![json!(0); n]);
        req["raw_projection"] = projection;
        Ok(req)
    }

    fn tap(&self, o: &V, want: Option<usize>) -> Option<usize> {
        if !o.get("abilities")?.is_null() || !o["granted_subtypes"].is_object() {
            return None;
        }
        let st = &o["granted_subtypes"];
        let recipe = self.v.intrinsic.get(s(&o["card"]))?;
        let printed = num(&recipe["kind"]) & 2 != 0;
        let fallback = recipe["mana_color"].as_u64().map(|i| i as usize);
        if printed || fallback.is_none() {
            if num(&o["kinds"]) & 2 != 0 {
                if st.get("card_types").is_some_and(|x| num(x) & 2 == 0) {
                    return None;
                }
                for (color, k) in ["Plains", "Island", "Swamp", "Mountain", "Forest"]
                    .into_iter()
                    .enumerate()
                {
                    if want.is_some_and(|j| j != color) {
                        continue;
                    }
                    let ok = if let Some(current) = st.get("effective_basic_lands") {
                        a(current).iter().any(|x| x == k)
                    } else {
                        a(&st["added_basic_lands"]).iter().any(|x| x == k)
                            || st["basic_land"] == k
                            || (st["basic_land"].is_null()
                                && !yes(&st["suppress_printed"])
                                && !yes(&st["suppress_printed_land"])
                                && a(&recipe["basic_types"]).iter().any(|x| x == k))
                    };
                    if ok {
                        return Some(color);
                    }
                }
            }
            if printed && !a(&recipe["basic_types"]).is_empty() {
                return None;
            }
        }
        fallback.filter(|i| want.is_none_or(|j| *i == j))
    }
    fn semantic(&self, r: &V, v: &mut V, e: &mut V) -> Result<V> {
        let mut sparse = Vec::new();
        let key = match s(&v["kind"]) {
            "ChooseSpellCost" | "ChooseActivationCost" => {
                let found = a(&r["cost_choices"])
                    .iter()
                    .find(|c| c["index"] == v["cost"])
                    .map(|c| &c["cost"])
                    .filter(|c| !c.is_null());
                e["semantic_cost_choice"] = V::Bool(true);
                e["semantic_cost_unknown"] = V::Bool(found.is_none());
                if let Some(c) = found {
                    cost(e, c, "cost_mana_")
                }
                None
            }
            "ChooseMode" => {
                let row = a(&r["mode_choices"])
                    .iter()
                    .find(|c| c["mode"] == v["mode"]);
                let mut key = None;
                let mut unknown = true;
                if let Some(m) = row {
                    let name = s(&r["announcing"]["source"]["card"]);
                    let text = mode(s(&m["text"]), name);
                    key = self.v.keys.get(&format!("mode:{text}")).copied();
                    if key.is_some() {
                        v["mode"] = V::Null
                    }
                    let c = &m["additional_mana"];
                    if c.is_null() || a(&c["colored"]).len() == 6 {
                        cost(e, c, "mode_mana_");
                        unknown = false;
                    }
                }
                e["semantic_cost_unknown"] = V::Bool(unknown);
                flags(e, "mode", key.is_some());
                key
            }
            "SelectTargetCounter" | "ChooseSourceCounterKind" | "ChooseCreatureCounterCost" => {
                let kind = counter(s(&v["counter"]));
                let key = self.v.keys.get(&format!("counter:{kind}")).copied();
                flags(e, "counter", key.is_some());
                let p = &r["target_counter_removal"];
                if v["kind"] == "SelectTargetCounter" && !p["target"].is_null() {
                    let id = card(&p["target"]);
                    let o = obj(r, id);
                    if !o.is_null() {
                        let amount = counts(&o["counters"]).get(&kind).copied().unwrap_or(0);
                        e["counter_available"] = json!(amount.saturating_sub(
                            counts(&p["selected"]).get(&kind).copied().unwrap_or(0)
                        ));
                    }
                    *v = json!({"kind":"ChooseHandCard","object":{"card":id}});
                }
                key
            }
            "ChooseCounterRemoval" => {
                let mut missing = false;
                let map = counts(&v["counters"]);
                for (k, n) in &map {
                    if let Some(i) = self.v.keys.get(&format!("counter:{k}")) {
                        sparse.push(json!([i, *n as f64]));
                    } else {
                        missing = true;
                    }
                }
                flags(e, "counter", !map.is_empty());
                e["semantic_unknown"] = V::Bool(missing);
                None
            }
            k @ ("TapMana" | "TapGrantedMana" | "ActivateMana" | "AnnounceMana" | "Activate"
            | "AnnounceActivate") => {
                let o = obj(r, &v["card"]);
                let hidden = yes(&o["face_down"]) || yes(&o["hideInfo"]) || o["card"].is_null();
                let mut color = None;
                let mana = !matches!(k, "Activate" | "AnnounceActivate");
                let key = if k == "TapGrantedMana" {
                    let prod = a(&v["production"]);
                    if v["grantor"]["card"] != v["card"]
                        || prod.len() != 6
                        || prod.iter().map(num).sum::<u64>() != 1
                    {
                        return Ok(json!([]));
                    }
                    color = self.tap(o, prod.iter().position(|v| v == 1));
                    if color.is_none() {
                        return Ok(json!([]));
                    }
                    color.map(|j| self.v.basic[j])
                } else if hidden {
                    None
                } else if k == "TapMana" {
                    color = self.tap(o, None);
                    color.map(|j| self.v.basic[j])
                } else if mana && (65529..=65534).contains(&num(&v["ability"])) {
                    let i = (65534 - num(&v["ability"])) as usize;
                    if v.get("production").is_none_or(|p| *p == json!(one_hot(i))) {
                        color = Some(i);
                        Some(self.v.basic[i])
                    } else {
                        None
                    }
                } else {
                    self.sources
                        .get(s(&o["card"]))
                        .and_then(|b| b.get(k))
                        .and_then(|b| b.get(&v["ability"].as_u64()?))
                        .copied()
                };
                flags(e, "ability", key.is_some());
                e["ability_unmapped"] = V::Bool(key.is_none());
                if mana {
                    let p = color
                        .map(one_hot)
                        .or_else(|| key.and_then(|i| self.v.productions.get(&i).copied()))
                        .map(|p| json!(p))
                        .unwrap_or_else(|| {
                            v.get("production")
                                .cloned()
                                .unwrap_or_else(|| V::Array(vec![V::Null; 6]))
                        });
                    *v = json!({"kind":"AnnounceMana","card":v["card"],"counter_payment":v.get("counter_payment").cloned().unwrap_or_else(||json!({})),"production":p});
                }
                v["ability"] = V::Null;
                key
            }
            _ => None,
        };
        if let Some(index) = key {
            sparse.push(json!([index, 1.0]));
        }
        Ok(V::Array(sparse))
    }

    fn project(&self, v: V, e: &mut V) -> Result<V> {
        let k = s(&v["kind"]);
        if matches!(k, "AnnounceSourceGraveyard" | "PlaySourceGraveyardLand") {
            let land = k == "PlaySourceGraveyardLand";
            let finality = v["play_kind"] == "GraveyardArtifactCreatureFinality";
            if !land {
                e["runtime.AnnounceGraveyardPaid"] = V::Bool(true);
                if finality {
                    e["runtime.AnnounceGraveyardFinality"] = V::Bool(true);
                }
                if yes(&v["flash_surcharge"]) {
                    e["runtime.AnnounceGraveyardFlashSurcharge"] = V::Bool(true);
                }
                match s(&v["face"]) {
                    "Back" => e["runtime.AnnounceGraveyardBack"] = V::Bool(true),
                    "RoomLeft" | "RoomRight" => {
                        e["runtime.AnnounceGraveyardRoom"] = V::Bool(true);
                        e["ordinal"] = json!(u8::from(v["face"] == "RoomRight"));
                    }
                    "Normal" => (),
                    _ => return Err("unsupported_face".into()),
                }
            }
            let ty = if land {
                Some("Land")
            } else if finality {
                Some("Creature")
            } else {
                None
            };
            return Ok(
                json!({"kind":"PlayGraveyardPermanent","card":v["card"],"permission":v["source"],"permanent_type":ty}),
            );
        }
        if matches!(
            k,
            "EndManaWindow"
                | "SubmitAttempt"
                | "ResetCostSelection"
                | "ChooseConspireObject"
                | "DeclareBargain"
        ) {
            e[format!("staged.action.{k}")] = V::Bool(true);
            return Ok(match k {
                "ChooseConspireObject" => json!({"kind":"ChooseHandCard","object":v["object"]}),
                "DeclareBargain" => json!({"kind":"ChooseOptional","accept":v["pay"]}),
                _ => json!({"kind":"FinishLibrarySelection"}),
            });
        }
        if self.v.fields.contains(k) {
            return Ok(v);
        }
        if self.v.new.get(k).is_none_or(|fields| {
            fields.len() + 1 != v.as_object().unwrap().len()
                || fields.iter().any(|f| v.get(f).is_none())
        }) {
            return Err(format!("unsupported_action_{k}"));
        }
        e[format!("runtime.{k}")] = V::Bool(true);
        let obj = ["object", "source", "first", "recipient"]
            .into_iter()
            .find_map(|f| v.get(f))
            .unwrap_or(&V::Null);
        let src = card(v.get("card").unwrap_or(obj));
        let ability = v.get("ability").or_else(|| v.get("slot"));
        let has = |field: &str| v.get(field).is_some();
        let counter = || {
            v.get("counter_payment")
                .cloned()
                .unwrap_or_else(|| json!({}))
        };
        Ok(if has("payment") {
            json!({"kind":"PayCosts","payment":v["payment"]})
        } else if has("production") {
            json!({"kind":"AnnounceMana","card":src,"ability":ability,"counter_payment":counter(),"production":v["production"]})
        } else if k.starts_with("Announce")
            || matches!(
                k,
                "CastFreeDuringResolution" | "BeginRoomUnlock" | "BeginFaceUpX"
            )
        {
            if ability.is_some() || matches!(k, "AnnounceRetainedCopyAbility" | "AnnounceEmbalm") {
                json!({"kind":"AnnounceActivate","card":src,"ability":ability,"counter_payment":counter()})
            } else {
                json!({"kind":"AnnounceCast","card":src})
            }
        } else {
            match k {
                "PlayTaxedExileLand" => json!({"kind":"PlayLand","card":src}),
                "BottomHandCard" => json!({"kind":"Bottom","card":src}),
                "ChooseCopiedSagaLore" => {
                    json!({"kind":"AssignDamage","target":{"Card":src},"amount":v["amount"]})
                }
                _ if has("defender") => {
                    json!({"kind":"ChooseHandDefender","defender":v["defender"]})
                }
                "ChooseAuraPlayerAttachment" => {
                    json!({"kind":"ChooseTarget","target":{"Player":v["player"]}})
                }
                "ChooseStackDamageSource" => {
                    json!({"kind":"ChooseTarget","target":{"Stack":v["id"]}})
                }
                "ChooseSearchGraveyard" => json!({"kind":"ChooseSearch","card":v["card"]}),
                "ChooseEntryCopy" if obj.is_null() => {
                    json!({"kind":"ChooseHandCard","object":null})
                }
                _ if !obj.is_null() => json!({"kind":"ChooseHandCard","object":{"card":card(obj)}}),
                _ if has("pay") || has("with_counter") => {
                    json!({"kind":"ChooseOptional","accept":v.get("pay").unwrap_or(&v["with_counter"])})
                }
                _ if has("value") => json!({"kind":"ChooseX","value":v["value"]}),
                _ if has("index") => json!({"kind":"ChooseMode","mode":v["index"]}),
                _ if has("effect") => json!({"kind":"ChooseMode","mode":null}),
                _ if has("creature_type") => {
                    json!({"kind":"ChooseCreatureType","creature_type":v["creature_type"]})
                }
                "ChooseSourceCounterKind" => {
                    json!({"kind":"SelectTargetCounter","counter":v["counter"]})
                }
                "ChooseResolutionColor" => {
                    json!({"kind":"ChooseMana","production":one_hot(COLORS.iter().position(|k|s(&v["color"]).eq_ignore_ascii_case(k)).ok_or("bad_color")?)})
                }
                "ChoosePermanentType" => {
                    json!({"kind":"ChooseMode","mode":(["Creature","Artifact","Enchantment","Planeswalker","Land","Battle"].iter().position(|p|v["permanent_type"]==*p))})
                }
                _ if has("library") => {
                    json!({"kind":"ChooseSearchZones","library":v["library"],"graveyard":yes(&v["graveyard"])})
                }
                "ChooseEntryRiot" => json!({"kind":"ChooseOptional","accept":v["counter"]}),
                "CancelBlockDeclaration" => {
                    e["undo"] = V::Bool(true);
                    json!({"kind":"FinishBlockers"})
                }
                _ if k.starts_with("Finish")
                    || k.starts_with("Abort")
                    || k.starts_with("Begin")
                    || matches!(k, "PayConspire" | "ChooseCounterRemoval") =>
                {
                    json!({"kind":"FinishLibrarySelection"})
                }
                _ => return Err(format!("unprojected_{k}")),
            }
        })
    }
}

fn one_hot(i: usize) -> [u32; 6] {
    std::array::from_fn(|j| u32::from(i == j))
}
fn cost(e: &mut V, c: &V, prefix: &str) {
    for (i, name) in COLORS.into_iter().enumerate() {
        e[format!("{prefix}{name}")] = json!(num(&c["colored"][i]));
    }
    e[format!("{prefix}generic")] = json!(num(&c["generic"]));
}
fn mode(text: &str, name: &str) -> String {
    let mut t = text
        .to_lowercase()
        .replace(['’', '‘'], "'")
        .replace(['−', '–', '—'], "-");
    if !name.is_empty() {
        t = t.replace(&name.to_lowercase(), "~");
        if let Some((first, _)) = name.split_once(',') {
            t = t.replace(&first.to_lowercase(), "~");
        }
    }
    let mut t = t
        .split_whitespace()
        .collect::<Vec<_>>()
        .join(" ")
        .replace("cardname", "~");
    for n in [
        "artifact",
        "creature",
        "enchantment",
        "equipment",
        "land",
        "planeswalker",
        "token",
        "case",
        "class",
    ] {
        t = t.replace(&format!("this {n}"), "~");
    }
    if t.starts_with('+')
        && let Some((before, after)) = t.split_once('-')
        && before.contains('{')
    {
        return after.trim().to_string();
    }
    t
}
fn counter(k: &str) -> String {
    match k {
        "P1P1" => "plus_one".into(),
        "M1M1" => "minus_one".into(),
        _ => {
            let mut out = String::new();
            for ch in k.chars() {
                if ch.is_uppercase() && !out.is_empty() {
                    out.push('_')
                }
                out.push(ch.to_ascii_lowercase());
            }
            out
        }
    }
}
fn counts(c: &V) -> std::collections::BTreeMap<String, u64> {
    let mut map = std::collections::BTreeMap::new();
    if let Some(o) = c.as_object() {
        for (k, v) in o {
            if num(v) > 0 {
                map.insert(counter(k), num(v));
            }
        }
    }
    if let Some(o) = c["named"].as_object() {
        for (k, v) in o {
            if num(v) > 0 {
                map.insert(counter(k), num(v));
            }
        }
    }
    for v in a(&c["named"]) {
        if num(&v[1]) > 0 {
            map.insert(counter(s(&v[0])), num(&v[1]));
        }
    }
    map
}

/// Local to a single search. Compare the entire projected input or the
/// entire reference view, always including the driver's filtered menu.
/// Only reuse logits. Each branch still consumes its own policy draw.
#[derive(Default)]
pub struct Batch {
    memo: HashMap<Box<[u8]>, Vec<f32>>,
    used: usize,
    pub calls: u32,
    pub requests: u32,
    pub evaluated: u32,
    pub largest: u32,
    pub codec_us: u64,
    pub actor_us: u64,
    pub limited: bool,
}
impl Batch {
    pub fn evaluate(
        &mut self,
        p: &Policy,
        s: &mut Scratch,
        inputs: &[(&Observation, &Menu)],
    ) -> Result<Vec<Vec<f32>>> {
        use std::time::Instant;
        let start = Instant::now();
        let mut out = vec![vec![]; inputs.len()];
        let mut duplicate = vec![];
        let mut todo: Vec<(usize, Vec<u8>)> = vec![];
        let mut records = Vec::with_capacity(inputs.len());
        for (i, &(v, m)) in inputs.iter().enumerate() {
            let a = m.actions.as_slice();
            // A group can wrap the reference codec in an owned graph.
            // Only native menus can use the compact-key fallback check below.
            let (mut bytes, n) = if !p.pinned
                && m.attack_all.is_none()
                && let Some(compact) = crate::direct::Direct::key(v, a)
            {
                (compact, 0)
            } else {
                let mut full = serde_json::to_vec(v).map_err(|e| e.to_string())?;
                let n = full.len();
                serde_json::to_writer(&mut full, a).map_err(|e| e.to_string())?;
                (full, n)
            };
            if let Some(plan) = &m.attack_all {
                // Distinguish the expanded menu from the primitive one,
                // including legal attackers absent from the first page.
                bytes.extend_from_slice(b"AttackAll");
                serde_json::to_writer(&mut bytes, &plan.cards).unwrap();
            }
            if let Some(y) = self.memo.get(bytes.as_slice()) {
                out[i] = y.clone();
                continue;
            }
            if let Some((src, _)) = todo.iter().find(|(_, x)| *x == bytes) {
                duplicate.push((i, *src));
                continue;
            }
            let record = p.menu_record(v, &bytes[..n], m)?;
            if n == 0 && matches!(record, crate::encoder::Record::Reference(_)) {
                // May depend on additional v6 fields, so don't memoize.
                bytes.clear();
            }
            records.push(record);
            todo.push((i, bytes));
        }
        self.requests += inputs.len() as u32;
        self.codec_us += start.elapsed().as_micros() as u64;
        let count = records.len() as u32;
        self.evaluated += count;
        self.calls += u32::from(count > 0);
        self.largest = self.largest.max(count);
        let t = Instant::now();
        for ((i, bytes), y) in todo.into_iter().zip(p.actor.batch(&records, s)) {
            if y.len() != inputs[i].1.len() || !y.iter().all(|x| x.is_finite()) {
                return Err("invalid_batch_scores".into());
            }
            let cost = bytes.len() + y.len() * 4 + 80;
            if bytes.is_empty() {
                out[i] = y;
                continue;
            }
            if self.used + cost <= 8 * 1024 * 1024 {
                self.used += cost;
                self.memo.insert(bytes.into_boxed_slice(), y.clone());
            } else {
                self.limited = true;
            }
            out[i] = y;
        }
        for (i, src) in duplicate {
            out[i] = out[src].clone();
        }
        self.actor_us += t.elapsed().as_micros() as u64;
        if p.audit {
            for (&(v, m), y) in inputs.iter().zip(&out) {
                if &p.logits(v, m, s)? != y {
                    return Err(format!(
                        "feature mismatch cached or batched logits at revision {}",
                        v.revision
                    ));
                }
            }
        }
        Ok(out)
    }
}
