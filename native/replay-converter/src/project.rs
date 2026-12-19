use crate::{semantics, state, util::*};
use anyhow::{Result, bail, ensure};
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};

#[derive(Clone, Serialize, Deserialize)]
pub struct Atom {
    pub raw: Value,
    pub actions: Vec<Value>,
    pub positives: Vec<usize>,
    pub context: Value,
    pub extras: Vec<Value>,
}
pub struct Projection {
    pub status: String,
    pub detail: String,
    pub decisions: Vec<Atom>,
}
pub fn canonical(decision: &str, context: &Value) -> Value {
    let mut out = if context.is_object() {
        context.clone()
    } else {
        json!({})
    };
    if [
        "attackers",
        "blockers",
        "targets",
        "spell_mode",
        "target_counter_removal",
    ]
    .contains(&decision)
        && !truth(&out["number_digit"])
    {
        for key in ["minimum", "maximum", "selected_count", "group_index"] {
            out.as_object_mut().unwrap().remove(key);
        }
    }
    out
}
fn gap(message: &str) -> anyhow::Error {
    anyhow::anyhow!("source_gap:{message}")
}
fn pos(pool: &[Value], selected: &[Value]) -> Vec<usize> {
    pool.iter()
        .enumerate()
        .filter(|(_, v)| selected.contains(v))
        .map(|(i, _)| i)
        .collect()
}
fn first_pos(pool: &[Value], v: &Value) -> usize {
    pool.iter().position(|x| x == v).unwrap()
}
fn recipient(v: &Value) -> Value {
    v.get("playerSystemSeatId")
        .or_else(|| v.get("planeswalkerInstanceId"))
        .unwrap_or(&v["battleInstanceId"])
        .clone()
}
fn attack(v: &Value) -> Value {
    if !player(&v[1]).is_null() {
        json!({"kind":"Attack","card":v[0]})
    } else {
        json!({"kind":"AttackPlaneswalker","card":v[0],"defender":{"card":v[1]}})
    }
}
struct Selection {
    pool: Vec<Value>,
    selected: Vec<Value>,
    actions: Vec<Value>,
    extras: Vec<Value>,
    decision: String,
    finish: Option<Value>,
    minimum: i64,
    maximum: i64,
    ordered: bool,
    repeats: bool,
    exclusive: bool,
    mark: bool,
    weights: Vec<i64>,
    weighted: bool,
    min_weight: i64,
    max_weight: i64,
    context: Value,
}
impl Selection {
    fn new(pool: Vec<Value>, selected: Vec<Value>, actions: Vec<Value>, decision: &str) -> Self {
        let len = pool.len();
        Self {
            pool,
            selected,
            actions,
            extras: vec![json!({}); len],
            decision: decision.into(),
            finish: None,
            minimum: 0,
            maximum: len as i64,
            ordered: false,
            repeats: false,
            exclusive: false,
            mark: false,
            weights: vec![1; len],
            weighted: false,
            min_weight: i32::MIN as i64,
            max_weight: i32::MAX as i64,
            context: json!({}),
        }
    }
}
pub struct Projector<'a> {
    pub mapping: &'a Value,
    observation: &'a Value,
    prompt: &'a Value,
    pub raw: Value,
    atoms: Vec<Atom>,
}
impl<'a> Projector<'a> {
    fn object(&self, id: &Value) -> &Value {
        arr(&self.observation["gameObjects"])
            .iter()
            .find(|o| o["instanceId"] == *id)
            .unwrap_or(&Value::Null)
    }
    fn ensure(&mut self, id: &Value) {
        state::ensure(&mut self.raw, id, &Value::Null, "")
    }
    fn source(&mut self, id: &Value) {
        self.ensure(id);
        if let Some(o) = arr(&self.raw["objects"]).iter().find(|o| o["id"] == *id) {
            self.raw["announcing"] = json!({"card":id,"source_card":o["card"]});
        }
    }
    fn emit(
        &mut self,
        decision: &str,
        mut actions: Vec<Value>,
        mut positives: Vec<usize>,
        context: Value,
        extras: Vec<Value>,
    ) -> Result<()> {
        for a in &mut actions {
            for key in ["object", "source", "equipment", "grantor", "sacrifice"] {
                if a[key].is_i64() || a[key].is_u64() {
                    a[key] = json!({"card":a[key]});
                }
            }
        }
        positives.sort_unstable();
        positives.dedup();
        if actions.is_empty()
            || positives.is_empty()
            || positives.iter().any(|i| *i >= actions.len())
        {
            return Err(gap("response_not_in_recorded_offers"));
        }
        let mut raw = self.raw.clone();
        raw["decision"] = json!(decision);
        self.atoms.push(Atom {
            raw,
            actions,
            positives,
            context: canonical(decision, &context),
            extras,
        });
        Ok(())
    }
    fn select(&mut self, mut sel: Selection) -> Result<()> {
        if sel.selected.iter().any(|v| !sel.pool.contains(v)) {
            return Err(gap("selection_outside_recorded_pool"));
        }
        let weight = |v: &Value| sel.weights[first_pos(&sel.pool, v)];
        let total: i64 = sel.selected.iter().map(weight).sum();
        let size = if sel.weighted {
            total
        } else {
            sel.selected.len() as i64
        };
        if size < sel.minimum
            || size > sel.maximum
            || total < sel.min_weight
            || total > sel.max_weight
        {
            return Err(gap("selection_outside_recorded_bounds"));
        }
        let mut prefix = Vec::new();
        loop {
            let used: i64 = prefix.iter().map(weight).sum();
            let count = if sel.weighted {
                used
            } else {
                prefix.len() as i64
            };
            if sel.selected.is_empty() && (sel.finish.is_none() || count >= sel.maximum) {
                break;
            }
            let mut choices = if sel.repeats {
                unique(&sel.pool)
            } else if sel.exclusive {
                sel.pool
                    .iter()
                    .filter(|i| !prefix.iter().any(|p: &Value| p[0] == i[0]))
                    .cloned()
                    .collect()
            } else {
                let mut remaining = sel.pool.clone();
                for p in &prefix {
                    if let Some(i) = remaining.iter().position(|x| x == p) {
                        remaining.remove(i);
                    }
                }
                unique(&remaining)
            };
            choices.retain(|v| {
                (if sel.weighted {
                    used + weight(v)
                } else {
                    prefix.len() as i64 + 1
                }) <= sel.maximum
                    && used + weight(v) <= sel.max_weight
            });
            let mut actions: Vec<_> = choices
                .iter()
                .map(|v| sel.actions[first_pos(&sel.pool, v)].clone())
                .collect();
            let mut extras: Vec<_> = choices
                .iter()
                .map(|v| sel.extras[first_pos(&sel.pool, v)].clone())
                .collect();
            if count >= sel.minimum && used >= sel.min_weight {
                if let Some(f) = &sel.finish {
                    actions.push(f.clone());
                    extras.push(json!({"finish":true}));
                }
            }
            let positives = if sel.selected.is_empty() {
                vec![actions.len().saturating_sub(1)]
            } else if sel.ordered {
                vec![first_pos(&choices, &sel.selected[0])]
            } else {
                sel.selected
                    .iter()
                    .map(|v| first_pos(&choices, v))
                    .collect()
            };
            self.emit(&sel.decision,actions,positives,merged(&sel.context,&json!({"minimum":sel.minimum,"maximum":sel.maximum,"selected_count":prefix.len()})),extras)?;
            if sel.selected.is_empty() {
                break;
            }
            let chosen = sel.selected.remove(0);
            prefix.push(chosen.clone());
            if sel.mark {
                for o in self.raw["objects"].as_array_mut().unwrap() {
                    if o["id"] == chosen {
                        o["_native_flags"]["selected"] = json!(true);
                    }
                }
            }
        }
        Ok(())
    }
    fn numeric(
        &mut self,
        lo: &Value,
        hi: &Value,
        chosen: &Value,
        step: &Value,
        kind: &str,
        field: &str,
        decision: &str,
    ) -> Result<()> {
        let vals = [lo, hi, chosen, step];
        if vals.iter().any(|v| v.as_i64().is_none())
            || n(step) <= 0
            || n(chosen) < n(lo)
            || n(chosen) > n(hi)
            || (n(chosen) - n(lo)) % n(step) != 0
        {
            return Err(gap("numeric_response_outside_recorded_domain"));
        }
        let (lo, hi, chosen, step) = (n(lo), n(hi), n(chosen), n(step));
        let action = |v: i64| {
            let mut a = json!({"kind":kind});
            a[field] = json!(v);
            a
        };
        if (hi - lo) / step <= 128 {
            let values: Vec<_> = (lo..=hi).step_by(step as usize).collect();
            return self.emit(
                decision,
                values.iter().map(|v| action(*v)).collect(),
                vec![values.iter().position(|v| *v == chosen).unwrap()],
                json!({}),
                Vec::new(),
            );
        }
        let maximum = (hi - lo) / step;
        let value = (chosen - lo) / step;
        let digits = maximum.to_string().len();
        let mut prefix = 0;
        for position in 0..digits {
            let place = 10i64.pow((digits - position - 1) as u32);
            let choices: Vec<_> = (0..10)
                .filter(|d| (prefix * 10 + d) * place <= maximum)
                .collect();
            let digit = (value / place) % 10;
            self.emit(decision,choices.iter().map(|d|action(*d)).collect(),vec![choices.iter().position(|d|*d==digit).unwrap()],json!({"number_digit":true,"minimum":lo,"maximum":hi,"prefix":prefix,"remaining_digits":digits-position,"position":position}),choices.iter().map(|d|json!({"digit":d,"ordinal":d})).collect())?;
            prefix = prefix * 10 + digit;
        }
        Ok(())
    }
    fn offered(&self) -> Vec<Value> {
        let direct = self.prompt["actionsAvailableReq"]
            .get("actions")
            .or_else(|| self.prompt["payCostsReq"]["paymentActions"].get("actions"));
        if let Some(v) = direct {
            return arr(v).to_vec();
        }
        arr(&self.observation["actions"])
            .iter()
            .filter(|a| player(&a["seatId"]) == self.raw["actor"])
            .map(|a| a["action"].clone())
            .collect()
    }
    fn offer_action(&mut self, o: &Value) -> Result<Value> {
        let typ = s(&o["actionType"]).trim_start_matches("ActionType_");
        let id = &o["instanceId"];
        self.ensure(id);
        let kind = match typ {
            "Pass" => "Pass",
            "Play" => "PlayLand",
            "Cast" | "CastLeft" | "CastRight" | "CastLeftRoom" | "CastRightRoom" => "AnnounceCast",
            "CastAdventure" => "AnnounceAdventure",
            "CastOmen" => "AnnounceOmen",
            "CastMDFC" => "AnnounceBack",
            "OpeningHandAction" => "BeginOnBattlefield",
            _ => "",
        };
        if !kind.is_empty() {
            return Ok(if kind == "Pass" {
                json!({"kind":kind})
            } else if kind == "BeginOnBattlefield" {
                json!({"kind":kind,"object":id})
            } else {
                json!({"kind":kind,"card":id})
            });
        }
        let ability = state::ability(o, self.object(id));
        if ["Activate_Mana", "FloatMana", "Make_Payment"].contains(&typ) {
            let opts = arr(&o["manaPaymentOptions"]);
            let units = if opts.len() == 1 {
                &opts[0]["mana"]
            } else {
                &Value::Null
            };
            let known = !arr(units).is_empty()
                && arr(units).iter().all(|u| {
                    state::COLORS.contains(&s(&u["color"]).trim_start_matches("ManaColor_"))
                        && u["count"].as_i64().is_some_and(|x| x >= 0)
                });
            return Ok(
                json!({"kind":"AnnounceMana","card":id,"ability":ability,"counter_payment":{},"production":if known{state::mana(units)}else{json!([null,null,null,null,null,null])}}),
            );
        }
        if ["Activate", "Special", "Special_TurnFaceUp"].contains(&typ) {
            return Ok(
                json!({"kind":"AnnounceActivate","card":id,"ability":ability,"counter_payment":{}}),
            );
        }
        bail!("Unsupported Arena action {typ}")
    }
    fn attacks(&mut self) -> (Value, Vec<Value>) {
        let req = self.prompt["declareAttackersReq"].clone();
        let mut pool = Vec::new();
        for item in arr(fallback(&req, "qualifiedAttackers", "attackers")) {
            self.ensure(&item["attackerInstanceId"]);
            for r in arr(&item["legalDamageRecipients"]) {
                let d = recipient(r);
                if !d.is_null() {
                    pool.push(json!([item["attackerInstanceId"], d]));
                }
            }
        }
        (req, pool)
    }
    fn blocks(&mut self) -> Vec<Value> {
        let mut pool = Vec::new();
        for item in arr(&self.prompt["declareBlockersReq"]["blockers"]) {
            self.ensure(&item["blockerInstanceId"]);
            for a in arr(&item["attackerInstanceIds"]) {
                self.ensure(a);
                pool.push(json!([item["blockerInstanceId"], a]));
            }
        }
        pool
    }
    fn select_n(&mut self, req: &Value, body: &Value, decision: Option<&str>) -> Result<()> {
        if !truth(req) {
            return Err(gap("selection_request_missing"));
        }
        let mut pool = arr(&req["ids"]).to_vec();
        let static_list = s(&req["staticList"]);
        if pool.is_empty()
            && ["StaticList_Colors", "StaticList_BasicLandTypes"].contains(&static_list)
        {
            pool = (1..=5).map(|i| json!(i)).collect()
        } else if pool.is_empty() && req["listType"] == "SelectionListType_Static" {
            return Err(gap(&format!(
                "static_selection_domain_not_recorded:{}",
                req.get("staticList").map(s).unwrap_or("unknown")
            )));
        }
        let context = s(&req["context"]);
        let identity = &req["idType"];
        self.source(&req["sourceId"]);
        if s(&body["useArbitrary"]).starts_with("OrderingType_OrderArbitrary") {
            return Ok(());
        }
        let mut actions = Vec::new();
        let mut mode = "spell_mode";
        let mut ordered = false;
        for (i, id) in pool.iter().enumerate() {
            let action = if static_list == "StaticList_BasicLandTypes" {
                mode = "entry_value";
                let names = ["Plains", "Island", "Swamp", "Mountain", "Forest"];
                json!({"kind":"ChooseEntryValue","value":{"BasicLandType":names[(n(id)-1)as usize]}})
            } else if static_list == "StaticList_Colors" {
                mode = "mana_choice";
                json!({"kind":"ChooseMana","production":(0..6).map(|j|i64::from(j==n(id)-1)).collect::<Vec<_>>()})
            } else if context.ends_with("TriggeredAbility") {
                mode = "order_triggers";
                ordered = true;
                self.ensure(id);
                if !arr(&self.raw["waiting_triggers"])
                    .iter()
                    .any(|s| s["id"] == *id)
                {
                    let name = arr(&self.raw["objects"])
                        .iter()
                        .find(|o| o["id"] == *id)
                        .unwrap()["card"]
                        .clone();
                    self.raw["waiting_triggers"]
                        .as_array_mut()
                        .unwrap()
                        .push(json!({"id":id,"card":id,"source_card":name,"targets":[]}));
                }
                json!({"kind":"PutTrigger","id":id})
            } else if *identity == "IdType_InstanceId" {
                self.ensure(id);
                let (kind, field) = if context.ends_with("Discard") {
                    mode = "discard";
                    ("Discard", "card")
                } else if context.ends_with("NonMana_Payment") {
                    mode = "additional_cost";
                    ("ChooseAdditionalCost", "object")
                } else {
                    mode = "effect_choice";
                    ("ChooseHandCard", "object")
                };
                let mut a = json!({"kind":kind});
                a[field] = id.clone();
                a
            } else if *identity == "IdType_ManaId" {
                mode = "pay_costs";
                let mut unit = None;
                for p in arr(&self.observation["players"]) {
                    for m in arr(&p["manaPool"]) {
                        if m["manaId"] == *id {
                            unit = Some(m.clone());
                        }
                    }
                }
                for sol in arr(&self.prompt["payCostsReq"]["autoTapActionsReq"]["autoTapSolutions"])
                {
                    for a in arr(&sol["autoTapActions"]) {
                        for m in arr(&a["manaPaymentOption"]["mana"]) {
                            if m["manaId"] == *id {
                                unit = Some(m.clone());
                            }
                        }
                    }
                }
                json!({"kind":"PayCosts","payment":unit.map_or(json!([null,null,null,null,null,null]),|m|state::mana(&json!([m])))})
            } else if *identity == "IdType_AbilityGrpId" || *identity == 5 {
                json!({"kind":"ChooseMode","mode":i,"_choice_semantics":semantics::mode(id,s(&self.raw["announcing"]["source_card"]),&Value::Null)})
            } else {
                json!({"kind":"ChooseMode","mode":i})
            };
            actions.push(action);
        }
        let mut sel = Selection::new(
            pool,
            arr(&body["ids"]).to_vec(),
            actions,
            decision.unwrap_or(mode),
        );
        sel.minimum = n(&req["minSel"]);
        sel.maximum = req["maxSel"].as_i64().unwrap_or(sel.pool.len() as i64);
        sel.ordered = ordered;
        if sel.minimum < sel.maximum {
            sel.finish = Some(json!({"kind":"FinishLibrarySelection"}))
        }
        sel.repeats = [
            "SelectionValidationType_Repeatable",
            "SelectionValidationType_ArbitraryRepeats",
        ]
        .contains(&s(&req["validationType"]));
        if truth(&req["weights"]) {
            sel.weights = arr(&req["weights"]).iter().map(n).collect();
            ensure!(
                sel.weights.len() == sel.pool.len(),
                "Invalid selection weights"
            );
        }
        sel.weighted = (context.ends_with("NonMana_Payment")
            || decision == Some("additional_cost"))
            && truth(&req["weights"]);
        sel.min_weight = req["minWeight"].as_i64().unwrap_or(i32::MIN as i64);
        sel.max_weight = req["maxWeight"].as_i64().unwrap_or(i32::MAX as i64);
        sel.context =
            json!({"generic_selection":*identity!="IdType_InstanceId"&&*identity!="IdType_ManaId"});
        sel.mark = *identity == "IdType_InstanceId";
        if *identity != "IdType_InstanceId" {
            sel.extras = (0..sel.pool.len()).map(|i| json!({"ordinal":i})).collect();
        }
        self.select(sel)
    }
    fn casting(&mut self, response: &Value) -> Result<()> {
        let outer = &response["castingTimeOptionsResp"];
        if let Some(many) = outer.get("castingTimeOptionResps") {
            for body in arr(many) {
                self.casting(&json!({"castingTimeOptionsResp":{"castingTimeOptionResp":body}}))?;
            }
            return Ok(());
        }
        let offers = arr(&self.prompt["castingTimeOptionsReq"]["castingTimeOptionReq"]).to_vec();
        let body = &outer["castingTimeOptionResp"];
        let matches: Vec<_> = offers
            .iter()
            .enumerate()
            .filter(|(_, o)| {
                o["castingTimeOptionType"] == body["castingTimeOptionType"]
                    && o["ctoId"] == body["ctoId"]
            })
            .map(|(i, _)| i)
            .collect();
        if matches.is_empty() {
            return Err(gap("casting_options_missing"));
        }
        if matches.len() != 1 {
            return Err(gap("ambiguous_casting_option"));
        }
        let offer = &offers[matches[0]];
        self.source(fallback(offer, "affectedId", "affectorId"));
        let actions = offers
            .iter()
            .enumerate()
            .map(|(i, o)| {
                match s(&o["castingTimeOptionType"]).trim_start_matches("CastingTimeOptionType_") {
                    "Kicker" => json!({"kind":"ChooseKicker","pay":true}),
                    "Done" => json!({"kind":"ChooseKicker","pay":false}),
                    "Bargain" => json!({"kind":"ChooseOptional","accept":true}),
                    _ => json!({"kind":"ChooseMode","mode":i}),
                }
            })
            .collect();
        self.emit(
            "spell_cost",
            actions,
            matches,
            json!({"cost_choice":true}),
            (0..offers.len())
                .map(|i| json!({"cost_choice":true,"ordinal":i}))
                .collect(),
        )?;
        if let Some(req) = offer.get("numericInputReq") {
            self.numeric(
                get(req, "minValue", &json!(0)),
                &req["maxValue"],
                get(&body["numericInputResp"], "numericInputValue", &json!(0)),
                get(req, "stepSize", &json!(1)),
                "ChooseX",
                "value",
                "x",
            )?;
        }
        if let Some(req) = offer.get("selectNReq") {
            self.select_n(req, &body["selectNResp"], None)?;
        }
        if let Some(req) = offer.get("selectManaTypeReq") {
            let colors = arr(&req["manaColors"]);
            let chosen = &body["selectManaTypeResp"]["manaColor"];
            if !colors.contains(chosen) {
                return Err(gap("mana_type_choice_missing"));
            }
            self.emit("mana_choice",colors.iter().map(|c|json!({"kind":"ChooseMana","production":state::mana(&json!([{"color":c,"count":1}]))})).collect(),vec![first_pos(colors,chosen)],json!({}),(0..colors.len()).map(|i|json!({"ordinal":i})).collect())?;
        }
        if let Some(req) = offer.get("modalReq") {
            let options = arr(&req["modalOptions"]);
            let pool: Vec<_> = options.iter().map(|o| o["grpId"].clone()).collect();
            let name = s(&self.raw["announcing"]["source_card"]);
            let actions = pool
                .iter()
                .enumerate()
                .map(|(i, id)| {
                    let opts: Vec<_> = options.iter().filter(|o| o["grpId"] == *id).collect();
                    let mut meaning = semantics::mode(id, name, &opts[0]["modeCost"]);
                    if opts[1..]
                        .iter()
                        .any(|o| o["modeCost"] != opts[0]["modeCost"])
                    {
                        meaning["additional_mana"] = Value::Null;
                    }
                    json!({"kind":"ChooseMode","mode":i,"_choice_semantics":meaning})
                })
                .collect();
            let mut sel = Selection::new(
                pool,
                arr(&body["chooseModalResp"]["grpIds"]).to_vec(),
                actions,
                "spell_mode",
            );
            sel.minimum = n(&req["minSel"]);
            sel.maximum = req["maxSel"].as_i64().unwrap_or(sel.pool.len() as i64);
            sel.repeats = truth(&req["repeatedSelectAllowed"]);
            sel.weighted = truth(&req["isWeighted"]);
            if sel.weighted {
                sel.weights = options
                    .iter()
                    .map(|v| v["weight"].as_i64().unwrap_or(1))
                    .collect();
            }
            if n(&req["minSel"]) < n(&req["maxSel"]) {
                sel.finish = Some(json!({"kind":"FinishLibrarySelection"}));
            }
            self.select(sel)?;
        }
        Ok(())
    }
    fn counter_selection(&mut self, req: &Value, body: &Value) -> Result<()> {
        let pairs = arr(&req["counterPairs"]);
        let pool: Vec<_> = pairs
            .iter()
            .map(|p| json!([p["instanceId"], p["counterType"]]))
            .collect();
        let selected = arr(&body["selections"])
            .iter()
            .map(|p| json!([p["instanceId"], p["counterType"]]))
            .collect();
        for v in &pool {
            self.ensure(&v[0]);
        }
        self.source(&req["sourceId"]);
        let actions = pool
            .iter()
            .map(|v| {
                let matches: Vec<_> = pairs
                    .iter()
                    .filter(|p| p["instanceId"] == v[0] && p["counterType"] == v[1])
                    .collect();
                let count = get(matches[0], "count", &json!(0)).clone();
                let known = count.as_i64().is_some_and(|x| x >= 0)
                    && matches.iter().all(|p| get(p, "count", &json!(0)) == &count);
                let mut meaning = semantics::counter(&v[1]);
                meaning["available_count"] = if known { count } else { Value::Null };
                json!({"kind":"ChooseHandCard","object":v[0],"_choice_semantics":meaning})
            })
            .collect();
        let mut sel = Selection::new(pool, selected, actions, "target_counter_removal");
        sel.minimum = n(&req["minSel"]);
        sel.maximum = req["maxSel"].as_i64().unwrap_or(sel.pool.len() as i64);
        sel.finish = Some(json!({"kind":"FinishTargetCounterRemoval"}));
        sel.extras = (0..sel.pool.len()).map(|i| json!({"ordinal":i})).collect();
        self.select(sel)
    }
    fn grouped(&mut self, req: &Value, body: &Value, search: bool) -> Result<()> {
        let groups = arr(&req["groups"]);
        let mut pool = Vec::new();
        let mut selected = Vec::new();
        for (n, g) in groups.iter().enumerate() {
            for id in arr(&g["ids"]) {
                pool.push(json!([get(g, "groupId", &json!(n)), id]));
            }
        }
        for (n, g) in arr(&body["groups"]).iter().enumerate() {
            for id in arr(&g["ids"]) {
                selected.push(json!([get(g, "groupId", &json!(n)), id]));
            }
        }
        for v in &pool {
            state::ensure(
                &mut self.raw,
                &v[1],
                &Value::Null,
                if search { "Library" } else { "" },
            );
        }
        let actions = pool
            .iter()
            .map(|v| {
                if search {
                    json!({"kind":"ChooseSearch","card":v[1]})
                } else {
                    json!({"kind":"ChooseHandCard","object":v[1]})
                }
            })
            .collect();
        let mut sel = Selection::new(
            pool,
            selected,
            actions,
            if search {
                "library_search"
            } else {
                "effect_choice"
            },
        );
        sel.minimum = n(&req["minTotalSel"]);
        sel.maximum = req
            .get("maxFind")
            .or_else(|| req.get("maxTotalSel"))
            .and_then(Value::as_i64)
            .unwrap_or(sel.pool.len() as i64);
        sel.finish = Some(json!({"kind":if search{"FinishSearch"}else{"FinishLibrarySelection"}}));
        sel.extras=sel.pool.iter().map(|v|json!({"ordinal":groups.iter().enumerate().position(|(i,g)|get(g,"groupId",&json!(i))==&v[0]).unwrap()})).collect();
        self.select(sel)
    }
    fn handle(&mut self, typ: &str, response: &Value) -> Result<()> {
        match typ {
            "MulliganResp" => {
                let values = vec![
                    json!("MulliganOption_AcceptHand"),
                    json!("MulliganOption_Mulligan"),
                ];
                self.emit(
                    "mulligan",
                    vec![json!({"kind":"Keep"}), json!({"kind":"Mulligan"})],
                    vec![index(&values, &response["mulliganResp"]["decision"])?],
                    json!({}),
                    Vec::new(),
                )
            }
            "ChooseStartingPlayerResp" => {
                let pool = arr(&self.prompt["chooseStartingPlayerReq"]["systemSeatIds"]);
                let chosen = &response["chooseStartingPlayerResp"]["systemSeatId"];
                if !pool.contains(chosen) {
                    return Err(gap("starting_player_pool_missing"));
                }
                self.emit(
                    "effect_choice",
                    pool.iter()
                        .map(|i| json!({"kind":"ChooseTarget","target":target(i)}))
                        .collect(),
                    vec![first_pos(pool, chosen)],
                    json!({"starting_player":true}),
                    Vec::new(),
                )
            }
            "PerformActionResp" => {
                let offers = self.offered();
                let selected = arr(&response["performActionResp"]["actions"]);
                if offers.is_empty() || selected.is_empty() {
                    return Err(gap("priority_offers_missing"));
                }
                for chosen in selected {
                    let matches = offers
                        .iter()
                        .enumerate()
                        .filter(|(_, o)| {
                            o["actionType"] == chosen["actionType"]
                                && o["instanceId"] == chosen["instanceId"]
                                && ["abilityGrpId", "alternativeGrpId", "uniqueAbilityId"]
                                    .iter()
                                    .all(|k| {
                                        o[*k].is_null()
                                            || chosen[*k].is_null()
                                            || o[*k] == chosen[*k]
                                    })
                        })
                        .map(|(i, _)| i)
                        .collect();
                    let mut actions = Vec::new();
                    for o in &offers {
                        actions.push(self.offer_action(o)?);
                    }
                    let extras=offers.iter().enumerate().map(|(i,o)|{let same:Vec<_>=offers.iter().enumerate().filter(|(_,v)|v["instanceId"]==o["instanceId"]&&v["actionType"]==o["actionType"]).map(|(j,_)|j).collect();json!({"ordinal":if same.len()>1{json!(same.iter().position(|j|*j==i).unwrap())}else{Value::Null}})}).collect();
                    self.emit(
                        if self.prompt.get("payCostsReq").is_some() {
                            "pay_costs"
                        } else {
                            "priority"
                        },
                        actions,
                        matches,
                        json!({}),
                        extras,
                    )?;
                    if selected.len() > 1 {
                        for o in self.raw["objects"].as_array_mut().unwrap() {
                            if o["id"] == chosen["instanceId"] {
                                o["_native_flags"]["selected"] = json!(true);
                            }
                        }
                    }
                }
                Ok(())
            }
            "DeclareAttackersResp" => {
                let (req, pool) = self.attacks();
                if pool.is_empty() {
                    return Err(gap("attackers_offer_missing"));
                }
                let body = &response["declareAttackersResp"];
                let mut current: Vec<_> = arr(&req["attackers"])
                    .iter()
                    .filter(|a| truth(&a["selectedDamageRecipient"]))
                    .map(|a| a["attackerInstanceId"].clone())
                    .collect();
                let mut selected = Vec::new();
                if truth(&body["autoDeclare"]) {
                    let d = recipient(&body["autoDeclareDamageRecipient"]);
                    selected = pool.iter().filter(|v| v[1] == d).cloned().collect();
                } else {
                    for item in arr(fallback(body, "selectedAttackers", "attackers")) {
                        let r = fallback(item, "selectedDamageRecipient", "damageRecipient");
                        let id = &item["attackerInstanceId"];
                        if !truth(r) && current.contains(id) {
                            self.emit(
                                "attackers",
                                pool.iter().map(attack).collect(),
                                pool.iter()
                                    .enumerate()
                                    .filter(|(_, v)| v[0] == *id)
                                    .map(|(i, _)| i)
                                    .collect(),
                                json!({}),
                                pool.iter()
                                    .map(|v| json!({"undo":current.contains(&v[0])}))
                                    .collect(),
                            )?;
                            current.retain(|x| x != id);
                            continue;
                        }
                        let d = recipient(r);
                        let choices: Vec<_> = pool
                            .iter()
                            .filter(|v| v[0] == *id && (d.is_null() || v[1] == d))
                            .cloned()
                            .collect();
                        if choices.len() != 1 {
                            return Err(gap("ambiguous_attack_recipient"));
                        }
                        selected.extend(choices);
                    }
                }
                if selected.is_empty() {
                    return Ok(());
                }
                let actions = pool.iter().map(attack).collect();
                let maximum = unique(&pool.iter().map(|v| v[0].clone()).collect::<Vec<_>>()).len();
                let mut sel = Selection::new(pool, selected, actions, "attackers");
                sel.maximum = maximum as i64;
                sel.exclusive = true;
                sel.finish = Some(json!({"kind":"FinishAttackers"}));
                self.select(sel)
            }
            "SubmitAttackersReq" => {
                let (req, pool) = self.attacks();
                let selected: Vec<_> = arr(&req["attackers"])
                    .iter()
                    .filter(|a| truth(&a["selectedDamageRecipient"]))
                    .map(|a| a["attackerInstanceId"].clone())
                    .collect();
                let remaining: Vec<_> = pool.iter().filter(|v| !selected.contains(&v[0])).collect();
                let mut actions: Vec<_> = remaining.iter().map(|v| attack(v)).collect();
                actions.push(json!({"kind":"FinishAttackers"}));
                self.emit(
                    "attackers",
                    actions,
                    vec![remaining.len()],
                    json!({}),
                    Vec::new(),
                )
            }
            "DeclareBlockersResp" => {
                let pool = self.blocks();
                let selected = arr(&response["declareBlockersResp"]["selectedBlockers"])
                    .iter()
                    .flat_map(|b| {
                        arr(&b["selectedAttackerInstanceIds"])
                            .iter()
                            .map(|a| json!([b["blockerInstanceId"], a]))
                    })
                    .collect();
                let actions = pool
                    .iter()
                    .map(|v| json!({"kind":"Block","blocker":v[0],"attacker":v[1]}))
                    .collect();
                let mut sel = Selection::new(pool, selected, actions, "blockers");
                sel.finish = Some(json!({"kind":"FinishBlockers"}));
                self.select(sel)
            }
            "SubmitBlockersReq" => {
                let pool = self.blocks();
                let mut actions: Vec<_> = pool
                    .iter()
                    .map(|v| json!({"kind":"Block","blocker":v[0],"attacker":v[1]}))
                    .collect();
                actions.push(json!({"kind":"FinishBlockers"}));
                self.emit("blockers", actions, vec![pool.len()], json!({}), Vec::new())
            }
            "SelectTargetsResp" => {
                let req = &self.prompt["selectTargetsReq"];
                let body = &response["selectTargetsResp"]["target"];
                let groups = arr(&req["targets"]);
                let Some((gi, group)) = groups.iter().enumerate().find(|(_, g)| {
                    get(g, "targetIdx", &json!(0)) == get(body, "targetIdx", &json!(0))
                }) else {
                    return Err(gap("target_group_missing"));
                };
                self.source(&req["sourceId"]);
                let pool: Vec<_> = arr(&group["targets"])
                    .iter()
                    .map(|o| {
                        json!([
                            o["targetInstanceId"],
                            get(o, "legalAction", &json!("SelectAction_Select"))
                        ])
                    })
                    .collect();
                for v in &pool {
                    self.ensure(&v[0]);
                }
                for chosen in arr(&body["targets"]) {
                    let value = json!([
                        chosen["targetInstanceId"],
                        get(chosen, "legalAction", &json!("SelectAction_Select"))
                    ]);
                    self.emit(
                        "targets",
                        pool.iter()
                            .map(|v| json!({"kind":"ChooseTarget","target":target(&v[0])}))
                            .collect(),
                        pos(&pool, &[value]),
                        json!({"group_index":gi}),
                        pool.iter()
                            .map(|v| json!({"undo":s(&v[1]).ends_with("Unselect")}))
                            .collect(),
                    )?;
                }
                Ok(())
            }
            "SubmitTargetsReq" => {
                let Some(req) = self.prompt.get("selectTargetsReq") else {
                    return Err(gap("target_request_missing"));
                };
                self.source(&req["sourceId"]);
                let pool: Vec<_> = arr(&req["targets"])
                    .iter()
                    .flat_map(|g| arr(&g["targets"]))
                    .filter(|t| t["legalAction"] == "SelectAction_Select")
                    .map(|t| t["targetInstanceId"].clone())
                    .collect();
                for id in &pool {
                    self.ensure(id);
                }
                let mut actions: Vec<_> = pool
                    .iter()
                    .map(|id| json!({"kind":"ChooseTarget","target":target(id)}))
                    .collect();
                actions.push(json!({"kind":"FinishTargets"}));
                self.emit("targets", actions, vec![pool.len()], json!({}), Vec::new())
            }
            "SelectNResp" => {
                let req = if truth(&self.prompt["selectNReq"]) {
                    &self.prompt["selectNReq"]
                } else {
                    &self.prompt["payCostsReq"]["paymentSelection"]
                };
                self.select_n(req, &response["selectNResp"], None)
            }
            "OptionalActionResp" => {
                let values = vec![
                    json!("OptionResponse_Cancel_No"),
                    json!("OptionResponse_Allow_Yes"),
                ];
                self.emit(
                    "optional_effect",
                    vec![
                        json!({"kind":"ChooseOptional","accept":false}),
                        json!({"kind":"ChooseOptional","accept":true}),
                    ],
                    vec![index(&values, &response["optionalResp"]["response"])?],
                    json!({}),
                    Vec::new(),
                )
            }
            "NumericInputResp" => {
                let req = &self.prompt["numericInputReq"];
                if req.get("maxValue").is_none() {
                    return Err(gap("numeric_domain_missing"));
                }
                self.source(&req["sourceId"]);
                self.numeric(
                    get(req, "minValue", &json!(0)),
                    &req["maxValue"],
                    get(
                        &response["numericInputResp"],
                        "numericInputValue",
                        &json!(0),
                    ),
                    get(req, "stepSize", &json!(1)),
                    "ChooseX",
                    "value",
                    "x",
                )
            }
            "CastingTimeOptionsResp" => self.casting(response),
            "EffectCostResp" => {
                let req = &self.prompt["payCostsReq"]["effectCostReq"];
                let body = &response["effectCostResp"];
                match s(&body["effectCostType"]) {
                    "EffectCostType_Select" => self.select_n(
                        &req["costSelection"],
                        &body["costSelection"],
                        Some("additional_cost"),
                    ),
                    "EffectCostType_SelectCounter" => self.counter_selection(
                        fallback(req, "costSelectCounter", "selectCountersReq"),
                        fallback(body, "costSelectCounter", "selectCountersResp"),
                    ),
                    _ => bail!("Unsupported effect cost {body}"),
                }
            }
            "PerformAutoTapActionsResp" => {
                let offers =
                    arr(&self.prompt["payCostsReq"]["autoTapActionsReq"]["autoTapSolutions"]);
                if offers.is_empty() {
                    return Err(gap("autotap_solutions_missing"));
                }
                let body = &response["performAutoTapActionsResp"];
                let chosen = body
                    .get("autoTapSolutionIndex")
                    .or_else(|| body.get("solutionIndex"))
                    .map(n)
                    .unwrap_or(0);
                let actions = offers
                    .iter()
                    .map(|o| {
                        let units: Vec<_> = arr(&o["autoTapActions"])
                            .iter()
                            .flat_map(|a| arr(&a["manaPaymentOption"]["mana"]))
                            .cloned()
                            .collect();
                        json!({"kind":"PayCosts","payment":state::mana(&json!(units))})
                    })
                    .collect();
                self.emit(
                    "pay_costs",
                    actions,
                    vec![chosen as usize],
                    json!({}),
                    (0..offers.len()).map(|i| json!({"ordinal":i})).collect(),
                )
            }
            "GroupResp" => {
                let req = &self.prompt["groupReq"];
                let mut pool = arr(&req["instanceIds"]).to_vec();
                let specs = arr(&req["groupSpecs"]);
                let groups = arr(&response["groupResp"]["groups"]);
                if specs.is_empty() || pool.is_empty() {
                    return Err(gap("group_request_missing"));
                }
                for id in &pool {
                    self.ensure(id);
                }
                for (i, spec) in specs.iter().enumerate() {
                    let Some(g) = groups.iter().find(|g| {
                        g["zoneType"] == spec["zoneType"] && g["subZoneType"] == spec["subZoneType"]
                    }) else {
                        return Err(gap("group_response_missing"));
                    };
                    if i == 0 && specs.len() > 1 {
                        continue;
                    }
                    let selected = arr(&g["ids"]).to_vec();
                    let bottom = req["context"] == "GroupingContext_LondonMulligan";
                    let destination = if spec["zoneType"] == "ZoneType_Graveyard" {
                        "Graveyard"
                    } else if spec["subZoneType"] == "SubZoneType_Bottom" {
                        "Bottom"
                    } else {
                        "Top"
                    };
                    let actions = pool
                        .iter()
                        .map(|id| {
                            if bottom {
                                json!({"kind":"Bottom","card":id})
                            } else {
                                json!({"kind":"ArrangeLibrary","card":id,"destination":destination})
                            }
                        })
                        .collect();
                    let mut sel = Selection::new(
                        pool.clone(),
                        selected.clone(),
                        actions,
                        if bottom { "bottom" } else { "library_choice" },
                    );
                    sel.minimum = n(&spec["lowerBound"]).max(0);
                    sel.maximum = spec["upperBound"]
                        .as_i64()
                        .unwrap_or(pool.len() as i64)
                        .min(pool.len() as i64);
                    sel.finish = Some(json!({"kind":"FinishLibrarySelection"}));
                    sel.context = json!({"grouping":true,"group_index":i});
                    sel.mark = true;
                    self.select(sel)?;
                    pool.retain(|v| !selected.contains(v));
                }
                Ok(())
            }
            "OrderResp" => {
                let req = &self.prompt["orderReq"];
                let body = &response["orderResp"];
                if s(&body["ordering"]).starts_with("OrderingType_OrderArbitrary") {
                    return Ok(());
                }
                let pool = arr(&req["ids"]).to_vec();
                for id in &pool {
                    self.ensure(id);
                }
                let actions = pool
                    .iter()
                    .map(|id| json!({"kind":"OrderLibraryBottom","card":id}))
                    .collect();
                let count = pool.len();
                let mut sel =
                    Selection::new(pool, arr(&body["ids"]).to_vec(), actions, "library_choice");
                sel.minimum = count as i64;
                sel.maximum = count as i64;
                sel.ordered = true;
                sel.mark = true;
                self.select(sel)
            }
            "SearchResp" => {
                let Some(req) = self.prompt.get("searchReq") else {
                    return Err(gap("search_request_missing"));
                };
                let mut pool = arr(fallback(req, "itemsToSearch", "ids")).to_vec();
                if pool.first().is_some_and(Value::is_object) {
                    pool = pool.iter().map(|v| v["instanceId"].clone()).collect();
                }
                for id in &pool {
                    state::ensure(&mut self.raw, id, &Value::Null, "Library");
                }
                let actions = pool
                    .iter()
                    .map(|id| json!({"kind":"ChooseSearch","card":id}))
                    .collect();
                let mut sel = Selection::new(
                    pool,
                    arr(&response["searchResp"]["itemsFound"]).to_vec(),
                    actions,
                    "library_search",
                );
                sel.minimum = if truth(&req["allowFailToFind"]) {
                    0
                } else {
                    n(&req["minFind"])
                };
                sel.maximum = req["maxFind"].as_i64().unwrap_or(sel.pool.len() as i64);
                sel.finish = Some(json!({"kind":"FinishSearch"}));
                sel.mark = true;
                self.select(sel)
            }
            "SearchFromGroupsResp" => self.grouped(
                &self.prompt["searchFromGroupsReq"],
                &response["searchFromGroupsResp"],
                true,
            ),
            "SelectFromGroupsResp" => self.grouped(
                &self.prompt["selectFromGroupsReq"],
                &response["selectFromGroupsResp"],
                false,
            ),
            "SelectNGroupResp" => {
                let req = &self.prompt["selectNGroupReq"];
                let groups = arr(&req["groups"]);
                let pool: Vec<_> = groups
                    .iter()
                    .enumerate()
                    .map(|(i, g)| get(g, "groupId", &json!(i)).clone())
                    .collect();
                let body = &response["selectNGroupResp"];
                let chosen = body
                    .get("selectedgroupids")
                    .or_else(|| body.get("groupIds"))
                    .unwrap_or(&body["ids"]);
                let actions = (0..pool.len())
                    .map(|i| json!({"kind":"ChooseMode","mode":i}))
                    .collect();
                let mut sel = Selection::new(pool, arr(chosen).to_vec(), actions, "effect_choice");
                sel.minimum = n(&req["minSel"]);
                sel.maximum = req["maxSel"].as_i64().unwrap_or(sel.pool.len() as i64);
                sel.finish = Some(json!({"kind":"FinishLibrarySelection"}));
                sel.context = json!({"grouping":true});
                sel.extras = groups
                    .iter()
                    .map(|g| json!({"select_group":true,"group_size":arr(&g["ids"]).len()}))
                    .collect();
                self.select(sel)
            }
            "SelectReplacementResp" => {
                let offers = arr(&self.prompt["selectReplacementReq"]["replacements"]);
                let chosen = &response["selectReplacementResp"]["replacement"];
                let matches = offers
                    .iter()
                    .enumerate()
                    .filter(|(_, o)| {
                        ["replacementEffectId", "objectInstance", "abilityGrpId"]
                            .iter()
                            .all(|k| o[*k] == chosen[*k])
                    })
                    .map(|(i, _)| i)
                    .collect();
                for o in offers {
                    self.ensure(&o["objectInstance"]);
                }
                let actions=offers.iter().map(|o|json!({"kind":"ChooseReplacement","source":o["objectInstance"],"ability":state::ability(o,self.object(&o["objectInstance"]))})).collect();
                self.emit(
                    "replacement",
                    actions,
                    matches,
                    json!({"replacement_choice":true}),
                    (0..offers.len())
                        .map(|i| json!({"replacement_choice":true,"ordinal":i}))
                        .collect(),
                )
            }
            "SelectCountersResp" => self.counter_selection(
                &self.prompt["selectCountersReq"],
                &response["selectCountersResp"],
            ),
            "DistributionResp" => {
                let req = &self.prompt["distributionReq"];
                let pool = arr(&req["targetIds"]);
                let selected = arr(&response["distributionResp"]["distributions"]);
                if selected.iter().any(|v| !pool.contains(&v["instanceId"])) {
                    return Err(gap("distribution_target_missing"));
                }
                let Some(mut remaining) = req["maxAmount"].as_i64() else {
                    return Err(gap("distribution_domain_missing"));
                };
                for (i, id) in pool.iter().enumerate() {
                    self.ensure(id);
                    self.raw["targeting_group"] = json!(i);
                    let chosen = selected
                        .iter()
                        .rev()
                        .find(|v| v["instanceId"] == *id)
                        .map(|v| n(&v["amount"]))
                        .unwrap_or(0);
                    self.numeric(
                        &json!(0),
                        &json!(remaining),
                        &json!(chosen),
                        &json!(1),
                        "AllocateTargetAmount",
                        "amount",
                        "target_amount",
                    )?;
                    remaining -= chosen;
                }
                Ok(())
            }
            "AssignDamageResp" => {
                let offers = arr(&self.prompt["assignDamageReq"]["damageAssigners"]);
                for body in arr(&response["assignDamageResp"]["assigners"]) {
                    let Some(offer) = offers
                        .iter()
                        .find(|a| a["instanceId"] == body["instanceId"])
                    else {
                        return Err(gap("damage_assigner_missing"));
                    };
                    self.source(&offer["instanceId"]);
                    let mut remaining = n(&offer["totalDamage"]);
                    let assignments = arr(&offer["assignments"]);
                    for (i, item) in assignments.iter().enumerate() {
                        let id = &item["instanceId"];
                        self.ensure(id);
                        let hi = remaining.min(item["maxDamage"].as_i64().unwrap_or(remaining));
                        let lo = if i == assignments.len() - 1 {
                            remaining
                        } else {
                            0
                        };
                        let values: Vec<_> = (lo..=hi).collect();
                        let chosen = arr(&body["assignments"])
                            .iter()
                            .rev()
                            .find(|a| a["instanceId"] == *id)
                            .map(|a| n(&a["assignedDamage"]))
                            .unwrap_or(0);
                        let positive = values
                            .iter()
                            .position(|v| *v == chosen)
                            .into_iter()
                            .collect();
                        self.emit("damage",values.iter().map(|v|json!({"kind":"AssignDamage","target":target(id),"amount":v})).collect(),positive,json!({"position":i,"required_count":item["minDamage"]}),Vec::new())?;
                        remaining -= chosen;
                    }
                }
                Ok(())
            }
            "SubmitDeckResp" => {
                let req = &self.prompt["submitDeckReq"]["deck"];
                let body = &response["submitDeckResp"]["deck"];
                if req.is_null() || body.is_null() {
                    return Err(gap("sideboard_starting_deck_missing"));
                }
                let before = arr(&req["deckCards"]);
                let after = arr(&body["deckCards"]);
                let side = arr(&req["sideboardCards"]);
                let newside = arr(&body["sideboardCards"]);
                let all: Vec<_> = before.iter().chain(side).cloned().collect();
                let mut a = all.clone();
                let mut b: Vec<_> = after.iter().chain(newside).cloned().collect();
                a.sort_by_key(n);
                b.sort_by_key(n);
                if a != b {
                    return Err(gap("sideboard_pool_changed"));
                }
                for gid in unique(&all) {
                    let id = json!(-n(&gid));
                    state::ensure(
                        &mut self.raw,
                        &id,
                        &self.mapping[gid.to_string()],
                        if before.contains(&gid) {
                            "Deck"
                        } else {
                            "Sideboard"
                        },
                    );
                }
                for removal in [true, false] {
                    let counts = if removal { before } else { side };
                    let origin = if removal { before } else { after };
                    let subtract = if removal { after } else { before };
                    let mut selected = Vec::new();
                    for v in unique(origin) {
                        let amount = origin
                            .iter()
                            .filter(|x| **x == v)
                            .count()
                            .saturating_sub(subtract.iter().filter(|x| **x == v).count());
                        selected.extend(std::iter::repeat_n(v, amount));
                    }
                    let pool = unique(counts);
                    let actions = pool
                        .iter()
                        .map(|v| json!({"kind":"ChooseHandCard","object":-n(v)}))
                        .collect();
                    let mut sel = Selection::new(pool, selected, actions, "effect_choice");
                    sel.maximum = counts.len() as i64;
                    sel.repeats = true;
                    sel.finish = Some(json!({"kind":"FinishLibrarySelection"}));
                    sel.context = if removal {
                        json!({"sideboard_remove":true})
                    } else {
                        json!({"sideboard_add":true})
                    };
                    sel.extras = sel
                        .pool
                        .iter()
                        .map(|_| json!({"sideboard_out":removal,"sideboard_in":!removal}))
                        .collect();
                    self.select(sel)?;
                }
                Ok(())
            }
            _ => bail!("Unsupported response family: {typ}"),
        }
    }
}
pub fn convert(
    row: &Value,
    observation: &Value,
    prompt: &Value,
    mapping: &Value,
) -> Result<Projection> {
    let typ = s(&row["response_type"]).trim_start_matches("ClientMessageType_");
    let status = if truth(&row["administrative"]) {
        Some("administrative")
    } else if truth(&row["server_rejected"]) {
        Some("server_rejected")
    } else if truth(&row["server_rewound"]) {
        Some("server_rewound")
    } else {
        None
    };
    if let Some(status) = status {
        return Ok(Projection {
            status: status.into(),
            detail: typ.into(),
            decisions: Vec::new(),
        });
    }
    if row["response"].is_null() {
        return Ok(Projection {
            status: "source_gap".into(),
            detail: "unreadable_response".into(),
            decisions: Vec::new(),
        });
    }
    if [
        "ConcedeReq",
        "UndoReq",
        "CancelActionReq",
        "EnterSideboardingReq",
    ]
    .contains(&typ)
    {
        return Ok(Projection {
            status: "protocol_component".into(),
            detail: typ.into(),
            decisions: Vec::new(),
        });
    }
    let raw = state::raw(observation, row, prompt, mapping)?;
    let mut p = Projector {
        mapping,
        observation,
        prompt,
        raw,
        atoms: Vec::new(),
    };
    if let Err(error) = p.handle(typ, &row["response"]) {
        if let Some(detail) = error.to_string().strip_prefix("source_gap:") {
            return Ok(Projection {
                status: "source_gap".into(),
                detail: detail.into(),
                decisions: Vec::new(),
            });
        }
        return Err(error);
    }
    if p.atoms.is_empty() {
        Ok(Projection {
            status: "protocol_component".into(),
            detail: typ.into(),
            decisions: Vec::new(),
        })
    } else {
        Ok(Projection {
            status: "projected".into(),
            detail: String::new(),
            decisions: p.atoms,
        })
    }
}
