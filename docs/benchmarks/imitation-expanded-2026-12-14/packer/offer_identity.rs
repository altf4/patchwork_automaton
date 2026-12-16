// Recover only an absent object's identity from the actor's pre-decision menu.
// Never infer a zone, controller, face or identity from a chosen action.
fn offered_card<'a>(row: &Value, observation: &Value, prompt: &Value, mapping: &'a Value,
                    id: &Value) -> &'a Value {
    let seat = &row["seat"];
    if n(id) <= 2 || player(seat).is_null() || observation["stateComplete"] != false
        || row["response_type"] != "ClientMessageType_PerformActionResp"
        || observation["recordingSeat"] != *seat
        || arr(&prompt["systemSeatIds"]) != std::slice::from_ref(seat)
        || !prompt["msgId"].is_u64() || row["response"]["respId"] != prompt["msgId"]
        || !prompt["gameStateId"].is_u64() || row["game_state_id"] != prompt["gameStateId"]
        || arr(&observation["gameObjects"]).iter().any(|o| o["instanceId"] == *id)
    {
        return &Value::Null;
    }
    let mut group = None;
    for a in arr(&prompt["actionsAvailableReq"]["actions"]).iter().filter(|a| a["instanceId"] == *id) {
        let g = n(&a["grpId"]);
        if !matches!(s(&a["actionType"]), "ActionType_Cast" | "ActionType_Play")
            || g <= 0 || group.is_some_and(|other| other != g)
            || (!a["facetId"].is_null() && a["facetId"] != *id)
            || truth(&a["alternativeGrpId"])
        {
            return &Value::Null;
        }
        group = Some(g);
    }
    group.and_then(|g| mapping.get(g.to_string()))
        .filter(|v| v.as_str().is_some_and(|name| !name.is_empty())).unwrap_or(&Value::Null)
}

#[cfg(test)]
mod offer_tests {
    use super::*;

    #[test]
    fn missing_identity_uses_only_consistent_actor_offers() {
        let row = json!({"seat":1, "game_state_id":5, "response_type":"ClientMessageType_PerformActionResp",
                         "response":{"respId":10}});
        let obs = json!({"recordingSeat":1,"stateComplete":false,"gameObjects":[]});
        let prompt = json!({"systemSeatIds":[1],"msgId":10,"gameStateId":5,
                            "actionsAvailableReq":{"actions":[
                                {"actionType":"ActionType_Cast","instanceId":7,"facetId":7,"grpId":17},
                                {"actionType":"ActionType_Play","instanceId":8,"grpId":18}]}});
        let lookup = json!({"17":"Card A","18":"Card B"});
        let get = |o:&Value,p:&Value| offered_card(&row,o,p,&lookup,&json!(7)).clone();
        assert_eq!(get(&obs,&prompt),"Card A");
        assert_eq!(offered_card(&row,&obs,&prompt,&lookup,&json!(8)),"Card B");
        assert!(offered_card(&row,&obs,&prompt,&lookup,&json!(9)).is_null());
        assert!(offered_card(&row,&obs,&prompt,&Value::Null,&json!(7)).is_null());
        for (k,v) in [("msgId",json!(9)), ("gameStateId",json!(6)), ("systemSeatIds",json!([2]))] {
            let mut p=prompt.clone(); p[k]=v;
            assert!(get(&obs,&p).is_null());
        }
        for (k,v) in [("recordingSeat",json!(2)), ("stateComplete",json!(true)),
                      ("gameObjects",json!([{"instanceId":7,"isFacedown":true}]))] {
            let mut o=obs.clone(); o[k]=v;
            assert!(get(&o,&prompt).is_null());
        }
        for (k,v) in [("actionType",json!("ActionType_CastLeftRoom")), ("facetId",json!(4)),
                      ("grpId",json!(18)), ("alternativeGrpId",json!(23))] {
            let mut p=prompt.clone();
            let actions=p["actionsAvailableReq"]["actions"].as_array_mut().unwrap();
            actions.push(actions[0].clone());
            actions[2][k]=v;
            assert!(get(&obs,&p).is_null());
        }
    }
}
