//! Half credit for unfinished games cannot by itself establish a working comparison.
use serde_json::Value;

pub(crate) fn eligible(result: &Value, other_changed: bool) -> bool {
    result["results"]["games"] == 1000
        && result["results"]["unfinished"]
            .as_u64()
            .is_some_and(|u| u <= 100)
        && result["search"]["completed"]
            .as_u64()
            .is_some_and(|n| n > 0)
        && other_changed
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    #[test]
    fn no_credit_for_a_failed_component_panel() {
        let mut result = json!({"results":{"games":1000,"unfinished":1000},"score_and_95pct":[0.5,0.5,0.5],"search":{"completed":0}});
        assert!(!eligible(&result, false));
        result["results"]["unfinished"] = json!(33);
        assert!(!eligible(&result, true));
        result["search"]["completed"] = json!(40000);
        assert!(!eligible(&result, false));
        assert!(eligible(&result, true));
        result["results"]["unfinished"] = json!(101);
        assert!(!eligible(&result, true));
    }
}
