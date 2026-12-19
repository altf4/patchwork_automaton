use serde_json::{Value, json};

pub fn zero() -> &'static Value {
    static ZERO: std::sync::OnceLock<Value> = std::sync::OnceLock::new();
    ZERO.get_or_init(|| json!(0))
}
pub fn arr(v: &Value) -> &[Value] {
    v.as_array().map_or(&[], Vec::as_slice)
}
pub fn s(v: &Value) -> &str {
    v.as_str().unwrap_or("")
}
pub fn n(v: &Value) -> i64 {
    v.as_i64().unwrap_or(0)
}
pub fn truth(v: &Value) -> bool {
    match v {
        Value::Null => false,
        Value::Bool(x) => *x,
        Value::Array(a) => !a.is_empty(),
        Value::Object(o) => !o.is_empty(),
        Value::String(x) => !x.is_empty(),
        Value::Number(x) => x.as_f64() != Some(0.),
    }
}
pub fn get<'a>(v: &'a Value, key: &str, default: &'a Value) -> &'a Value {
    v.get(key).unwrap_or(default)
}
pub fn merged(a: &Value, b: &Value) -> Value {
    let mut out = a.as_object().cloned().unwrap_or_default();
    if let Some(b) = b.as_object() {
        out.extend(b.clone());
    }
    Value::Object(out)
}
pub fn counter_name(name: &str) -> String {
    if name == "P1P1" {
        return "plus_one".into();
    }
    if name == "M1M1" {
        return "minus_one".into();
    }
    let mut out = String::new();
    for (i, c) in name.chars().enumerate() {
        if i > 0 && c.is_uppercase() {
            out.push('_')
        }
        out.extend(c.to_lowercase())
    }
    out
}
pub fn numeric(v: &Value) -> [f32; 2] {
    if v.is_boolean() {
        return [0., 0.];
    }
    let x = v
        .as_f64()
        .or_else(|| v.as_str().and_then(|s| s.parse().ok()));
    match x.filter(|x| x.is_finite()) {
        Some(x) => [(x.abs().ln_1p().copysign(x) / 5.) as f32, 1.],
        None => [0., 0.],
    }
}
