use anyhow::{Result, ensure};
use serde_json::{Value, json};
use sha2::{Digest, Sha256};
use std::{fs::File, io::Read, path::Path};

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
pub fn fallback<'a>(v: &'a Value, key: &str, other: &str) -> &'a Value {
    v.get(key).unwrap_or(&v[other])
}
pub fn unique(values: &[Value]) -> Vec<Value> {
    let mut out = Vec::new();
    for v in values {
        if !out.contains(v) {
            out.push(v.clone());
        }
    }
    out
}
pub fn index(values: &[Value], v: &Value) -> Result<usize> {
    values
        .iter()
        .position(|x| x == v)
        .ok_or_else(|| anyhow::anyhow!("Missing legal choice: {v}"))
}
pub fn merged(a: &Value, b: &Value) -> Value {
    let mut out = a.as_object().cloned().unwrap_or_default();
    if let Some(b) = b.as_object() {
        out.extend(b.clone());
    }
    Value::Object(out)
}
pub fn player(v: &Value) -> Value {
    match n(v) {
        1 => json!("P0"),
        2 => json!("P1"),
        _ => Value::Null,
    }
}
pub fn target(v: &Value) -> Value {
    if !player(v).is_null() {
        json!({"Player":player(v)})
    } else {
        json!({"Card":v})
    }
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
pub fn digest(path: &Path) -> Result<String> {
    let mut f = File::open(path)?;
    let mut h = Sha256::new();
    let mut b = [0; 1024 * 1024];
    loop {
        let n = f.read(&mut b)?;
        if n == 0 {
            break;
        }
        h.update(&b[..n]);
    }
    Ok(format!("{:x}", h.finalize()))
}
pub fn json_file(path: &Path) -> Result<Value> {
    Ok(serde_json::from_reader(File::open(path)?)?)
}
pub fn save(path: &Path, value: &Value) -> Result<()> {
    let tmp = path.with_extension("partial.json");
    std::fs::write(&tmp, serde_json::to_vec_pretty(value)?)?;
    std::fs::rename(tmp, path)?;
    Ok(())
}
pub fn reserve(path: &Path, gib: u64) -> Result<u64> {
    use std::ffi::CString;
    let p = CString::new(path.as_os_str().as_encoded_bytes())?;
    let mut stat = std::mem::MaybeUninit::<libc::statvfs>::uninit();
    ensure!(
        unsafe { libc::statvfs(p.as_ptr(), stat.as_mut_ptr()) } == 0,
        "Cannot determine free space"
    );
    let st = unsafe { stat.assume_init() };
    let free = st.f_bavail as u64 * st.f_frsize as u64;
    ensure!(
        free >= gib * 1024 * 1024 * 1024,
        "Disk reserve reached ({gib} GiB)"
    );
    Ok(free)
}
