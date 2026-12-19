//! Verda CLI 1.12.1 removes VMs with volumes but retains deleted volumes
//! against quota. Restrict the missing API step to this batch's recorded
//! OS disks, after the CLI has verified teardown. No secrets in arguments.
use crate::{now, save, verda};
use anyhow::{Context, Result, ensure};
use serde_json::{Value, json};
use std::{
    collections::BTreeMap,
    env, fs,
    io::Write,
    path::Path,
    process::{Command, Stdio},
    thread,
    time::Duration,
};

const API: &str = "https://api.verda.com/v1";
fn request(route: &str, method: &str, token: Option<&str>, body: &[u8]) -> Result<Vec<u8>> {
    let mut cmd = Command::new("curl");
    cmd.args([
        "-q",
        "--silent",
        "--fail",
        "--proto",
        "=https",
        "--max-time",
        "24",
        "--connect-timeout",
        "8",
        "--request",
        method,
        "--header",
        "Content-Type: application/json",
    ]);
    let input;
    if let Some(t) = token {
        ensure!(
            !t.is_empty() && t.bytes().all(|b| b.is_ascii_graphic()),
            "invalid token response"
        );
        cmd.args(["--header", "@-"]);
        if !body.is_empty() {
            cmd.args(["--data-binary", std::str::from_utf8(body)?]);
        }
        input = format!("Authorization: Bearer {t}\n").into_bytes();
    } else {
        cmd.args(["--data-binary", "@-"]);
        input = body.to_vec();
    }
    let mut c = cmd
        .arg(format!("{API}{route}"))
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .spawn()?;
    c.stdin.take().unwrap().write_all(&input)?;
    let r = c.wait_with_output()?;
    ensure!(
        r.status.success(),
        "Verda {method} {route} failed ({})",
        r.status
    );
    Ok(r.stdout)
}
fn token() -> Result<String> {
    // Use only the documented local default profile on the official API.
    // A different account cannot match the journal and the authenticated
    // trash inventory at once.
    let file = fs::read_to_string(
        Path::new(&env::var_os("HOME").context("HOME")?).join(".verda/credentials"),
    )?;
    let mut profile = false;
    let mut fields = BTreeMap::new();
    for row in file.lines().map(str::trim) {
        if row.starts_with('[') {
            profile = row == "[default]";
            continue;
        }
        if profile && let Some((key, val)) = row.split_once('=') {
            ensure!(
                fields.insert(key.trim(), val.trim()).is_none(),
                "duplicate default profile field"
            );
        }
    }
    ensure!(
        fields
            .get("verda_base_url")
            .is_none_or(|x| x.trim_end_matches('/') == API),
        "nonstandard API endpoint"
    );
    let data = json!({"grant_type":"client_credentials","client_id":fields.get("verda_client_id").context("default client ID required")?,"client_secret":fields.get("verda_client_secret").context("default client secret required")?});
    let response: Value = serde_json::from_slice(&request(
        "/oauth2/token",
        "POST",
        None,
        &serde_json::to_vec(&data)?,
    )?)?;
    Ok(response["access_token"]
        .as_str()
        .context("login failed")?
        .to_owned())
}
fn uuid(s: &str) -> bool {
    s.len() == 36
        && s.bytes().enumerate().all(|(i, x)| {
            if matches!(i, 8 | 13 | 18 | 23) {
                x == b'-'
            } else {
                x.is_ascii_hexdigit()
            }
        })
}
fn matches_disk(r: &Value, d: &Value) -> bool {
    let host = r["host"].as_str().unwrap_or_default();
    host.starts_with("rl-")
        && r["name"] == format!("{host}-os")
        && r["region"] == "us-southwest-1"
        && r["disk"].as_str().is_some_and(uuid)
        && r["vm"].as_str().is_some_and(uuid)
        && ["bound", "order", "verified"]
            .iter()
            .all(|k| r[k].is_number())
        && d["name"] == r["name"]
        && d["id"] == r["disk"]
        && d["location"] == r["region"]
        && d["size"] == 50
        && d["status"] == "deleted"
        && d["is_os_volume"] == true
        && d["is_permanently_deleted"] == false
        && d["deleted_at"].is_string()
        && d.get("instance_id") == Some(&Value::Null)
        && d["instances"] == json!([])
}
fn inventory(access: &str) -> Result<Vec<Value>> {
    Ok(serde_json::from_slice(&request(
        "/volumes/trash",
        "GET",
        Some(access),
        b"",
    )?)?)
}
pub fn reclaim(dir: &Path) -> Result<()> {
    let before: Value = serde_json::from_slice(&fs::read(dir.join("after.json"))?)?;
    ensure!(
        verda::idle(&before) && verda::idle(&verda::status()?),
        "reclaim only after teardown"
    );
    let mut leases = Vec::new();
    for i in 0..8 {
        let file = dir.join(format!("lease-{i}.json"));
        if file.exists() {
            let x: Value = serde_json::from_slice(&fs::read(file)?)?;
            if x["disk"].is_string() {
                leases.push(x)
            }
        }
    }
    if leases.is_empty() {
        return Ok(());
    }
    let access = token()?;
    let mut deleted = vec![];
    let mut trash = inventory(&access)?;
    for l in &leases {
        let identified = |d: &&Value| d["id"] == l["disk"] || d["name"] == l["name"];
        let hits = trash.iter().filter(identified).collect::<Vec<_>>();
        if hits.is_empty() {
            continue;
        }
        ensure!(
            hits.len() == 1 && matches_disk(l, hits[0]),
            "refusing unexpected disk in deleted storage"
        );
        let disk = l["disk"].as_str().unwrap();
        request(
            &format!("/volumes/{disk}"),
            "DELETE",
            Some(&access),
            br#"{"is_permanent":true}"#,
        )?;
        deleted.push(disk);
    }
    for i in 0..8 {
        if !deleted.is_empty() {
            trash = inventory(&access)?;
        }
        if !leases.iter().any(|l| {
            trash
                .iter()
                .any(|d| l["disk"] == d["id"] || l["name"] == d["name"])
        }) {
            eprintln!(
                "Verified {} lease disks absent from trash ({} removed).",
                leases.len(),
                deleted.len()
            );
            return save(
                &dir.join("disks.json"),
                &json!({"checked":leases.len(),"purged":deleted,"verified":now()}),
            );
        }
        thread::sleep(Duration::from_secs((i + 1).min(4)));
    }
    anyhow::bail!("deleted disks still count toward quota")
}
#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn deleted_disposable_journal_disk_only() {
        let l = json!({"vm":"ecbf3011-bfa6-48e8-958b-2461dcbaf581","disk":"6f457db6-74df-4245-ba59-bec3f8e2bd0c","region":"us-southwest-1","host":"rl-aa-64-1","name":"rl-aa-64-1-os","bound":1,"verified":3,"order":0});
        let d = json!({"name":l["name"],"location":l["region"],"id":l["disk"],"size":50,"status":"deleted","is_os_volume":true,"is_permanently_deleted":false,"deleted_at":"date","instance_id":null,"instances":[]});
        assert!(matches_disk(&l, &d));
        for key in [
            "name",
            "location",
            "id",
            "size",
            "status",
            "is_os_volume",
            "is_permanently_deleted",
            "deleted_at",
            "instance_id",
            "instances",
        ] {
            let mut x = d.clone();
            x.as_object_mut().unwrap().remove(key);
            assert!(!matches_disk(&l, &x), "{key}");
        }
        let mut x = l;
        x["verified"] = Value::Null;
        assert!(!matches_disk(&x, &d));
    }
}
