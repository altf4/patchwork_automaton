use anyhow::{Result, ensure};
use patchwork_replay_converter::{build, configure, features, project, util};
use serde_json::{Value, json};
use std::path::Path;
fn main() -> Result<()> {
    let args: Vec<String> = std::env::args().collect();
    ensure!(
        args.len() >= 3,
        "Usage: patchwork-replay-converter <command> <encoder-config> ..."
    );
    configure(util::json_file(Path::new(&args[2]))?)?;
    match args[1].as_str() {
        "build" => build::run(&args[3..], Path::new(&args[2]))?,
        "project-document" => {
            let mapping = util::json_file(Path::new(&args[3]))?;
            let doc = util::json_file(Path::new(&args[4]))?;
            let mut results = Vec::new();
            for row in util::arr(&doc["responses"]) {
                let p = project::convert(
                    row,
                    &doc["observations"][util::n(&row["observation"]) as usize],
                    if row["prompt"].is_null() {
                        &Value::Null
                    } else {
                        &doc["prompts"][util::n(&row["prompt"]) as usize]
                    },
                    &mapping,
                )?;
                let mut records = Vec::new();
                for a in &p.decisions {
                    records.push(features::encode(a)?);
                }
                results.push(json!({"response":row["index"],"status":p.status,"detail":p.detail,"atoms":p.decisions,"records":records}));
            }
            println!("{}", json!(results));
        }
        _ => anyhow::bail!("Unknown converter command"),
    }
    Ok(())
}
