//! GPU learner runs separately so the RustMage process pool never forks a CUDA context.
use std::{env, fs, path::PathBuf};
mod belief;
mod ppo;

// Compile the same CPU actor as the collector without linking the game
// engine or live encoder. The adapter expands only the recorded graph.
type Result<T, E = String> = std::result::Result<T, E>;
#[allow(dead_code)]
#[path = "../../belief-search/src/actor.rs"]
mod actor;
mod encoder;
#[allow(dead_code)]
#[path = "../../belief-search/src/net.rs"]
mod net;
#[allow(dead_code)]
#[path = "../../belief-search/src/rng.rs"]
mod rng;
unsafe extern "C" {
    fn reproducible();
}

fn main() -> Result<(), String> {
    let args: Vec<_> = env::args_os().skip(1).map(PathBuf::from).collect();
    let [control, parent, initial_reader, out, batch] = args.as_slice() else {
        return Err("expected CONTROL PARENT INITIAL_READER OUT BATCH.json".into());
    };
    if env::var("CUBLAS_WORKSPACE_CONFIG").as_deref() != Ok(":4096:8")
        || env::var("NVIDIA_TF32_OVERRIDE").as_deref() != Ok("0")
    {
        return Err("deterministic CUDA environment required".into());
    }
    unsafe { reproducible() };
    tch::set_num_threads(1);
    if !tch::Cuda::is_available() {
        return Err("no CUDA device".into());
    }
    let data: serde_json::Value =
        serde_json::from_slice(&fs::read(batch).map_err(|e| e.to_string())?)
            .map_err(|e| e.to_string())?;
    let round = data["round"].as_u64().ok_or("missing round")?;
    tch::manual_seed(42 + round as i64);
    let mut games = Vec::new();
    let mut examples = Vec::new();
    for g in data["games"].as_array().ok_or("missing games")? {
        let path = PathBuf::from(g["path"].as_str().ok_or("missing trace")?);
        let split = g["split"]
            .as_u64()
            .filter(|s| *s < 10)
            .ok_or("invalid split")?;
        games.push(path.with_extension("ppo"));
        examples.push((path.with_extension("belief"), split as u8));
    }
    if out.as_os_str() == "--verify-only" {
        let result = ppo::verify(&control.join("assets"), parent, &games, round as usize)?;
        println!("{result}");
        return Ok(());
    }
    let actor = ppo::train(
        &control.join("assets"),
        parent,
        out,
        &games,
        round as usize,
        tch::Device::Cuda(0),
    )?;
    eprintln!("round {round} PPO {actor}");
    let reader = belief::train(
        &parent.join("assets"),
        initial_reader,
        &examples,
        &out.join("assets"),
        round,
    )?;
    eprintln!("round {round} belief {reader}");
    fs::write(
        out.join("learn.json"),
        serde_json::to_vec_pretty(&serde_json::json!({"ppo":actor,"belief":reader})).unwrap(),
    )
    .map_err(|e| e.to_string())
}
