use crate::{c, features, pack::Builder, project, util::*};
use anyhow::{Context, Result, ensure};
use flate2::{
    Compression,
    read::{GzDecoder, MultiGzDecoder},
    write::GzEncoder,
};
use rayon::prelude::*;
use serde_json::{Value, json};
use std::{
    collections::{BTreeMap, BTreeSet, HashMap},
    fs::File,
    io::{BufRead, BufReader, Read, Seek, SeekFrom, Write},
    path::{Path, PathBuf},
    sync::Mutex,
    time::Instant,
};

pub const FAMILIES: [&str; 32] = [
    "AssignDamageResp",
    "CancelActionReq",
    "CastingTimeOptionsResp",
    "ChooseStartingPlayerResp",
    "ConcedeReq",
    "DeclareAttackersResp",
    "DeclareBlockersResp",
    "DistributionResp",
    "EffectCostResp",
    "EnterSideboardingReq",
    "GroupResp",
    "MulliganResp",
    "NumericInputResp",
    "OptionalActionResp",
    "OrderResp",
    "PerformActionResp",
    "PerformAutoTapActionsResp",
    "SearchFromGroupsResp",
    "SearchResp",
    "SelectCountersResp",
    "SelectFromGroupsResp",
    "SelectNGroupResp",
    "SelectNResp",
    "SelectReplacementResp",
    "SelectTargetsResp",
    "SetSettingsReq",
    "SubmitAttackersReq",
    "SubmitBlockersReq",
    "SubmitDeckResp",
    "SubmitTargetsReq",
    "UndoReq",
    "unparsed",
];
type Counts = BTreeMap<String, u64>;
fn count(counts: &mut Counts, key: impl Into<String>, n: u64) {
    *counts.entry(key.into()).or_default() += n;
}
pub fn gzip_json(path: &Path) -> Result<Value> {
    Ok(serde_json::from_reader(GzDecoder::new(File::open(path)?))?)
}
pub fn gzip_lines(path: &Path) -> Result<Vec<Value>> {
    BufReader::new(MultiGzDecoder::new(File::open(path)?))
        .lines()
        .map(|l| Ok(serde_json::from_str(&l?)?))
        .collect()
}
fn canonical(value: &Value) -> Value {
    match value {
        Value::Object(o) => {
            let mut keys = o.keys().collect::<Vec<_>>();
            keys.sort();
            let mut out = serde_json::Map::new();
            for k in keys {
                out.insert(k.clone(), canonical(&o[k]));
            }
            Value::Object(out)
        }
        Value::Array(a) => Value::Array(a.iter().map(canonical).collect()),
        _ => value.clone(),
    }
}
pub fn canonical_hash(value: &Value) -> Result<String> {
    use sha2::{Digest, Sha256};
    Ok(format!(
        "{:x}",
        Sha256::digest(serde_json::to_vec(&canonical(value))?)
    ))
}
pub struct Options {
    code_root: Option<PathBuf>,
    source: PathBuf,
    output: PathBuf,
    context: Option<PathBuf>,
    workers: usize,
    captures: Option<usize>,
    chunk: usize,
    shard_mib: usize,
    reserve: u64,
}
impl Options {
    pub fn parse(args: &[String]) -> Result<Self> {
        ensure!(args.len() >= 2, "build needs source and output directories");
        let mut out = Self {
            code_root: None,
            source: args[0].as_str().into(),
            output: args[1].as_str().into(),
            context: None,
            workers: 6,
            captures: None,
            chunk: 64,
            shard_mib: 32,
            reserve: 100,
        };
        let mut i = 2;
        while i < args.len() {
            ensure!(i + 1 < args.len(), "Missing option argument");
            let v = &args[i + 1];
            match args[i].as_str() {
                "--code-root" => out.code_root = Some(v.into()),
                "--context" => out.context = Some(v.into()),
                "--workers" => out.workers = v.parse()?,
                "--captures" => out.captures = Some(v.parse()?),
                "--chunk-captures" => out.chunk = v.parse()?,
                "--shard-mib" => out.shard_mib = v.parse()?,
                "--reserve-gib" => out.reserve = v.parse()?,
                _ => anyhow::bail!("Unknown option {}", args[i]),
            }
            i += 2;
        }
        ensure!(
            out.workers > 0 && out.chunk > 0 && out.shard_mib > 0,
            "Invalid resource options"
        );
        Ok(out)
    }
}
#[derive(Default)]
struct Partition {
    builder: Builder,
    matches: BTreeSet<String>,
    sequence: usize,
}
fn flush(
    part: &str,
    p: &mut Partition,
    stage: &Path,
    target: &Path,
    shards: &mut Vec<Value>,
    reserve_gib: u64,
) -> Result<()> {
    if p.builder.count == 0 {
        return Ok(());
    }
    reserve(stage, reserve_gib)?;
    let name = format!("{part}-{:03}", p.sequence);
    let files = p.builder.write(&stage.join(&name))?;
    let bytes: u64 = files
        .as_object()
        .unwrap()
        .values()
        .map(|v| v["bytes"].as_u64().unwrap())
        .sum();
    shards.push(json!({"path":target.join(&name).to_str().unwrap(),"partition":part,"samples":p.builder.count,"candidates":p.builder.candidates(),"bytes":bytes,"weight":p.builder.weight(),"files":files,"match_ids":p.matches.iter().collect::<Vec<_>>()}));
    p.sequence += 1;
    p.builder = Builder::default();
    p.matches.clear();
    Ok(())
}
fn chunk(
    index: usize,
    sources: &[Value],
    partitions: &[i32],
    opts: &Options,
    config_hash: &str,
    mapping: &Value,
    context: &HashMap<i64, Value>,
) -> Result<Value> {
    let relative = PathBuf::from(format!("chunks/{index:05}"));
    let target = opts.output.join(&relative);
    let receipt_path = target.join("receipt.json");
    if receipt_path.exists() {
        let receipt = json_file(&receipt_path)?;
        ensure!(
            receipt["config_sha256"] == config_hash,
            "Existing chunk configuration changed"
        );
        ensure!(
            digest(&target.join("coverage.jsonl.gz"))? == receipt["ledger_sha256"],
            "Existing coverage ledger changed"
        );
        for shard in arr(&receipt["shards"]) {
            for (name, info) in shard["files"].as_object().unwrap() {
                ensure!(
                    digest(&opts.output.join(s(&shard["path"])).join(name))? == info["sha256"],
                    "Existing shard changed"
                );
            }
        }
        return Ok(receipt);
    }
    let stage = opts.output.join(format!("chunks/.{index:05}.partial"));
    if stage.exists() {
        std::fs::remove_dir_all(&stage)?;
    }
    std::fs::create_dir_all(&stage)?;
    let mut counts = Counts::new();
    let mut shards = Vec::new();
    let mut parts = [Partition::default(), Partition::default()];
    let mut archive = File::open(opts.source.join("arena-native-replays.jsonl.gz"))?;
    let mut ledger = GzEncoder::new(
        File::create(stage.join("coverage.jsonl.gz"))?,
        Compression::new(6),
    );
    for (source, partition) in sources.iter().zip(partitions) {
        reserve(&stage, opts.reserve)?;
        archive.seek(SeekFrom::Start(
            source["archive_offset"]
                .as_u64()
                .context("Missing archive offset")?,
        ))?;
        let bytes = source["archive_bytes"]
            .as_u64()
            .context("Missing archive length")?;
        let doc: Value = serde_json::from_reader(GzDecoder::new((&mut archive).take(bytes)))?;
        let capture = n(&source["index"]);
        let supplement = context.get(&capture).unwrap_or(&Value::Null);
        if truth(supplement) {
            ensure!(
                supplement["source_sha256"] == source["sha256"],
                "Causal context belongs to another source"
            );
        }
        let part = if *partition != 0 { 1 } else { 0 };
        let part_name = if part == 1 { "validation" } else { "training" };
        for row in arr(&doc["responses"]) {
            let observation = &doc["observations"][n(&row["observation"]) as usize];
            let added = arr(&supplement["rows"][row["index"].to_string()]);
            let mut repaired;
            let observation = if added.is_empty() {
                observation
            } else {
                repaired = observation.clone();
                let mut objects = arr(&observation["gameObjects"]).to_vec();
                objects.extend_from_slice(added);
                repaired["gameObjects"] = json!(objects);
                &repaired
            };
            let prompt = if row["prompt"].is_null() {
                &Value::Null
            } else {
                &doc["prompts"][n(&row["prompt"]) as usize]
            };
            let projection = project::convert(row, observation, prompt, mapping)
                .with_context(|| format!("capture {capture}, response {}", row["index"]))?;
            let family = s(&row["response_type"]).trim_start_matches("ClientMessageType_");
            let fi = FAMILIES
                .iter()
                .position(|x| *x == family)
                .context("Unknown response family")?;
            count(&mut counts, "responses", 1);
            count(&mut counts, format!("status:{}", projection.status), 1);
            count(
                &mut counts,
                format!("family:{family}:{}", projection.status),
                1,
            );
            if !projection.detail.is_empty() {
                count(&mut counts, format!("detail:{}", projection.detail), 1);
            }
            let informative_count = projection
                .decisions
                .iter()
                .filter(|a| a.actions.len() > 1 && a.positives.len() < a.actions.len())
                .count();
            let mut informative = 0;
            for (atomic, atom) in projection.decisions.iter().enumerate() {
                count(&mut counts, "atomic", 1);
                if atom.actions.len() == 1 || atom.positives.len() == atom.actions.len() {
                    count(&mut counts, "forced_or_indifferent_atomic", 1);
                    continue;
                }
                let record = features::encode(atom).with_context(|| {
                    format!(
                        "capture {capture}, response {}, atomic {atomic}",
                        row["index"]
                    )
                })?;
                for (i, audit) in record.audits.iter().enumerate() {
                    if let Some(semantic) = audit {
                        let prefix = format!(
                            "semantic:{}:{}",
                            s(&semantic["family"]),
                            s(&semantic["status"])
                        );
                        count(&mut counts, format!("{prefix}:candidates"), 1);
                        if atom.positives.contains(&i) {
                            count(&mut counts, format!("{prefix}:positive_candidates"), 1);
                        }
                    }
                }
                parts[part].builder.append(
                    record,
                    &atom.positives,
                    capture as i32,
                    n(&row["index"]) as i32,
                    atomic as i32,
                    fi as i32,
                    (1f64 / informative_count as f64) as f32,
                );
                parts[part].matches.insert(if truth(&row["match_id"]) {
                    s(&row["match_id"]).into()
                } else {
                    format!("capture:{capture}")
                });
                count(&mut counts, "informative_atomic", 1);
                count(&mut counts, format!("partition:{part_name}"), 1);
                informative += 1;
                if parts[part].builder.bytes >= opts.shard_mib * 1024 * 1024
                    || parts[part].builder.count >= 8192
                {
                    flush(
                        part_name,
                        &mut parts[part],
                        &stage,
                        &relative,
                        &mut shards,
                        opts.reserve,
                    )?;
                }
            }
            if informative > 0 {
                count(&mut counts, "informative_responses", 1);
                count(&mut counts, format!("family:{family}:informative"), 1);
            }
            let row = json!({"capture":capture,"response":row["index"],"status":projection.status,"reason":if projection.detail.is_empty(){Value::Null}else{json!(projection.detail)},"atomic":projection.decisions.len(),"informative":informative,"repaired_objects":added.len()});
            serde_json::to_writer(&mut ledger, &row)?;
            ledger.write_all(b"\n")?;
        }
        count(&mut counts, "captures", 1);
    }
    for (part, p) in ["training", "validation"].into_iter().zip(&mut parts) {
        flush(part, p, &stage, &relative, &mut shards, opts.reserve)?;
    }
    ledger.finish()?;
    let bytes: u64 = shards.iter().map(|s| s["bytes"].as_u64().unwrap()).sum();
    let receipt = json!({"chunk":index,"config_sha256":config_hash,"counts":counts,"shards":shards,"ledger_sha256":digest(&stage.join("coverage.jsonl.gz"))?,"bytes":bytes});
    save(&stage.join("receipt.json"), &receipt)?;
    std::fs::rename(&stage, &target)?;
    Ok(receipt)
}
pub fn run(args: &[String], encoder_path: &Path) -> Result<()> {
    let opts = Options::parse(args)?;
    std::fs::create_dir_all(&opts.output)?;
    reserve(&opts.output, opts.reserve)?;
    let source_manifest = json_file(&opts.source.join("dataset.json"))?;
    ensure!(
        source_manifest["decision_schema"] == "arena-native-replays-v2",
        "Current native archive required"
    );
    let mapping = gzip_json(&opts.source.join("arena-card-map.json.gz"))?;
    let mut sources = gzip_lines(&opts.source.join("captures.jsonl.gz"))?;
    ensure!(
        sources.len()
            == source_manifest["captures"]
                .as_u64()
                .context("Missing native capture count")? as usize,
        "Native capture ledger cardinality differs"
    );
    if let Some(captures) = opts.captures {
        sources.truncate(captures);
    }
    let partitions = crate::pack::read_i32(&opts.source.join("capture_partitions.npy"))?;
    ensure!(
        partitions.len() >= sources.len(),
        "Missing split assignments"
    );
    let mut context = HashMap::new();
    if let Some(path) = &opts.context {
        for row in gzip_lines(path)? {
            context.insert(n(&row["capture"]), row);
        }
    }
    let manifest_dir = opts
        .code_root
        .as_deref()
        .unwrap_or(Path::new(env!("CARGO_MANIFEST_DIR")));
    let mut code = BTreeMap::new();
    for path in std::fs::read_dir(manifest_dir.join("src"))? {
        let path = path?.path();
        if path.extension().is_some_and(|e| e == "rs") {
            code.insert(
                format!("src/{}", path.file_name().unwrap().to_str().unwrap()),
                digest(&path)?,
            );
        }
    }
    for name in ["Cargo.toml", "Cargo.lock"] {
        code.insert(name.into(), digest(&manifest_dir.join(name))?);
    }
    let config = json!({"representation":c()["encoder"]["representation"],"adapter":"arena-hartford-projection-v4","encoder":c()["encoder"],"source_dataset_sha256":digest(&opts.source.join("dataset.json"))?,"source_archive_sha256":digest(&opts.source.join("arena-native-replays.jsonl.gz"))?,"split_sha256":digest(&opts.source.join("capture_partitions.npy"))?,"context_sha256":opts.context.as_ref().map(|p|digest(p)).transpose()?,"code":code,"captures":sources.len(),"chunk_captures":opts.chunk,"shard_mib":opts.shard_mib,"families":FAMILIES,"weighting":"Unit total weight per original response with an informative choice","producer":{"language":"Rust","binary_sha256":digest(&std::env::current_exe()?)?,"encoder_config_sha256":digest(encoder_path)?,"config_hash_format":"sorted-utf8-compact-json-v1"}});
    let config_hash = canonical_hash(&config)?;
    let config_path = opts.output.join("config.json");
    if config_path.exists() {
        ensure!(
            json_file(&config_path)? == config,
            "Cache configuration changed; use a new output directory"
        );
    } else {
        save(&config_path, &config)?;
    }
    let started = Instant::now();
    let progress = Mutex::new((Counts::new(), Vec::<usize>::new(), 0u64));
    let pool = rayon::ThreadPoolBuilder::new()
        .num_threads(opts.workers)
        .build()?;
    let results:Result<Vec<Value>>=pool.install(||sources.par_chunks(opts.chunk).enumerate().map(|(i,rows)|{let result=chunk(i,rows,&partitions[i*opts.chunk..i*opts.chunk+rows.len()],&opts,&config_hash,&mapping,&context);if let Ok(receipt)=&result{let mut p=progress.lock().unwrap();for (key,value) in receipt["counts"].as_object().unwrap(){count(&mut p.0,key,value.as_u64().unwrap());}p.1.push(i);p.1.sort_unstable();p.2+=receipt["bytes"].as_u64().unwrap();let update=json!({"counts":p.0,"completed_chunks":p.1,"bytes":p.2,"seconds":started.elapsed().as_secs_f64(),"free_bytes":reserve(&opts.output,opts.reserve)?,"total_captures":sources.len()});save(&opts.output.join("progress.json"),&update)?;println!("{}",json!({"captures":p.0.get("captures"),"completed_chunks":p.1.len(),"seconds":started.elapsed().as_secs_f64()}));}result}).collect());
    let receipts = results?;
    let mut counts = Counts::new();
    let mut shards = Vec::new();
    let mut matches = [BTreeSet::new(), BTreeSet::new()];
    for receipt in receipts {
        for (key, value) in receipt["counts"].as_object().unwrap() {
            count(&mut counts, key, value.as_u64().unwrap());
        }
        for shard in arr(&receipt["shards"]) {
            let part = usize::from(shard["partition"] == "validation");
            for id in arr(&shard["match_ids"]) {
                matches[part].insert(s(id).to_string());
            }
            shards.push(shard.clone());
        }
    }
    ensure!(
        matches[0].is_disjoint(&matches[1]),
        "Match leakage across partitions"
    );
    ensure!(
        counts.get("responses").copied().unwrap_or(0)
            == sources
                .iter()
                .map(|s| s["records"].as_u64().unwrap())
                .sum::<u64>(),
        "Missing response coverage"
    );
    let bytes: u64 = shards.iter().map(|s| s["bytes"].as_u64().unwrap()).sum();
    let dataset = merged(
        &config,
        &json!({"schema":1,"config_sha256":config_hash,"counts":counts,"shards":shards,"matches":{"training":matches[0].len(),"validation":matches[1].len()},"bytes":bytes,"seconds":started.elapsed().as_secs_f64()}),
    );
    let output = opts.output.join("dataset.json");
    if output.exists() {
        let previous = json_file(&output)?;
        let mut comparable = dataset.clone();
        comparable["seconds"] = previous["seconds"].clone();
        ensure!(previous == comparable, "Completed manifest differs");
    } else {
        save(&output, &dataset)?;
    }
    println!(
        "{}",
        json!({"complete":true,"counts":counts,"bytes":bytes,"seconds":started.elapsed().as_secs_f64()})
    );
    Ok(())
}
