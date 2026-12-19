//! Off-policy replay of a *closed* evaluation. The decision engine never
//! gets a reference row. Compare it against the finished replay in the
//! same exporters used by the single-machine audit.
use super::*;
use crate::{
    analyze,
    assets::Loaded,
    combat,
    panel::{GameRow, Protocol},
    retrace, tape,
};
use std::{
    io::{BufReader, BufWriter},
    sync::Arc,
};

pub(super) fn kind(s: &str) -> bool {
    matches!(s, "tapes" | "interventions")
}

fn evidence(source: &Path) -> Result<Value> {
    let mut links = json!({});
    for f in [
        "protocol.json",
        "schedule.json",
        "games.jsonl",
        "result.json",
    ] {
        links[f] = json!(digest(&source.join(f))?);
    }
    links["verifier"] = json!(digest(&env::current_exe().map_err(io)?)?);
    Ok(links)
}
pub(super) fn read_references(plan: &[Deal]) -> Result<Vec<GameRow>> {
    let f = File::open("reference.jsonl").map_err(io)?;
    let rows = BufReader::new(f)
        .lines()
        .map(|line| serde_json::from_str::<GameRow>(&line.map_err(io)?).map_err(err))
        .collect::<Result<Vec<_>>>()?;
    if rows.len() != plan.len() || rows.iter().zip(plan).any(|(r, d)| r.index != d.index) {
        return Err("incorrect reference ordering".into());
    }
    Ok(rows)
}
pub(super) fn play(
    kind: &str,
    assets: &Arc<Loaded>,
    opponent: Option<&Opponent>,
    sets: &Catalog,
    d: &Deal,
    settings: &Settings,
    old: &GameRow,
) -> Result<Value> {
    if old.index != d.index {
        return Err("wrong historical game".into());
    }
    if kind == "interventions" {
        let buf = combat::paired(assets, opponent, sets, d, settings, old)?;
        let pairs: Value = serde_json::from_slice(&buf).map_err(err)?;
        return Ok(json!({"index":d.index,"pairs":pairs}));
    }
    let trial = |fast| tape::replay(assets, opponent, sets, d, settings, old, fast);
    let (data, retry) = match crate::play::catch_engine(|| trial(true)) {
        Ok(buf) => (buf, None),
        Err(e) => (trial(false)?, Some(e)),
    };
    // Preserve exact exporter bytes, including map order and numeric types.
    Ok(json!({"index":d.index,"tape":String::from_utf8(data).map_err(err)?,"retry":retry}))
}

pub(crate) struct Cache {
    pub id: String,
    dir: PathBuf,
    mapping: BTreeMap<usize, (usize, String)>,
}
impl Cache {
    fn parse(dir: &Path, source: &Path, kind: &str) -> Result<Self> {
        let info: Value = read(dir.join("verified-source.json"))?;
        if info["inputs"] != evidence(source)? || info["kind"] != kind {
            return Err("replay inputs changed".into());
        }
        let mapping: BTreeMap<usize, (usize, String)> =
            serde_json::from_value(info["mapping"].clone()).map_err(err)?;
        let id = string(&info["id"])?.to_owned();
        if mapping.len() != number(&info["count"])? || mapping.is_empty() {
            return Err("invalid replay coverage".into());
        }
        Ok(Self {
            dir: dir.join("frames"),
            id,
            mapping,
        })
    }
    pub(crate) fn load(source: &Path) -> Result<Option<Self>> {
        env::var_os("RL_VERIFIED_TAPES")
            .map(|p| Self::parse(Path::new(&p), source, "tapes"))
            .transpose()
    }
    fn game(&self, d: &Deal) -> Result<Value> {
        let (offset, hash) = self
            .mapping
            .get(&d.index)
            .ok_or("no replay for global index")?;
        let mut f = File::open(self.dir.join(format!("{}.frame", d.index))).map_err(io)?;
        let frame = Frame::read(&mut f)?;
        if f.metadata().map_err(io)?.len() != 40 + frame.data.len() as u64
            || wire::hex(&frame.hash) != *hash
        {
            return Err("offline receipt changed".into());
        }
        let (i, row, tapes) = frame.unpack(&self.id)?;
        if i != *offset
            || row["seed"] != d.seed
            || row["decks"] != json!(d.deck_variants)
            || !tapes.is_empty()
            || (row.get("error").is_none() && row["result"]["index"] != d.index)
        {
            return Err("mismatched replay".into());
        }
        Ok(row)
    }
    pub(crate) fn lookup(&self, old: &GameRow, d: &Deal) -> Result<(Vec<u8>, Option<String>)> {
        let row = self.game(d)?;
        let bytes = string(&row["result"]["tape"])?.as_bytes();
        let data: Value = serde_json::from_slice(bytes).map_err(err)?;
        if data["index"] != d.index
            || data["block"] != d.block_id
            || data["learner_seat"] != d.learner_seat
            || data["starting_player"] != json!(d.starting_player)
            || data["seed"] != d.seed
            || data["transcript"] != old.transcript
            || data["future_draws"] != json!(old.future_draws)
            || data["controller"] != json!(old.actor)
            || data["changed"] != old.player.changed
            || data["status"] != old.outcome
            || old.reason.is_some()
            || data["frames"].as_array().is_none_or(Vec::is_empty)
        {
            return Err("replayed tape did not match sealed game".into());
        }
        let retry = serde_json::from_value(row["result"]["retry"].clone()).map_err(err)?;
        Ok((bytes.to_vec(), retry))
    }
}

fn dispatch(
    kind: &str,
    dir: &Path,
    catalog: &Path,
    source: &Path,
    cfg: &Protocol,
    schedule: &[Deal],
    rows: &mut [GameRow],
    out: &Path,
    timeout: u64,
) -> Result<Cache> {
    if !enabled()
        || cfg.player.mode != crate::Mode::Search
        || cfg.control_opponent.is_none()
        || cfg.audit_graphs
        || cfg.reference_encoder
    {
        return Err("fleet replay requires an archived search-versus-Control match".into());
    }
    mkdir(out)?;
    let inputs = evidence(source)?;
    let mut f = BufWriter::new(File::create(out.join("reference.jsonl")).map_err(io)?);
    let mut plan = Vec::with_capacity(rows.len());
    for row in rows {
        let d = schedule.get(row.index).ok_or("missing original deal")?;
        if d.index != row.index {
            return Err("original id mismatch".into());
        }
        plan.push(d.clone());
        // The exporter consults only changed revisions, and the paired
        // intervention reconstructs the entire original run independently.
        row.player.attempts.retain(|p| p.changed);
        serde_json::to_writer(&mut f, row).map_err(err)?;
        writeln!(f).map_err(io)?;
    }
    f.flush().map_err(io)?;
    drop(f);
    let req = Request {
        kind,
        left: dir.parent().ok_or("missing release")?,
        right: cfg.control_opponent.as_deref(),
        catalog,
        settings: json!(cfg.player),
        plan: &plan,
        target: plan.len(),
        timeout,
        out,
        dest: out.join("frames"),
    };
    let receipt = req.begin()?;
    if inputs != evidence(source)? || number(&receipt["starts"])? != plan.len() {
        return Err("source changed during replay".into());
    }
    let mut mapping = BTreeMap::new();
    for (i, d) in plan.iter().enumerate() {
        if mapping
            .insert(d.index, (i, string(&receipt["hashes"][i.to_string()])?))
            .is_some()
        {
            return Err("duplicate replay id".into());
        }
    }
    rl::save(
        &out.join("verified-source.json"),
        &json!({"id":receipt["id"],"inputs":inputs,"mapping":mapping,"kind":kind,"count":plan.len()}),
    )?;
    Cache::parse(out, source, kind)
}

pub(crate) fn tapes(
    dir: &Path,
    catalog: &Path,
    models: &Path,
    source: &Path,
    out: &Path,
) -> Result<()> {
    let (_, cfg, _, schedule) = retrace::inputs(dir, catalog, models, source)?;
    if models != dir.parent().ok_or("no release root")?.join("outcome-v1") {
        return Err("nonstandard replay models".into());
    }
    let mut seen = vec![false; schedule.len()];
    let mut rows = vec![];
    analyze::each(source, |g| {
        if g.index >= seen.len() || std::mem::replace(&mut seen[g.index], true) {
            return Err("invalid historical index".into());
        }
        if g.reason.is_none() && matches!(g.outcome.as_str(), "win" | "loss" | "draw") {
            rows.push(g);
        } else if g.outcome != "unfinished" || g.reason.is_none() {
            return Err("unexplained outcome".into());
        }
        Ok(())
    })?;
    if seen.contains(&false) {
        return Err("missing historical game".into());
    }
    rows.sort_unstable_by_key(|g| g.index);
    let cache = dispatch(
        "tapes", dir, catalog, source, &cfg, &schedule, &mut rows, out, 3600,
    )?;
    for row in &rows {
        cache.lookup(row, &schedule[row.index])?;
    }
    println!(
        "verified {}/{} historical action tapes",
        rows.len(),
        schedule.len()
    );
    Ok(())
}

pub(crate) fn interventions(
    dir: &Path,
    catalog: &Path,
    source: &Path,
    cfg: &Protocol,
    schedule: &[Deal],
    rows: &mut [GameRow],
    out: &Path,
    timeout: u64,
) -> Result<Vec<Result<Vec<u8>>>> {
    let c = dispatch(
        "interventions",
        dir,
        catalog,
        source,
        cfg,
        schedule,
        rows,
        out,
        timeout,
    )?;
    let mut result = Vec::with_capacity(rows.len());
    for g in rows {
        let row = c.game(&schedule[g.index])?;
        if let Some(reason) = row["error"].as_str() {
            result.push(Err(reason.to_owned()));
            continue;
        }
        let pairs = row["result"]["pairs"]
            .as_array()
            .ok_or("missing interventions")?;
        let expected = g.player.open_attacks.started + g.player.open_attacks.stopped;
        if pairs.len() != expected as usize
            || pairs
                .iter()
                .any(|p| p["game"] != g.index || p["block"] != schedule[g.index].block_id)
        {
            return Err("wrong intervention schedule".into());
        }
        result.push(serde_json::to_vec(pairs).map_err(err));
    }
    Ok(result)
}
