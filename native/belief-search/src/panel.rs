//! Controlled head-to-head harness. A block fixes both decks and the game
//! seed. Swap the planning seat independently of the starting player. All
//! results, including fallbacks and games interrupted by the watchdog,
//! contribute to the four-game block.
use crate::{
    Result,
    assets::{Loaded, digest, manifest},
    io,
    live::{Seat, Table, Transition},
    memory::peak,
    net::{Weights, json as read},
    play::{Stats, catch_engine},
    player::Settings,
    policy::Policy,
    schedule::{Catalog, Deal, seat},
};
use rustmage::Outcome;
use serde::{Deserialize, Serialize};
use serde_json::json;
use std::{
    collections::{BTreeMap, hash_map::DefaultHasher},
    fs::{self, File},
    hash::Hasher,
    io::{BufWriter, Write},
    path::{Path, PathBuf},
    sync::Arc,
    time::Instant,
};

#[derive(Serialize, Deserialize, Clone)]
#[serde(deny_unknown_fields, default)]
pub struct Protocol {
    pub deals: usize,
    pub schedule_seed: u64,
    pub seconds: u64,
    pub workers: usize,
    pub player: Settings,
    pub opponent: Option<PathBuf>,
    /// A full, verified search release. The historical opponent flag
    /// continues to mean policy-only assets.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub control_opponent: Option<PathBuf>,
    pub audit_graphs: bool,
    pub reference_encoder: bool,
}
impl Default for Protocol {
    fn default() -> Self {
        Self {
            deals: 25,
            schedule_seed: 0x736d6f6b6531,
            seconds: 180,
            workers: 48,
            player: Settings::default(),
            opponent: None,
            control_opponent: None,
            audit_graphs: false,
            reference_encoder: false,
        }
    }
}

#[derive(Serialize, Deserialize, Default)]
pub struct GameRow {
    pub index: usize,
    pub outcome: String,
    pub reason: Option<String>,
    pub transcript: u64,
    #[serde(default)]
    pub future_draws: Option<u64>,
    pub actor: Stats,
    pub player: crate::player::Stats,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub opponent_changes: Option<u32>,
    pub us: u64,
    pub peak_kib: u64,
    pub fast_calls: u64,
}

impl GameRow {
    pub fn score(&self) -> f64 {
        match self.outcome.as_str() {
            "win" => 1.,
            "loss" => 0.,
            _ => 0.5,
        }
    }
}

pub(crate) enum Opponent {
    Sampled(Box<Policy>),
    Control(Box<crate::Control>),
    Child(Arc<Loaded>, Box<Settings>),
}

pub(crate) fn opposing_seat<'a>(opponent: Option<&'a Opponent>, assets: &'a Loaded) -> Seat<'a> {
    match opponent {
        Some(Opponent::Control(c)) => c.seat(),
        Some(Opponent::Child(loaded, cfg)) => Seat::configured(loaded, cfg),
        Some(Opponent::Sampled(p)) => Seat::sampled(p),
        None => Seat::sampled(&assets.core.policy),
    }
}

pub fn game(
    assets: &Arc<Loaded>,
    opponent: Option<&Opponent>,
    catalog: &Catalog,
    deal: &Deal,
    cfg: &Settings,
) -> Result<GameRow> {
    play_game(assets, opponent, catalog, deal, cfg, None)
}

pub(crate) fn play_game(
    assets: &Arc<Loaded>,
    opponent: Option<&Opponent>,
    catalog: &Catalog,
    deal: &Deal,
    cfg: &Settings,
    retain_policy_at: Option<u64>,
) -> Result<GameRow> {
    let start = Instant::now();
    let (g, mains) = catalog.start(deal)?;
    let hero = seat(deal.learner_seat);
    let seats = std::array::from_fn(|i| {
        if i == hero.index() {
            Seat::configured(assets, cfg)
        } else {
            opposing_seat(opponent, assets)
        }
    });
    let mut table = Table::start(g, mains, seats, deal.seed, deal.index as u64)?;
    let mut hash = DefaultHasher::new();
    let fast = || {
        assets
            .core
            .policy
            .fast_calls
            .load(std::sync::atomic::Ordering::Relaxed)
    };
    let calls = fast();
    let end = catch_engine(|| {
        while let Some(actor) = table.actor() {
            let revision = table.revision();
            if retain_policy_at == Some(revision) {
                table.retain_current_policy(hero)?;
            }
            hash.write_u64(revision);
            hash.write_usize(actor.index());
            match table.step(actor, revision, None)? {
                Transition::Paid { steps, native } => {
                    hash.write_u32(steps);
                    hash.write_u8(u8::from(native));
                }
                Transition::Played(x) => hash.write(&serde_json::to_vec(&x).unwrap()),
            }
        }
        table.outcome().ok_or_else(|| "missing_actor".into())
    });
    let (outcome, reason) = match end {
        Ok(Outcome::Winner(p)) if p == hero => ("win", None),
        Ok(Outcome::Winner(_)) => ("loss", None),
        Ok(Outcome::Draw) => ("draw", None),
        Err(e) => ("unfinished", Some(e)),
    };
    let opponent_changes = table.stats(hero.other()).map(|s| s.changed);
    let (probe, actor, player) = table.finish(hero);
    Ok(GameRow {
        index: deal.index,
        outcome: outcome.into(),
        reason,
        transcript: hash.finish(),
        future_draws: Some(probe),
        actor,
        player,
        opponent_changes,
        us: start.elapsed().as_micros() as u64,
        peak_kib: peak(),
        fast_calls: fast() - calls,
    })
}

impl Protocol {
    pub(crate) fn opponent_identity(&self, dir: &Path) -> Result<serde_json::Value> {
        match &self.control_opponent {
            Some(path) => crate::control::identity(path),
            None => manifest(self.opponent.as_deref().unwrap_or(dir)),
        }
    }
    pub(crate) fn validate(&self) -> Result<()> {
        self.player.validate()?;
        if self.control_opponent.is_some() && self.opponent.is_some() {
            return Err("choose either control_opponent or a sampled opponent".into());
        }
        if self.deals == 0
            || self.deals > 100000
            || self.seconds == 0
            || self.seconds > 3600
            || self.workers == 0
            || self.workers > 96
            || self.workers * self.player.search.scoring_threads > 96
        {
            return Err("invalid experiment".into());
        }
        Ok(())
    }
}

pub(crate) fn load_seats(
    dir: &Path,
    models: &Path,
    cfg: &Protocol,
) -> Result<(Arc<Loaded>, Option<Opponent>)> {
    let mut assets = Loaded::new(dir, models)?;
    assets.core.policy.audit = cfg.audit_graphs;
    assets.core.policy.pinned = cfg.reference_encoder;
    let assets = Arc::new(assets);
    let opponent = match &cfg.opponent {
        Some(p) => {
            let mut policy = Policy::load(p, &mut Weights::read(p)?)?;
            policy.audit = cfg.audit_graphs;
            policy.pinned = cfg.reference_encoder;
            Some(Opponent::Sampled(Box::new(policy)))
        }
        None => cfg
            .control_opponent
            .as_deref()
            .map(crate::Control::load)
            .transpose()?
            .map(|c| Opponent::Control(Box::new(c))),
    };
    Ok((assets, opponent))
}

pub(crate) fn value_hashes(models: &Path) -> Result<BTreeMap<&'static str, String>> {
    let mut values = BTreeMap::new();
    for file in [
        "board.json",
        "visible.json",
        "sampled.json",
        "protocol.json",
    ] {
        values.insert(file, digest(&models.join(file))?);
    }
    Ok(values)
}

pub fn run(dir: &Path, catalog: &Path, models: &Path, config: &Path, out: &Path) -> Result<()> {
    let mut cfg: Protocol = read(config)?;
    cfg.validate()?;
    // Record the resolved directory so a later promotion cannot affect replay.
    if let Some(p) = &mut cfg.control_opponent {
        *p = p.canonicalize().map_err(io)?;
    }
    let sets = Catalog::read(catalog)?;
    let (assets, opponent) = load_seats(dir, models, &cfg)?;
    let schedule = sets.sample(cfg.schedule_seed, cfg.deals);
    write_protocol(dir, catalog, models, &cfg, &sets, &schedule, out)?;
    let mut log = BufWriter::new(File::create(out.join("games.jsonl")).map_err(io)?);
    let start = Instant::now();
    let mut games = Vec::with_capacity(schedule.len());
    let mut searched = 0;
    let mut changed = 0;
    crate::memory::trim();
    let imported = None;
    #[cfg(feature = "fleet")]
    let imported = if crate::fleet::enabled() {
        if cfg.audit_graphs
            || cfg.reference_encoder
            || models != dir.parent().ok_or("asset root")?.join("outcome-v1")
        {
            return Err("unsupported remote panel assets or graph override".into());
        }
        let (kind, right) = match (&cfg.control_opponent, &cfg.opponent) {
            (Some(root), None) => ("control", Some(root.as_path())),
            (None, Some(a)) if a.ends_with("assets") => ("actor-only", a.parent()),
            _ => return Err("fleet panels require a pinned opponent".into()),
        };
        Some(crate::fleet::panel(
            kind,
            dir.parent().unwrap(),
            right,
            catalog,
            &cfg.player,
            &schedule,
            out,
            cfg.seconds,
        )?)
    } else {
        imported
    };
    crate::pool::run_or_import(
        imported,
        schedule.len(),
        cfg.workers,
        cfg.seconds,
        &out.join("working"),
        |i| {
            let row = game(&assets, opponent.as_ref(), &sets, &schedule[i], &cfg.player)?;
            serde_json::to_vec(&row).map_err(|e| e.to_string())
        },
        |i, r| {
            let game = match r {
                Ok(b) => serde_json::from_slice::<GameRow>(&b).map_err(|e| e.to_string())?,
                Err(e) => GameRow {
                    index: i,
                    outcome: "unfinished".into(),
                    reason: Some(e),
                    ..Default::default()
                },
            };
            if game.index != i {
                return Err("receipt id mismatch".into());
            }
            if game
                .reason
                .as_ref()
                .is_some_and(|e| e.starts_with("feature mismatch"))
            {
                return Err(game.reason.unwrap());
            }
            if cfg.audit_graphs
                && let Some(e) = game
                    .player
                    .attempts
                    .iter()
                    .filter_map(|a| a.failure.as_ref())
                    .find(|e| e.starts_with("feature mismatch"))
            {
                return Err(e.clone());
            }
            searched += game
                .player
                .attempts
                .iter()
                .filter(|a| a.failure.is_none())
                .count();
            changed += game.player.changed;
            writeln!(log, "{}", serde_json::to_string(&game).unwrap()).map_err(io)?;
            games.push(game);
            let n = games.len();
            if n % if cfg.deals < 50 { 10 } else { 100 } == 0 {
                log.flush().map_err(io)?;
                println!(
                    "games {n}/{} searches {searched} changes {changed} elapsed {:.1}",
                    schedule.len(),
                    start.elapsed().as_secs_f64()
                );
            }
            Ok(())
        },
    )?;
    log.flush().map_err(io)?;
    let seconds = start.elapsed().as_secs_f64();
    games.sort_unstable_by_key(|g| g.index);
    let result = crate::report::summarize(&games, &schedule, seconds)?;
    fs::write(
        out.join("result.json"),
        serde_json::to_vec_pretty(&result).unwrap(),
    )
    .map_err(io)?;
    println!(
        "games {} elapsed {:.1} summary {}",
        games.len(),
        seconds,
        out.join("result.json").display()
    );
    Ok(())
}

/// Preserve an ordinary, replayable protocol for each arm of a mixed fleet.
pub(crate) fn write_protocol(
    dir: &Path,
    catalog: &Path,
    models: &Path,
    cfg: &Protocol,
    sets: &Catalog,
    schedule: &[Deal],
    out: &Path,
) -> Result<()> {
    let primary = manifest(dir)?;
    let other = cfg.opponent_identity(dir)?;
    let other_mode = if cfg.control_opponent.is_some() {
        "search"
    } else {
        "sampled"
    };
    let values = value_hashes(models)?;
    let binary = digest(&std::env::current_exe().map_err(io)?)?;
    // Embed hashes at build time. A later checkout must not change the
    // provenance recorded by a running or archived binary.
    let mut source = BTreeMap::new();
    for line in include_str!("sources.sha256").lines() {
        let (digest, name) = line.split_once("  ").ok_or("malformed source manifest")?;
        if digest.len() != 64 || source.insert(name, digest).is_some() {
            return Err("invalid source hash".into());
        }
    }
    fs::create_dir(out).map_err(io)?;
    fs::write(
        out.join("schedule.json"),
        serde_json::to_vec(&schedule).unwrap(),
    )
    .map_err(io)?;
    let protocol = json!({
        "format":1,"temperature":0.5,"selection":cfg.player.mode,"baseline_selection":if cfg.player.greedy(){"greedy"}else{"sampled"},"opponent_selection":other_mode,
        "player":primary,"opponent":other,"values":values,"control":{"autotap":if cfg.player.automatic_spells() {"atomic"} else {"policy"},"failure_budget":5,"resets":3,"combat_retries":2,
        "turn_limit":null,"step_limit":null},"config":cfg,"rules":"91a7111f4d2557fb9a7f92c8d194b979c158ba67","schema":227,
        "schedule":digest(&out.join("schedule.json"))?,"catalog":digest(catalog)?,"binary":binary,"source":source,
        "policy":sets.recipe(),"analysis":"all deals, unfinished=0.5, 5000 deal bootstraps seed 42"
    });
    fs::write(
        out.join("protocol.json"),
        serde_json::to_vec_pretty(&protocol).unwrap(),
    )
    .map_err(io)?;
    Ok(())
}
