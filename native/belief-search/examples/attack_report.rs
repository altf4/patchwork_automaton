//! Export one paired outcome and original six-world evidence per attack
//! cancellation. This example requires no engine state or model weights.
use serde::Deserialize;
use serde_json::{Value, json};
use std::{
    collections::{BTreeMap, BTreeSet},
    env, fs,
    path::Path,
};
type Result<T> = std::result::Result<T, Box<dyn std::error::Error>>;
#[allow(dead_code)]
#[path = "../src/rng.rs"]
mod rng;

#[derive(Deserialize)]
struct Evidence {
    reached_reply: bool,
    flash_options: Vec<String>,
    combat_spells: Vec<String>,
    combat_creatures: Vec<String>,
    blocked_by: Vec<String>,
    hasty: Vec<String>,
    can_block_haste: Vec<String>,
    did_block_haste: Vec<String>,
    did_block: Vec<String>,
    funded: Vec<String>,
    mana_used: usize,
    next_attackers: Vec<String>,
}
#[derive(Deserialize)]
struct Base {
    evidence: Vec<Vec<Evidence>>,
    // Preserve the archived decimal strings. Compare as recorded, without a float round trip.
    scores: Value,
    flash_hands: Vec<Vec<String>>,
}
#[derive(Deserialize)]
struct Answer {
    pick: usize,
    gap: f64,
}
#[derive(Deserialize)]
struct Decision {
    revision: u64,
    turn: usize,
    seat: usize,
    attacker: String,
    power: i64,
    toughness: i64,
    gap: f64,
    original_pick: usize,
    masked_pick: usize,
    flash_pick: usize,
    ready_pick: usize,
    base: Base,
    actual_hold: Evidence,
    combat_suppressed: Option<Answer>,
    no_haste: Option<Answer>,
    no_block: Option<Answer>,
    combat_cards: BTreeMap<String, Answer>,
    own_spells: BTreeMap<String, Answer>,
    hand_cards: BTreeMap<String, Answer>,
    rechecks: Vec<Value>,
}
#[derive(Deserialize)]
struct Restore {
    revision: u64,
    turn: usize,
    seat: usize,
    attacker: String,
    held: f64,
    attacked: Option<f64>,
    unfinished: Option<String>,
    combat_finished: bool,
    actual_attack: Evidence,
}
#[derive(Deserialize)]
struct Game<T> {
    game: usize,
    block: usize,
    transcript: u64,
    cases: Vec<T>,
}
#[derive(Deserialize)]
struct Meta {
    round: usize,
    selected: Vec<usize>,
    games: usize,
    stops: usize,
    group: String,
    archive: String,
    schedule: String,
    protocol: Value,
    input_hashes: Value,
    original_evaluator: String,
    restore_from: Option<String>,
    binary: String,
}

#[derive(Clone, Copy, Default)]
struct Score {
    n: usize,
    held: f64,
    attacked: f64,
    held_if_complete: f64,
    unfinished: usize,
    hold_better: usize,
    attack_better: usize,
    one_batch_gain: f64,
    all_batches_gain: f64,
}
impl Score {
    // Compare with retaining the original cancellation. Each fresh
    // check either confirms the hold or restores the actor's proposal.
    fn add(&mut self, r: &Restore, reject_fraction: f64, pooled_hold: bool) {
        let gain = r.attacked.unwrap_or(0.5) - r.held;
        self.one_batch_gain += reject_fraction * gain;
        if !pooled_hold {
            self.all_batches_gain += gain;
        }
        self.n += 1;
        self.held += r.held;
        if let Some(v) = r.attacked {
            self.held_if_complete += r.held;
            self.attacked += v;
            self.hold_better += usize::from(r.held > v);
            self.attack_better += usize::from(r.held < v);
        } else {
            self.unfinished += 1;
        }
    }
    fn delta(&self) -> f64 {
        self.held - self.attacked - 0.5 * self.unfinished as f64
    }
}
fn summary(blocks: &BTreeMap<(usize, usize), Score>) -> Value {
    let rows: Vec<_> = blocks.values().collect();
    let mut rng = rng::Rng::seeded(42);
    let mut reps = Vec::with_capacity(5000);
    let mut single = Vec::with_capacity(5000);
    let mut pooled = Vec::with_capacity(5000);
    for _ in 0..5000 {
        let (mut delta, mut n, mut one, mut all) = (0., 0, 0., 0.);
        for _ in &rows {
            let block = rows[rng.index(rows.len())];
            delta += block.delta();
            one += block.one_batch_gain;
            all += block.all_batches_gain;
            n += block.n;
        }
        reps.push(delta / n as f64);
        single.push(one / n as f64);
        pooled.push(all / n as f64);
    }
    for s in [&mut reps, &mut single, &mut pooled] {
        s.sort_unstable_by(f64::total_cmp);
    }
    let n = rows.iter().map(|r| r.n).sum::<usize>();
    let u = rows.iter().map(|r| r.unfinished).sum::<usize>();
    let win = rows.iter().map(|r| r.hold_better).sum::<usize>();
    let loss = rows.iter().map(|r| r.attack_better).sum::<usize>();
    let hold = rows.iter().map(|r| r.held).sum::<f64>();
    let attack = rows.iter().map(|r| r.attacked).sum::<f64>();
    let complete = rows.iter().map(|r| r.held_if_complete).sum::<f64>();
    let gap = hold - attack;
    let one = rows.iter().map(|r| r.one_batch_gain).sum::<f64>() / n as f64;
    let all = rows.iter().map(|r| r.all_batches_gain).sum::<f64>() / n as f64;
    json!({"n":n,"blocks":rows.len(),"hold_better":win,"attack_better":loss,"same":n-u-win-loss,"unfinished":u,
        "one_more_batch_vs_hold":[one,single[125],single[4874]],"pooled_recheck_vs_hold":[all,pooled[125],pooled[4874]],
        "hold_score":hold/n as f64, "attack_score":(attack+0.5*u as f64)/n as f64,
        "difference":(gap-0.5*u as f64)/n as f64,"interval_95":[reps[125],reps[4874]],
        "finished_difference":(n>u).then(||(complete-attack)/(n-u)as f64),
        "bounds":[(gap-u as f64)/n as f64,gap/n as f64]})
}

fn csv(s: &str) -> String {
    format!("\"{}\"", s.replace('"', "\"\""))
}
fn choices(map: &BTreeMap<String, Answer>) -> String {
    csv(&map
        .iter()
        .filter(|(_, v)| v.pick != 1)
        .map(|(k, _)| k.as_str())
        .collect::<Vec<_>>()
        .join(" | "))
}
fn changed(a: &Option<Answer>) -> String {
    u8::from(a.as_ref().is_some_and(|x| x.pick != 1)).to_string()
}
fn names(e: &[Evidence], f: fn(&Evidence) -> &Vec<String>) -> String {
    csv(&e
        .iter()
        .flat_map(f)
        .map(String::as_str)
        .collect::<BTreeSet<_>>()
        .into_iter()
        .collect::<Vec<_>>()
        .join(" | "))
}
fn count(e: &[Evidence], f: fn(&Evidence) -> bool) -> String {
    e.iter().filter(|x| f(x)).count().to_string()
}
type Groups = BTreeMap<String, BTreeMap<(usize, usize), Score>>;
const HEADER: &str = "round,game,deal_block,revision,seat,turn,attacker,power,toughness,hold_minus_attack,flip_original_evaluator,flip_hide_hand,flip_hide_flash,flip_untapped,flip_no_opponent_combat,flip_no_haste,flip_no_block,combat_cards_flipped,own_spells_flipped,hand_cards_flipped,flash_draws,flash_menu_lines,attack_spell_lines,creature_lines,blocked_lines,simulated_blockers,attack_reached_reply,hold_reached_reply,hold_haste_lines,hold_could_block_haste,hold_blocked_haste,hold_blocked,hold_mana_lines,hold_paid_lines,simulated_spells_funded,valid_rechecks,rechecks_held,fresh_held,fresh_gap,fresh_blocks,scheduled_counterattacks,scheduled_haste,scheduled_can_block_haste,scheduled_blocked_haste,scheduled_blocked,scheduled_mana_uses,scheduled_paid_for,restored_combat_complete,restored_enemy_spells,restored_blockers,restored_next_attackers,restored_mana_spells,held_score,attacked_score,unfinished";
const EXTRA: &str = ",flip_untapped_power,flip_readiness,flip_blocking,postcombat_gap,postcombat_pick,opponent_main_gap,opponent_main_pick,opponent_end_gap,opponent_end_pick,next_main_gap,next_main_pick,clean_worlds,mean_life_lost,mean_gain_from_damage,mean_cost_of_tapping,previous_gain_from_damage,previous_cost_of_tapping";
#[derive(Deserialize)]
struct Trade {
    life: f64,
    held: f64,
    attack: f64,
    untapped: f64,
    former: [f64; 3],
}
#[derive(Deserialize)]
struct Timing {
    revision: u64,
    seat: usize,
    turn: usize,
    attacker: String,
    timing: Value,
}
fn timed(c: &Decision, t: &Timing, cells: &mut Vec<String>) -> Result<()> {
    if t.revision != c.revision || t.seat != c.seat || t.turn != c.turn || t.attacker != c.attacker
    {
        return Err("unmatched timing position".into());
    }
    let normal = &t.timing["normal"];
    if normal["scores"] != c.base.scores
        || c.base.scores.as_array().is_none_or(|a| {
            a.len() != c.base.evidence.len()
                || a.iter().any(|r| {
                    r.as_array()
                        .is_none_or(|v| v.len() != 6 || !v.iter().all(Value::is_number))
                })
        })
        || normal["pick"] != 1
        || normal["variants"][7]["pick"] != c.ready_pick
    {
        return Err(format!(
            "mismatched phase probe at revision {} (scores equal {}, original {}, tap {} vs {})",
            t.revision,
            normal["scores"] == c.base.scores,
            normal["pick"],
            normal["variants"][7]["pick"],
            c.ready_pick
        )
        .into());
    }
    for key in [1, 2, 4] {
        let answer: Answer = serde_json::from_value(normal["variants"][key].clone())?;
        cells.push(u8::from(answer.pick != 1).to_string());
    }
    for key in ["postcombat", "reply", "reply_end", "untap"] {
        let phase = &t.timing[key];
        if phase["complete"] == 6 {
            let answer: Answer = serde_json::from_value(phase.clone())?;
            cells.push(format!("{:.9}", answer.gap));
            cells.push(answer.pick.to_string());
        } else {
            if !phase["errors"].is_array() {
                return Err("missing phase".into());
            }
            cells.extend([String::new(), String::new()]);
        }
    }
    let post = &t.timing["postcombat"];
    let deals: Vec<Trade> = if post["complete"] == 6 {
        serde_json::from_value(post["trades"].clone())?
    } else {
        vec![]
    };
    cells.push(deals.len().to_string());
    let fns: [fn(&Trade) -> f64; 5] = [
        |t| t.life,
        |t| t.untapped - t.held,
        |t| t.untapped - t.attack,
        |t| t.former[2] - t.former[0],
        |t| t.former[2] - t.former[1],
    ];
    for f in fns {
        cells.push(if deals.is_empty() {
            String::new()
        } else {
            format!(
                "{:.9}",
                deals.iter().map(f).sum::<f64>() / deals.len() as f64
            )
        });
    }
    Ok(())
}

// Pool only fresh batches. Ties that need the root priors are outside
// this export since the observer's per-world dump omits those priors.
fn pool(c: &Decision) -> Result<(bool, f64, usize)> {
    let mut scores = vec![0.; c.base.evidence.len()];
    let mut n = 0;
    let mut blocked = 0;
    for trial in &c.rechecks {
        if trial["failed"].is_string() {
            continue;
        }
        let terms: Vec<Vec<f64>> = serde_json::from_value(trial["scores"].clone())?;
        let attack: Vec<Evidence> = serde_json::from_value(trial["attack"].clone())?;
        if terms.len() != scores.len()
            || terms.iter().any(|row| row.len() != 6)
            || attack.len() != 6
            || !trial["pick"].is_u64()
        {
            return Err("unpaired recheck".into());
        }
        for (sum, row) in scores.iter_mut().zip(terms) {
            *sum += row.iter().sum::<f64>();
        }
        blocked += attack.iter().filter(|e| !e.blocked_by.is_empty()).count();
        n += 6;
    }
    if n == 0 || scores.len() < 2 {
        return Err("no complete rechecks".into());
    }
    for q in &mut scores {
        *q /= n as f64;
    }
    let best = scores.iter().copied().fold(f64::NEG_INFINITY, f64::max);
    if best - scores[0] > 0.04 && scores.iter().filter(|&&s| s == best).count() != 1 {
        return Err("ambiguous recheck".into());
    }
    Ok((
        best == scores[1] && best - scores[0] > 0.04,
        scores[1] - scores[0],
        blocked,
    ))
}

fn pair(
    c: &Decision,
    r: &Restore,
    t: &Timing,
    key: (usize, usize, usize),
    groups: &mut Groups,
    csv_out: &mut String,
) -> Result<()> {
    let (round, game, block) = key;
    if (c.revision, c.turn, c.seat, &c.attacker) != (r.revision, r.turn, r.seat, &r.attacker)
        || c.gap <= 0.04
        || c.base.flash_hands.len() != 6
        || c.base.evidence.len() < 2
        || c.base.evidence.iter().any(|e| e.len() != 6)
        || c.rechecks.len() != 8
        || ![0., 0.5, 1.].contains(&r.held)
        || r.attacked.is_some_and(|a| ![0., 0.5, 1.].contains(&a))
        || r.attacked.is_some() == r.unfinished.is_some()
    {
        return Err("invalid decision pair".into());
    }
    let a = &c.base.evidence[0];
    let h = &c.base.evidence[1];
    let live = &c.actual_hold;
    let alt = &r.actual_attack;
    let attack = |x: usize| u8::from(x != 1).to_string();
    let valid = c.rechecks.iter().filter(|e| e["pick"].is_u64()).count();
    let held = c.rechecks.iter().filter(|e| e["pick"] == 1).count();
    let (again, gap, blocked) = pool(c)?;
    for (group, include) in [
        ("all", true),
        ("one_one", c.power == 1 && c.toughness == 1),
        ("tap_sensitive", c.ready_pick != 1),
        ("former_would_attack", c.original_pick != 1),
        (
            "no_haste_flip",
            c.no_haste.as_ref().is_some_and(|x| x.pick != 1),
        ),
        (
            "combat_flip",
            c.combat_suppressed.as_ref().is_some_and(|x| x.pick != 1),
        ),
        ("fresh_attack", !again),
        ("fresh_hold", again),
        ("repeated_majority", held * 2 > valid && valid > 0),
        ("repeated_minority", held * 2 < valid),
    ] {
        if include {
            groups
                .entry(group.into())
                .or_default()
                .entry((round, block))
                .or_default()
                .add(r, (valid - held) as f64 / 8., again);
        }
    }
    let mut row = vec![
        round.to_string(),
        game.to_string(),
        block.to_string(),
        c.revision.to_string(),
        c.seat.to_string(),
        c.turn.to_string(),
        csv(&c.attacker),
        c.power.to_string(),
        c.toughness.to_string(),
        format!("{:.9}", c.gap),
        attack(c.original_pick),
        attack(c.masked_pick),
        attack(c.flash_pick),
        attack(c.ready_pick),
        changed(&c.combat_suppressed),
        changed(&c.no_haste),
        changed(&c.no_block),
        choices(&c.combat_cards),
        choices(&c.own_spells),
        choices(&c.hand_cards),
        c.base
            .flash_hands
            .iter()
            .filter(|e| !e.is_empty())
            .count()
            .to_string(),
        count(a, |e| !e.flash_options.is_empty()),
        count(a, |e| !e.combat_spells.is_empty()),
        count(a, |e| !e.combat_creatures.is_empty()),
        count(a, |e| !e.blocked_by.is_empty()),
        names(a, |e| &e.blocked_by),
        count(a, |e| e.reached_reply),
        count(h, |e| e.reached_reply),
        count(h, |e| !e.hasty.is_empty()),
        count(h, |e| !e.can_block_haste.is_empty()),
        count(h, |e| !e.did_block_haste.is_empty()),
        count(h, |e| !e.did_block.is_empty()),
        count(h, |e| e.mana_used > 0),
        count(h, |e| !e.funded.is_empty()),
        names(h, |e| &e.funded),
        valid.to_string(),
        held.to_string(),
        u8::from(again).to_string(),
        format!("{gap:.9}"),
        blocked.to_string(),
        csv(&live.next_attackers.join(" | ")),
        csv(&live.hasty.join(" | ")),
        csv(&live.can_block_haste.join(" | ")),
        csv(&live.did_block_haste.join(" | ")),
        csv(&live.did_block.join(" | ")),
        live.mana_used.to_string(),
        csv(&live.funded.join(" | ")),
        u8::from(r.combat_finished).to_string(),
        csv(&alt.combat_spells.join(" | ")),
        csv(&alt.blocked_by.join(" | ")),
        csv(&alt.next_attackers.join(" | ")),
        csv(&alt.funded.join(" | ")),
        r.held.to_string(),
        r.attacked.map(|v| v.to_string()).unwrap_or_default(),
        csv(r.unfinished.as_deref().unwrap_or("")),
    ];
    timed(c, t, &mut row)?;
    if row.len() != format!("{HEADER}{EXTRA}").split(',').count() {
        return Err("CSV column mismatch".into());
    }
    csv_out.push_str(&row.join(","));
    csv_out.push('\n');
    Ok(())
}
fn read<T: serde::de::DeserializeOwned>(dir: &str, name: &str) -> Result<T> {
    Ok(serde_json::from_slice(&fs::read(
        Path::new(dir).join(name),
    )?)?)
}
#[derive(Deserialize)]
struct Matched {
    life: f64,
    attack: f64,
    untapped: f64,
    held: f64,
    total_only: f64,
    former: [f64; 3],
    former_total_only: f64,
    subgroups: [f64; 8],
}

fn contributions(scores: [f64; 8]) -> [f64; 3] {
    // Average marginal contributions over all six orders.
    let mut values = [0.; 3];
    for order in [
        [0, 1, 2],
        [0, 2, 1],
        [1, 0, 2],
        [1, 2, 0],
        [2, 0, 1],
        [2, 1, 0],
    ] {
        let mut m = 0;
        for i in order {
            let next = m | (1 << i);
            values[i] += (scores[next] - scores[m]) / 6.;
            m = next;
        }
    }
    values
}
#[derive(Deserialize)]
struct Proposal {
    revision: u64,
    turn: usize,
    seat: usize,
    attacker: String,
    power: i64,
    toughness: i64,
    life: [i64; 2],
    stopped: bool,
    complete: usize,
    errors: Vec<Value>,
    trades: Vec<Matched>,
}

// A proposal can have between one and six comparable worlds. Give each
// proposal one vote and resample whole paired deals, retaining both seats.
#[derive(Default)]
struct Effects {
    n: usize,
    positive: usize,
    former_positive: usize,
    sum: [f64; 5],
}
impl Effects {
    fn add(&mut self, mean: [f64; 12]) {
        let [_, held, attack, up, _, old_held, old_attack, ..] = mean;
        let net = attack - held;
        let former = old_attack - old_held;
        self.n += 1;
        self.positive += usize::from(net > 0.);
        self.former_positive += usize::from(former > 0.);
        for (total, x) in
            self.sum
                .iter_mut()
                .zip([up - held, up - attack, net, former, net - former])
        {
            *total += x;
        }
    }
}
fn effects(group: &BTreeMap<(u64, usize), Effects>) -> Value {
    let blocks: Vec<_> = group.values().collect();
    let mean = |draw: &mut dyn FnMut(usize) -> usize| {
        let mut sum = [0.; 5];
        let mut n = 0;
        for i in 0..blocks.len() {
            let b = blocks[draw(i)];
            n += b.n;
            for (s, v) in sum.iter_mut().zip(b.sum) {
                *s += v;
            }
        }
        sum.map(|s| s / n as f64)
    };
    let estimate = mean(&mut |i| i);
    let mut rng = rng::Rng::seeded(42);
    let mut boot: [Vec<f64>; 5] = std::array::from_fn(|_| Vec::with_capacity(5000));
    for _ in 0..5000 {
        let values = mean(&mut |_| rng.index(blocks.len()));
        for (sample, v) in boot.iter_mut().zip(values) {
            sample.push(v);
        }
    }
    let mut summary = json!({
        "n":blocks.iter().map(|b|b.n).sum::<usize>(),
        "positive":blocks.iter().map(|b|b.positive).sum::<usize>(),
        "former_positive":blocks.iter().map(|b|b.former_positive).sum::<usize>(),
        "blocks":blocks.len()
    });
    for (i, name) in ["damage", "cost", "net", "former_net", "net_change"]
        .iter()
        .enumerate()
    {
        boot[i].sort_unstable_by(f64::total_cmp);
        summary[*name] = json!([estimate[i], boot[i][125], boot[i][4874]]);
    }
    summary
}

fn proposals(out: &Path, dirs: &[String]) -> Result<()> {
    if dirs.is_empty() {
        return Err("expected proposal directories".into());
    }
    let mut rounds = BTreeMap::new();
    let mut groups: BTreeMap<&str, BTreeMap<(u64, usize), Effects>> = BTreeMap::new();
    let mut output = String::from(
        "round,game,deal_block,revision,seat,turn,attacker,power,toughness,our_life,opposing_life,stopped,complete_worlds,matched_worlds,life_difference,held,attack,attack_as_untapped,life_total_only,former_held,former_attack,former_as_untapped,former_life_total_only,untapped_power,attack_readiness,blocking\n",
    );
    for dir in dirs {
        let meta: Value = read(dir, "protocol.json")?;
        let round = meta["round"].as_u64().ok_or("missing round")?;
        let ids: Vec<usize> = serde_json::from_value(meta["selected"].clone())?;
        if meta["proposals"] != true
            || rounds.contains_key(&round)
            || meta["games"] != ids.len()
            || ids.windows(2).any(|x| x[0] >= x[1])
        {
            return Err("incomplete proposal cohort".into());
        }
        let mut count = 0;
        let mut failed = vec![];
        let mut incomplete = vec![];
        for id in &ids {
            let g: Game<Value> = read(dir, &format!("game-{id:04}.json"))?;
            if g.game != *id || g.cases.is_empty() {
                return Err("unverified episode".into());
            }
            let mut prev = None;
            for row in g.cases {
                count += 1;
                let rev = row["revision"].as_u64().ok_or("missing revision")?;
                if prev.is_some_and(|r| r >= rev) {
                    return Err("unordered proposals".into());
                }
                prev = Some(rev);
                if !row["failed"].is_null() {
                    failed.push(json!({"id":id,"error":row["failed"],"revision":row["revision"]}));
                    continue;
                }
                let p: Proposal = serde_json::from_value(row)?;
                if p.complete + p.errors.len() != 6 || p.trades.len() > p.complete {
                    return Err("inconsistent proposed action".into());
                }
                if !p.errors.is_empty() {
                    incomplete.push(json!({"id":id,"revision":p.revision,"errors":p.errors}));
                }
                let mut cells = vec![
                    round.to_string(),
                    id.to_string(),
                    g.block.to_string(),
                    p.revision.to_string(),
                    p.seat.to_string(),
                    p.turn.to_string(),
                    csv(&p.attacker),
                    p.power.to_string(),
                    p.toughness.to_string(),
                    p.life[0].to_string(),
                    p.life[1].to_string(),
                    u8::from(p.stopped).to_string(),
                    p.complete.to_string(),
                    p.trades.len().to_string(),
                ];
                let mut totals = [0.; 12];
                for t in &p.trades {
                    let [power, attack, defense] = contributions(t.subgroups);
                    if t.life <= 0.
                        || (power + attack + defense - (t.untapped - t.attack)).abs() > 1e-8
                    {
                        return Err("invalid feature effects".into());
                    }
                    for (n, x) in totals.iter_mut().zip([
                        t.life,
                        t.held,
                        t.attack,
                        t.untapped,
                        t.total_only,
                        t.former[0],
                        t.former[1],
                        t.former[2],
                        t.former_total_only,
                        power,
                        attack,
                        defense,
                    ]) {
                        *n += x;
                    }
                }
                if p.complete == 6 && !p.trades.is_empty() {
                    let mean = totals.map(|x| x / p.trades.len() as f64);
                    for (name, include) in [
                        ("all", true),
                        ("canceled", p.stopped),
                        ("not_canceled", !p.stopped),
                        ("one_one", p.power == 1 && p.toughness == 1),
                        ("other_one_power", p.power == 1 && p.toughness != 1),
                        ("two_power", p.power == 2),
                        ("three_plus", p.power >= 3),
                        ("one_damage", mean[0] == 1.),
                        ("six_matches", p.trades.len() == 6),
                    ] {
                        if include {
                            groups
                                .entry(name)
                                .or_default()
                                .entry((round, g.block))
                                .or_default()
                                .add(mean);
                        }
                    }
                }
                for x in totals {
                    cells.push(if p.trades.is_empty() {
                        String::new()
                    } else {
                        format!("{:.9}", x / p.trades.len() as f64)
                    });
                }
                output.push_str(&cells.join(","));
                output.push('\n');
            }
        }
        if meta["decisions"] != count {
            return Err("incorrect number of proposals".into());
        }
        rounds.insert(round,json!({"games":ids.len(),"decisions":count,"missing":failed,"incomplete":incomplete,"input":meta["input_hashes"],"original_evaluator":meta["original_evaluator"],"schedule":meta["schedule"],"archive":meta["archive"],"binary":meta["binary"],"group":meta["group"]}));
    }
    fs::create_dir(out)?;
    fs::write(out.join("attack-proposals.csv"), output)?;
    fs::write(
        out.join("proposal-inputs.json"),
        format!("{}\n", serde_json::to_string_pretty(&rounds)?),
    )?;
    let matched: BTreeMap<_, _> = groups
        .iter()
        .map(|(name, rows)| (*name, effects(rows)))
        .collect();
    let result = json!({"fields":["estimate","lower_95","upper_95"],"unit":"round and deal block",
        "replicates":5000,"bootstrap_seed":42,"scores":matched});
    fs::write(
        out.join("attack-effects.json"),
        format!("{}\n", serde_json::to_string_pretty(&result)?),
    )?;
    println!("verified {} rounds", rounds.len());
    Ok(())
}

fn main() -> Result<()> {
    let args: Vec<_> = env::args().skip(1).collect();
    if args.get(1).is_some_and(|a| a == "--proposals") {
        return proposals(Path::new(&args[0]), &args[2..]);
    }
    if args.len() < 4 || !(args.len() - 1).is_multiple_of(3) {
        return Err(
            "usage: attack_report NEW_DIR STOPS RESTORED TIMING [STOPS RESTORED TIMING ...]".into(),
        );
    }
    let out = Path::new(&args[0]);
    let mut groups = Groups::new();
    let mut rounds = BTreeMap::new();
    let mut csv_out = format!("{HEADER}{EXTRA}\n");
    for dirs in args[1..].chunks_exact(3) {
        let base: Meta = read(&dirs[0], "protocol.json")?;
        let restore: Meta = read(&dirs[1], "protocol.json")?;
        let timing: Meta = read(&dirs[2], "protocol.json")?;
        let round = base.round;
        if rounds.contains_key(&round)
            || base.selected.len() != base.games
            || base.restore_from.is_some()
            || restore.restore_from.is_none()
            || timing.restore_from.is_some()
            || base.selected.iter().copied().collect::<BTreeSet<_>>().len() != base.games
            || [&restore, &timing].iter().any(|t| {
                t.round != round
                    || t.schedule != base.schedule
                    || t.input_hashes != base.input_hashes
                    || t.original_evaluator != base.original_evaluator
                    || t.archive != base.archive
                    || t.selected != base.selected
                    || t.stops != base.stops
                    || t.group != base.group
                    || t.protocol != base.protocol
            })
        {
            return Err("mismatched inputs, incomplete cohort or duplicate round".into());
        }
        let mut total = 0;
        for &id in &base.selected {
            let file = format!("game-{id:04}.json");
            let g: Game<Decision> = read(&dirs[0], &file)?;
            let r: Game<Restore> = read(&dirs[1], &file)?;
            let t: Game<Timing> = read(&dirs[2], &file)?;
            if g.game != id
                || r.game != id
                || t.game != id
                || g.block != r.block
                || g.block != t.block
                || g.transcript != r.transcript
                || g.transcript != t.transcript
                || g.cases.len() != r.cases.len()
                || g.cases.len() != t.cases.len()
                || g.cases.is_empty()
                || g.cases.windows(2).any(|w| w[0].revision >= w[1].revision)
            {
                return Err(format!("unmatched episode {round}/{id}").into());
            }
            for ((c, a), b) in g.cases.iter().zip(&r.cases).zip(&t.cases) {
                pair(c, a, b, (round, id, g.block), &mut groups, &mut csv_out)?;
                total += 1;
            }
        }
        if total != base.stops {
            return Err("incorrect number of cancellations".into());
        }
        rounds.insert(round,json!({"group":base.group,"games":base.games,"decisions":total,"schedule":base.schedule,
            "archive":base.archive,"input":base.input_hashes,"original_evaluator":base.original_evaluator,
            "binaries":[base.binary,restore.binary,timing.binary],"protocol":base.protocol}));
    }
    let scores = groups
        .iter()
        .map(|(name, blocks)| (name, summary(blocks)))
        .collect::<BTreeMap<_, _>>();
    fs::create_dir(out)?;
    fs::write(out.join("attack-decisions.csv"), csv_out)?;
    let report = json!({"rounds":rounds,"scores":scores,"bootstrap_seed":42,"replicates":5000,"unit":"round and deal block","unfinished_points":0.5});
    fs::write(
        out.join("attack-pairs.json"),
        format!("{}\n", serde_json::to_string_pretty(&report)?),
    )?;
    println!("{}", report["scores"]["all"]);
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn cluster_keeps_sibling_decisions_together() {
        let s = Score {
            n: 3,
            held: 2.,
            attacked: 0.,
            held_if_complete: 1.,
            unfinished: 1,
            hold_better: 1,
            attack_better: 0,
            one_batch_gain: 0.75,
            all_batches_gain: 1.,
        };
        let groups = BTreeMap::from([((26, 5), s)]);
        let report = summary(&groups);
        assert_eq!(report["interval_95"], json!([0.5, 0.5]));
        assert_eq!(report["bounds"], json!([1. / 3., 2. / 3.]));
        assert_eq!(report["finished_difference"], 0.5);
        assert_eq!(report["same"], 1);
        assert_eq!(report["one_more_batch_vs_hold"], json!([0.25, 0.25, 0.25]));
    }
    #[test]
    fn attributes_the_combined_tap_effect_even_with_interactions() {
        let v = contributions([0., 1., 2., 3., 0., 1., 5., 6.]);
        assert_eq!(v.map(|x| (10. * x).round() as i32), [10, 35, 15]);
    }
    #[test]
    fn trade_differences_are_paired_and_weight_decisions_equally() {
        let mut x = Effects::default();
        let a = [1., 0.5, 0.375, 0.625, 0.5, 0.5, 0.5, 0.5, 0.5, 0.25, 0., 0.];
        let mut b = a;
        b[2] = 0.625;
        b[6] = 0.75;
        x.add(a);
        x.add(b);
        let s = effects(&BTreeMap::from([((26, 1), x)]));
        assert_eq!(s["n"], 2);
        assert_eq!(s["positive"], 1);
        assert_eq!(s["net"], json!([0., 0., 0.]));
        assert_eq!(s["net_change"], json!([-0.125, -0.125, -0.125]));
    }
    #[test]
    fn quoting() {
        assert_eq!(csv("one, \"two\""), "\"one, \"\"two\"\"\"");
    }
}
