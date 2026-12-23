//! Real-game labels are kept on a host-only tape. No private field is ever
//! added to a player's observation, policy history, or hypothetical worlds.
#[path = "belief_data.rs"]
pub(crate) mod data;
use crate::{
    Result,
    bank::{Bank, Cache},
    calibration::Score,
    io,
    knowledge::Knowledge,
    net::Weights,
    reader::Memory,
    rng::{Rng, stream},
    sample::{Belief, Evidence, Slot, SlotKey},
};
use data::{Prefix, Shard};
use rustmage::{Card, Game, ObjectRef, Zone};
use serde_json::{Value, json};
use std::{
    collections::BTreeMap,
    fs,
    path::{Path, PathBuf},
};

#[derive(Default)]
pub(crate) struct Samples {
    // One reservoir per seat and turn range, plus one for rare hidden objects.
    seen: [u64; 10],
    rows: [Option<Prefix>; 10],
    last: [usize; 2],
    excluded: BTreeMap<String, usize>,
}

impl Samples {
    fn skip(&mut self, reason: &str) -> Result<()> {
        *self.excluded.entry(reason.to_owned()).or_default() += 1;
        Ok(())
    }
    pub(crate) fn record(
        &mut self,
        g: &Game,
        k: &Knowledge,
        b: &Bank,
        opponent: &[Card],
    ) -> Result<()> {
        let p = k.viewer.index();
        if self.last[p] == k.events.len() {
            return Ok(());
        }
        self.last[p] = k.events.len();
        if let Some(e) = k.broken.as_ref().or(k.unsupported.as_ref()) {
            return self.skip(e);
        }
        let v = &k.evidence;
        let Some(state) = k.events.last() else {
            return Ok(());
        };
        if state[0] < 1 {
            return Ok(());
        }
        let st = if !v.slots.is_empty() {
            4
        } else {
            match state[0] {
                ..=3 => 0,
                4..=7 => 1,
                8..=11 => 2,
                _ => 3,
            }
        };
        let j = 5 * p + st;
        self.seen[j] += 1;
        if self.rows[j].is_some()
            && data::mix(g.revision() ^ ((j as u64) << 32) ^ 42) % self.seen[j] != 0
        {
            return Ok(());
        }
        // Only the host extracts labels, after choosing an observation.
        let foe = k.viewer.other();
        let view = g.observe(foe);
        let mut hand = view
            .objects
            .iter()
            .filter(|o| o.zone == Zone::Hand && o.owner == foe)
            .map(|o| b.physical(o.card))
            .collect::<Vec<_>>();
        let mut main = opponent.iter().map(|&c| b.physical(c)).collect::<Vec<_>>();
        main.sort_unstable();
        hand.sort_unstable();
        let mut hidden = vec![];
        let mut exiles = None;
        for s in &v.slots {
            let id = match s.key {
                SlotKey::Permanent(object) => view
                    .face_down_permanents
                    .iter()
                    .chain(&view.face_down_spells)
                    .find(|f| f.object == object)
                    .and_then(|f| f.underlying)
                    .map(|card| b.physical(card)),
                // The owner may have no look rights. A known identity from the
                // observing seat already supplies a label in that case.
                SlotKey::Exile(marker) => s.known.or_else(|| {
                    let rows = exiles
                        .get_or_insert_with(|| g.search_exiles(foe).ok())
                        .as_ref()?;
                    let object = rows.iter().find(|x| x.marker == marker)?.visible?;
                    view.objects
                        .iter()
                        .find(|o| o.zone == Zone::Exile && o.owner == foe && o.reference == object)
                        .map(|o| b.physical(o.card))
                }),
            };
            let Some(id) = id else {
                return self.skip("unlabelled_hidden");
            };
            hidden.push(id);
        }
        let sample = Prefix {
            events: k.events.as_flattened().to_vec(),
            board: v.board.clone(),
            shown: v.shown.clone(),
            known_hand: v.known_hand.clone(),
            known_library: v.known_library.clone(),
            faces: v
                .slots
                .iter()
                .map(|s| (s.kind, s.origin, s.known, s.disguise))
                .collect(),
            main,
            hand,
            hidden,
        };
        if !sample.valid() {
            return self.skip("inventory_mismatch");
        }
        self.rows[j] = Some(sample);
        Ok(())
    }
    pub(crate) fn save(&self, path: &Path) -> Result<()> {
        let shard = Shard {
            samples: self.rows.iter().flatten().cloned().collect(),
            excluded: self.excluded.clone(),
        };
        fs::write(path, serde_json::to_vec(&shard).map_err(|e| e.to_string())?).map_err(io)
    }
}

type Metrics = [[f64; 4]; 3];
fn evaluate(reader: &Belief, x: &Prefix, seed: u64, uniform: bool) -> Result<[f64; 4]> {
    let state = x.state();
    let v = Evidence {
        board: x.board.clone(),
        shown: x.shown.clone(),
        known_hand: x.known_hand.clone(),
        known_library: x.known_library.clone(),
        hand: state[5] as usize,
        library: state[7] as usize,
        slots: x
            .faces
            .iter()
            .enumerate()
            .map(|(i, &(kind, origin, known, disguise))| Slot {
                key: if kind == 3 {
                    SlotKey::Exile(i as u64)
                } else {
                    SlotKey::Permanent(ObjectRef {
                        card: i as u32,
                        generation: 1,
                    })
                },
                kind,
                origin,
                known,
                disguise,
            })
            .collect(),
    };
    let mut m = Memory::default();
    let forecast = reader.forecast(
        &mut m,
        &mut Cache::default(),
        x.events.as_chunks::<37>().0,
        &v,
    )?;
    let mut hand = Score::new(&x.hand);
    let mut main = Score::new(&x.main);
    for i in 0..64 {
        // Equal seeds pair sampled lists across the candidate and uniform allocation.
        let mut rng = Rng::seeded(stream(seed, i) as u128);
        let guess = reader.draw(&forecast, &v, &m, &mut rng, uniform)?;
        let mut counts = BTreeMap::new();
        for id in guess.hand {
            *counts.entry(id).or_insert(0u16) += 1
        }
        hand.add(&counts.into_iter().collect::<Vec<_>>(), &x.hand);
        main.add(&reader.bank.decks[guess.deck].items, &x.main);
    }
    let [h, hb] = hand.finish(&x.hand);
    let [d, db] = main.finish(&x.main);
    Ok([h, hb, d, db])
}

fn panel(inc: &Belief, can: &Belief, rows: &[Prefix], seed: u64) -> (Value, Option<[f64; 2]>) {
    let mut excluded = BTreeMap::<String, usize>::new();
    let mut groups = BTreeMap::<&str, Vec<Metrics>>::new();
    let data = std::thread::scope(|s| {
        (0..8)
            .map(|j| {
                s.spawn(move || {
                    (j..rows.len())
                        .step_by(8)
                        .map(|i| {
                            let x = &rows[i];
                            let key = stream(seed, i as u64);
                            let result = (|| -> Result<Metrics> {
                                if x.hand.is_empty() {
                                    return Err("empty_hand".into());
                                }
                                if x.hand.len() == x.known_hand.len() {
                                    return Err("fully_known_hand".into());
                                }
                                Ok([
                                    evaluate(inc, x, key, false)?,
                                    evaluate(can, x, key, true)?,
                                    evaluate(can, x, key, false)?,
                                ])
                            })();
                            (i, result)
                        })
                        .collect::<Vec<_>>()
                })
            })
            .collect::<Vec<_>>()
            .into_iter()
            .flat_map(|h| h.join().unwrap())
            .collect::<BTreeMap<_, _>>()
    });
    for (i, v) in data {
        match v {
            Ok(a) => {
                for name in ["all", ["early", "middle", "late"][rows[i].stratum()]] {
                    groups.entry(name).or_default().push(a);
                }
            }
            Err(e) => *excluded.entry(e).or_default() += 1,
        }
    }
    let mut diff = None;
    if let Some(all) = groups.get("all").filter(|a| a.len() >= 32) {
        // Equal weighting of normalized hand and deck copy Brier. Inflate
        // uncertainty for the two starters that can share a deal.
        let n = all.len() as f64;
        let delta = |r: &Metrics| 0.5 * (r[2][1] + r[2][3] - r[0][1] - r[0][3]);
        let mean = all.iter().map(delta).sum::<f64>() / n;
        let se =
            (2. * all.iter().map(|r| (delta(r) - mean).powi(2)).sum::<f64>() / n / (n - 1.)).sqrt();
        diff = Some([mean, se]);
    }
    let strata = groups
        .into_iter()
        .map(|(k, a)| (k, crate::calibration::report(&a)))
        .collect::<BTreeMap<_, _>>();
    (
        json!({"strata":strata,"excluded":excluded,"delta_brier_mean_se":diff}),
        diff,
    )
}

pub(crate) fn compare(
    incumbent_assets: &Path,
    candidate_assets: &Path,
    games: &[(PathBuf, u8)],
    round: u64,
) -> Result<Value> {
    let load = |dir: &Path| Belief::load(dir, &mut Weights::read(dir)?);
    let inc = load(incumbent_assets)?;
    let can = load(candidate_assets)?;
    let mut rng = Rng::seeded(stream(42, round) as u128);
    let mut eval = Vec::new();
    for g in games.iter().filter(|x| x.1 == 9) {
        let mut rows = data::self_play(std::slice::from_ref(g), 9)?.samples;
        rows.retain(|x| x.hand.len() > x.known_hand.len());
        if !rows.is_empty() {
            eval.push(rows.swap_remove(rng.index(rows.len())))
        }
    }
    let (self_play, delta) = panel(&inc, &can, &eval, rng.next());
    let admit = delta.is_some_and(|[d, _]| d < 0.);
    Ok(
        json!({"admit":admit,"self_play":self_play,"draws":64,"columns":["hand_overlap","hand_copy_brier","main_overlap","main_copy_brier"]}),
    )
}
