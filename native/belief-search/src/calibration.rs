//! Closed-list evaluation of both frozen readers on the same held-out
//! matches. Consume packed arrays directly. Truth is used only after a
//! forecast, never as a candidate pool. One sampled prefix per match.
use crate::{
    Result,
    bank::Cache,
    io,
    net::{Weights, json as read},
    reader::{Event, Id, Memory, VOCAB},
    rng::{Rng, stream},
    sample::{Belief, Evidence},
};
use serde_json::{Value, json};
use std::{
    collections::BTreeMap,
    fs::{self, File},
    io::{Read, Seek, SeekFrom},
    path::Path,
    time::Instant,
};

/// Only the small fixed NumPy v1 integer matrices in the pack are accepted.
pub(crate) struct Matrix<const WIDTH: usize> {
    file: File,
    offset: u64,
    rows: usize,
    dtype: usize,
}
impl<const WIDTH: usize> Matrix<WIDTH> {
    pub(crate) fn open(root: &Path, name: &str, dtype: usize) -> Result<Self> {
        let mut file = File::open(root.join(format!("{name}.npy"))).map_err(io)?;
        let mut head = [0u8; 10];
        file.read_exact(&mut head).map_err(io)?;
        if &head[..8] != b"\x93NUMPY\x01\x00" {
            return Err("npy version".into());
        }
        let mut info = vec![0; u16::from_le_bytes([head[8], head[9]]) as usize];
        file.read_exact(&mut info).map_err(io)?;
        let header = std::str::from_utf8(&info).map_err(|_| "npy header")?;
        let offset = 10 + info.len() as u64;
        let size = file.metadata().map_err(io)?.len() - offset;
        let rows = size as usize / (dtype * WIDTH);
        if size as usize != rows * dtype * WIDTH
            || !header.contains(&format!("'descr': '<i{dtype}'"))
            || !header.contains("'fortran_order': False")
            || !header.contains(&format!("'shape': ({rows}, {WIDTH})"))
        {
            return Err(format!("unexpected matrix {name}"));
        }
        Ok(Self {
            file,
            offset,
            rows,
            dtype,
        })
    }
    fn read(&mut self, at: usize, n: usize) -> Result<Vec<[i32; WIDTH]>> {
        if at > self.rows || n > self.rows - at {
            return Err("packed offset".into());
        }
        let stride = WIDTH * self.dtype;
        let mut b = vec![0; stride * n];
        self.file
            .seek(SeekFrom::Start(self.offset + (stride * at) as u64))
            .map_err(io)?;
        self.file.read_exact(&mut b).map_err(io)?;
        Ok(b.chunks_exact(stride)
            .map(|x| {
                std::array::from_fn(|i| {
                    if self.dtype == 2 {
                        i16::from_le_bytes(x[i * 2..i * 2 + 2].try_into().unwrap()) as i32
                    } else {
                        i32::from_le_bytes(x[i * 4..i * 4 + 4].try_into().unwrap())
                    }
                })
            })
            .collect())
    }
    pub(crate) fn all(mut self) -> Result<Vec<[i32; WIDTH]>> {
        self.read(0, self.rows)
    }
}
struct Prefix {
    index: usize,
    ev: Vec<Event>,
    evidence: Evidence,
    hand: Vec<Id>,
    main: Vec<Id>,
    flags: i32,
}
impl Prefix {
    fn phase(&self) -> &'static str {
        let phase = self.ev.last().unwrap()[1];
        if self.flags & 4 != 0 {
            return "response";
        }
        match phase {
            3 if self.flags & 8 != 0 => "main1_followup",
            3 => "main1_first",
            5 => "attackers",
            6 => "blockers",
            10 => "main2",
            11 => "end",
            _ => "other",
        }
    }
}
fn panel(path: &Path) -> Result<(Vec<Prefix>, usize)> {
    let games = Matrix::<7>::open(path, "games", 4)?.all()?;
    let points = Matrix::<5>::open(path, "points", 2)?.all()?;
    let mut slots = Matrix::<3>::open(path, "slots", 2)?;
    let mut boards = Matrix::<5>::open(path, "objects", 2)?;
    let mut events = Matrix::<37>::open(path, "events", 2)?;
    let mut decks = Matrix::<2>::open(path, "decks", 2)?;
    let mut chosen = BTreeMap::new();
    let (mut ev, mut frame, mut obj, mut slot, mut deck) = (0, 0, 0, 0, 0);
    for g in games {
        for _ in 0..g[5] {
            let row = points[frame];
            if g[2] == 2 && row[1] > 0 {
                let key = stream(42, frame as u64);
                let item = chosen.entry(g[1]).or_insert((u64::MAX, 0, 0, 0, 0, 0, 0));
                if key < item.0 {
                    *item = (key, frame, ev, obj, slot, deck, g[6] as usize)
                }
            }
            obj += row[2] as usize;
            slot += row[3] as usize;
            frame += 1;
        }
        deck += g[6] as usize;
        ev += g[4] as usize;
    }
    let mut out = Vec::with_capacity(chosen.len());
    let total = chosen.len();
    for (_, index, e, o, s, d, n) in chosen.into_values() {
        let [at, h, l, f, flags] = points[index];
        let board = boards.read(o, l as usize)?;
        // No public origin-rule masks in the packed slots. Do not silently
        // treat a disguise or face-down exile as an unrestricted draw.
        if f != h || board.iter().any(|b| b[0] == 2) {
            continue;
        }
        let ev = events.read(e, at as usize + 1)?;
        let state = ev.last().ok_or("missing event")?;
        let hand = slots
            .read(s, f as usize)?
            .into_iter()
            .filter(|q| q[1] == 1)
            .map(|q| q[0] as Id)
            .collect::<Vec<_>>();
        let main = decks
            .read(d, n)?
            .into_iter()
            .flat_map(|[id, k]| std::iter::repeat_n(id as Id, k as usize))
            .collect::<Vec<_>>();
        let shown = board
            .iter()
            .filter(|x| x[0] >= 4 && matches!(x[1], 1 | 3 | 5 | 8 | 11))
            .map(|x| x[0] as Id)
            .collect();
        let evidence = Evidence {
            hand: h as usize,
            library: state[7] as usize,
            board,
            shown,
            ..Default::default()
        };
        if evidence.size() != main.len() || hand.len() != h as usize || state[5] != h {
            return Err("unbalanced holdout".into());
        }
        out.push(Prefix {
            index,
            ev,
            evidence,
            hand,
            main,
            flags,
        })
    }
    Ok((out, total))
}
const DRAWS: usize = 64;
/// Multiset overlap and a proper score for each copy threshold. Brier
/// includes absent cards and is normalized by the true number of cards.
/// Subtract finite Monte Carlo variance from the squared-probability term.
#[derive(Default)]
struct Score {
    observed: BTreeMap<(Id, usize), usize>,
    n: usize,
    shared: usize,
    size: usize,
}
impl Score {
    fn new(truth: &[Id]) -> Self {
        let mut observed = BTreeMap::new();
        let mut count = [0usize; VOCAB];
        for &c in truth {
            count[c as usize] += 1;
            observed.insert((c, count[c as usize]), 0);
        }
        Self {
            observed,
            n: 0,
            shared: 0,
            size: truth.len(),
        }
    }
    fn add(&mut self, cards: &[(Id, u16)], truth: &[Id]) {
        self.n += 1;
        for &(id, count) in cards {
            let actual = truth.iter().filter(|&&k| k == id).count();
            self.shared += actual.min(count as usize);
            for k in 1..=count as usize {
                *self.observed.entry((id, k)).or_default() += 1;
            }
        }
    }
    fn finish(self, truth: &[Id]) -> [f64; 2] {
        let n = self.n as f64;
        let mut brier = 0.;
        for ((c, k), p) in self.observed {
            let hit = truth.iter().filter(|&&x| x == c).count() >= k;
            let wrong = if hit { self.n - p } else { p } as f64;
            brier += wrong * (wrong - 1.) / (n * (n - 1.));
        }
        [
            (self.shared as f64 / n) / self.size as f64,
            brier / self.size as f64,
        ]
    }
}

fn scores(b: &Belief, x: &Prefix, uniform: bool) -> Result<[f64; 4]> {
    let mut memory = Memory::default();
    let forecast = b.forecast(&mut memory, &mut Cache::default(), &x.ev, &x.evidence)?;
    let mut hand = Score::new(&x.hand);
    let mut deck = Score::new(&x.main);
    for k in 0..DRAWS {
        let mut rng = Rng::seeded(stream(57 + x.index as u64 * DRAWS as u64, k as u64) as u128);
        let guess = b.draw(&forecast, &x.evidence, &memory, &mut rng, uniform)?;
        let mut counts = Vec::new();
        for c in guess.hand {
            if let Some((_, n)) = counts.iter_mut().find(|(id, _)| *id == c) {
                *n += 1;
            } else {
                counts.push((c, 1u16))
            }
        }
        hand.add(&counts, &x.hand);
        deck.add(&b.bank.decks[guess.deck].items, &x.main);
    }
    let [h, hb] = hand.finish(&x.hand);
    let [d, db] = deck.finish(&x.main);
    Ok([h, hb, d, db])
}

type Holding = [[f64; 4]; 3];
fn report(rows: &[Holding]) -> Value {
    let n = rows.len().max(1) as f64;
    let average = |j: usize| {
        std::array::from_fn::<_, 4, _>(|i| rows.iter().map(|r| r[j][i]).sum::<f64>() / n)
    };
    let diff = |arm: usize| {
        std::array::from_fn::<_, 4, _>(|i| {
            let mean = average(2)[i] - average(arm)[i];
            let se = (rows
                .iter()
                .map(|r| (r[2][i] - r[arm][i] - mean).powi(2))
                .sum::<f64>()
                / n
                / (n - 1.).max(1.))
            .sqrt();
            [mean, mean - 1.96 * se, mean + 1.96 * se]
        })
    };
    json!({"matches":rows.len(),"old":average(0),"uniform":average(1),"adapted":average(2),
        "adapted_minus_old":diff(0),"adapted_minus_uniform":diff(1)})
}

pub fn run(old: &Path, new: &Path, pack: &Path, out: &Path, workers: usize) -> Result<()> {
    if !(1..=48).contains(&workers) || out.exists() {
        return Err("bad calibration output or workers".into());
    }
    let t = Instant::now();
    let receipt: Value = read(pack.join("packed.json"))?;
    let load = |p: &Path| -> Result<Belief> {
        let manifest: Value = read(p.join("manifest.json"))?;
        if manifest["training_signature"]["vocab"] != receipt["vocab_sha256"] {
            return Err("holdout vocabulary".into());
        }
        let mut w = Weights::read(p)?;
        Belief::load(p, &mut w)
    };
    let old = load(old)?;
    let adapted = load(new)?;
    let (data, total) = panel(pack)?;
    eprintln!("holdout {}/{} matches", data.len(), total);
    let analyzed = std::thread::scope(|s| {
        let jobs = (0..workers)
            .map(|j| {
                let data = &data;
                let old = &old;
                let adapted = &adapted;
                s.spawn(move || {
                    (j..data.len())
                        .step_by(workers)
                        .map(|i| {
                            let x = &data[i];
                            let r = (|| -> Result<Holding> {
                                Ok([
                                    scores(old, x, false)?,
                                    scores(adapted, x, true)?,
                                    scores(adapted, x, false)?,
                                ])
                            })();
                            (i, r)
                        })
                        .collect::<Vec<_>>()
                })
            })
            .collect::<Vec<_>>();
        jobs.into_iter()
            .flat_map(|h| h.join().unwrap())
            .collect::<BTreeMap<_, _>>()
    });
    let mut errors = BTreeMap::<String, usize>::new();
    let mut groups = BTreeMap::<&str, Vec<Holding>>::new();
    for (i, row) in analyzed {
        let x = &data[i];
        match row {
            Ok(a) => {
                let turn = match x.ev.last().unwrap()[0] {
                    0..=3 => "turns_1_3",
                    4..=7 => "turns_4_7",
                    _ => "turns_8_plus",
                };
                for tag in ["all", x.phase(), turn] {
                    groups.entry(tag).or_default().push(a)
                }
            }
            Err(e) => *errors.entry(e).or_default() += 1,
        }
    }
    let report = groups
        .into_iter()
        .map(|(name, rows)| (name, report(&rows)))
        .collect::<BTreeMap<_, _>>();
    let summary = json!({"test_matches":total,"prefixes":data.len(),"skip_faces":total-data.len(),"failures":errors,
        "draws":DRAWS,"columns":["hand_overlap","hand_copy_brier","main_overlap","main_copy_brier"],
        "workers":workers,"seconds":t.elapsed().as_secs_f64(),"strata":report});
    fs::write(out, serde_json::to_vec_pretty(&summary).unwrap()).map_err(io)?;
    println!("{}", summary["strata"]["all"]);
    Ok(())
}
