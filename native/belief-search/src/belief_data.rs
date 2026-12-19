//! Portable belief training examples. The collector, CPU validation and GPU
//! learner share this schema. A prefix contains no future observations.
use serde::{Deserialize, Serialize};
use std::{
    collections::BTreeMap,
    fs::{self, File},
    io::{Read, Seek, SeekFrom},
    path::{Path, PathBuf},
};
type Result<T> = std::result::Result<T, String>;
fn io(e: std::io::Error) -> String {
    e.to_string()
}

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
    pub(crate) fn read(&mut self, at: usize, n: usize) -> Result<Vec<[i32; WIDTH]>> {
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

#[derive(Serialize, Deserialize, Debug, Clone)]
pub struct Prefix {
    // Public features respect the observer's own hand, reveals and library knowledge.
    pub events: Vec<i32>,
    pub board: Vec<[i32; 5]>,
    pub shown: Vec<u16>,
    pub known_hand: Vec<u16>,
    pub known_library: Vec<(usize, u16)>,
    pub faces: Vec<(usize, usize, Option<u16>, bool)>, // kind, origin, known, disguise
    // Supervised labels only. The public encoder never takes deck or slot identities.
    pub main: Vec<u16>,
    pub hand: Vec<u16>,
    pub hidden: Vec<u16>, // aligned with faces
}
impl Prefix {
    pub fn state(&self) -> &[i32] {
        &self.events[self.events.len() - 37..]
    }
    pub fn size(&self) -> usize {
        self.shown.len() + self.faces.len() + (self.state()[5] + self.state()[7]) as usize
    }
    pub fn stratum(&self) -> usize {
        match self.state()[0] {
            ..=3 => 0,
            4..=7 => 1,
            _ => 2,
        }
    }
    pub fn valid(&self) -> bool {
        if self.events.len() < 37
            || self.events.len() % 37 != 0
            || self.events.len() > 1024 * 37
            || self.state()[5] != self.hand.len() as i32
            || self.state()[7] < 0
            || self.size() != self.main.len()
            || self.board.len() > 96
            || self.hand.len() + self.faces.len() > 16
            || self.hidden.len() != self.faces.len()
            || !self.main.is_sorted()
            || self.known_library.iter().enumerate().any(|(j, &(p, _))| {
                p >= self.state()[7] as usize
                    || self.known_library[..j].iter().any(|&(q, _)| p == q)
            })
            || self.main.iter().any(|&id| !(4..5088).contains(&id))
            || self
                .faces
                .iter()
                .enumerate()
                .any(|(i, &(zone, org, id, _))| {
                    !(2..=3).contains(&zone)
                        || org >= self.events.len() / 37
                        || id.is_some_and(|k| k != self.hidden[i])
                })
            || self
                .board
                .iter()
                .any(|row| !(1..5088).contains(&row[0]) || !(1..=12).contains(&row[1]))
            || self
                .events
                .chunks_exact(37)
                .any(|r| r[27..].iter().any(|k| !(0..5088).contains(k)))
        {
            return false;
        }
        let mut deck = self.main.clone();
        let mut unknown = self.hand.clone();
        for k in &self.known_hand {
            let Some(i) = unknown.iter().position(|v| v == k) else {
                return false;
            };
            unknown.swap_remove(i);
        }
        for k in self
            .shown
            .iter()
            .chain(&self.hand)
            .chain(&self.hidden)
            .chain(self.known_library.iter().map(|r| &r.1))
        {
            let Some(i) = deck.iter().position(|v| v == k) else {
                return false;
            };
            deck.swap_remove(i);
        }
        true
    }
}

#[derive(Default, Serialize, Deserialize)]
pub struct Shard {
    pub samples: Vec<Prefix>,
    pub excluded: BTreeMap<String, usize>,
}

pub fn self_play(games: &[(PathBuf, u8)], split: u8) -> Result<Shard> {
    let mut data = Shard::default();
    for (path, bucket) in games {
        if *bucket > 9 {
            return Err("invalid auxiliary partition".into());
        }
        if (*bucket < 8 && split != 0) || (*bucket >= 8 && *bucket != split) {
            continue;
        }
        let shard: Shard =
            serde_json::from_slice(&fs::read(path).map_err(io)?).map_err(|e| e.to_string())?;
        for (cause, n) in shard.excluded {
            *data.excluded.entry(cause).or_default() += n;
        }
        for sample in shard.samples {
            if !sample.valid() {
                return Err("invalid self-play belief row".into());
            }
            data.samples.push(sample);
        }
    }
    Ok(data)
}

pub fn mix(mut x: u64) -> u64 {
    x = (x ^ (x >> 30)).wrapping_mul(0xbf58476d1ce4e5b9);
    x = (x ^ (x >> 27)).wrapping_mul(0x94d049bb133111eb);
    x ^ (x >> 31)
}

/// Sample one prefix per human match in its original split, giving priority
/// to training prefixes with verified labels for rare face-down slots.
pub fn human(path: &Path, split: i32, n: usize, seed: u64) -> Result<Vec<Prefix>> {
    if n == 0 {
        return Ok(vec![]);
    }
    let receipt: serde_json::Value =
        serde_json::from_slice(&fs::read(path.join("packed.json")).map_err(io)?)
            .map_err(|e| e.to_string())?;
    if !(0..=1).contains(&split)
        || receipt["version"] != 2
        || receipt["split_sha256"]
            != "7951be75eb95926bdfdfbdb43a54f4fc0f9004d0e5b4be9fa06ee42c8a24f181"
        || receipt["vocab_sha256"]
            != "0060f6957abbd9016184f72be20c6f8cc0744f06b28f8d562240462e4709420e"
    {
        return Err("wrong human training split, vocabulary or pack".into());
    }
    let games = Matrix::<7>::open(path, "games", 4)?.all()?;
    let points = Matrix::<5>::open(path, "points", 2)?.all()?;
    let mut slots = Matrix::<3>::open(path, "slots", 2)?;
    let mut boards = Matrix::<5>::open(path, "objects", 2)?;
    let mut events = Matrix::<37>::open(path, "events", 2)?;
    let mut decks = Matrix::<2>::open(path, "decks", 2)?;
    let mut chosen = std::collections::HashMap::new();
    let (mut ev, mut frame, mut obj, mut slot, mut deck) = (0, 0, 0, 0, 0);
    for g in games {
        for _ in 0..g[5] {
            let row = points[frame];
            if g[2] == split {
                let score = mix(seed ^ frame as u64);
                // The priority bit acts only within a training match.
                let key = (split != 0 || row[3] == row[1], score);
                let item = chosen
                    .entry(g[1])
                    .or_insert(((true, u64::MAX), 0, 0, 0, 0, 0, 0));
                if key < item.0 {
                    *item = (key, frame, ev, obj, slot, deck, g[6] as usize);
                }
            }
            obj += row[2] as usize;
            slot += row[3] as usize;
            frame += 1;
        }
        deck += g[6] as usize;
        ev += g[4] as usize;
    }
    let mut rows = chosen.into_values().collect::<Vec<_>>();
    rows.sort_unstable_by_key(|x| mix(x.1 as u64 ^ seed.rotate_left(23)));
    let mut out = Vec::with_capacity(n);
    let mut missing = 0;
    for (_, index, e, o, s, d, k) in rows {
        let [at, h, l, f, _] = points[index];
        let board = boards.read(o, l as usize)?;
        // The archive keeps valid hand labels even if an opponent's
        // face-down object never acquired a verified physical identity.
        // Skip those incomplete inventories instead of guessing a label.
        let faces = board
            .iter()
            .filter(|x| x[0] == 2 && matches!(x[1], 1 | 3 | 5 | 8 | 11))
            .count();
        if faces > (f - h) as usize {
            missing += 1;
            continue;
        }
        let shown = board
            .iter()
            .filter(|x| x[0] >= 4 && matches!(x[1], 1 | 3 | 5 | 8 | 11))
            .map(|x| x[0] as u16)
            .collect();
        let mut x = Prefix {
            events: events.read(e, at as usize + 1)?.into_flattened(),
            board,
            shown,
            known_hand: vec![],
            known_library: vec![],
            faces: vec![],
            main: decks
                .read(d, k)?
                .into_iter()
                .flat_map(|[id, c]| std::iter::repeat_n(id as u16, c as usize))
                .collect(),
            hand: vec![],
            hidden: vec![],
        };
        for [id, zone, origin] in slots.read(s, f as usize)? {
            if zone == 1 {
                x.hand.push(id as u16)
            } else {
                x.faces.push((zone as usize, origin as usize, None, false));
                x.hidden.push(id as u16)
            }
        }
        x.main.sort_unstable();
        if x.hand.len() != h as usize || !x.valid() {
            return Err(format!("invalid decision-v2 row {index}"));
        }
        out.push(x);
        if out.len() == n {
            break;
        }
    }
    if out.len() != n {
        return Err("insufficient human prefixes".into());
    }
    if missing > 0 {
        eprintln!("belief human split {split} skipped {missing} unlabelled face-down positions");
    }
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn duplicate_copies_and_reveals_are_conserved() {
        let mut p = Prefix {
            events: vec![0; 37],
            board: vec![[2, 1, 0, 2, 2]],
            shown: vec![],
            known_hand: vec![10],
            known_library: vec![(0, 12)],
            faces: vec![(2, 0, None, true)],
            main: vec![10, 10, 11, 12],
            hand: vec![10, 10],
            hidden: vec![11],
        };
        p.events[5] = 2;
        p.events[7] = 1;
        assert!(p.valid());
        p.hidden[0] = 10;
        assert!(!p.valid(), "third copy is absent");
        p.hidden[0] = 11;
        p.known_hand[0] = 11;
        assert!(!p.valid(), "reveal must occur in hand");
        p.known_hand[0] = 10;
        p.known_library[0].0 = 1;
        assert!(!p.valid(), "known position outside library");
        p.known_library[0].0 = 0;
        p.faces[0].1 = 1;
        assert!(!p.valid(), "origin references future event");
    }

    #[test]
    fn partitions_are_disjoint_before_read() {
        let missing = PathBuf::from("not-a-valid-belief-shard");
        assert!(
            self_play(&[(missing.clone(), 8), (missing.clone(), 9)], 0)
                .unwrap()
                .samples
                .is_empty()
        );
        assert!(
            self_play(&[(missing.clone(), 0), (missing.clone(), 7)], 9)
                .unwrap()
                .samples
                .is_empty()
        );
        assert!(self_play(&[(missing, 10)], 0).is_err());
    }
}
