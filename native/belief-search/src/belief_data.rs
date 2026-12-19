//! Portable belief training examples. The collector, CPU validation and GPU
//! learner share this schema. A prefix contains no future observations.
use serde::{Deserialize, Serialize};
use std::{collections::BTreeMap, fs, path::PathBuf};
type Result<T> = std::result::Result<T, String>;
fn io(e: std::io::Error) -> String {
    e.to_string()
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
