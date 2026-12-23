//! Transport for committed proposal decisions. The wire format is deliberately
//! independent of the runtime's Action and borrowed codec pointers.
use flate2::read::MultiGzDecoder;
use std::{fs, io::Read, ops::Range, path::PathBuf};
type Result<T> = std::result::Result<T, String>;

/// Intern repeated sparse rows once for the round. Keys compare all bits,
/// including weights and feature order. Separate dictionaries prevent
/// sharing indices between node, local move and context feature spaces.
#[derive(Default)]
pub struct Dictionary {
    pub rows: Vec<std::sync::Arc<[i32]>>,
    index: std::collections::HashMap<std::sync::Arc<[i32]>, i32>,
}
impl Dictionary {
    fn insert(&mut self, values: &[i32]) -> i32 {
        if let Some(&key) = self.index.get(values) {
            return key;
        }
        let key = self.rows.len() as i32;
        let row = std::sync::Arc::<[i32]>::from(values);
        self.index.insert(row.clone(), key);
        self.rows.push(row);
        key
    }
    fn bytes(&self) -> usize {
        self.rows.capacity() * size_of::<std::sync::Arc<[i32]>>()
            + self
                .rows
                .iter()
                .map(|r| std::mem::size_of_val(&**r) + 16)
                .sum::<usize>()
    }
}

struct Cursor<'a>(&'a [u8]);
impl<'a> Cursor<'a> {
    fn take(&mut self, n: usize) -> Result<&'a [u8]> {
        let (head, tail) = self
            .0
            .split_at_checked(n)
            .ok_or("truncated proposal trace")?;
        self.0 = tail;
        Ok(head)
    }
    fn u32(&mut self) -> Result<u32> {
        Ok(u32::from_le_bytes(self.take(4)?.try_into().unwrap()))
    }
    fn u64(&mut self) -> Result<u64> {
        Ok(u64::from_le_bytes(self.take(8)?.try_into().unwrap()))
    }
}

pub struct Graph {
    pub chosen: usize,
    pub prior: Vec<f64>,
    offsets: [u32; 20],
    buf: Box<[i32]>,
}
impl Graph {
    fn compact(&mut self, dictionaries: &mut [Dictionary; 3], scratch: &mut Vec<i32>) {
        let mut offsets = [0u32; 20];
        let mut buf = Vec::with_capacity(
            self.i(0).len() + self.i(3).len() + 1 + self.buf.len() - self.offsets[9] as usize,
        );
        for (j, dict) in dictionaries.iter_mut().enumerate() {
            let k = 3 * j;
            for split in self.i(k).windows(2) {
                let range = split[0] as usize..split[1] as usize;
                scratch.clear();
                scratch.extend_from_slice(&self.i(k + 1)[range.clone()]);
                scratch.extend_from_slice(&self.i(k + 2)[range]);
                buf.push(dict.insert(scratch));
            }
            offsets[k + 1..k + 4].fill(buf.len() as u32);
        }
        for (i, off) in offsets.iter_mut().enumerate().skip(10) {
            *off = self.offsets[i] - self.offsets[9] + buf.len() as u32;
        }
        buf.extend_from_slice(&self.buf[self.offsets[9] as usize..]);
        self.offsets = offsets;
        self.buf = buf.into_boxed_slice();
    }
    pub fn i(&self, key: usize) -> &[i32] {
        &self.buf[self.offsets[key] as usize..self.offsets[key + 1] as usize]
    }
    fn parse(src: &mut Cursor<'_>) -> Result<Self> {
        let chosen = src.u32()? as usize;
        let m = src.u32()? as usize;
        if !(2..=65536).contains(&m) || chosen >= m {
            return Err("invalid proposal menu".into());
        }
        let mut prior = Vec::with_capacity(m);
        for _ in 0..m {
            let p = f64::from_bits(src.u64()?);
            if !(0.0..=1.0).contains(&p) {
                return Err("non-probability in trace".into());
            }
            prior.push(p);
        }
        if prior[chosen] <= 0. || (prior.iter().sum::<f64>() - 1.).abs() > 1e-8 {
            return Err("invalid proposal distribution".into());
        }
        let mut offsets = [0u32; 20];
        // Count the 19 subarrays first. One exact allocation per graph
        // avoids retaining many differently sized free blocks over a round.
        let mut arrays = [&[][..]; 19];
        let mut words = 0usize;
        for (offset, data) in offsets[1..].iter_mut().zip(&mut arrays) {
            let n = src.u32()? as usize;
            *data = src.take(n * 4)?;
            words += n;
            *offset = u32::try_from(words).map_err(|_| "oversized graph")?;
        }
        let mut buf = Vec::with_capacity(words);
        for data in arrays {
            buf.extend(
                data.as_chunks::<4>()
                    .0
                    .iter()
                    .copied()
                    .map(i32::from_le_bytes),
            );
        }
        let g = Self {
            chosen,
            prior,
            offsets,
            buf: buf.into_boxed_slice(),
        };
        g.check()?;
        Ok(g)
    }
    fn check(&self) -> Result<()> {
        let m = self.prior.len();
        let n = self.i(0).len().checked_sub(1).ok_or("empty graph")?;
        for (key, count, cap) in [(0, n, 748), (3, m, 41805), (6, 1, 632)] {
            let splits = self.i(key);
            let cols = self.i(key + 1);
            if splits.len() != count + 1
                || splits[0] != 0
                || !splits.is_sorted()
                || splits[count] as usize != cols.len()
                || cols.len() != self.i(key + 2).len()
                || cols.iter().any(|&i| i < 0 || i >= cap)
            {
                return Err(format!("invalid sparse graph bag {key}"));
            }
        }
        let ids = self.i(13).len();
        if n == 0
            || ids == 0
            || self.i(18).len() < 4
            || self.i(18)[0] as usize >= n
            || self.i(18)[0] as usize >= ids
            || self.i(18)[3] as usize >= ids
            || self.i(9).len() != 3 * m
            || self.i(15).len() != 3 * m
            || self.i(14).len() != ids
            || self.i(9).iter().chain(self.i(14)).any(|&i| i as usize >= n)
            || self.i(13).iter().any(|&i| i as usize >= 18264)
            || self.i(15).iter().any(|&i| i as usize >= ids)
            || !self.i(10).len().is_multiple_of(3)
            || self
                .i(10)
                .as_chunks::<3>()
                .0
                .iter()
                .any(|&[a, b, k]| a as usize >= n || b as usize >= n || k as usize >= 4)
            || self.i(11).len() != 2 * self.i(12).len()
            || self
                .i(11)
                .as_chunks::<2>()
                .0
                .iter()
                .any(|&[a, b]| a as usize >= m || b as usize >= n - 1)
            || [2, 5, 8, 12].iter().any(|&k| {
                self.i(k)
                    .iter()
                    .any(|&w| !f32::from_bits(w as u32).is_finite())
            })
        {
            return Err("invalid v6 proposal features".into());
        }
        crate::actor::attack_group(self.i(18), m)?;
        Ok(())
    }
}

pub struct Decision {
    pub factors: Range<usize>,
    pub seat: usize,
    pub outcome: f32,
    pub flags: u32,
    pub old_value: f32,
    pub advantage: f32,
}

#[derive(Default)]
pub struct Data {
    pub bags: [Dictionary; 3],
    pub graphs: Vec<Graph>,
    pub decisions: Vec<Decision>,
    pub games: Vec<Range<usize>>,
}
impl Data {
    pub fn allocated_bytes(&self) -> usize {
        self.bags.iter().map(Dictionary::bytes).sum::<usize>()
            + self.games.capacity() * size_of::<Range<usize>>()
            + self.graphs.capacity() * size_of::<Graph>()
            + self.decisions.capacity() * size_of::<Decision>()
            + self
                .graphs
                .iter()
                .map(|g| g.prior.capacity() * size_of::<f64>() + std::mem::size_of_val(&*g.buf))
                .sum::<usize>()
    }
    pub fn load(paths: &[PathBuf]) -> Result<Self> {
        let mut data = Self::default();
        let mut unique = std::collections::HashSet::new();
        let mut decoded = Vec::new();
        for path in paths {
            let compressed = path.with_extension("ppo.gz");
            let path = if !path.exists() && path.extension().is_some_and(|ext| ext == "ppo") {
                &compressed
            } else {
                path
            };
            if !unique.insert(path.clone()) {
                return Err(format!("duplicate game {}", path.display()));
            }
            let bytes = fs::read(path).map_err(|e| format!("{}: {e}", path.display()))?;
            let input = if bytes.starts_with(&[0x1f, 0x8b]) {
                decoded.clear();
                MultiGzDecoder::new(bytes.as_slice())
                    .read_to_end(&mut decoded)
                    .map_err(|e| format!("{}: {e}", path.display()))?;
                &decoded
            } else {
                &bytes
            };
            data.append(input)
                .map_err(|e| format!("{}: {e}", path.display()))?;
        }
        if data.decisions.is_empty() {
            return Err("no trainable decisions".into());
        }
        for bag in &mut data.bags {
            bag.index = Default::default();
        }
        Ok(data)
    }
    pub(super) fn append(&mut self, bytes: &[u8]) -> Result<()> {
        let mut src = Cursor(bytes);
        if src.take(8)? != b"BSPPO001" {
            return Err("unsupported trace".into());
        }
        let reward = src.u32()? as i32;
        if !(-1..=1).contains(&reward) {
            return Err("invalid game result".into());
        }
        let begin = self.decisions.len();
        let count = src.u32()?;
        let mut last = None;
        let mut scratch = Vec::new();
        for _ in 0..count {
            let seat = src.u32()? as usize;
            let flags = src.u32()?;
            let rev = src.u64()?;
            if seat > 1 || last.is_some_and(|old| rev <= old) {
                return Err("invalid decision order".into());
            }
            last = Some(rev);
            let size = src.u32()? as usize;
            src.take(size)?; // Sealed audit metadata stays out of training.
            let factors = src.u32()?;
            if factors == 0 {
                return Err("missing proposal".into());
            }
            let start = self.graphs.len();
            for _ in 0..factors {
                let mut graph = Graph::parse(&mut src)?;
                graph.compact(&mut self.bags, &mut scratch);
                self.graphs.push(graph);
            }
            self.decisions.push(Decision {
                factors: start..self.graphs.len(),
                seat,
                flags,
                outcome: if seat == 0 { reward } else { -reward } as f32,
                old_value: 0.,
                advantage: 0.,
            });
        }
        if !src.0.is_empty() {
            return Err("trailing trace bytes".into());
        }
        self.games.push(begin..self.decisions.len());
        Ok(())
    }
    /// No discount between a player's consecutive decisions. The terminal
    /// reward replaces the missing bootstrap on that player's final decision.
    pub fn gae(&mut self, first: bool) -> Result<(f64, f64)> {
        let mut sum = 0.;
        let mut squares = 0.;
        for game in &self.games {
            let mut next = [None, None];
            let mut carry = [0f32; 2];
            for d in self.decisions[game.clone()].iter_mut().rev() {
                let k = d.seat;
                let a = if first {
                    d.outcome
                } else {
                    next[k].unwrap_or(d.outcome) - d.old_value + 0.95 * carry[k]
                };
                next[k] = Some(d.old_value);
                carry[k] = a;
                d.advantage = a;
                sum += a as f64;
                squares += (a as f64).powi(2);
            }
        }
        let n = self.decisions.len() as f64;
        let mean = sum / n;
        let sd = (squares / n - mean * mean).max(0.).sqrt();
        if !mean.is_finite() || !sd.is_finite() {
            return Err("nonfinite advantages".into());
        }
        for d in &mut self.decisions {
            d.advantage = ((d.advantage as f64 - mean) / sd.max(1e-8)) as f32;
        }
        Ok((mean, sd))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn seat_relative_gae() {
        let mut data = Data::default();
        for (seat, outcome, old_value) in [(0, 1., 0.1), (1, -1., -0.2), (0, 1., 0.3), (0, 0., 0.1)]
        {
            data.decisions.push(Decision {
                seat,
                outcome,
                old_value,
                flags: 1,
                factors: 0..1,
                advantage: 0.,
            });
        }
        data.games.push(0..3);
        data.games.push(3..4);
        let (mu, sd) = data.gae(false).unwrap();
        for (d, expect) in data
            .decisions
            .iter()
            .zip([0.2 + 0.95 * 0.7, -0.8, 0.7, -0.1])
        {
            assert!((d.advantage as f64 * sd + mu - expect).abs() < 1e-6);
        }
        let (mu, sd) = data.gae(true).unwrap();
        for d in &data.decisions {
            assert!((d.advantage as f64 * sd + mu - d.outcome as f64).abs() < 1e-6);
        }
    }
    #[test]
    fn rejects_bad_or_incomplete_rows() {
        for bad in [
            b"BSPPO001\x01\0\0\0\x01\0\0\0".as_slice(),
            b"BSPPO001\x02\0\0\0\0\0\0\0",
            b"BSPPO000",
        ] {
            assert!(Data::default().append(bad).is_err());
        }
    }
}
