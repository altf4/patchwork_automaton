//! Read-only inference tables. The fast path uses contiguous output rows.
//! Fixed output sizes let LLVM vectorize the small affine layers on the host CPU.
use crate::Result;
use serde::de::DeserializeOwned;
use std::{collections::BTreeMap, fs, path::Path};

pub fn json<T: DeserializeOwned>(p: impl AsRef<Path>) -> Result<T> {
    let p = p.as_ref();
    let data = fs::read(p).map_err(|e| format!("{}: {e}", p.display()))?;
    serde_json::from_slice(&data).map_err(|e| format!("{}: {e}", p.display()))
}

pub struct Weights(BTreeMap<String, (Vec<usize>, Vec<f32>)>);

// The training process supplies a flat in-memory snapshot for the same
// forward pass the live player performs from a checkpoint on disk.
impl FromIterator<(String, (Vec<usize>, Vec<f32>))> for Weights {
    fn from_iter<I: IntoIterator<Item = (String, (Vec<usize>, Vec<f32>))>>(iter: I) -> Self {
        Self(iter.into_iter().collect())
    }
}

impl Weights {
    pub fn read(path: &Path) -> Result<Self> {
        let index: BTreeMap<String, (usize, Vec<usize>)> = json(path.join("tables.json"))?;
        let bytes = fs::read(path.join("weights.f32")).map_err(|e| e.to_string())?;
        let mut data = BTreeMap::new();
        let mut total = 0;
        for (key, (at, dims)) in index {
            let len = dims
                .iter()
                .try_fold(1_usize, |n, d| n.checked_mul(*d))
                .ok_or("bad size")?;
            if len == 0 || at > bytes.len() / 4 || len > bytes.len() / 4 - at {
                return Err(format!("truncated weights: {key}"));
            }
            let values: Vec<_> = bytes[4 * at..4 * (at + len)]
                .as_chunks::<4>()
                .0
                .iter()
                .copied()
                .map(f32::from_le_bytes)
                .collect();
            if !values.iter().all(|v| v.is_finite()) {
                return Err(format!("nonfinite values: {key}"));
            }
            total += 4 * len;
            data.insert(key, (dims, values));
        }
        if total != bytes.len() {
            return Err("tensor length mismatch".into());
        }
        Ok(Self(data))
    }

    pub fn take(&mut self, key: &str) -> Result<(Vec<usize>, Vec<f32>)> {
        self.0.remove(key).ok_or_else(|| format!("no tensor {key}"))
    }
    pub fn rows<const N: usize>(&mut self, key: &str) -> Result<Vec<[f32; N]>> {
        let (s, w) = self.take(key)?;
        if s.len() != 2 || s[1] != N {
            return Err(format!("bad matrix {key}: {s:?}"));
        }
        Ok(w.as_chunks::<N>().0.to_vec())
    }
    pub fn array<const N: usize>(&mut self, key: &str) -> Result<[f32; N]> {
        self.take(key)?
            .1
            .try_into()
            .map_err(|_| format!("bad vector {key}"))
    }
    pub fn vector(&mut self, key: &str) -> Result<Vec<f32>> {
        Ok(self.take(key)?.1)
    }
    pub fn check_empty(&self) -> Result<()> {
        if self.0.is_empty() {
            Ok(())
        } else {
            Err(format!("unconsumed weights {:?}", self.0.keys()))
        }
    }
}

#[inline]
pub fn add<const N: usize>(dst: &mut [f32; N], src: &[f32; N], v: f32) {
    for i in 0..N {
        dst[i] += src[i] * v;
    }
}
#[inline]
pub fn scaled<const N: usize>(src: &[f32; N], v: f32) -> [f32; N] {
    std::array::from_fn(|i| src[i] * v)
}
#[inline]
pub fn sigmoid(x: f32) -> f32 {
    1.0 / (1.0 + (-x).exp())
}
#[inline]
pub fn silu(x: f32) -> f32 {
    x * sigmoid(x)
}
#[inline]
pub fn relu(x: f32) -> f32 {
    x.max(0.0)
}

pub struct Dense<const N: usize> {
    pub kernel: Vec<[f32; N]>,
    pub bias: [f32; N],
}
impl<const N: usize> Dense<N> {
    pub fn load(w: &mut Weights, key: &str) -> Result<Self> {
        Ok(Self {
            kernel: w.rows(&format!("{key}.0"))?,
            bias: w.array(&format!("{key}.1"))?,
        })
    }
    /// Project a tile of independent inputs together. Each weight row
    /// stays hot across four examples. Preserve each dot product's original
    /// accumulation order so batch shape cannot change policy draws.
    pub fn batch<const D: usize>(&self, input: &[[f32; D]], out: &mut Vec<[f32; N]>) {
        assert_eq!(D, self.kernel.len());
        out.clear();
        out.reserve(input.len());
        let (tiles, tail) = input.as_chunks::<4>();
        for tile in tiles {
            let mut y = [self.bias; 4];
            for (i, w) in self.kernel.iter().enumerate() {
                for j in 0..4 {
                    add(&mut y[j], w, tile[j][i]);
                }
            }
            out.extend(y);
        }
        for x in tail {
            out.push(self.apply(&[x]));
        }
    }
    #[inline]
    pub fn apply(&self, parts: &[&[f32]]) -> [f32; N] {
        let mut y = self.bias;
        let mut rows = self.kernel.as_slice();
        for part in parts {
            let (head, tail) = rows.split_at(part.len());
            for (row, &v) in head.iter().zip(*part) {
                if v != 0. {
                    add(&mut y, row, v);
                }
            }
            rows = tail;
        }
        assert!(rows.is_empty(), "wrong input width");
        y
    }
}
pub struct Norm<const N: usize> {
    gain: [f32; N],
    bias: [f32; N],
}
impl<const N: usize> Norm<N> {
    pub fn load(w: &mut Weights, key: &str, idx: usize) -> Result<Self> {
        Ok(Self {
            gain: w.array(&format!("{key}.{idx}"))?,
            bias: w.array(&format!("{key}.{}", idx + 1))?,
        })
    }
    pub fn apply(&self, x: [f32; N]) -> [f32; N] {
        let avg = x.iter().sum::<f32>() / N as f32;
        let variance = x.iter().map(|v| (v - avg) * (v - avg)).sum::<f32>() / N as f32;
        let factor = (variance + 0.001).sqrt().recip();
        std::array::from_fn(|i| self.bias[i] + (x[i] - avg) * factor * self.gain[i])
    }
}
pub struct Normalized<const N: usize>(Dense<N>, Norm<N>);
impl<const N: usize> Normalized<N> {
    pub fn load(w: &mut Weights, key: &str) -> Result<Self> {
        Ok(Self(Dense::load(w, key)?, Norm::load(w, key, 2)?))
    }
    pub fn apply(&self, x: &[&[f32]]) -> [f32; N] {
        self.1.apply(self.0.apply(x).map(silu))
    }
}

/// Keras GRU(reset_after=true), gates in z,r,h order. Keep a state per
/// public prefix so an extra priority window only encodes its new events.
pub struct Gru {
    x: Dense<576>,
    h: Dense<576>,
}
impl Gru {
    pub fn load(w: &mut Weights, key: &str) -> Result<Self> {
        let mut b = w.rows::<576>(&format!("{key}.2"))?.into_iter();
        let x = Dense {
            kernel: w.rows(&format!("{key}.0"))?,
            bias: b.next().ok_or("GRU bias")?,
        };
        let h = Dense {
            kernel: w.rows(&format!("{key}.1"))?,
            bias: b.next().ok_or("GRU bias")?,
        };
        Ok(Self { x, h })
    }
    pub fn step(&self, x: &[f32], h: &mut [f32; 192]) {
        let a = self.x.apply(&[x]);
        let b = self.h.apply(&[h]);
        for k in 0..192 {
            let keep = sigmoid(a[k] + b[k]);
            let reset = sigmoid(a[k + 192] + b[k + 192]);
            let memory = (a[k + 384] + reset * b[k + 384]).tanh();
            h[k] = keep * h[k] + (1. - keep) * memory;
        }
    }
}
