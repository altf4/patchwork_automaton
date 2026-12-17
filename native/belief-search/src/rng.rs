//! Reproduce NumPy's default_rng(integer) for the frozen player's game draws.
//! All hypothetical chance and search draws use separately derived streams.
use crate::Result;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Rng {
    state: u128,
    increment: u128,
}

fn seed_sequence(seed: u128) -> [u32; 8] {
    let hash = |x: u32, k: &mut u32| {
        let mut a = x ^ *k;
        *k = k.wrapping_mul(0x931e8875);
        a = a.wrapping_mul(*k);
        a ^ (a >> 16)
    };
    let mut k = 0x43b0d7e5;
    let mut pool: [u32; 4] = std::array::from_fn(|i| hash((seed >> (i * 32)) as u32, &mut k));
    for i in 0..4 {
        for j in 0..4 {
            if i != j {
                let n = 0xca01f9dd_u32
                    .wrapping_mul(pool[j])
                    .wrapping_sub(0x4973f715_u32.wrapping_mul(hash(pool[i], &mut k)));
                pool[j] = n ^ (n >> 16);
            }
        }
    }
    k = 0x8b51f9dd;
    std::array::from_fn(|i| {
        let n = pool[i % 4] ^ k;
        k = k.wrapping_mul(0x58f38ded);
        let x = n.wrapping_mul(k);
        x ^ (x >> 16)
    })
}

impl Rng {
    pub fn seeded(seed: u128) -> Self {
        let words = seed_sequence(seed);
        let long = |i: usize| u128::from(words[i]) | (u128::from(words[i + 1]) << 32);
        let pair = |i| long(i) << 64 | long(i + 2);
        let mut rng = Self {
            state: 0,
            increment: (pair(4) << 1) | 1,
        };
        rng.next();
        rng.state = rng.state.wrapping_add(pair(0));
        rng.next();
        rng
    }
    pub fn next(&mut self) -> u64 {
        self.state = self
            .state
            .wrapping_mul(0x2360ed051fc65da44385df649fccf645)
            .wrapping_add(self.increment);
        ((self.state >> 64) as u64 ^ self.state as u64).rotate_right((self.state >> 122) as u32)
    }
    pub fn unit(&mut self) -> f64 {
        (self.next() >> 11) as f64 * (1. / 9007199254740992.)
    }
    pub fn index(&mut self, n: usize) -> usize {
        assert!(n > 0);
        let mut x = u128::from(self.next()) * n as u128;
        if (x as u64) < n as u64 {
            let cutoff = (n as u64).wrapping_neg() % n as u64;
            while (x as u64) < cutoff {
                x = u128::from(self.next()) * n as u128;
            }
        }
        (x >> 64) as usize
    }
    pub fn shuffle<T>(&mut self, v: &mut [T]) {
        for i in (1..v.len()).rev() {
            let j = self.index(i + 1);
            v.swap(i, j);
        }
    }
    pub fn choose(&mut self, p: &[f64]) -> usize {
        let mut x = self.unit();
        for (i, v) in p.iter().enumerate() {
            x -= v;
            if x < 0. {
                return i;
            }
        }
        p.len() - 1
    }
}
pub fn stream(root: u64, label: u64) -> u64 {
    let mut x = root.wrapping_add(0x9e3779b97f4a7c15_u64.wrapping_mul(label.wrapping_add(1)));
    x = (x ^ (x >> 30)).wrapping_mul(0xbf58476d1ce4e5b9);
    x = (x ^ (x >> 27)).wrapping_mul(0x94d049bb133111eb);
    x ^ (x >> 31)
}
pub fn normalize(logits: &[f32], temperature: f64) -> Vec<f64> {
    let high = logits.iter().copied().reduce(f32::max).unwrap();
    let mut p: Vec<_> = logits
        .iter()
        .map(|&z| ((f64::from(z) - f64::from(high)) / temperature).exp())
        .collect();
    let denom = p.iter().sum::<f64>();
    for v in &mut p {
        *v /= denom;
    }
    p
}

pub fn verify() -> Result<()> {
    let mut r = Rng::seeded(42);
    for v in [0.7739560485559633, 0.4388784397520523, 0.8585979199113825] {
        if r.unit() != v {
            return Err("actor stream".into());
        }
    }
    Ok(())
}
