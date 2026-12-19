//! Compare candidate and incumbent reader predictions on held-out self-play games.
use crate::reader::{Id, VOCAB};
use serde_json::{Value, json};
use std::collections::BTreeMap;

/// Multiset overlap and a proper score for each copy threshold. Brier
/// includes absent cards and is normalized by the true number of cards.
/// Subtract finite Monte Carlo variance from the squared-probability term.
#[derive(Default)]
pub(crate) struct Score {
    observed: BTreeMap<(Id, usize), usize>,
    n: usize,
    shared: usize,
    size: usize,
}
impl Score {
    pub(crate) fn new(truth: &[Id]) -> Self {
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
    pub(crate) fn add(&mut self, cards: &[(Id, u16)], truth: &[Id]) {
        self.n += 1;
        for &(id, count) in cards {
            let actual = truth.iter().filter(|&&k| k == id).count();
            self.shared += actual.min(count as usize);
            for k in 1..=count as usize {
                *self.observed.entry((id, k)).or_default() += 1;
            }
        }
    }
    pub(crate) fn finish(self, truth: &[Id]) -> [f64; 2] {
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

type Holding = [[f64; 4]; 3];
pub(crate) fn report(rows: &[Holding]) -> Value {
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
