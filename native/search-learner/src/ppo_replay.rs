//! Audit the collector's frozen policy by evaluating its real CPU graph,
//! including the precise bias/add order and f64 temperature normalization.
use super::{Data, Result};
use crate::{
    actor::{Actor, Scratch},
    encoder::Record,
};
use std::thread;

pub(super) fn replay(
    actor: &Actor,
    data: &Data,
    order: &[usize],
    verify: bool,
) -> Result<Vec<f32>> {
    let mut out = Vec::with_capacity(3 * order.len());
    let mut s = Scratch::default();
    let mut rec = Record::default();
    for &idx in order {
        for k in data.decisions[idx].factors.clone() {
            let graph = &data.graphs[k];
            rec.fill(data, graph);
            let scores = actor.forward(&rec, &mut s);
            if scores.len() != graph.prior.len() || scores.iter().any(|v| !v.is_finite()) {
                return Err(format!("invalid replay at decision {idx} factor {k}"));
            }
            if verify {
                compare(&scores, &graph.prior)
                    .map_err(|e| format!("decision {idx} factor {k}: {e}"))?;
            }
            out.extend(scores);
        }
    }
    Ok(out)
}

fn compare(scores: &[f32], prob: &[f64]) -> Result<()> {
    let p = crate::rng::normalize(scores, 0.5);
    if p.len() != prob.len() {
        return Err("menu mismatch".into());
    }
    for (j, (x, y)) in p.iter().zip(prob).enumerate() {
        if x.to_bits() != y.to_bits() {
            return Err(format!(
                "recorded proposal differs from native replay at option {j}, abs error {}",
                (x - y).abs()
            ));
        }
    }
    Ok(())
}

pub(super) fn batch(actor: &Actor, data: &Data, order: &[usize], verify: bool) -> Result<Vec<f32>> {
    if order.len() <= 64 {
        return replay(actor, data, order, verify);
    }
    thread::scope(|s| {
        let parts = order
            .chunks(order.len().div_ceil(8))
            .map(|part| s.spawn(move || replay(actor, data, part, verify)))
            .collect::<Vec<_>>();
        let mut all = Vec::new();
        for h in parts {
            all.extend(h.join().map_err(|_| "actor replay worker failed")??);
        }
        Ok(all)
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn checks_every_option_even_if_the_chosen_probability_matches() {
        let scores = [0.5, -0.5, 0.25];
        let mut p = crate::rng::normalize(&scores, 0.5);
        compare(&scores, &p).unwrap();
        p[1] += 1e-10;
        p[2] -= 1e-10;
        assert!(compare(&scores, &p).is_err());
        assert!(compare(&scores, &p[..2]).is_err());
    }
}
