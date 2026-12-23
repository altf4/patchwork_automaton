//! Direct, stateless v6 actor inference. No value layer is loaded.
//! Keep original role offsets, directed messages and weighted reference pooling.

use crate::{
    Result,
    encoder::Record,
    net::{Dense, Weights, add, relu, scaled},
};

// Graph metadata after the four v6 fields: marker, total attackers,
// then the ordered indices of direct player attacks on this menu.
// Both the collector and the learner read the same feature, including on
// capped menus where the complete group is larger than the first page.
pub const ATTACK_ALL_TAG: i32 = -0x41544B31;
pub const ATTACK_ALL_OFFSET: f32 = -1.4722195; // -ln(19)/2 at temperature 0.5

pub fn attack_group(meta: &[i32], choices: usize) -> Result<Option<(f32, &[i32])>> {
    if meta.len() == 4 {
        return Ok(None);
    }
    let [_, _, _, _, ATTACK_ALL_TAG, count, indices @ ..] = meta else {
        return Err("invalid attack group metadata".into());
    };
    if indices.len() < 2
        || *count < indices.len() as i32
        || !indices.windows(2).all(|w| w[0] < w[1])
        || indices
            .iter()
            .any(|&i| i < 0 || i as usize >= choices.saturating_sub(1))
    {
        return Err("invalid attack group indices".into());
    }
    Ok(Some(((*count as f32).ln_1p(), indices)))
}

type Node = [f32; 32];

// Start with one unit of group weight per 19 units of direct-attack
// weight. Finish and attacks on other defenders don't contribute. The
// learned logit adjustment can move this prior in either direction.
fn group_score(
    native: &[f32],
    attacks: &[i32],
    size: f32,
    board: &Node,
    group: &Node,
    weights: &[f32; crate::net::ATTACK_ALL_LEN],
) -> f32 {
    let scores = attacks.iter().map(|&j| native[j as usize]);
    let high = scores.clone().fold(f32::NEG_INFINITY, f32::max);
    let mass: f32 = scores.map(|x| (2. * (x - high)).exp()).sum();
    let features = board.iter().chain(group).copied().chain([size, 1.]);
    let adjustment: f32 = features.zip(weights).map(|(x, w)| x * w).sum();
    high + 0.5 * mass.ln() + ATTACK_ALL_OFFSET + adjustment
}

type Id = [f32; 16];
pub struct Actor {
    node: Vec<Node>,
    local: Vec<Node>,
    context: Vec<Node>,
    relation: Vec<Node>,
    node_projection: Dense<32>,
    message: Dense<32>,
    global: Dense<32>,
    hidden: Dense<64>,
    score: Dense<1>,
    pub(crate) identity: Vec<Id>,
    id_node: Dense<16>,
    id_hidden: Dense<64>,
    id_score: Dense<1>,
    attack_all: [f32; crate::net::ATTACK_ALL_LEN],
}

// Reuse all short-lived graph buffers within a worker.
#[derive(Default)]
pub struct Scratch {
    nodes: Vec<Node>,
    inputs: Vec<Node>,
    projected: Vec<Node>,
    messages: Vec<Node>,
    identity: Vec<Id>,
    refs: Vec<Node>,
}

fn bag(record: &Record, table: &[Node], offset: usize, row: usize) -> Node {
    let splits = record.i(offset);
    let cols = record.i(offset + 1);
    let values = record.f(offset + 2);
    let mut dst = [0.; 32];
    for j in splits[row] as usize..splits[row + 1] as usize {
        add(&mut dst, &table[cols[j] as usize], values[j]);
    }
    dst
}

impl Actor {
    pub fn load(w: &mut Weights) -> Result<Self> {
        let mut id_node = Dense::load(w, "identity.node")?;
        // The native identity-only training arm multiplied all descriptor
        // channels by zero. Drop those rows, retaining the original bias.
        if id_node.kernel.len() != 89 {
            return Err("identity layer schema".into());
        }
        id_node.kernel.truncate(48);
        Ok(Self {
            node: w.rows("actor.node_embedding.0")?,
            local: w.rows("actor.local_embedding.0")?,
            context: w.rows("actor.context_embedding.0")?,
            relation: w.rows("actor.relation_embedding.0")?,
            node_projection: Dense::load(w, "actor.node_projection")?,
            message: Dense::load(w, "actor.message_projection")?,
            global: Dense::load(w, "actor.global_projection")?,
            hidden: Dense::load(w, "actor.hidden")?,
            score: Dense::load(w, "actor.score")?,
            identity: w.rows("identity.identity.0")?,
            id_node,
            id_hidden: Dense::load(w, "identity.hidden")?,
            id_score: Dense::load(w, "identity.output_layer")?,
            attack_all: w.attack_all()?,
        })
    }

    pub fn forward(&self, r: &Record, s: &mut Scratch) -> Vec<f32> {
        let n = r.i(0).len() - 1;
        s.nodes.clear();
        for i in 0..n {
            let row = bag(r, &self.node, 0, i);
            s.nodes.push(self.node_projection.apply(&[&row]).map(relu));
        }
        self.finish(r, s)
    }
    pub fn batch(&self, records: &[Record], s: &mut Scratch) -> Vec<Vec<f32>> {
        if records.len() == 1 {
            return vec![self.forward(&records[0], s)];
        }
        s.inputs.clear();
        for r in records {
            for i in 0..r.i(0).len() - 1 {
                s.inputs.push(bag(r, &self.node, 0, i));
            }
        }
        self.node_projection.batch(&s.inputs, &mut s.projected);
        let mut at = 0;
        records
            .iter()
            .map(|r| {
                let n = r.i(0).len() - 1;
                s.nodes.clear();
                s.nodes
                    .extend(s.projected[at..at + n].iter().map(|row| row.map(relu)));
                at += n;
                self.finish(r, s)
            })
            .collect()
    }

    fn finish(&self, r: &Record, s: &mut Scratch) -> Vec<f32> {
        let n = s.nodes.len();
        let choices = r.i(9).len() / 3;
        let board = r.i(18)[0] as usize;
        let context = r.i(18)[3] as usize;
        if !r.i(10).is_empty() {
            s.messages.clear();
            s.messages.resize(n, [0.; 32]);
            for e in r.i(10).as_chunks::<3>().0 {
                let [a, b, k] = [e[0] as usize, e[1] as usize, e[2] as usize];
                let m = self
                    .message
                    .apply(&[&s.nodes[a], &s.nodes[b], &self.relation[k]])
                    .map(relu);
                add(&mut s.messages[a], &m, 1.);
            }
            for (v, m) in s.nodes.iter_mut().zip(&s.messages) {
                add(v, m, 1.);
            }
        }
        let mut pooled = [0.; 32];
        for v in &s.nodes[1..1 + board] {
            add(&mut pooled, v, 1.);
        }
        let inv = 1. / board.max(1) as f32;
        let context_bag = bag(r, &self.context, 6, 0);
        let g = self
            .global
            .apply(&[&context_bag, &scaled(&pooled, inv), &scaled(&pooled, 0.125)])
            .map(relu);
        s.identity.clear();
        let mut h = [0.; 16];
        for (i, (&id, &base)) in r.i(13).iter().zip(r.i(14)).enumerate() {
            let k = if id == 0 {
                &[0.; 16]
            } else {
                &self.identity[id as usize]
            };
            let item = if i == 0 {
                [0.; 16]
            } else {
                self.id_node.apply(&[&s.nodes[base as usize], k]).map(relu)
            };
            if i <= board {
                add(&mut h, &item, 1.);
            }
            s.identity.push(item);
        }
        let mean = scaled(&h, inv);
        let sum = scaled(&h, 0.125);
        s.refs.clear();
        s.refs.resize(choices, [0.; 32]);
        for (e, &v) in r.i(11).as_chunks::<2>().0.iter().zip(r.f(12)) {
            add(&mut s.refs[e[0] as usize], &s.nodes[e[1] as usize + 1], v);
        }
        let mut logits = Vec::with_capacity(choices);
        // Encoded locally or validated when the trace was read. Never
        // send a group through the ordinary, single-source attack scorer.
        let group = attack_group(r.i(18), choices).expect("validated actor metadata");
        let primitives = choices - usize::from(group.is_some());
        for i in 0..primitives {
            let local = bag(r, &self.local, 3, i);
            let role = |k: usize| &s.nodes[r.i(9)[3 * i + k] as usize];
            let interaction = |a: &Node| -> Node { std::array::from_fn(|j| g[j] * a[j]) };
            let (a, b, c) = (role(0), role(1), role(2));
            let z = self
                .hidden
                .apply(&[
                    &local,
                    &g,
                    a,
                    b,
                    c,
                    &interaction(a),
                    &interaction(b),
                    &interaction(c),
                    &s.refs[i],
                ])
                .map(relu);
            let slot = |k: usize| &s.identity[r.i(15)[3 * i + k] as usize];
            let y = self
                .id_hidden
                .apply(&[
                    &g,
                    &mean,
                    &sum,
                    &s.identity[context],
                    slot(0),
                    slot(1),
                    slot(2),
                    &local,
                ])
                .map(relu);
            logits.push(self.score.apply(&[&z])[0] + self.id_score.apply(&[&y])[0]);
        }
        if let Some((size, attacks)) = group {
            logits.push(group_score(
                &logits,
                attacks,
                size,
                &g,
                &s.refs[primitives],
                &self.attack_all,
            ));
        }
        logits
    }
}

#[cfg(test)]
mod attack_tests {
    use super::*;
    #[test]
    fn prior_is_a_fraction_of_direct_attack_mass() {
        let weights = [0.; crate::net::ATTACK_ALL_LEN];
        for n in [2, 63, 143] {
            let mut scores = vec![56.21189; n];
            scores.push(58.25956); // Finish
            let ids = (0..n as i32).collect::<Vec<_>>();
            let score = group_score(
                &scores,
                &ids,
                144f32.ln(),
                &[100.; 32],
                &[50.; 32],
                &weights,
            );
            scores.push(score);
            let p = crate::rng::normalize(&scores, 0.5);
            let direct = p[..n].iter().sum::<f64>();
            assert!((p[n + 1] / (p[n + 1] + direct) - 0.05).abs() < 1e-6);
            assert!(p[n + 1] < 0.05);
        }
    }

    #[test]
    fn group_is_trainable_and_uses_board_attackers_and_count() {
        let mut weights = [0.; crate::net::ATTACK_ALL_LEN];
        let score = |w: &[f32; crate::net::ATTACK_ALL_LEN]| {
            group_score(&[2., 3.], &[0, 1], 1.5, &[1.; 32], &[2.; 32], w)
        };
        let prior = score(&weights);
        for (i, delta) in [(0, 1.), (32, 2.), (64, 1.5), (65, 1.)] {
            weights[i] = 1.;
            assert!((score(&weights) - prior - delta).abs() < 1e-6);
            weights[i] = 0.;
        }
    }
    #[test]
    fn metadata_excludes_duplicates_and_self_references() {
        assert_eq!(attack_group(&[2, 0, 0, 0], 3).unwrap(), None);
        for (count, i, j) in [(1, 0, 1), (2, 0, 0), (2, -1, 1), (2, 0, 2)] {
            assert!(attack_group(&[2, 0, 0, 0, ATTACK_ALL_TAG, count, i, j], 3).is_err());
        }
    }
}
