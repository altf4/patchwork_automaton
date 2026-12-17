//! Direct, stateless v6 actor inference. No value layer is loaded.
//! Keep original role offsets, directed messages and weighted reference pooling.

use crate::{
    Result,
    encoder::Record,
    net::{Dense, Weights, add, relu, scaled},
};

type Node = [f32; 32];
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
        for i in 0..choices {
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
        logits
    }
}
