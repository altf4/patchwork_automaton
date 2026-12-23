//! A batch is a disjoint union of codec graphs. Only categorical logits
//! and direct attack groups have padding. References use one-based nodes.
use super::data::Data;
use std::collections::BTreeMap;
use tch::{Device, Kind, Tensor};

pub type Model = BTreeMap<String, Tensor>;

#[derive(Clone, Copy)]
#[repr(usize)]
enum Index {
    NodeCol,
    NodeRow,
    NodeBag,
    LocalCol,
    LocalRow,
    LocalBag,
    ContextCol,
    ContextRow,
    ContextBag,
    EdgeA,
    EdgeB,
    Relation,
    PoolNode,
    PoolId,
    PoolFactor,
    Card,
    Base,
    NodeContext,
    Role0,
    Role1,
    Role2,
    Slot0,
    Slot1,
    Slot2,
    RefMove,
    RefNode,
    MoveFactor,
    Primary,
    Selected,
    FactorDecision,
    Padded,
    AttackAll,
    DirectAttack,
    AttackPadded,
    Count,
}
#[derive(Clone, Copy)]
#[repr(usize)]
enum Real {
    NodeWeight,
    LocalWeight,
    ContextWeight,
    RefWeight,
    Inverse,
    IdentityMask,
    Prior,
    OldLog,
    Advantage,
    Outcome,
    AttackLogCount,
    Count,
}
use Index::*;
use Real::{
    Advantage, AttackLogCount, ContextWeight, IdentityMask, Inverse, LocalWeight, NodeWeight,
    OldLog, Outcome, Prior, RefWeight,
};

type II = [Vec<i32>; Index::Count as usize];
type FF = [Vec<f32>; Real::Count as usize];
pub struct Batch {
    index: Vec<Tensor>,
    real: Vec<Tensor>,
    nodes: i64,
    width: i64,
    attack_width: i64,
    factors: i64,
    moves: i64,
    decisions: i64,
    unique: [i64; 3],
    dev: Device,
}
impl std::ops::Index<Index> for Batch {
    type Output = Tensor;
    fn index(&self, k: Index) -> &Tensor {
        &self.index[k as usize]
    }
}
impl std::ops::Index<Real> for Batch {
    type Output = Tensor;
    fn index(&self, k: Real) -> &Tensor {
        &self.real[k as usize]
    }
}

fn floats(bits: &[i32]) -> impl Iterator<Item = f32> + '_ {
    bits.iter().map(|&x| f32::from_bits(x as u32))
}
fn pack<T: tch::kind::Element>(values: &[Vec<T>], dev: Device, kind: Kind) -> Vec<Tensor> {
    let lengths = values.iter().map(|v| v.len() as i64).collect::<Vec<_>>();
    let buf = values.concat();
    Tensor::from_slice(&buf)
        .to_device(dev)
        .to_kind(kind)
        .split_with_sizes(&lengths[..], 0)
}
fn zeros(n: i64, dim: i64, dev: Device) -> Tensor {
    Tensor::zeros([n, dim], (Kind::Float, dev))
}
fn affine(x: &Tensor, w: &Model, key: &str) -> Tensor {
    x.matmul(&w[&format!("{key}.0")]) + &w[&format!("{key}.1")]
}
fn rows(a: &Tensor, k: &Tensor) -> Tensor {
    a.index_select(0, k)
}
fn add_to(n: i64, k: &Tensor, a: &Tensor) -> Tensor {
    zeros(n, a.size()[1], a.device()).index_add(0, k, a)
}
fn col(x: &Tensor) -> Tensor {
    x.unsqueeze(-1)
}
fn cat(v: &[&Tensor]) -> Tensor {
    Tensor::cat(v, 1)
}

impl Batch {
    pub fn new(d: &Data, subset: &[usize], dev: Device) -> Self {
        let mut z: II = std::array::from_fn(|_| Vec::new());
        let mut r: FF = Default::default();
        let width = subset
            .iter()
            .flat_map(|&i| &d.graphs[d.decisions[i].factors.clone()])
            .map(|g| g.prior.len())
            .max()
            .unwrap() as i32;
        let mut node = 0;
        let mut action = 0;
        let mut factor = 0;
        let mut attack_sizes = Vec::new();
        let mut unique = [0i64; 3];
        let mut remap = d.bags.each_ref().map(|dict| vec![-1i32; dict.rows.len()]);
        for (i, &id) in subset.iter().enumerate() {
            let dec = &d.decisions[id];
            r[Outcome as usize].push(dec.outcome);
            r[Advantage as usize].push(dec.advantage);
            z[Primary as usize].push(factor);
            for g in &d.graphs[dec.factors.clone()] {
                let n = g.i(0).len() as i32;
                let m = g.prior.len() as i32;
                let start_id = z[Card as usize].len() as i32;
                // Evaluate each distinct sparse row once per batch. The
                // indexed expansion preserves every occurrence, so their
                // gradients accumulate on the shared embedding exactly.
                for (j, cols, indices, weights, bag) in [
                    (0, NodeCol, NodeRow, NodeWeight, NodeBag),
                    (1, LocalCol, LocalRow, LocalWeight, LocalBag),
                    (2, ContextCol, ContextRow, ContextWeight, ContextBag),
                ] {
                    for &row in g.i(3 * j) {
                        let key = row as usize;
                        let idx = &mut remap[j][key];
                        if *idx < 0 {
                            *idx = unique[j] as i32;
                            unique[j] += 1;
                            let raw = &d.bags[j].rows[key];
                            let (col, weight) = raw.split_at(raw.len() / 2);
                            z[cols as usize].extend_from_slice(col);
                            r[weights as usize].extend(floats(weight));
                            let out = &mut z[indices as usize];
                            out.resize(out.len() + col.len(), *idx);
                        }
                        z[bag as usize].push(*idx);
                    }
                }
                let count = g.i(18)[0];
                r[Inverse as usize].push(1. / count.max(1) as f32);
                z[PoolNode as usize].extend(node + 1..node + 1 + count);
                z[PoolId as usize].extend(start_id + 1..start_id + 1 + count);
                z[PoolFactor as usize].extend(std::iter::repeat_n(factor, count as usize));
                z[Card as usize].extend_from_slice(g.i(13));
                z[Base as usize].extend(g.i(14).iter().map(|k| node + k));
                r[IdentityMask as usize]
                    .extend((0..g.i(13).len()).map(|j| if j == 0 { 0. } else { 1. }));
                z[NodeContext as usize].push(g.i(18)[3] + start_id);
                for ([a, b, k], off, offset) in [
                    ([Role0, Role1, Role2], 9, node),
                    ([EdgeA, EdgeB, Relation], 10, node),
                    ([Slot0, Slot1, Slot2], 15, start_id),
                ] {
                    for &[v, w, t] in g.i(off).as_chunks::<3>().0 {
                        z[a as usize].push(v + offset);
                        z[b as usize].push(w + offset);
                        z[k as usize].push(t + if off == 10 { 0 } else { offset });
                    }
                }
                for &[a, b] in g.i(11).as_chunks::<2>().0 {
                    z[RefMove as usize].push(a + action);
                    z[RefNode as usize].push(b + node + 1);
                }
                r[RefWeight as usize].extend(floats(g.i(12)));
                z[MoveFactor as usize].extend(std::iter::repeat_n(factor, m as usize));
                z[FactorDecision as usize].push(i as i32);
                z[Selected as usize].push(action + g.chosen as i32);
                z[Padded as usize].extend(factor * width..factor * width + m);
                if let Some((log_count, attacks)) =
                    crate::actor::attack_group(g.i(18), m as usize).expect("validated attack group")
                {
                    z[AttackAll as usize].push(action + m - 1);
                    z[DirectAttack as usize].extend(attacks.iter().map(|&k| action + k));
                    r[AttackLogCount as usize].push(log_count);
                    attack_sizes.push(attacks.len() as i32);
                }
                for &p in &g.prior {
                    r[Prior as usize].push(p as f32);
                    r[OldLog as usize].push(p.max(f64::MIN_POSITIVE).ln() as f32);
                }
                node += n;
                action += m;
                factor += 1;
            }
        }
        // Pad only tagged groups to the widest direct attack menu. The
        // recorded count may include attackers on later pages.
        let attack_width = attack_sizes.iter().copied().max().unwrap_or(0);
        for (i, n) in attack_sizes.into_iter().enumerate() {
            let start = i as i32 * attack_width;
            z[AttackPadded as usize].extend(start..start + n);
        }
        Self {
            index: pack(&z, dev, Kind::Int64),
            real: pack(&r, dev, Kind::Float),
            nodes: node as i64,
            width: width as i64,
            attack_width: attack_width as i64,
            factors: factor as i64,
            moves: action as i64,
            decisions: subset.len() as i64,
            unique,
            dev,
        }
    }

    fn bag(&self, w: &Tensor, j: usize) -> Tensor {
        let (cols, dest, scale, map) = [
            (NodeCol, NodeRow, NodeWeight, NodeBag),
            (LocalCol, LocalRow, LocalWeight, LocalBag),
            (ContextCol, ContextRow, ContextWeight, ContextBag),
        ][j];
        let pooled = add_to(
            self.unique[j],
            &self[dest],
            &(rows(w, &self[cols]) * col(&self[scale])),
        );
        rows(&pooled, &self[map])
    }
    fn pooled(&self, x: &Tensor, offsets: Index) -> (Tensor, Tensor) {
        let sum = add_to(self.factors, &self[PoolFactor], &rows(x, &self[offsets]));
        (&sum * col(&self[Inverse]), sum * 0.125)
    }
    fn card(&self, w: &Tensor) -> Tensor {
        rows(w, &self[Card]) * col(&self[Card].ne(0).to_kind(Kind::Float))
    }
    pub fn logits(&self, w: &Model) -> Tensor {
        let nodes = self.bag(&w["actor.node_embedding.0"], 0);
        let initial = affine(&nodes, w, "actor.node_projection").relu();
        let a = rows(&initial, &self[EdgeA]);
        let b = rows(&initial, &self[EdgeB]);
        let k = rows(&w["actor.relation_embedding.0"], &self[Relation]);
        let msg = affine(&cat(&[&a, &b, &k]), w, "actor.message_projection").relu();
        let h = initial + add_to(self.nodes, &self[EdgeA], &msg);
        let context = self.bag(&w["actor.context_embedding.0"], 2);
        let (mean, sum) = self.pooled(&h, PoolNode);
        let state = affine(&cat(&[&context, &mean, &sum]), w, "actor.global_projection").relu();
        let id = self.card(&w["identity.identity.0"]);
        // The final 41 descriptor rows remain in the checkpoint but are inactive.
        let emb = (cat(&[&rows(&h, &self[Base]), &id])
            .matmul(&w["identity.node.0"].narrow(0, 0, 48))
            + &w["identity.node.1"])
            .relu()
            * col(&self[IdentityMask]);
        let (u, v) = self.pooled(&emb, PoolId);
        let refs = add_to(
            self.moves,
            &self[RefMove],
            &(rows(&h, &self[RefNode]) * col(&self[RefWeight])),
        );
        let local = self.bag(&w["actor.local_embedding.0"], 1);
        let g = rows(&state, &self[MoveFactor]);
        let [p, q, s] = [Role0, Role1, Role2].map(|role| rows(&h, &self[role]));
        let main = cat(&[
            &local,
            &g,
            &p,
            &q,
            &s,
            &(&g * &p),
            &(&g * &q),
            &(&g * &s),
            &refs,
        ]);
        let z = affine(&main, w, "actor.hidden").relu();
        let per_factor = cat(&[&state, &u, &v, &rows(&emb, &self[NodeContext])]);
        let [x, y, j] = [Slot0, Slot1, Slot2].map(|slot| rows(&emb, &self[slot]));
        let residual = cat(&[&rows(&per_factor, &self[MoveFactor]), &x, &y, &j, &local]);
        let m = affine(&residual, w, "identity.hidden").relu();
        let scores =
            (affine(&z, w, "actor.score") + affine(&m, w, "identity.output_layer")).view([-1]);
        if self.attack_width == 0 {
            return scores;
        }
        // Keep the anchor differentiable through the native attack logits.
        // Each group has a unique final move, which replaces the placeholder.
        let all = &self[AttackAll];
        let padded = Tensor::full(
            [all.size()[0] * self.attack_width],
            f64::NEG_INFINITY,
            (Kind::Float, self.dev),
        )
        .index_copy(
            0,
            &self[AttackPadded],
            &(rows(&scores, &self[DirectAttack]) * 2.),
        );
        let anchor = padded.view([-1, self.attack_width]).logsumexp([1], false) * 0.5;
        let count = col(&self[AttackLogCount]);
        let features = cat(&[
            &rows(&g, all),
            &rows(&refs, all),
            &count,
            &count.ones_like(),
        ]);
        let group_scores = anchor
            + crate::actor::ATTACK_ALL_OFFSET as f64
            + features.matmul(&w[crate::net::ATTACK_ALL_KEY]);
        scores.index_copy(0, all, &group_scores)
    }

    pub fn logp(&self, w: &Model) -> Tensor {
        self.logp_from(&self.logits(w))
    }
    pub fn logp_from(&self, actor_scores: &Tensor) -> Tensor {
        let logits = actor_scores * 2.; // Control temperature 0.5
        let padded = Tensor::full(
            [self.factors * self.width],
            f64::NEG_INFINITY,
            (Kind::Float, self.dev),
        )
        .index_copy(0, &self[Padded], &logits);
        rows(
            &padded
                .view([self.factors, self.width])
                .log_softmax(-1, Kind::Float)
                .view([-1]),
            &self[Padded],
        )
    }
    /// The declared policy is the scalar Rust actor. Use its exact logits
    /// for the forward pass and the equivalent batched graph's Jacobian
    /// for backpropagation. The zero term has unit derivative w.r.t. scores.
    /// No probabilities or actions from the tape enter this computation.
    pub fn deployed_logp(&self, scores: &Tensor, native: &[f32]) -> Tensor {
        assert_eq!(scores.numel(), native.len());
        let z = Tensor::from_slice(native).to_device(self.dev);
        self.logp_from(&(z + (scores - scores.detach())))
    }
    /// Independent state-only baseline with its own embeddings. The first
    /// factor precedes all conditional draws. No later factor, search status,
    /// selected action or opponent-private field enters this computation.
    pub fn value(&self, w: &Model) -> Tensor {
        let nodes = self.bag(&w["v.node"], 0);
        let context = self.bag(&w["v.context"], 2);
        let (a, b) = self.pooled(&affine(&nodes, w, "v.project").relu(), PoolNode);
        let (u, v) = self.pooled(&self.card(&w["v.card"]), PoolId);
        let state = rows(&cat(&[&context, &a, &b, &u, &v]), &self[Primary]);
        let hidden = affine(&state, w, "v.hidden").relu();
        affine(&hidden, w, "v.out").view([-1]).tanh()
    }

    fn joint(&self, conditional: &Tensor) -> Tensor {
        add_to(self.decisions, &self[FactorDecision], &col(conditional)).view([-1])
    }
    fn reduce(&self, per_move: &Tensor) -> Tensor {
        self.joint(&add_to(self.factors, &self[MoveFactor], &col(per_move)).view([-1]))
    }
    pub fn chosen(&self, logp: &Tensor) -> Tensor {
        self.joint(&rows(logp, &self[Selected]))
    }
    pub fn old_log(&self) -> &Tensor {
        &self[OldLog]
    }
    pub fn old_prob(&self) -> &Tensor {
        &self[Prior]
    }
    pub fn target(&self) -> &Tensor {
        &self[Outcome]
    }
    pub fn advantage(&self) -> &Tensor {
        &self[Advantage]
    }
    pub fn entropy(&self, logp: &Tensor) -> Tensor {
        self.reduce(&(-logp * logp.exp()))
    }
    pub fn kl(&self, logp: &Tensor) -> Tensor {
        self.reduce(&((&self[OldLog] - logp) * &self[Prior]))
    }
}
