//! The joint public reader. A recurrent prefix is advanced exactly once,
//! lazily on demand. No deck guesses or private identities enter its GRUs.
use crate::{
    Result,
    net::{Dense, Gru, Norm, Normalized, Weights, add, scaled, sigmoid, silu},
};
use std::collections::VecDeque;

pub const VOCAB: usize = 5088;
pub const THRESHOLDS: usize = 10711;
pub const FAMILIES: usize = 762;
pub type Event = [i32; 37];
pub type Object = [i32; 5];
pub type State = [f32; 192];
pub type Z = [f32; 352];
pub type Id = u16;
pub struct Reader {
    pub cards: Vec<[f32; 64]>,
    table: Vec<[f32; 64]>,
    events: Vec<[f32; 16]>,
    scale: [f32; 27],
    node: Dense<64>,
    node_out: Dense<64>,
    board: Normalized<128>,
    join: Normalized<192>,
    event: Normalized<128>,
    first: Gru,
    second: Gru,
    clock: Dense<48>,
    recent: Dense<80>,
    side: Dense<64>,
    mix: Dense<352>,
    n1: Norm<352>,
    expand: Dense<512>,
    contract: Dense<352>,
    n2: Norm<352>,
    copy_head: Dense<THRESHOLDS>,
    family_head: Dense<FAMILIES>,
    pub lists: Vec<[f32; 96]>,
    condition: Dense<128>,
    slot: Dense<128>,
    decode: Dense<64>,
    keys: Vec<[f32; 64]>,
    bias: Vec<f32>,
}

#[derive(Clone)]
pub struct Memory {
    low: State,
    pub history: Vec<State>,
    recent: VecDeque<(usize, usize, i32)>,
}
impl Default for Memory {
    fn default() -> Self {
        Self {
            low: [0.; 192],
            history: Vec::new(),
            recent: VecDeque::with_capacity(32),
        }
    }
}

impl Reader {
    pub fn load(w: &mut Weights) -> Result<Self> {
        let cards = w.rows::<64>("cards")?;
        if cards.len() != VOCAB {
            return Err("unexpected reader vocabulary".into());
        }
        let table = cards
            .iter()
            .map(|c| {
                std::array::from_fn(|j| {
                    if j < 32 {
                        3. * c[j]
                    } else {
                        0.35 * c[j].tanh()
                    }
                })
            })
            .collect();
        let mut copy_head = Dense::<THRESHOLDS>::load(w, "copy_head")?;
        add(&mut copy_head.bias, &w.array("prior")?, 1.);
        Ok(Self {
            cards,
            table,
            events: w.rows("event_cards")?,
            scale: w.array("scale")?,
            node: Dense::load(w, "node")?,
            node_out: Dense::load(w, "node_out")?,
            board: Normalized::load(w, "board")?,
            join: Normalized::load(w, "join")?,
            event: Normalized::load(w, "event")?,
            first: Gru::load(w, "gru1")?,
            second: Gru::load(w, "gru2")?,
            clock: Dense::load(w, "clock")?,
            recent: Dense::load(w, "recent")?,
            side: Dense::load(w, "side")?,
            mix: Dense::load(w, "mix")?,
            n1: Norm::load(w, "n1", 0)?,
            expand: Dense::load(w, "expand")?,
            contract: Dense::load(w, "contract")?,
            n2: Norm::load(w, "n2", 0)?,
            copy_head,
            family_head: Dense::load(w, "family_head")?,
            lists: w.rows("list_keys")?,
            condition: Dense::load(w, "condition")?,
            slot: Dense {
                kernel: w.rows("slot.0")?,
                bias: [0.; 128],
            },
            decode: Dense::load(w, "decode")?,
            keys: w.rows("card_keys")?,
            bias: w.vector("card_bias")?,
        })
    }
    pub fn advance(&self, m: &mut Memory, events: &[Event]) -> Result<()> {
        if events.is_empty() || events.len() > 1024 || events.len() < m.history.len() {
            return Err("unsupported_prefix".into());
        }
        let mut high = m.history.last().copied().unwrap_or([0.; 192]);
        for e in &events[m.history.len()..] {
            let mut input = [0.; 187];
            for j in 0..27 {
                input[j] = e[j] as f32 / self.scale[j];
            }
            for (j, chunk) in input[27..].as_chunks_mut::<16>().0.iter_mut().enumerate() {
                let id = e[27 + j] as usize;
                chunk.copy_from_slice(self.events.get(id).ok_or("event_vocab")?);
                if j < 8 && j % 2 == 0 && id >= 4 {
                    if m.recent.len() == 32 {
                        m.recent.pop_front();
                    }
                    m.recent.push_back((id, 1 + j / 2, e[0].min(127)));
                }
            }
            let x = self.event.apply(&[&input]);
            self.first.step(&x, &mut m.low);
            self.second.step(&m.low, &mut high);
            m.history.push(high);
        }
        Ok(())
    }
    fn pool(&self, mut ids: Vec<Id>, limit: usize) -> [f32; 64] {
        ids.sort_unstable_by(|a, b| b.cmp(a));
        let mut row = [0.; 64];
        for id in ids.iter().take(limit) {
            add(&mut row, &self.table[*id as usize], 1.);
        }
        scaled(&row, (ids.len().min(limit).max(1) as f32).sqrt().recip())
    }
    pub fn read(
        &self,
        m: &mut Memory,
        events: &[Event],
        objects: &[Object],
        size: usize,
        exposed: &[Id],
    ) -> Result<Z> {
        self.advance(m, events)?;
        let state = events.last().unwrap();
        let direct: [f32; 27] = std::array::from_fn(|j| state[j] as f32 / self.scale[j]);
        let mut node = [0.; 64];
        let mut ours = Vec::new();
        for &[id, kind, tapped, power, toughness] in objects {
            if !(1..=12).contains(&kind) || !(1..VOCAB as i32).contains(&id) {
                return Err("invalid_board".into());
            }
            if matches!(kind, 2 | 4 | 6 | 7 | 12) && id >= 4 {
                ours.push(id as Id);
            }
            let mut features = [0.; 14];
            if kind > 10 {
                features[0] = 1.;
                features[kind as usize - 10] = 1.;
            } else {
                features[kind as usize] = 1.;
            }
            features[11] = tapped as f32;
            features[12] = power as f32 / 5.;
            features[13] = toughness as f32 / 5.;
            let n = self
                .node
                .apply(&[&self.cards[id as usize], &features])
                .map(silu);
            add(&mut node, &self.node_out.apply(&[&n]), 0.25);
        }
        let pooled = self.board.apply(&[&direct, &node]);
        let joined = self
            .join
            .apply(&[&pooled, &direct, m.history.last().unwrap()]);
        let mut sum = [0.; 80];
        let mut max_values = if m.recent.len() == 32 {
            [f32::NEG_INFINITY; 80]
        } else {
            [0.; 80]
        };
        let mut weighted = [0.; 80];
        for (i, &(card, event, when)) in m.recent.iter().enumerate() {
            let mut timing = [0.; 8];
            timing[event] = 1.;
            timing[5] = (state[0] - when) as f32 / 8.;
            timing[6] = when as f32 / 8.;
            let rank = (32 - m.recent.len() + i) as f32 / 31. - 1.;
            timing[7] = rank;
            let t = self.clock.apply(&[&timing]).map(silu);
            let token = self.recent.apply(&[&self.table[card], &t]).map(silu);
            add(&mut sum, &token, 1.);
            add(&mut weighted, &token, (2. * rank).exp());
            for (h, x) in max_values.iter_mut().zip(token) {
                *h = h.max(x);
            }
        }
        let changes = scaled(&sum, (m.recent.len().max(1) as f32).sqrt().recip());
        // Game 1, queue unknown, no earlier games. Keep all six queue and
        // four game channels rather than substituting training popularity.
        let mut extra = [0.; 13];
        extra[0] = (size as f32 - 60.) / 8.;
        extra[2] = 1.;
        extra[5] = 1.;
        extra[11] = (exposed.len().min(40) as f32).ln_1p();
        let side = self.side.apply(&[&direct, &extra]).map(silu);
        let h = self.mix.apply(&[
            &scaled(&joined, 0.25),
            &side,
            &changes,
            &max_values,
            &weighted,
            &self.pool(exposed.to_vec(), 40),
            &self.pool(ours, 16),
            &[0.; 128],
        ]);
        let mut z = self.n1.apply(h);
        let x = self.expand.apply(&[&z]).map(silu);
        add(&mut z, &self.contract.apply(&[&x]), 1.);
        let z = self.n2.apply(z);
        if !z.iter().all(|v| v.is_finite()) {
            return Err("nonfinite_belief".into());
        }
        Ok(z)
    }
    pub fn families(&self, z: &Z) -> Vec<f64> {
        crate::rng::normalize(&self.family_head.apply(&[z]), 1.)
    }
    pub fn copies(&self, z: &Z) -> Vec<f32> {
        self.copy_head
            .apply(&[z])
            .into_iter()
            .map(sigmoid)
            .collect()
    }
    pub fn context(&self, z: &Z, deck: usize) -> [f32; 128] {
        self.condition.apply(&[z, &self.lists[deck]])
    }
    pub fn query(
        &self,
        context: &[f32; 128],
        kind: usize,
        prefix: &[f32; 64],
        count: usize,
        origin: Option<&State>,
    ) -> [f32; 64] {
        let mut zone = [0.; 4];
        zone[kind] = 1.;
        let mut combined = self.slot.apply(&[
            &zone,
            &scaled(prefix, 1. / 3.),
            &[count as f32 / 7.],
            origin.unwrap_or(&[0.; 192]),
        ]);
        add(&mut combined, context, 1.);
        self.decode.apply(&[&combined.map(silu)])
    }
    pub fn score(&self, q: &[f32; 64], id: Id) -> f32 {
        let k = id as usize;
        q.iter().zip(&self.keys[k]).map(|(a, b)| a * b).sum::<f32>() * 0.125 + self.bias[k]
    }
}
