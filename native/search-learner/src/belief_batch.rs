//! Batch the same public read as native/belief-search/src/reader.rs. Deal
//! labels are introduced only after the public embedding has been computed.
use super::*;

const WIDTH: usize = 10711;
fn gather(x: &Tensor, idx: &[i32], n: i64, d: i64) -> Tensor {
    x.index_select(0, &ints(idx)).view([n, -1, d])
}
fn pool(table: &Tensor, all: &[i32], n: i64) -> Tensor {
    let x = gather(table, all, n, 64);
    let count = sum(&ints(all).view([n, -1]).ge(4).to_kind(F), 1);
    sum(&x, 1) * count.clamp_min(1.).rsqrt().unsqueeze(-1)
}

fn recent_data(sample: &Prefix, ids: &mut [i32], features: &mut [f32]) {
    let mut next = 32;
    for e in sample.events.as_chunks::<37>().0.iter().rev() {
        for j in (0..4).rev() {
            let id = e[27 + 2 * j];
            if id < 4 {
                continue;
            }
            next -= 1;
            ids[next] = id;
            let row = &mut features[next * 8..][..8];
            row[j + 1] = 1.;
            let turn = e[0].min(127);
            row[5] = (sample.state()[0] - turn) as f32 / 8.;
            row[6] = turn as f32 / 8.;
            row[7] = next as f32 / 31. - 1.;
            if next == 0 {
                return;
            }
        }
    }
}
fn pad(mut ids: Vec<u16>, k: usize) -> impl Iterator<Item = i32> {
    ids.sort_unstable_by(|a, b| b.cmp(a));
    ids.resize(k, 0);
    ids.into_iter().map(i32::from)
}

impl Model {
    fn encode(&self, rows: &[Prefix], c: &Tensor, t: usize, train: bool) -> (Tensor, Tensor) {
        let n = rows.len();
        let mut last = vec![];
        let mut ids = vec![0; n * t * 10];
        let mut events = vec![0f32; n * t * 27];
        let mut objs = vec![];
        let mut owner = vec![];
        let mut features = Vec::new();
        let mut recent = vec![0; n * 32];
        let mut timing = vec![0f32; n * 32 * 8];
        let mut extras = vec![0f32; n * 13];
        let mut shown = vec![];
        let mut ours = vec![];
        for (i, row) in rows.iter().enumerate() {
            let seq = row.events.as_chunks::<37>().0;
            for (j, e) in seq.iter().enumerate() {
                let k = i * t + j;
                for p in 0..27 {
                    events[k * 27 + p] = e[p] as f32
                }
                ids[k * 10..][..10].copy_from_slice(&e[27..]);
            }
            last.push((i * t + seq.len() - 1) as i32);
            let mut own = vec![];
            for &[id, kind, tap, power, tough] in &row.board {
                if matches!(kind, 2 | 4 | 6 | 7 | 12) && id >= 4 {
                    own.push(id as u16)
                }
                let mut x = [0f32; 14];
                if kind > 10 {
                    x[0] = 1.;
                    x[kind as usize - 10] = 1.
                } else {
                    x[kind as usize] = 1.
                }
                x[11] = tap as f32;
                x[12] = power as f32 / 5.;
                x[13] = tough as f32 / 5.;
                objs.push(id);
                owner.push(i as i32);
                features.extend(x);
            }
            recent_data(
                row,
                &mut recent[i * 32..][..32],
                &mut timing[i * 256..][..256],
            );
            let extra = &mut extras[13 * i..][..13];
            extra[0] = (row.size() as f32 - 60.) / 8.;
            extra[2] = 1.;
            extra[5] = 1.;
            extra[11] = (row.shown.len().min(40) as f32).ln_1p();
            shown.extend(pad(row.shown.clone(), 40));
            ours.extend(pad(own, 16));
        }
        let n = n as i64;
        // GRUs are causal. Gather each last true prefix before the padded suffix.
        let last = ints(&last);
        let numeric = floats(&events).view([-1, 27]) / &self.scale;
        let direct = numeric.index_select(0, &last);
        let ec = c
            .matmul(&self.w[11])
            .index_select(0, &ints(&ids))
            .view([-1, 160]);
        let e = self
            .normalized(&cat(&[&numeric, &ec]), 12)
            .view([n, t as i64, 128]);
        let hist = self
            .gru(&self.gru(&e, 16, train), 19, train)
            .reshape([-1, 192]);
        let object_input = cat(&[
            &c.index_select(0, &ints(&objs)),
            &floats(&features).view([-1, 14]),
        ]);
        let nodes = self.affine(&self.affine(&object_input, 3).silu(), 5);
        let board = Tensor::zeros([n, 64], (F, GPU)).index_add(0, &ints(&owner), &nodes) * 0.25;
        let board = self.normalized(&cat(&[&direct, &board]), 7);
        let joined = self
            .normalized(&cat(&[&board, &direct, &hist.index_select(0, &last)]), 22)
            .dropout(0.1, train);
        let table = cat(&[
            &(c.narrow(1, 0, 32) * 3.),
            &(c.narrow(1, 32, 32).tanh() * 0.35),
        ]);
        let timing = floats(&timing).view([n, 32, 8]);
        let clock = self.affine(&timing, 45).silu();
        let tokens = cat(&[&gather(&table, &recent, n, 64), &clock]);
        let visible = ints(&recent).ge(4).to_kind(F).view([n, 32, 1]);
        let tokens = self.affine(&tokens, 47).silu() * &visible;
        let avg = sum(&tokens, 1) * sum(&visible, 1).clamp_min(1.).rsqrt();
        let max = tokens.max_dim(1, false).0;
        let weighted = sum(&(&tokens * (timing.narrow(2, 7, 1) * 2.).exp()), 1);
        let side = self
            .affine(&cat(&[&direct, &floats(&extras).view([n, 13])]), 49)
            .silu();
        let out = cat(&[
            &(joined * 0.25),
            &side,
            &avg,
            &max,
            &weighted,
            &pool(&table, &shown, n),
            &pool(&table, &ours, n),
            &Tensor::zeros([n, 128], (F, GPU)),
        ]);
        let h = self.norm(&self.affine(&out, 51), 53);
        let y = self.affine(&self.affine(&h, 55).silu().dropout(0.14, train), 57);
        (self.norm(&(h + y), 59).dropout(0.14, train), hist)
    }
}

// Each sample has an oracle list for the conditional decoder only. Known
// cards are reserved up front. The decoder observes prior draws, never the
// current target. Different orderings of the same hand share the first loss.
impl Model {
    pub(super) fn objective(&self, rows: &[Prefix], shuffle: Option<u64>) -> (Tensor, Tensor) {
        let t = rows.iter().map(|r| r.events.len() / 37).max().unwrap();
        let c = self.cards();
        let (z, hist) = self.encode(rows, &c, t, shuffle.is_some());
        let copies = self.affine(&z, 61) + &self.prior;
        let family = self.affine(&z, 63);
        let n = rows.len();
        let d = rows.iter().map(|r| r.main.len()).max().unwrap();
        let m = 1 + rows
            .iter()
            .map(|r| r.hand.len() + r.hidden.len())
            .max()
            .unwrap(); // first prediction + slot predictions
        let mut ids = vec![0; n * d];
        let mut counts = vec![0f32; n * d];
        let mut availability = vec![-1e8f32; n * m * d];
        // Count the prefix on the host. CUDA floating cumsum is not
        // available with deterministic algorithms on some torch builds.
        let mut previous = vec![0f32; n * m * d];
        let mut slot_labels = vec![0f32; n * m * d];
        let mut weight = vec![0f32; n * m];
        let mut origin = vec![0; n * m];
        let mut zone = vec![0f32; n * m * 4];
        let mut amount = vec![0f32; n * m];
        let mut special = vec![0f32; n * m];
        let mut gt = vec![0f32; n * WIDTH];
        let mut mask = vec![1f32; n * WIDTH];
        let mut cls = vec![0; n];
        let mut family_mask = vec![0f32; n];
        let mut available = vec![0f32; n];
        let mut held = vec![0f32; n * d];
        for (i, x) in rows.iter().enumerate() {
            let base = i * d;
            if let Some(&label) = self.families.get(&x.main).filter(|&&k| k >= 0) {
                cls[i] = label as i32;
                family_mask[i] = 1.;
            }
            let mut main = x.main.clone();
            main.dedup();
            let col = |card| main.binary_search(&card).unwrap();
            for (j, &id) in main.iter().enumerate() {
                ids[base + j] = id as i32;
            }
            for &id in &x.main {
                let j = base + col(id);
                let k = self.offsets[id as usize] + counts[j] as usize;
                if k < self.offsets[id as usize + 1] {
                    gt[i * WIDTH + k] = 1.
                }
                counts[j] += 1.;
            }
            let mut pool = counts[base..base + d].to_vec();
            for &id in &x.shown {
                let j = col(id);
                let k = self.offsets[id as usize] + (counts[base + j] - pool[j]) as usize;
                if k < self.offsets[id as usize + 1] {
                    mask[i * WIDTH + k] = 0.
                }
                pool[j] -= 1.;
            }
            available[i] = (x.main.len() - x.shown.len()).max(1) as f32;
            let mut hand = x.hand.clone();
            for &id in &x.known_hand {
                hand.swap_remove(hand.iter().position(|&k| k == id).unwrap());
            }
            let mut known = vec![0f32; d];
            for &id in x
                .known_hand
                .iter()
                .chain(x.faces.iter().filter_map(|q| q.2.as_ref()))
            {
                pool[col(id)] -= 1.;
                known[col(id)] += 1.;
            }
            for &(_, id) in &x.known_library {
                pool[col(id)] -= 1.;
            }
            for &id in &hand {
                held[base + col(id)] += 1.
            }
            if let Some(seed) = shuffle {
                for k in (1..hand.len()).rev() {
                    hand.swap(
                        k,
                        (data::mix(seed ^ ((i as u64) << 32) ^ k as u64) as usize) % (k + 1),
                    );
                }
            }
            let mut slots = x
                .faces
                .iter()
                .zip(&x.hidden)
                .filter_map(|(&(kind, at, key, disguise), &id)| {
                    key.is_none().then_some((kind, at, id, disguise))
                })
                .collect::<Vec<_>>();
            slots.sort_by_key(|q| !q.3);
            slots.extend(hand.iter().map(|&id| (1, 0, id, false)));
            let nknown = known.iter().sum::<f32>();
            for j in 0..=slots.len() {
                let k = i * m + j;
                previous[k * d..(k + 1) * d].copy_from_slice(&known);
                for (q, &v) in pool.iter().enumerate() {
                    if v > 0. {
                        availability[k * d + q] = v.ln();
                    }
                }
                amount[k] = (nknown + j.saturating_sub(1) as f32) / 7.;
                if j == 0 {
                    zone[k * 4 + 1] = 1.;
                    continue;
                }
                let (kind, at, id, _) = slots[j - 1];
                special[k] = if kind > 1 { 1. } else { 0. };
                origin[k] = (i * t + at) as i32;
                zone[k * 4 + kind] = 1.;
                weight[k] = if kind > 1 { 4. } else { 1. } / slots.len() as f32;
                pool[col(id)] -= 1.;
                known[col(id)] += 1.;
                slot_labels[k * d + col(id)] = 1.;
            }
        }
        let (n, m, d) = (n as i64, m as i64, d as i64);
        let gt = floats(&gt).view([n, WIDTH as i64]);
        let mask = floats(&mask).view([n, WIDTH as i64]) / floats(&available).unsqueeze(-1);
        let brier = sum(&((copies.sigmoid() - &gt).square() * &mask), 1);
        let ce = sum(&((copies.softplus() - copies * &gt) * mask), 1);
        let family_ce = -family
            .log_softmax(-1, F)
            .gather(1, &ints(&cls).unsqueeze(-1), false)
            .view([n])
            * floats(&family_mask);
        let keys = gather(&self.keys(&c), &ids, n, 64);
        let bias = gather(&self.affine(&c, 43), &ids, n, 1).transpose(1, 2);
        let list = self.list_keys(&sum(
            &(gather(&self.affine(&c, 26).silu(), &ids, n, 64) * floats(&counts).view([n, d, 1])),
            1,
        ));
        let ctx = self.affine(&cat(&[&z, &list]), 38).unsqueeze(1);
        let truth = floats(&slot_labels).view([n, m, d]);
        let seen = floats(&previous).view([n, m, d]);
        let prior = seen.bmm(&gather(&c, &ids, n, 64)) / 3.;
        let past = hist.index_select(0, &ints(&origin)).view([n, m, 192])
            * floats(&special).view([n, m, 1]);
        let inputs = cat(&[
            &floats(&zone).view([n, m, 4]),
            &prior,
            &floats(&amount).view([n, m, 1]),
            &past,
        ]);
        let q = self.affine(&(ctx + inputs.matmul(&self.w[40])).silu(), 41);
        let log_pool = floats(&availability).view([n, m, d]);
        let logits = (&log_pool + q.bmm(&keys.transpose(1, 2)) / 8. + bias).log_softmax(-1, F);
        let slots = sum(
            &(sum(&(-&logits * truth), 2) * floats(&weight).view([n, m])),
            1,
        );
        let held = floats(&held).view([n, d]);
        let non_empty = sum(&held, 1).gt(0.).to_kind(F);
        let labels = &held / sum(&held, 1).clamp_min(1.).unsqueeze(-1);
        let nll = -sum(&(logits.select(1, 0) * &labels), 1);
        let uniform = -sum(&(log_pool.select(1, 0).log_softmax(-1, F) * labels), 1);
        let loss = (&ce + &brier * 0.65 + &family_ce * 0.28 + &slots).mean(F)
            + nll.sum(F) / non_empty.sum(F).clamp_min(1.) * 0.65;
        (
            loss,
            Tensor::stack(
                &[
                    ce,
                    brier,
                    family_ce,
                    slots,
                    nll,
                    uniform,
                    non_empty,
                    floats(&family_mask),
                ],
                1,
            ),
        )
    }
}
