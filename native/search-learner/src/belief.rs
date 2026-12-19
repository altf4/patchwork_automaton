//! GPU training of the complete calibrated joint reader. The Control
//! inference tables alone lack the trainable trait, list and card encoders.
//! Start from the archived reader and rebuild all dependent tables.
#[path = "belief_batch.rs"]
mod batch;
#[path = "../../belief-search/src/belief_data.rs"]
mod data;
use data::Prefix;
use serde::Deserialize;
use serde_json::{Value, json};
use std::{
    collections::{BTreeMap, HashMap},
    fs,
    path::{Path, PathBuf},
};
use tch::{Device, Kind, Tensor, no_grad};
type Result<T> = std::result::Result<T, String>;
const GPU: Device = Device::Cuda(0);
const F: Kind = Kind::Float;
const LR: f64 = 0.00003;
const N: usize = 65;
const LIMIT: usize = 128;
type Tables = BTreeMap<String, (usize, Vec<i64>)>;
fn msg(e: impl std::fmt::Display) -> String {
    e.to_string()
}
fn cat(xs: &[&Tensor]) -> Tensor {
    Tensor::cat(xs, -1)
}
fn floats(x: &[f32]) -> Tensor {
    Tensor::from_slice(x).to_device(GPU)
}
fn ints(x: &[i32]) -> Tensor {
    Tensor::from_slice(x).to_device(GPU).to_kind(Kind::Int64)
}
fn sum(x: &Tensor, dim: i64) -> Tensor {
    x.sum_dim_intlist(&[dim][..], false, F)
}
fn vector(x: &Tensor) -> Vec<f32> {
    let mut v = vec![0f32; x.numel()];
    x.to_device(Device::Cpu)
        .contiguous()
        .copy_data(&mut v, x.numel());
    v
}

#[derive(Deserialize)]
struct Bank {
    caps: Vec<usize>,
    decks: Vec<Vec<(u16, usize)>>,
    tags: Vec<i64>,
}
struct Model {
    w: Vec<Tensor>,
    first: Vec<Tensor>,
    second: Vec<Tensor>,
    step: u64,
    traits: Tensor,
    prior: Tensor,
    scale: Tensor,
    offsets: Vec<usize>,
    families: HashMap<Vec<u16>, i64>,
    bank: Bank,
}
fn read_f32(b: &[u8]) -> Tensor {
    floats(
        &b.as_chunks::<4>()
            .0
            .iter()
            .map(|&v| f32::from_le_bytes(v))
            .collect::<Vec<_>>(),
    )
}
fn bytes(value: &Tensor) -> Vec<u8> {
    vector(value).iter().flat_map(|x| x.to_le_bytes()).collect()
}
fn matrix_at(table: &Tables, blob: &[u8], k: &str) -> Result<Tensor> {
    let (at, dims) = table.get(k).ok_or_else(|| format!("missing tensor {k}"))?;
    let n = dims.iter().product::<i64>() as usize;
    Ok(read_f32(blob.get(at * 4..(at + n) * 4).ok_or("short weights.f32")?).view(dims.as_slice()))
}
fn archive(path: &Path) -> Result<Vec<Tensor>> {
    let mut params = Tensor::read_npz(path)
        .map_err(msg)?
        .into_iter()
        .collect::<HashMap<_, _>>();
    if params.len() != N {
        return Err("reader checkpoint count".into());
    }
    (0..N)
        .map(|i| {
            let w = params
                .remove(&format!("arr_{i}"))
                .ok_or("missing reader layer")?;
            if w.kind() != F {
                return Err("belief tensor dtype".into());
            }
            Ok(w.to_device(GPU))
        })
        .collect()
}

impl Model {
    fn load(dir: &Path, pack: &Path, round: u64) -> Result<(Self, Tables)> {
        let bank: Bank =
            serde_json::from_slice(&fs::read(dir.join("bank.json")).map_err(msg)?).map_err(msg)?;
        let tables: Tables =
            serde_json::from_slice(&fs::read(dir.join("tables.json")).map_err(msg)?)
                .map_err(msg)?;
        let blob = fs::read(dir.join("weights.f32")).map_err(msg)?;
        let param = |k: &str| matrix_at(&tables, &blob, k);
        let prior = param("prior")?;
        let traits = param("traits")?;
        let scale = param("scale")?;
        let mut offsets = vec![0];
        for cap in &bank.caps {
            offsets.push(offsets.last().unwrap() + cap)
        }
        if offsets.len() != 5089 || offsets[5088] != 10711 || bank.decks.len() != bank.tags.len() {
            return Err("wrong reader catalogue".into());
        }
        let families = bank
            .decks
            .iter()
            .zip(&bank.tags)
            .map(|(items, &tag)| {
                let mut main = items
                    .iter()
                    .flat_map(|&(k, n)| std::iter::repeat_n(k, n))
                    .collect::<Vec<_>>();
                main.sort_unstable();
                (main, tag)
            })
            .collect();
        let initial = pack
            .parent()
            .ok_or("human pack parent")?
            .join("decision-v2/fit/best.npz");
        let mut w = archive(&initial)?;
        let mut step = 0;
        let mut first = w.iter().map(Tensor::zeros_like).collect::<Vec<_>>();
        let mut second = w.iter().map(Tensor::zeros_like).collect::<Vec<_>>();
        if round > 1 {
            let raw = fs::read(dir.join("belief-state.ot")).map_err(msg)?;
            if raw.len() != 24 + 12 * w.iter().map(Tensor::numel).sum::<usize>()
                || &raw[..8] != b"READER01"
                || u64::from_le_bytes(raw[8..16].try_into().unwrap()) + 1 != round
            {
                return Err("reader resume mismatch".into());
            }
            step = u64::from_le_bytes(raw[16..24].try_into().unwrap());
            let mut start = 24;
            for x in w.iter_mut().chain(&mut first).chain(&mut second) {
                let n = x.numel() * 4;
                *x = read_f32(&raw[start..start + n]).reshape(x.size());
                start += n;
            }
        }
        for x in &mut w {
            *x = x.set_requires_grad(true)
        }
        let model = Self {
            w,
            first,
            second,
            step,
            traits,
            prior,
            scale,
            offsets,
            families,
            bank,
        };
        if round == 1 {
            // This also catches changed ordering of the source framework's weights.
            let mut max = 0f64;
            for (name, value) in no_grad(|| model.export_tables()) {
                let original = param(&name)?;
                if original.size() != value.size() {
                    return Err(format!("mismatched shape of reader table {name}"));
                }
                let err = (original - value).abs().max().double_value(&[]);
                if !err.is_finite() || err > 0.0001 {
                    return Err(format!("reader checkpoint mismatch {name} max error {err}"));
                }
                max = max.max(err);
            }
            eprintln!("reader derived table parity max delta {max}");
        }
        Ok((model, tables))
    }
    fn save(&self, dir: &Path, tables: &Tables, round: u64) -> Result<()> {
        let path = dir.join("weights.f32");
        let mut b = fs::read(&path).map_err(msg)?;
        let mut raw = b"READER01".to_vec();
        raw.extend(round.to_le_bytes());
        raw.extend(self.step.to_le_bytes());
        for x in self.w.iter().chain(&self.first).chain(&self.second) {
            let v = vector(x);
            if !v.iter().all(|s| s.is_finite()) {
                return Err("nonfinite belief state".into());
            }
            raw.extend(v.iter().flat_map(|v| v.to_le_bytes()));
        }
        for (name, x) in self.export_tables() {
            let (offset, shape) = tables.get(&name).ok_or("unknown reader tensor")?;
            if *shape != x.size() || *offset < 1711906 || x.isfinite().all().int64_value(&[]) != 1 {
                return Err(format!("reader tensor {name}"));
            }
            b.get_mut(4 * offset..4 * (offset + x.numel()))
                .ok_or("short actor asset")?
                .copy_from_slice(&bytes(&x));
        }
        fs::write(path, b).map_err(msg)?;
        fs::write(dir.join("belief-state.ot"), raw).map_err(msg)
    }
    fn affine(&self, x: &Tensor, i: usize) -> Tensor {
        x.matmul(&self.w[i]) + &self.w[i + 1]
    }
    fn norm(&self, x: &Tensor, i: usize) -> Tensor {
        x.layer_norm(
            [self.w[i].size()[0]],
            Some(&self.w[i]),
            Some(&self.w[i + 1]),
            0.001,
            false,
        )
    }
    fn normalized(&self, x: &Tensor, i: usize) -> Tensor {
        self.norm(&self.affine(x, i).silu(), i + 2)
    }
    fn cards(&self) -> Tensor {
        let c = cat(&[&self.w[0], &self.affine(&self.traits, 1).silu()]);
        Tensor::cat(&[Tensor::zeros([1, 64], (F, GPU)), c.narrow(0, 1, 5087)], 0)
    }
    fn list_keys(&self, summary: &Tensor) -> Tensor {
        let x = self.affine(&self.affine(&(summary / 10.), 28).silu(), 30);
        let scale = sum(&x.square(), -1).clamp_min(1e-6).rsqrt().unsqueeze(-1);
        x * scale
    }
    fn keys(&self, c: &Tensor) -> Tensor {
        self.norm(&self.affine(&self.affine(c, 32).silu(), 34), 36)
    }
    fn export_tables(&self) -> BTreeMap<String, Tensor> {
        // Keras v2 weight sequence at decision-v2/fit/best.npz. Some parameters
        // support only table construction, and have no standalone runtime slot.
        let mut m = BTreeMap::new();
        for (name, start, len) in [
            ("node", 3, 2),
            ("node_out", 5, 2),
            ("board", 7, 4),
            ("event", 12, 4),
            ("gru1", 16, 3),
            ("gru2", 19, 3),
            ("join", 22, 4),
            ("condition", 38, 2),
            ("slot", 40, 1),
            ("decode", 41, 2),
            ("clock", 45, 2),
            ("recent", 47, 2),
            ("side", 49, 2),
            ("mix", 51, 2),
            ("n1", 53, 2),
            ("expand", 55, 2),
            ("contract", 57, 2),
            ("n2", 59, 2),
            ("copy_head", 61, 2),
            ("family_head", 63, 2),
        ] {
            for j in 0..len {
                m.insert(format!("{name}.{j}"), self.w[start + j].shallow_clone());
            }
        }
        let c = self.cards();
        let mut ids = Vec::new();
        let mut owner = Vec::new();
        let mut counts = Vec::new();
        for (i, deck) in self.bank.decks.iter().enumerate() {
            for &(k, n) in deck {
                ids.push(k as i32);
                owner.push(i as i32);
                counts.push(n as f32);
            }
        }
        let list =
            self.affine(&c, 26).silu().index_select(0, &ints(&ids)) * floats(&counts).unsqueeze(-1);
        let summary = Tensor::zeros([self.bank.decks.len() as i64, 64], (F, GPU)).index_add(
            0,
            &ints(&owner),
            &list,
        );
        m.insert("list_keys".into(), self.list_keys(&summary));
        m.insert("card_keys".into(), self.keys(&c));
        m.insert("event_cards".into(), c.matmul(&self.w[11]));
        m.insert("card_bias".into(), self.affine(&c, 43));
        m.insert("cards".into(), c);
        m
    }
    fn gru(&self, x: &Tensor, i: usize, train: bool) -> Tensor {
        // Keras reset_after uses (update,reset,new); PyTorch expects (reset,update,new).
        let permute = |t: &Tensor| {
            Tensor::cat(
                &[
                    t.narrow(0, 192, 192),
                    t.narrow(0, 0, 192),
                    t.narrow(0, 384, 192),
                ],
                0,
            )
        };
        let weights = [
            permute(&self.w[i].transpose(0, 1)),
            permute(&self.w[i + 1].transpose(0, 1)),
            permute(&self.w[i + 2].get(0)),
            permute(&self.w[i + 2].get(1)),
        ];
        let init = Tensor::zeros([1, x.size()[0], 192], (F, GPU));
        x.gru(&init, &weights, true, 1, 0., train, false, true).0
    }
    fn update(&mut self, loss: &Tensor) -> Result<f64> {
        loss.backward();
        let grad: Vec<_> = self.w.iter().map(Tensor::grad).collect();
        if grad.iter().any(|g| !g.defined()) {
            return Err("disconnected belief loss".into());
        }
        let norm = Tensor::stack(
            &grad.iter().map(|g| g.square().sum(F)).collect::<Vec<_>>(),
            0,
        )
        .sum(F)
        .sqrt()
        .double_value(&[]);
        if !norm.is_finite() || norm == 0. {
            return Err("invalid belief gradient".into());
        }
        self.step += 1;
        let step = self.step as f64;
        let a = 1. - 0.9f64.powf(step);
        let b = 1. - 0.999f64.powf(step);
        no_grad(|| {
            for (i, g) in grad.into_iter().enumerate() {
                let grad = g / norm.max(1.);
                self.first[i] = &self.first[i] * 0.9 + &grad * 0.1;
                self.second[i] = &self.second[i] * 0.999 + grad.square() * 0.001;
                let delta = (&self.first[i] / a) / ((&self.second[i] / b).sqrt() + 1e-7);
                let _ = self.w[i].g_sub_(&(delta * LR));
                self.w[i].zero_grad();
            }
        });
        Ok(norm)
    }
}

fn report(rows: &[Prefix], m: &[[f32; 8]]) -> Value {
    let mut result = BTreeMap::new();
    for (k, name) in ["early", "middle", "late", "all"].into_iter().enumerate() {
        let mut s = [0f64; 8];
        let mut n = 0;
        for (row, entry) in rows.iter().zip(m) {
            if k == 3 || row.stratum() == k {
                for (a, v) in s.iter_mut().zip(entry) {
                    *a += *v as f64
                }
                n += 1;
            }
        }
        if n == 0 {
            continue;
        }
        let d = n as f64;
        result.insert(
            name,
            json!({"positions":n,"hands":s[6],"copy_ce":s[0]/d,"count_brier":s[1]/d,
            "family_ce":s[2]/s[7].max(1.),"missing_family":d-s[7],"slot_ce":s[3]/d,
            "hand_nll":(s[6]>0.).then(||s[4]/s[6]),"uniform_nll":(s[6]>0.).then(||s[5]/s[6])}),
        );
    }
    json!(result)
}

fn evaluate(model: &Model, rows: &[Prefix]) -> Result<Value> {
    if rows.is_empty() {
        return Ok(Value::Null);
    }
    no_grad(|| {
        let mut scores = Vec::new();
        for group in rows.chunks(LIMIT) {
            let (_, t) = model.objective(group, None);
            let chunk = vector(&t);
            if chunk.iter().any(|x| !x.is_finite()) {
                return Err("invalid belief metric".into());
            }
            scores.extend_from_slice(chunk.as_chunks::<8>().0);
        }
        Ok(report(rows, &scores))
    })
}

pub fn train(
    input_assets: &Path,
    human_pack: &Path,
    games: &[(PathBuf, u8)],
    output_assets: &Path,
    round: u64,
) -> Result<Value> {
    let start = std::time::Instant::now();
    let (mut model, tables) = Model::load(input_assets, human_pack, round)?;
    let seed = data::mix(42 ^ round);
    let mut fit = data::self_play(games, 0)?;
    let mut validation = data::self_play(games, 9)?;
    let n = fit.samples.len();
    if n == 0 {
        return Err("empty belief fitting fold".into());
    }
    let human = data::human(human_pack, 0, n, seed)?;
    let mut holdout = data::human(human_pack, 1, 512, 42)?;
    validation.samples.sort_by_key(|r| r.events.len());
    holdout.sort_by_key(|r| r.events.len());
    let old_human = evaluate(&model, &holdout)?;
    let old_self = evaluate(&model, &validation.samples)?;
    fit.samples.extend(human);
    // Shuffle length buckets before optimization to bound recurrent padding
    // while keeping late-game batches interspersed with early ones.
    fit.samples.sort_by_key(|r| r.events.len());
    let mut chunks = fit.samples.chunks(LIMIT).enumerate().collect::<Vec<_>>();
    chunks.sort_by_key(|(j, _)| data::mix(seed ^ *j as u64));
    let mut sum_loss = 0.;
    let mut max_norm = 0f64;
    for (j, batch) in chunks {
        let (loss, _) = model.objective(batch, Some(data::mix(seed ^ j as u64)));
        sum_loss += loss.double_value(&[]) * batch.len() as f64;
        max_norm = max_norm.max(model.update(&loss)?);
    }
    if !sum_loss.is_finite() {
        return Err("invalid reader loss".into());
    }
    let new_human = evaluate(&model, &holdout)?;
    let new_self = evaluate(&model, &validation.samples)?;
    no_grad(|| model.save(output_assets, &tables, round))?;
    Ok(
        json!({"human":{"before":old_human,"after":new_human},"self_play":{"before":old_self,"after":new_self},
        "training_per_source":n,"excluded":fit.excluded,"steps":model.step,"clip":1.0,"max_grad":max_norm,
        "loss":sum_loss/(2*n) as f64,"learning_rate":LR,"seconds":start.elapsed().as_secs_f64()}),
    )
}
