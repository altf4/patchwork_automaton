//! A small seat-relative estimator trained on completed games. The actor
//! checkpoint's critic was never trained. It is deliberately not consulted.
use crate::{
    Result, io,
    leaf::{HAND, Pair, WIDTH},
    net::{add, json as read, sigmoid},
    rng::Rng,
};
use rustmage::Player;
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};
use std::{
    collections::BTreeMap,
    fs::{self, File},
    io::{BufReader, Read},
    path::Path,
    time::Instant,
};

const H: usize = 32;
const SEED: u128 = 42;
const VERSION: u32 = 1;
type Row = [f32; H];

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum Kind {
    Board,
    Visible,
    Sampled,
}
impl Kind {
    fn dims(self) -> usize {
        if self == Self::Board { 7 } else { WIDTH }
    }
    pub fn name(self) -> &'static str {
        match self {
            Self::Board => "board",
            Self::Visible => "visible",
            Self::Sampled => "sampled",
        }
    }
}

#[derive(Clone, Serialize, Deserialize)]
struct Parameters {
    weights: Vec<Row>,
    bias: Row,
    out: Row,
    intercept: f32,
}
impl Parameters {
    fn empty(n: usize) -> Self {
        Self {
            weights: vec![[0.; H]; n],
            bias: [0.; H],
            out: [0.; H],
            intercept: 0.,
        }
    }
    fn clear(&mut self) {
        self.weights.fill([0.; H]);
        self.bias.fill(0.);
        self.out.fill(0.);
        self.intercept = 0.;
    }
}

#[derive(Clone, Serialize, Deserialize)]
pub struct ValueNet {
    pub kind: Kind,
    version: u32,
    scale: Vec<f32>,
    params: Parameters,
    temperature: f32,
}
impl ValueNet {
    pub fn load(path: &Path) -> Result<Self> {
        let model: Self = read(path)?;
        if model.version != VERSION
            || model.scale.len() != WIDTH
            || model.params.weights.len() != 2 * model.kind.dims()
            || !model.temperature.is_finite()
            || model.temperature <= 0.
        {
            return Err("wrong evaluator schema".into());
        }
        Ok(model)
    }
    fn hidden(&self, x: &Pair, root: usize, scaled: bool) -> Row {
        let mut h = self.params.bias;
        let n = self.kind.dims();
        for k in 0..2 {
            let keep = if self.kind == Kind::Visible && k == 1 {
                HAND
            } else {
                n
            };
            for (j, (&v, w)) in x[root ^ k][..keep]
                .iter()
                .zip(&self.params.weights[k * n..])
                .enumerate()
            {
                if v != 0. {
                    add(
                        &mut h,
                        w,
                        if scaled {
                            v
                        } else {
                            (v * self.scale[j]).clamp(-8., 8.)
                        },
                    );
                }
            }
        }
        if self.kind == Kind::Board {
            return h;
        }
        h.map(|z| z.max(0.))
    }
    fn forward(&self, x: &Pair, root: usize, scaled: bool) -> (f32, Row) {
        let h = self.hidden(x, root, scaled);
        let y = self.params.intercept
            + h.into_iter()
                .zip(self.params.out)
                .map(|(a, b)| a * b)
                .sum::<f32>();
        (y, h)
    }
    fn logit(&self, x: &Pair, root: usize, scaled: bool) -> f32 {
        let y = self.forward(x, root, scaled).0;
        // Do not swap a private view to see the hidden cards in the visible model.
        if self.kind == Kind::Visible {
            y
        } else {
            (y - self.forward(x, 1 - root, scaled).0) * 0.5
        }
    }
    /// Branch-major leaf batch. Project both perspectives together for
    /// symmetric models. A visible estimate never projects the other hand.
    pub fn batch(&self, pairs: &[Pair], hero: Player) -> Result<Vec<f64>> {
        let n = self.kind.dims();
        let sides = if self.kind == Kind::Visible { 1 } else { 2 };
        let mut hidden = vec![self.params.bias; sides * pairs.len()];
        for seat in 0..2 {
            let keep = if self.kind == Kind::Visible && seat == 1 {
                HAND
            } else {
                n
            };
            for j in 0..keep {
                let row = &self.params.weights[seat * n + j];
                for (i, x) in pairs.iter().enumerate() {
                    for k in 0..sides {
                        let v = x[hero.index() ^ seat ^ k][j];
                        if v != 0. {
                            add(
                                &mut hidden[i * sides + k],
                                row,
                                (v * self.scale[j]).clamp(-8., 8.),
                            );
                        }
                    }
                }
            }
        }
        let project = |h: &Row| {
            self.params.intercept
                + h.iter()
                    .zip(self.params.out)
                    .map(|(&x, w)| {
                        (if self.kind == Kind::Board {
                            x
                        } else {
                            x.max(0.)
                        }) * w
                    })
                    .sum::<f32>()
        };
        hidden
            .chunks_exact(sides)
            .map(|h| {
                let z = if sides == 1 {
                    project(&h[0])
                } else {
                    (project(&h[0]) - project(&h[1])) * 0.5
                };
                let p = sigmoid(z / self.temperature);
                if !p.is_finite() {
                    return Err("nonfinite_value".into());
                }
                Ok(f64::from(p))
            })
            .collect()
    }
    pub fn score(&self, x: &Pair, hero: Player) -> Result<f64> {
        let p = sigmoid(self.logit(x, hero.index(), false) / self.temperature);
        if !p.is_finite() {
            return Err("nonfinite_value".into());
        }
        Ok(f64::from(p))
    }
}

struct Example {
    id: u32,
    rev: u64,
    y: f32,
    // Keep the game turn independent of normalizing the model input.
    turn: u32,
    x: Pair,
}
impl Example {
    fn from_raw(id: u32, rev: u64, y: f32, x: Pair) -> Self {
        Self {
            id,
            rev,
            y,
            turn: x[0][33] as u32,
            x,
        }
    }
    fn turn_group(&self) -> &'static str {
        match self.turn {
            0..=4 => "early",
            5..=10 => "middle",
            _ => "late",
        }
    }
    fn split(&self) -> usize {
        (self.id / 4 % 10) as usize
    }
    fn phase(&self) -> &'static str {
        if self.x[0][30] + self.x[1][30] > 0. {
            "stack"
        } else if self.x[0][47] > 0. {
            "main1"
        } else if self.x[0][48..=53].iter().sum::<f32>() > 0. {
            "combat"
        } else if self.x[0][54] > 0. {
            "main2"
        } else {
            "other"
        }
    }
}
fn read_examples(in_dir: &Path) -> Result<Vec<Example>> {
    let mut file = BufReader::new(File::open(in_dir.join("positions.bin")).map_err(io)?);
    let bytes = file.get_ref().metadata().map_err(io)?.len() as usize;
    let mut magic = [0; 8];
    file.read_exact(&mut magic).map_err(io)?;
    let length = 16 + 2 * WIDTH * 4;
    if &magic != b"LEAF0001" || bytes <= 8 || !(bytes - 8).is_multiple_of(length) {
        return Err("bad leaf rows".into());
    }
    let count = (bytes - 8) / length;
    let mut samples = Vec::with_capacity(count);
    let mut row = vec![0; length];
    for _ in 0..count {
        file.read_exact(&mut row).map_err(io)?;
        let id = u32::from_le_bytes(row[..4].try_into().unwrap());
        let rev = u64::from_le_bytes(row[4..12].try_into().unwrap());
        let y = f32::from_le_bytes(row[12..16].try_into().unwrap());
        let mut x = [[0.; WIDTH]; 2];
        for (out, input) in x.iter_mut().flatten().zip(row[16..].as_chunks::<4>().0) {
            *out = f32::from_le_bytes(*input);
        }
        if ![0., 0.5, 1.].contains(&y) || !x.iter().flatten().all(|v| v.is_finite()) {
            return Err("invalid leaf data".into());
        }
        samples.push(Example::from_raw(id, rev, y, x));
    }
    // Worker completion order cannot affect fitting or selection.
    samples.sort_unstable_by_key(|r| (r.id, r.rev));
    if samples
        .windows(2)
        .any(|p| p[0].id == p[1].id && (p[0].rev == p[1].rev || p[0].y != p[1].y))
    {
        return Err("inconsistent game".into());
    }
    Ok(samples)
}

#[derive(Default, Clone)]
struct Metric {
    n: usize,
    p: f64,
    y: f64,
    brier: f64,
    nll: f64,
    accuracy: f64,
}
impl Metric {
    fn add(&mut self, p: f32, y: f32) {
        let p = f64::from(p).clamp(1e-7, 1. - 1e-7);
        let y = f64::from(y);
        self.n += 1;
        self.p += p;
        self.y += y;
        self.brier += (p - y).powi(2);
        self.nll -= y * p.ln() + (1. - y) * (-p).ln_1p();
        self.accuracy += if p == 0.5 {
            0.5
        } else if p > 0.5 {
            y
        } else {
            1. - y
        };
    }
    fn mean(&self) -> f64 {
        self.nll / (self.n.max(1) as f64)
    }
    fn finish(&self) -> Value {
        let n = self.n.max(1) as f64;
        json!({"n":self.n,"prediction":self.p/n,"actual":self.y/n,"log_loss":self.mean(),"brier":self.brier/n,"accuracy":self.accuracy/n})
    }
}
#[derive(Serialize, Deserialize)]
struct Adam {
    m: Parameters,
    v: Parameters,
    step: i32,
}
impl Adam {
    fn update(&mut self, p: &mut Parameters, g: &Parameters, n: usize, rate: f32, kind: Kind) {
        self.step += 1;
        let lr = rate * (1. - 0.999f32.powi(self.step)).sqrt() / (1. - 0.9f32.powi(self.step));
        let step = |w: &mut f32, m: &mut f32, v: &mut f32, grad: f32, decay: f32| {
            let d = grad / (n as f32);
            *m = 0.9 * *m + 0.1 * d;
            *v = 0.999 * *v + 0.001 * d * d;
            *w -= lr * *m / (v.sqrt() + 1e-8) + rate * decay * *w;
        };
        let count = if kind == Kind::Board { 1 } else { H };
        for (((p, m), v), grad) in p
            .weights
            .iter_mut()
            .zip(&mut self.m.weights)
            .zip(&mut self.v.weights)
            .zip(&g.weights)
        {
            for j in 0..count {
                step(&mut p[j], &mut m[j], &mut v[j], grad[j], 0.04);
            }
        }
        if kind != Kind::Board {
            for j in 0..H {
                step(
                    &mut p.out[j],
                    &mut self.m.out[j],
                    &mut self.v.out[j],
                    g.out[j],
                    0.01,
                );
                step(
                    &mut p.bias[j],
                    &mut self.m.bias[j],
                    &mut self.v.bias[j],
                    g.bias[j],
                    0.,
                );
            }
            step(
                &mut p.intercept,
                &mut self.m.intercept,
                &mut self.v.intercept,
                g.intercept,
                0.,
            );
        }
    }
}

fn gradient(net: &ValueNet, g: &mut Parameters, row: &Example, root: usize) {
    let (z, h) = net.forward(&row.x, root, true);
    let err = sigmoid(z) - if root == 0 { row.y } else { 1. - row.y };
    let n = net.kind.dims();
    if net.kind == Kind::Board {
        for j in 0..n {
            g.weights[j][0] += err * row.x[root][j];
            g.weights[j + n][0] += err * row.x[root ^ 1][j];
        }
        return;
    }
    g.intercept += err;
    add(&mut g.out, &h, err);
    let dh: Row = std::array::from_fn(|j| {
        if h[j] > 0. {
            net.params.out[j] * err
        } else {
            0.
        }
    });
    add(&mut g.bias, &dh, 1.);
    for k in 0..2 {
        let keep = if net.kind == Kind::Visible && k == 1 {
            HAND
        } else {
            n
        };
        for (dst, &v) in g.weights[k * n..].iter_mut().zip(&row.x[k ^ root][..keep]) {
            if v != 0. {
                add(dst, &dh, v);
            }
        }
    }
}

fn stats(net: &ValueNet, data: &[Example], indices: &[usize], detail: bool) -> (Metric, Value) {
    let mut metric = Metric::default();
    let mut rows = BTreeMap::<String, Metric>::new();
    let mut bins = vec![Metric::default(); 10];
    for &i in indices {
        let row = &data[i];
        let a = sigmoid(net.logit(&row.x, 0, true) / net.temperature);
        let b = if net.kind == Kind::Visible {
            sigmoid(net.logit(&row.x, 1, true) / net.temperature)
        } else {
            1. - a
        };
        for (side, p, y) in [(0, a, row.y), (1, b, 1. - row.y)] {
            metric.add(p, y);
            if detail {
                bins[((p * 10.) as usize).min(9)].add(p, y);
                let phase = row.phase();
                let turn = row.turn_group();
                for key in [
                    format!("seat{side}"),
                    phase.into(),
                    turn.into(),
                    format!("{phase}_seat{side}"),
                ] {
                    rows.entry(key).or_default().add(p, y);
                }
            }
        }
    }
    let summary = if detail {
        let groups: BTreeMap<_, _> = rows.iter().map(|(k, m)| (k, m.finish())).collect();
        let ece = bins.iter().map(|b| (b.p - b.y).abs()).sum::<f64>() / metric.n.max(1) as f64;
        json!({"combined":metric.finish(),"by_group":groups,"bins":bins.iter().map(Metric::finish).collect::<Vec<_>>(),"ece":ece})
    } else {
        Value::Null
    };
    (metric, summary)
}

fn fit(
    kind: Kind,
    scale: &[f32],
    data: &[Example],
    split: &[Vec<usize>; 3],
    out: &Path,
    epochs: usize,
) -> Result<Value> {
    let start = Instant::now();
    let mut order = split[0].clone();
    let mut rng = Rng::seeded(SEED);
    let n = 2 * kind.dims();
    let mut net = ValueNet {
        kind,
        version: VERSION,
        scale: scale.to_vec(),
        temperature: 1.,
        params: Parameters::empty(n),
    };
    if kind == Kind::Board {
        net.params.out[0] = 1.;
    } else {
        let radius = (6. / (n as f64)).sqrt();
        for w in net.params.weights.iter_mut().flatten() {
            *w = ((2. * rng.unit() - 1.) * radius) as f32;
        }
        for w in &mut net.params.out {
            *w = ((2. * rng.unit() - 1.) * 0.12) as f32;
        }
    }
    let mut optim = Adam {
        m: Parameters::empty(n),
        v: Parameters::empty(n),
        step: 0,
    };
    let mut grad = Parameters::empty(n);
    let mut history = Vec::new();
    let mut best = net.clone();
    let mut best_loss = f64::INFINITY;
    let mut best_epoch = 0;
    for epoch in 1..=epochs {
        rng.shuffle(&mut order);
        let rate = if kind == Kind::Board { 0.018 } else { 0.0025 }
            * (if epoch * 3 > epochs * 2 { 0.3 } else { 1. });
        for batch in order.chunks(384) {
            grad.clear();
            for &idx in batch {
                gradient(&net, &mut grad, &data[idx], rng.index(2));
            }
            optim.update(&mut net.params, &grad, batch.len(), rate, kind);
        }
        let (score, _) = stats(&net, data, &split[1], false);
        if !score.mean().is_finite() {
            return Err("nonfinite loss".into());
        }
        if score.mean() < best_loss {
            best_loss = score.mean();
            best = net.clone();
            best_epoch = epoch;
        }
        println!(
            "{} epoch {epoch} validation NLL {:.6} Brier {:.6} elapsed {:.1}s",
            kind.name(),
            score.mean(),
            score.brier / score.n as f64,
            start.elapsed().as_secs_f64()
        );
        history.push(json!({"epoch":epoch,"validation":score.finish()}));
        if epoch >= best_epoch + 6 {
            break;
        }
    }
    calibrate(&mut best, data, split);
    let (_, val) = stats(&best, data, &split[1], true);
    let (_, test) = stats(&best, data, &split[2], true);
    let name = kind.name();
    fs::write(
        out.join(format!("{name}.json")),
        serde_json::to_vec(&best).unwrap(),
    )
    .map_err(io)?;
    let summary = json!({"name":name,"best_epoch":best_epoch,"temperature":best.temperature,"seconds":start.elapsed().as_secs_f64(),"epochs":history,"validation":val,"test":test});
    println!("{} test {}", name, summary["test"]["combined"]);
    Ok(summary)
}

pub fn train(dir: &Path, out: &Path, epochs: usize) -> Result<()> {
    let mut data = read_examples(dir)?;
    let mut splits: [Vec<usize>; 3] = Default::default();
    let mut squares = [0f64; WIDTH];
    let mut games = [0; 3];
    let mut deals = [0; 3];
    for (i, row) in data.iter().enumerate() {
        let k = match row.split() {
            0..=7 => 0,
            8 => 1,
            _ => 2,
        };
        splits[k].push(i);
        if i == 0 || data[i - 1].id != row.id {
            games[k] += 1;
        }
        if i == 0 || data[i - 1].id / 4 != row.id / 4 {
            deals[k] += 1;
        }
        if k == 0 {
            for side in &row.x {
                for (s, &v) in squares.iter_mut().zip(side) {
                    *s += f64::from(v).powi(2);
                }
            }
        }
    }
    if epochs == 0 || splits.iter().any(Vec::is_empty) {
        return Err("need nonempty deal partitions".into());
    }
    let scale =
        squares.map(|v| ((v / (2 * splits[0].len()) as f64).sqrt().max(0.025).recip()) as f32);
    for e in &mut data {
        for a in &mut e.x {
            for (v, &s) in a.iter_mut().zip(&scale) {
                *v = (*v * s).clamp(-8., 8.);
            }
        }
    }
    fs::create_dir(out).map_err(io)?;
    let protocol = json!({"version":VERSION,"seed":SEED,"input":dir,"rows":splits.each_ref().map(Vec::len),"games":games,"deals":deals,"optimizer":"AdamW","epochs":epochs,"batch":384,"width":WIDTH,"units":H,"split":"deal%10, train 0..7 / validation 8 / test 9","targets":"natural result, root-relative"});
    fs::write(out.join("protocol.json"), protocol.to_string()).map_err(io)?;
    let mut baseline = Metric::default();
    for &i in &splits[2] {
        baseline.add(0.5, data[i].y);
        baseline.add(0.5, 1. - data[i].y);
    }
    let results = std::thread::scope(|scope| {
        let (scale, data, splits) = (&scale, &data, &splits);
        let jobs = [Kind::Board, Kind::Visible, Kind::Sampled]
            .map(|kind| scope.spawn(move || fit(kind, scale, data, splits, out, epochs)));
        jobs.map(|job| job.join().unwrap())
            .into_iter()
            .collect::<Result<Vec<_>>>()
    })?;
    let report = json!({"constant":baseline.finish(),"models":results});
    fs::write(
        out.join("result.json"),
        serde_json::to_vec(&report).unwrap(),
    )
    .map_err(io)?;
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn report_uses_raw_turn_even_after_model_scaling() {
        for (turn, group) in [
            (4., "early"),
            (5., "middle"),
            (10., "middle"),
            (11., "late"),
        ] {
            let mut input = [[0.; WIDTH]; 2];
            for side in &mut input {
                side[33] = turn;
            }
            let mut row = Example::from_raw(1, 2, 0., input);
            for side in &mut row.x {
                side[33] *= 0.1;
            }
            assert_eq!(row.turn_group(), group);
        }
    }
}

fn calibrate(net: &mut ValueNet, data: &[Example], split: &[Vec<usize>; 3]) {
    // Fit one temperature on validation only, preserving ordering.
    let mut logits = Vec::new();
    for &i in &split[1] {
        let e = &data[i];
        for j in 0..2 {
            logits.push((
                net.logit(&e.x, j, true),
                if j == 0 { e.y } else { 1. - e.y },
            ));
        }
    }
    let mut scale_value = 1f64;
    for _ in 0..12 {
        let (mut grad, mut hess) = (0., 0.);
        for &(z, y) in &logits {
            let x = f64::from(z);
            let p = 1. / (1. + (-x * scale_value).exp());
            grad += (p - f64::from(y)) * x;
            hess += p * (1. - p) * x * x;
        }
        scale_value = (scale_value - grad / hess.max(1e-8)).clamp(0.25, 4.);
    }
    net.temperature = scale_value.recip() as f32;
}

// A round reuses the original feature scale, the frozen card lookup and
// the candidate optimizer. The deployed copy stays unchanged until a gate.
pub(crate) fn update(
    parent: &Path,
    active: &Path,
    output: &Path,
    round: u64,
    games: &[(std::path::PathBuf, u8)],
) -> Result<Value> {
    let mut net = ValueNet::load(&parent.join("sampled.json"))?;
    let deployed = ValueNet::load(&active.join("sampled.json"))?;
    if net.kind != Kind::Sampled || net.scale != deployed.scale {
        return Err("evaluator feature scale changed".into());
    }
    let mut adam: Adam = if round == 1 {
        Adam {
            m: Parameters::empty(2 * WIDTH),
            v: Parameters::empty(2 * WIDTH),
            step: 0,
        }
    } else {
        read(parent.join("leaf-adam.json"))?
    };
    let mut rng = Rng::seeded(SEED + round as u128);
    let mut split: [Vec<usize>; 3] = Default::default();
    let mut data = vec![];
    for (idx, (path, k)) in games.iter().enumerate() {
        let raw = fs::read(path).map_err(io)?;
        let size = 2 * WIDTH * 4;
        if raw.len() < 4 || !(raw.len() - 4).is_multiple_of(size) {
            return Err("truncated evaluator tape".into());
        }
        let y = f32::from_le_bytes(raw[..4].try_into().unwrap());
        if ![0., 0.5, 1.].contains(&y) {
            return Err("bad terminal label".into());
        }
        let part = match k {
            0..=7 => 0,
            8 => 1,
            9 => 2,
            _ => return Err("bad split".into()),
        };
        for (j, row) in raw[4..].chunks_exact(size).enumerate() {
            let mut x = [[0.; WIDTH]; 2];
            for (v, b) in x.iter_mut().flatten().zip(row.as_chunks::<4>().0) {
                *v = f32::from_le_bytes(*b);
                if !v.is_finite() {
                    return Err("nonfinite evaluator feature".into());
                }
            }
            let mut e = Example::from_raw(idx as u32, j as u64, y, x);
            for side in &mut e.x {
                for (v, s) in side.iter_mut().zip(&net.scale) {
                    *v = (*v * s).clamp(-8., 8.);
                }
            }
            split[part].push(data.len());
            data.push(e);
        }
    }
    if split.iter().any(Vec::is_empty) {
        return Err("missing evaluator split".into());
    }
    let (_, current) = stats(&deployed, &data, &split[2], true);
    let (before, _) = stats(&net, &data, &split[2], false);
    let mut grad = Parameters::empty(2 * WIDTH);
    rng.shuffle(&mut split[0]);
    for batch in split[0].chunks(384) {
        grad.clear();
        for &i in batch {
            gradient(&net, &mut grad, &data[i], rng.index(2));
        }
        adam.update(&mut net.params, &grad, batch.len(), 0.00015, Kind::Sampled);
    }
    calibrate(&mut net, &data, &split);
    let (score, validation) = stats(&net, &data, &split[2], true);
    if !score.mean().is_finite() || !score.brier.is_finite() {
        return Err("non-finite evaluator loss".into());
    }
    for (name, payload) in [
        ("sampled.json", serde_json::to_vec(&net)),
        ("leaf-adam.json", serde_json::to_vec(&adam)),
    ] {
        fs::write(output.join(name), payload.map_err(|e| e.to_string())?).map_err(io)?;
    }
    ValueNet::load(&output.join("sampled.json"))?;
    Ok(
        json!({"current":current,"validation":validation,"pre_update":before.finish(),
        "rows":split.each_ref().map(Vec::len),"temperature":net.temperature,"steps":adam.step}),
    )
}
