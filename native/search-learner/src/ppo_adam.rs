//! Contiguous trainable parameters with serializable Adam state. A rejected
//! epoch discards the trial parameters, moments and step counter together.
use super::{Result, graph::Model};
use std::{collections::BTreeMap, fs, path::Path};
use tch::{Device, Kind, Tensor, no_grad};

#[derive(Clone)]
pub struct Layout {
    pub fields: BTreeMap<String, (usize, Vec<i64>)>,
    pub length: usize,
}
fn bytes(path: &Path) -> Result<Vec<u8>> {
    fs::read(path).map_err(|e| format!("{}: {e}", path.display()))
}
fn read_tensor(bytes: &mut &[u8], n: usize, dev: Device) -> Result<Tensor> {
    let (arr, tail) = bytes.split_at_checked(n * 4).ok_or("truncated tensor")?;
    *bytes = tail;
    let data: Vec<_> = arr
        .as_chunks::<4>()
        .0
        .iter()
        .map(|&b| f32::from_le_bytes(b))
        .collect();
    if data.iter().any(|x| !x.is_finite()) {
        return Err("nonfinite checkpoint".into());
    }
    Ok(Tensor::from_slice(&data).to_device(dev))
}
fn store(w: &Tensor, buf: &mut Vec<u8>) -> Result<()> {
    let numbers: Vec<f32> =
        Vec::<f32>::try_from(&w.to_device(Device::Cpu)).map_err(|e| e.to_string())?;
    if numbers.iter().any(|x| !x.is_finite()) {
        return Err("nonfinite parameter or Adam state".into());
    }
    buf.reserve(numbers.len() * 4);
    for x in numbers {
        buf.extend_from_slice(&x.to_le_bytes())
    }
    Ok(())
}
impl Layout {
    pub fn actor(root: &Path) -> Result<Self> {
        let mut fields: BTreeMap<String, (usize, Vec<i64>)> =
            serde_json::from_slice(&bytes(&root.join("tables.json"))?)
                .map_err(|e| e.to_string())?;
        fields.retain(|k, _| k.starts_with("actor.") || k.starts_with("identity."));
        let mut chunks: Vec<_> = fields.values().collect();
        chunks.sort_by_key(|f| f.0);
        let mut length = 0;
        for (offset, dims) in chunks {
            if *offset != length || dims.iter().any(|&d| !(1..=100000).contains(&d)) {
                return Err("incompatible actor layout".into());
            }
            length += dims.iter().product::<i64>() as usize;
        }
        if length != 1711906 || fields.len() != 21 {
            return Err(format!("unexpected v6 layout {length} {}", fields.len()));
        }
        Ok(Self { fields, length })
    }
    pub fn view(&self, flat: &Tensor) -> Model {
        self.fields
            .iter()
            .map(|(name, (offset, dims))| {
                let arr = flat
                    .narrow(0, *offset as i64, dims.iter().product::<i64>())
                    .view(&dims[..]);
                (name.clone(), arr)
            })
            .collect()
    }
    /// Copy the current actor from the GPU without serializing it to disk.
    pub fn deployed(&self, flat: &Tensor) -> Result<crate::actor::Actor> {
        let x = Vec::<f32>::try_from(&flat.detach().to_device(Device::Cpu))
            .map_err(|e| e.to_string())?;
        if x.len() != self.length {
            return Err("wrong native policy size".into());
        }
        let mut table = self
            .fields
            .iter()
            .map(|(name, (at, dims))| {
                let shape = dims.iter().map(|&n| n as usize).collect::<Vec<_>>();
                let end = at + shape.iter().product::<usize>();
                (name.clone(), (shape, x[*at..end].to_vec()))
            })
            .collect::<crate::net::Weights>();
        let actor = crate::actor::Actor::load(&mut table)?;
        table.check_empty()?;
        Ok(actor)
    }
    pub fn read(&self, root: &Path, dev: Device) -> Result<Tensor> {
        read_tensor(
            &mut &bytes(&root.join("weights.f32"))?[..],
            self.length,
            dev,
        )
    }
    pub fn critic(&self, initial: &Tensor) -> (Self, Tensor) {
        let actor = self.view(initial);
        let dev = initial.device();
        // Independent trainable critic parameters, initialized from a copy
        // of Control's visible feature tables. The output starts at zero.
        let mut parts = vec![];
        let mut fields = BTreeMap::new();
        let mut length = 0;
        for (name, x) in [
            ("v.node", actor["actor.node_embedding.0"].shallow_clone()),
            (
                "v.context",
                actor["actor.context_embedding.0"].shallow_clone(),
            ),
            ("v.card", actor["identity.identity.0"].shallow_clone()),
            (
                "v.project.0",
                actor["actor.node_projection.0"].shallow_clone(),
            ),
            (
                "v.project.1",
                actor["actor.node_projection.1"].shallow_clone(),
            ),
            (
                "v.hidden.0",
                Tensor::randn([128, 64], (Kind::Float, dev)) * 0.05,
            ),
            ("v.hidden.1", Tensor::zeros([64], (Kind::Float, dev))),
            ("v.out.0", Tensor::zeros([64, 1], (Kind::Float, dev))),
            ("v.out.1", Tensor::zeros([1], (Kind::Float, dev))),
        ] {
            fields.insert(name.to_string(), (length, x.size()));
            length += x.numel();
            parts.push(x.view([-1]));
        }
        (Self { fields, length }, Tensor::cat(&parts, 0))
    }
}

pub struct Adam {
    pub w: Tensor,
    m: Tensor,
    v: Tensor,
    pub step: u64,
    pub lr: f64,
}
impl Adam {
    pub fn matches(&self, other: &Self) -> bool {
        self.step == other.step
            && self.lr.to_bits() == other.lr.to_bits()
            && self.w.equal(&other.w)
            && self.m.equal(&other.m)
            && self.v.equal(&other.v)
    }

    pub fn fresh(w: Tensor, lr: f64) -> Self {
        Self {
            m: w.zeros_like(),
            v: w.zeros_like(),
            w: w.set_requires_grad(true),
            step: 0,
            lr,
        }
    }
    pub fn trial(&self) -> Self {
        Self {
            w: self.w.detach().set_requires_grad(true),
            m: self.m.shallow_clone(),
            v: self.v.shallow_clone(),
            step: self.step,
            lr: self.lr,
        }
    }
    pub fn update(&mut self) -> Result<()> {
        no_grad(|| {
            let grad = self.w.grad();
            if !grad.defined() {
                return Err("missing PPO gradient".into());
            }
            let norm = grad.norm().clamp_min(0.5);
            let g = &grad * 0.5 / norm;
            self.step += 1;
            self.m = &self.m * 0.9 + &g * 0.1;
            self.v = &self.v * 0.999 + g.square() * 0.001;
            let m = &self.m / (1. - 0.9f64.powf(self.step as f64));
            let v = &self.v / (1. - 0.999f64.powf(self.step as f64));
            // Allocate fresh tensors here. In-place updates would corrupt
            // the pre-epoch snapshot held for a possible trust-region retry.
            self.w = (&self.w - m * self.lr / (v.sqrt() + 1e-8)).set_requires_grad(true);
            Ok(())
        })
    }
}
fn pop_u64(src: &mut &[u8]) -> Result<u64> {
    let (head, tail) = src.split_at_checked(8).ok_or("truncated PPO state")?;
    *src = tail;
    Ok(u64::from_le_bytes(head.try_into().unwrap()))
}
pub fn load(
    parent: &Path,
    initial: &Tensor,
    layout: &Layout,
    critic: &Layout,
    critic_init: Tensor,
    round: usize,
) -> Result<(Adam, Adam)> {
    if round == 1 {
        return Ok((
            Adam::fresh(initial.copy(), 3e-5),
            Adam::fresh(critic_init, 3e-4),
        ));
    }
    let buf = bytes(&parent.join("ppo.bin"))?;
    let dev = initial.device();
    let mut src = buf.strip_prefix(b"BSADAM01").ok_or("invalid PPO state")?;
    if pop_u64(&mut src)? + 1 != round as u64 {
        return Err("round out of order".into());
    }
    let mut read = |w: Option<Tensor>, n: usize| -> Result<Adam> {
        let step = pop_u64(&mut src)?;
        let lr = f64::from_bits(pop_u64(&mut src)?);
        if !(lr > 0. && lr <= 0.001) || step == 0 || step > 1_000_000_000 {
            return Err("bad Adam metadata".into());
        }
        let w = match w {
            Some(t) => t,
            None => read_tensor(&mut src, n, dev)?,
        };
        let m = read_tensor(&mut src, n, dev)?;
        let v = read_tensor(&mut src, n, dev)?;
        Ok(Adam {
            w: w.set_requires_grad(true),
            m,
            v,
            step,
            lr,
        })
    };
    let a = read(
        Some(layout.read(&parent.join("assets"), dev)?),
        layout.length,
    )?;
    let c = read(None, critic.length)?;
    if !src.is_empty() || a.step != c.step {
        return Err("inconsistent PPO state".into());
    }
    Ok((a, c))
}
pub fn save(out: &Path, actor: &Adam, critic: &Adam, round: usize) -> Result<()> {
    let mut raw = Vec::new();
    store(&actor.w, &mut raw)?;
    let path = out.join("assets/weights.f32");
    let mut buf = bytes(&path)?;
    buf.get_mut(..raw.len())
        .ok_or("truncated output asset")?
        .copy_from_slice(&raw);
    fs::write(path, buf).map_err(|e| e.to_string())?;
    let mut state = b"BSADAM01".to_vec();
    state.extend_from_slice(&(round as u64).to_le_bytes());
    for (i, opt) in [actor, critic].iter().enumerate() {
        state.extend_from_slice(&opt.step.to_le_bytes());
        state.extend_from_slice(&opt.lr.to_le_bytes());
        if i == 1 {
            store(&opt.w, &mut state)?
        }
        store(&opt.m, &mut state)?;
        store(&opt.v, &mut state)?;
    }
    let scratch = out.join("ppo.bin.partial");
    fs::write(&scratch, state).map_err(|e| e.to_string())?;
    fs::rename(scratch, out.join("ppo.bin")).map_err(|e| e.to_string())
}
