//! Contiguous trainable parameters with serializable Adam state. A rejected
//! epoch discards the trial parameters, moments and step counter together.
use super::{Result, graph::Model};
use crate::net::{ATTACK_ALL_KEY, ATTACK_ALL_LEN, Checkpoint, V6_ACTOR_LEN};
use std::{collections::BTreeMap, fs, path::Path};
use tch::{Device, Kind, Tensor, no_grad};

const ADAM_MAGIC: &[u8] = b"BSADAM02";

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
        // The optimizer uses one flat actor vector. The on-disk extension
        // follows the reader and must be remapped to sit next to the actor.
        if let Some((at, shape)) = fields.remove(ATTACK_ALL_KEY)
            && (at < V6_ACTOR_LEN || shape != [ATTACK_ALL_LEN as i64])
        {
            return Err("invalid Attack All layout".into());
        }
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
        if length != V6_ACTOR_LEN || fields.len() != 21 {
            return Err(format!("unexpected v6 layout {length} {}", fields.len()));
        }
        fields.insert(ATTACK_ALL_KEY.into(), (length, vec![ATTACK_ALL_LEN as i64]));
        length += ATTACK_ALL_LEN;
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
        self.actor_tensor(Checkpoint::read(root)?, dev)
    }
    fn actor_tensor(&self, checkpoint: Checkpoint, dev: Device) -> Result<Tensor> {
        let prefix = 4 * V6_ACTOR_LEN;
        if checkpoint.base_bytes < prefix {
            return Err("truncated actor".into());
        }
        let mut raw = checkpoint.weights;
        let tail = raw.split_off(checkpoint.base_bytes);
        raw.truncate(prefix);
        raw.extend_from_slice(&tail);
        raw.resize(4 * self.length, 0);
        read_tensor(&mut raw.as_slice(), self.length, dev)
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
    let checkpoint = Checkpoint::read(&parent.join("assets"))?;
    let legacy = !checkpoint.tables.contains_key(ATTACK_ALL_KEY);
    let magic: &[u8] = if legacy { b"BSADAM01" } else { ADAM_MAGIC };
    let mut src = buf.strip_prefix(magic).ok_or("invalid PPO state")?;
    if pop_u64(&mut src)? + 1 != round as u64 {
        return Err("round out of order".into());
    }
    let mut read = |w: Option<Tensor>, n: usize| -> Result<Adam> {
        let step = pop_u64(&mut src)?;
        let lr = f64::from_bits(pop_u64(&mut src)?);
        if !(lr > 0. && lr <= 0.001) || step == 0 || step > 1_000_000_000 {
            return Err("bad Adam metadata".into());
        }
        let extend = legacy && w.is_some();
        let w = match w {
            Some(t) => t,
            None => read_tensor(&mut src, n, dev)?,
        };
        let mut moment = || -> Result<Tensor> {
            if !extend {
                return read_tensor(&mut src, n, dev);
            }
            let old = read_tensor(&mut src, V6_ACTOR_LEN, dev)?;
            let zeros = Tensor::zeros([ATTACK_ALL_LEN as i64], (Kind::Float, dev));
            Ok(Tensor::cat(&[old, zeros], 0))
        };
        let m = moment()?;
        let v = moment()?;
        Ok(Adam {
            w: w.set_requires_grad(true),
            m,
            v,
            step,
            lr,
        })
    };
    let a = read(Some(layout.actor_tensor(checkpoint, dev)?), layout.length)?;
    let c = read(None, critic.length)?;
    if !src.is_empty() || a.step != c.step {
        return Err("inconsistent PPO state".into());
    }
    Ok((a, c))
}
pub fn save(out: &Path, actor: &Adam, critic: &Adam, round: usize) -> Result<()> {
    let mut raw = Vec::new();
    store(&actor.w, &mut raw)?;
    let assets = out.join("assets");
    let mut checkpoint = Checkpoint::read(&assets)?;
    let prefix = 4 * V6_ACTOR_LEN;
    if checkpoint.base_bytes < prefix || raw.len() != prefix + 4 * ATTACK_ALL_LEN {
        return Err("invalid output actor length".into());
    }
    checkpoint.weights[..prefix].copy_from_slice(&raw[..prefix]);
    checkpoint.weights.truncate(checkpoint.base_bytes);
    checkpoint.weights.extend_from_slice(&raw[prefix..]);
    fs::write(assets.join("weights.f32"), checkpoint.weights).map_err(|e| e.to_string())?;
    if !checkpoint.tables.contains_key(ATTACK_ALL_KEY) {
        checkpoint.tables.insert(
            ATTACK_ALL_KEY.into(),
            (checkpoint.base_bytes / 4, vec![ATTACK_ALL_LEN]),
        );
        let tables = serde_json::to_vec(&checkpoint.tables).map_err(|e| e.to_string())?;
        let scratch = assets.join("tables.json.partial");
        fs::write(&scratch, tables).map_err(|e| e.to_string())?;
        fs::rename(scratch, assets.join("tables.json")).map_err(|e| e.to_string())?;
    }
    let mut state = ADAM_MAGIC.to_vec();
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

#[test]
fn attack_all_checkpoint_preserves_v6_reader_and_adam() {
    let root = std::env::temp_dir().join(format!("servo-actor-{}", std::process::id()));
    fs::create_dir(&root).unwrap();
    let assets = root.join("assets");
    fs::create_dir(&assets).unwrap();
    // Use a full-sized v6 prefix and a distinctive one-float reader.
    let mut tables = BTreeMap::new();
    for i in 0..21 {
        let at = i * V6_ACTOR_LEN / 21;
        tables.insert(
            format!("actor.{i}"),
            (at, vec![(i + 1) * V6_ACTOR_LEN / 21 - at]),
        );
    }
    tables.insert("reader".into(), (V6_ACTOR_LEN, vec![1]));
    fs::write(
        assets.join("tables.json"),
        serde_json::to_vec(&tables).unwrap(),
    )
    .unwrap();
    let mut raw = vec![0; 4 * V6_ACTOR_LEN];
    raw.extend(7f32.to_le_bytes());
    fs::write(assets.join("weights.f32"), raw).unwrap();

    let layout = Layout::actor(&assets).unwrap();
    let initial = layout.read(&assets, Device::Cpu).unwrap();
    assert_eq!(layout.length, V6_ACTOR_LEN + ATTACK_ALL_LEN);
    assert_eq!(initial.abs().max().double_value(&[]), 0.);
    let mut actor = Adam::fresh(initial.copy(), 3e-5);
    let mut critic = Adam::fresh(Tensor::from_slice(&[1f32]), 3e-4);
    layout.view(&actor.w)[ATTACK_ALL_KEY]
        .sum(Kind::Float)
        .backward();
    critic.w.sum(Kind::Float).backward();
    actor.update().unwrap();
    critic.update().unwrap();
    save(&root, &actor, &critic, 1).unwrap();
    let mut disk = crate::net::Weights::read(&assets).unwrap();
    assert_eq!(disk.vector("reader").unwrap(), [7.]);
    assert!(disk.attack_all().unwrap().iter().all(|&v| v < 0.));
    let updated = Layout::actor(&assets).unwrap();
    assert_eq!(layout.fields, updated.fields);
    let value = Layout {
        fields: BTreeMap::new(),
        length: 1,
    };
    let (a, c) = load(&root, &initial, &updated, &value, Tensor::new(), 2).unwrap();
    assert!(actor.matches(&a) && critic.matches(&c));
    fs::remove_dir_all(root).unwrap();
}
