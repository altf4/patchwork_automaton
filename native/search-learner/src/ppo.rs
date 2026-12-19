//! PPO on sampled proposals, with a fixed search wrapper during collection.
//! This never assigns a raw policy likelihood to a search substitution.
#[path = "ppo_adam.rs"]
mod adam;
#[path = "ppo_data.rs"]
pub(crate) mod data;
#[path = "ppo_graph.rs"]
mod graph;
#[path = "ppo_replay.rs"]
mod replay;
use adam::{Adam, Layout};
use data::Data;
use graph::{Batch, Model};
use serde_json::{Value, json};
use std::{
    path::{Path, PathBuf},
    time::Instant,
};
use tch::{Device, Kind, Tensor, no_grad};

type Result<T> = std::result::Result<T, String>;
const BATCH: usize = 512;
const CLIP: f64 = 0.2;
const ENTROPY: f64 = 0.01;
const MEAN_LIMIT: f64 = 0.02;
const STATE_LIMIT: f64 = 0.5;

fn reorder(index: &mut [usize], round: usize, epoch: usize) {
    // Deterministic stream independent of policy, planner and belief draws.
    let mut v = 0x504f5f5348554646_u64 ^ 42 ^ ((round as u64) << 32) ^ epoch as u64;
    for i in (1..index.len()).rev() {
        v = v.wrapping_add(0x9e3779b97f4a7c15);
        let mut x = (v ^ (v >> 30)).wrapping_mul(0xbf58476d1ce4e5b9);
        x = (x ^ (x >> 27)).wrapping_mul(0x94d049bb133111eb);
        let j = (((x ^ (x >> 31)) as u128 * (i + 1) as u128) >> 64) as usize;
        index.swap(i, j);
    }
}
fn metrics(items: &[Tensor]) -> Result<Vec<f64>> {
    let v = Vec::<f64>::try_from(
        &Tensor::stack(items, 0)
            .to_device(Device::Cpu)
            .to_kind(Kind::Double),
    )
    .map_err(|e| e.to_string())?;
    if v.iter().any(|x| !x.is_finite()) {
        return Err("nonfinite PPO metrics".into());
    }
    Ok(v)
}

fn gradient_probe(batch: &Batch, layout: &Layout, a: &Adam) -> Result<Value> {
    // Finite differences of a selected log probability with respect to
    // a high-sensitivity output weight. This checks the full masked path.
    let mut trial = a.trial();
    let objective = |w: &Tensor| batch.chosen(&batch.logp(&layout.view(w))).mean(Kind::Float);
    objective(&trial.w).backward();
    let grad = trial.w.grad();
    let mut winner = (0, 0f64);
    for key in ["actor.score.0", "identity.output_layer.0"] {
        let start = layout.fields[key].0 as i64;
        let i = grad
            .narrow(0, start, 64)
            .abs()
            .argmax(None, false)
            .int64_value(&[])
            + start;
        let x = grad.double_value(&[i]);
        if x.abs() > winner.1.abs() {
            winner = (i, x)
        }
    }
    trial.w.zero_grad();
    let (i, exact) = winner;
    let numerical = no_grad(|| {
        let delta = trial.w.zeros_like();
        let _ = delta.narrow(0, i, 1).fill_(0.001);
        let plus = objective(&(&trial.w + &delta));
        let minus = objective(&(&trial.w - &delta));
        ((plus - minus) / 0.002).double_value(&[])
    });
    if !numerical.is_finite()
        || !exact.is_finite()
        || (numerical - exact).abs() > 0.003 + 0.02 * exact.abs()
    {
        return Err(format!("actor gradient mismatch {exact} vs {numerical}"));
    }
    Ok(json!({"index":i,"analytic":exact,"finite_difference":numerical}))
}

pub fn verify(control: &Path, parent: &Path, games: &[PathBuf], round: usize) -> Result<Value> {
    let timer = Instant::now();
    let device = Device::Cuda(0);
    let layout = Layout::actor(control)?;
    let initial = layout.read(control, device)?;
    let (critic, init) = layout.critic(&initial);
    let (w, _) = adam::load(parent, &initial, &layout, &critic, init, round)?;
    let model = layout.view(&w.w);
    let assets = if round == 1 {
        control.to_owned()
    } else {
        parent.join("assets")
    };
    let actor = crate::actor::Actor::load(&mut crate::net::Weights::read(&assets)?)?;
    let data = Data::load(games)?;
    let order: Vec<_> = (0..data.decisions.len()).collect();
    let t = Instant::now();
    let scores = replay::batch(&actor, &data, &order, true)?;
    let cpu = t.elapsed().as_secs_f64();
    eprintln!(
        "Replayed {} factors bit for bit in {cpu:.3}s",
        data.graphs.len()
    );
    no_grad(|| {
        let mut offset = 0;
        let mut values = [0f64; 4];
        let mut exceeding = 0;
        let mut worst = 0;
        for chunk in order.chunks(BATCH) {
            let b = Batch::new(&data, chunk, device);
            let approx = b.logp(&model);
            let n = approx.numel();
            let z = Tensor::from_slice(&scores[offset..offset + n]).to_device(device);
            let precise = b.logp_from(&z);
            let diff = (approx.exp() - b.old_prob()).abs();
            let vals = metrics(&[
                diff.max(),
                (precise.exp() - b.old_prob()).abs().max(),
                (&precise - &approx).abs().max(),
                (b.chosen(&approx) - b.chosen(b.old_log())).abs().max(),
            ])?;
            if vals[0] > values[0] {
                worst = offset + diff.argmax(None, false).int64_value(&[]) as usize;
            }
            if vals[0] > 2e-5 {
                exceeding += diff.gt(2e-5).sum(Kind::Int64).int64_value(&[]);
            }
            for (v, x) in values.iter_mut().zip(vals) {
                *v = v.max(x);
            }
            offset += n;
        }
        if offset != scores.len() {
            return Err("replayed menu count mismatch".into());
        }
        Ok(
            json!({"games":games.len(),"decisions":order.len(),"factors":data.graphs.len(),"choices":scores.len(),"cpu_seconds":cpu,"elapsed":timer.elapsed().as_secs_f64(),"gpu_max_abs":values[0],"native_max_abs":values[1],"all_max_log_delta":values[2],"max_chosen_log_delta":values[3],"options_over_limit":exceeding,"worst_offset":worst}),
        )
    })
}

fn collect_values(
    data: &mut Data,
    order: &[usize],
    a: &Model,
    native: &crate::actor::Actor,
    c: &Model,
    dev: Device,
) -> Result<Value> {
    let mut parity = [0f64; 6];
    // Verify every action in every conditional menu at the collector's
    // original precision before inspecting the differentiable path.
    let deployed = replay::batch(native, data, order, true)?;
    let mut offset = 0;
    let mut value_stats = [0f64; 5];
    for chunk in order.chunks(BATCH) {
        let b = Batch::new(data, chunk, dev);
        let z = b.logits(a);
        let end = offset + z.numel();
        let logp = b.deployed_logp(&z, &deployed[offset..end]);
        let approx = b.logp_from(&z);
        offset = end;
        let delta = b.chosen(&logp) - b.chosen(b.old_log());
        let checks = metrics(&[
            (logp.exp() - b.old_prob()).abs().max(),
            delta.abs().max(),
            (delta.exp() - 1.).abs().max(),
            (approx.exp() - b.old_prob()).abs().max(),
            (b.chosen(&approx) - b.chosen(b.old_log())).abs().max(),
            (&approx - &logp).abs().max(),
        ])?;
        for (m, x) in parity.iter_mut().zip(checks) {
            *m = m.max(x)
        }
        let values =
            Vec::<f32>::try_from(&b.value(c).to_device(Device::Cpu)).map_err(|e| e.to_string())?;
        for (&id, value) in chunk.iter().zip(values) {
            if !value.is_finite() {
                return Err("nonfinite critic".into());
            }
            let row = &mut data.decisions[id];
            row.old_value = value;
            let target = row.outcome as f64;
            let diff = target - value as f64;
            for (a, b) in value_stats.iter_mut().zip([
                diff,
                diff * diff,
                target,
                target * target,
                value as f64,
            ]) {
                *a += b;
            }
        }
    }
    let n = order.len() as f64;
    if offset != deployed.len() {
        return Err("incomplete old policy replay".into());
    }
    if parity[0] > 2e-5 || parity[1] > 1e-3 || parity[4] > 1e-3 || parity[5] > 1e-3 {
        return Err(format!(
            "old policy parity failed. max errors [deployed abs prob / chosen log / ratio, raw GPU abs prob / chosen log / all log] {parity:?}"
        ));
    }
    let [diff, mse, target, sq, prediction] = value_stats.map(|x| x / n);
    let variance = sq - target * target;
    let explained = if variance > 1e-9 {
        Some(1. - (mse - diff * diff) / variance)
    } else {
        None
    };
    Ok(
        json!({"max_abs_probability":parity[0],"max_abs_logp":parity[1],"max_abs_ratio_error":parity[2],
              "cpu_bit_exact_options":offset,"raw_gpu_abs_probability":parity[3],
              "raw_gpu_abs_chosen_log":parity[4],"raw_gpu_abs_all_log":parity[5],
              "pre_value_mse":mse,"pre_explained_variance":explained,"mean_prediction":prediction}),
    )
}

struct Weights {
    actor: Adam,
    critic: Adam,
}
struct Epoch<'a> {
    data: &'a Data,
    order: &'a [usize],
    dev: Device,
    actor: &'a Layout,
    critic: &'a Layout,
    initial: &'a crate::actor::Actor,
}
impl Epoch<'_> {
    fn fit(&self, trial: &mut Weights) -> Result<[f64; 4]> {
        let mut stats = vec![];
        for chunk in self.order.chunks(BATCH) {
            let b = Batch::new(self.data, chunk, self.dev);
            let z = b.logits(&self.actor.view(&trial.actor.w));
            let current = self.actor.deployed(&trial.actor.w)?;
            let deployed = replay::batch(&current, self.data, chunk, false)?;
            let logp = b.deployed_logp(&z, &deployed);
            let ratio = (b.chosen(&logp) - b.chosen(b.old_log())).exp();
            let unclipped = &ratio * b.advantage();
            let clipped = ratio.clamp(1. - CLIP, 1. + CLIP) * b.advantage();
            let actor_loss = -unclipped.minimum(&clipped).mean(Kind::Float);
            let entropy = b.entropy(&logp).mean(Kind::Float);
            let value = b.value(&self.critic.view(&trial.critic.w));
            let critic_loss = (value - b.target()).square().mean(Kind::Float);
            let objective = &actor_loss - ENTROPY * &entropy + &critic_loss;
            objective.backward();
            trial.actor.update()?;
            trial.critic.update()?;
            let clip_fraction = (ratio.detach() - 1.)
                .abs()
                .gt(CLIP)
                .to_kind(Kind::Float)
                .mean(Kind::Float);
            let summary = Tensor::stack(
                &[
                    actor_loss.detach(),
                    critic_loss.detach(),
                    entropy.detach(),
                    clip_fraction,
                ],
                0,
            );
            stats.push(summary * chunk.len() as f64);
        }
        let avg = Tensor::stack(&stats, 0).sum_dim_intlist(&[0i64][..], false, Kind::Float)
            / self.order.len() as f64;
        let values = Vec::<f64>::try_from(&avg.to_device(Device::Cpu).to_kind(Kind::Double))
            .map_err(|e| e.to_string())?;
        if values.iter().any(|x| !x.is_finite()) {
            return Err("nonfinite epoch".into());
        }
        Ok(values.try_into().unwrap())
    }
    fn check(&self, w: &Weights, drift: bool) -> Result<(f64, f64, Option<f64>)> {
        let mut totals = Vec::new();
        let mut maxima = Vec::new();
        let mut drifts = Vec::new();
        // Score trust-region checks with the policy that actually plays.
        let a = self.actor.deployed(&w.actor.w)?;
        let scored = replay::batch(&a, self.data, self.order, false)?;
        let base = drift
            .then(|| replay::batch(self.initial, self.data, self.order, false))
            .transpose()?;
        let mut offset = 0;
        for chunk in self.order.chunks(BATCH) {
            let b = Batch::new(self.data, chunk, self.dev);
            let end = offset + b.old_prob().numel();
            let lg = b.logp_from(&Tensor::from_slice(&scored[offset..end]).to_device(self.dev));
            let kl = b.kl(&lg);
            if let Some(base) = &base {
                let init = b.logp_from(&Tensor::from_slice(&base[offset..end]).to_device(self.dev));
                drifts.push((init.exp() * (init - &lg)).sum(Kind::Float));
            }
            offset = end;
            totals.push(kl.sum(Kind::Float));
            maxima.push(kl.max());
        }
        let n = self.order.len() as f64;
        let mut t = vec![
            Tensor::stack(&totals, 0).sum(Kind::Float) / n,
            Tensor::stack(&maxima, 0).max(),
        ];
        if drift {
            t.push(Tensor::stack(&drifts, 0).sum(Kind::Float) / n)
        }
        let checks = metrics(&t)?;
        Ok((checks[0], checks[1], checks.get(2).copied()))
    }
}

pub fn train(
    control: &Path,
    parent: &Path,
    out: &Path,
    games: &[PathBuf],
    round: usize,
    device: Device,
) -> Result<Value> {
    use std::os::unix::fs::MetadataExt;
    let start = Instant::now();
    let metadata =
        std::fs::symlink_metadata(out.join("assets/weights.f32")).map_err(|e| e.to_string())?;
    if metadata.nlink() != 1
        || !metadata.is_file()
        || out.canonicalize().map_err(|e| e.to_string())?
            == parent.canonicalize().map_err(|e| e.to_string())?
    {
        return Err("learner requires isolated output weights".into());
    }
    let layout = Layout::actor(control)?;
    let initial = layout.read(control, device)?;
    let (critic, critic_init) = layout.critic(&initial);
    let (actor, value) = adam::load(parent, &initial, &layout, &critic, critic_init, round)?;
    let mut w = Weights {
        actor,
        critic: value,
    };
    let initial_model = layout.view(&initial);
    let initial_native = layout.deployed(&initial)?;
    let mut data = Data::load(games)?;
    let batch_bytes = data.allocated_bytes();
    let mut order: Vec<_> = (0..data.decisions.len()).collect();
    eprintln!(
        "round {round}: {} decisions, {} factors ({:.1} MiB) read in {:.1}s",
        order.len(),
        data.graphs.len(),
        batch_bytes as f64 / 1048576.,
        start.elapsed().as_secs_f64()
    );
    let gradient = if round == 1 {
        let batch = Batch::new(&data, &order[..order.len().min(64)], device);
        gradient_probe(&batch, &layout, &w.actor)?
    } else {
        Value::Null
    };
    let parity = no_grad(|| {
        collect_values(
            &mut data,
            &order,
            &layout.view(&w.actor.w),
            &layout.deployed(&w.actor.w)?,
            &critic.view(&w.critic.w),
            device,
        )
    })?;
    let (mean, sd) = data.gae(round == 1)?;
    let mut changes = [0usize; 2];
    let mut advantages = [0f64; 2];
    let mut attempts = 0;
    let mut completed = 0;
    let mut factored = 0;
    for d in &data.decisions {
        let i = (d.flags & 1) as usize;
        changes[i] += 1;
        advantages[i] += d.advantage as f64;
        attempts += usize::from(d.flags & 2 != 0);
        completed += usize::from(d.flags & 4 != 0);
        factored += usize::from(d.flags & 8 != 0);
    }
    let mut epochs = vec![];
    for epoch in 1..=2 {
        reorder(&mut order, round, epoch);
        let run = Epoch {
            data: &data,
            order: &order,
            dev: device,
            actor: &layout,
            critic: &critic,
            initial: &initial_native,
        };
        let mut checks = vec![];
        for attempt in 1..=2 {
            let mut trial = Weights {
                actor: w.actor.trial(),
                critic: w.critic.trial(),
            };
            let [loss, mse, entropy, clip] = run.fit(&mut trial)?;
            let (mean_kl, max_kl, drift) = no_grad(|| run.check(&trial, epoch == 2))?;
            let accepted = mean_kl <= MEAN_LIMIT && max_kl <= STATE_LIMIT;
            checks.push(
                json!({"accepted":accepted,"mean_kl":mean_kl,"max_kl":max_kl,"lr":trial.actor.lr}),
            );
            eprintln!(
                "round {round} PPO epoch {epoch} trial {attempt} lr {:.2e} mean KL {mean_kl:.6} max KL {max_kl:.6} {:.1}s",
                trial.actor.lr,
                start.elapsed().as_secs_f64()
            );
            if accepted {
                epochs.push(json!({"epoch":epoch,"attempts":checks,"actor_loss":loss,"critic_loss":mse,
                                  "entropy":entropy,"clip_fraction":clip,"mean_kl":mean_kl,"max_kl":max_kl,
                                  "kl_from_control":drift,"actor_lr":trial.actor.lr,"critic_lr":trial.critic.lr}));
                w = trial;
                break;
            }
            if attempt == 2 {
                return Err(format!(
                    "PPO trust region exceeded twice in epoch {epoch}: {checks:?}"
                ));
            }
            w.actor.lr *= 0.5;
        }
    }
    let after = layout.view(&w.actor.w);
    if !initial_model["identity.node.0"]
        .narrow(0, 48, 41)
        .equal(&after["identity.node.0"].narrow(0, 48, 41))
    {
        return Err("inactive identity descriptor rows changed".into());
    }
    adam::save(out, &w.actor, &w.critic, round)?;
    let (a, c) = adam::load(out, &initial, &layout, &critic, Tensor::new(), round + 1)?;
    if !a.matches(&w.actor) || !c.matches(&w.critic) {
        return Err("PPO checkpoint round trip".into());
    }
    Ok(
        json!({"round":round,"games":games.len(),"decisions":order.len(),"factors":data.graphs.len(),
        "batch_bytes":batch_bytes,
        "parity":parity,"gradient":gradient,"epochs":epochs,"step":w.actor.step,"mean_advantage":mean,"sd_advantage":sd,
        "attempts":attempts,"completed":completed,"overrides":changes[1],"factored":factored,
        "mean_override_advantage":advantages[1]/changes[1].max(1) as f64,
        "mean_retain_advantage":advantages[0]/changes[0].max(1) as f64,
        "seconds":start.elapsed().as_secs_f64()}),
    )
}

#[cfg(test)]
#[path = "ppo_tests.rs"]
mod tests;
