//! Bounded-memory traversal of exact numeric and special-payment domains.
//! A legal domain can contain more actions than the concrete engine menu.
use crate::{
    Result,
    actor::Scratch,
    policy::Policy,
    rng::{Rng, normalize},
};
use rustmage::{Action, Mana, ManaPaymentDomain, Observation};
use serde_json::{Value as V, json};

const LIMIT: usize = 129;

/// Verify a policy or search choice against the current public domain, even
/// when RustMage emitted only a few concrete suggestions for that domain.
pub(crate) fn legal(v: &Observation, action: &Action) -> bool {
    if v.actions.contains(action) {
        return true;
    }
    match *action {
        Action::ChooseX { value } => v.x_choice.as_ref().is_some_and(|d| d.contains(value)),
        Action::AllocateTargetAmount { amount } => v
            .target_amount
            .as_ref()
            .is_some_and(|d| (d.minimum..=d.maximum).contains(&amount)),
        Action::ChooseManaLotSpend { amount } => v
            .mana_lot_spend
            .as_ref()
            .is_some_and(|d| d.contains(amount)),
        Action::PayCosts { payment } => {
            v.mana_payment.as_ref().is_some_and(|d| d.contains(payment))
        }
        Action::PayFaceUp { payment }
        | Action::PayRoomUnlock { payment }
        | Action::PayPlot { payment }
        | Action::PayForetell { payment }
        | Action::PayResolutionMana { payment } => v
            .special_mana_payments
            .iter()
            .any(|d| d.action.action(payment) == *action && d.domain.contains(payment)),
        _ => false,
    }
}
enum Values {
    Intervals(Vec<(i128, i128)>),
    Exact(Vec<u32>),
    Payment(ManaPaymentDomain, Vec<Mana>),
}
struct Domain {
    template: V,
    field: &'static str,
    values: Values,
}

fn payments(d: ManaPaymentDomain, k: usize, left: u32, p: &mut Mana, out: &mut Vec<Mana>) {
    if k == 6 {
        if left == 0 {
            out.push(*p)
        }
        return;
    }
    let capacity = (k + 1..6)
        .map(|j| u64::from(d.available[j].saturating_sub(d.required[j])))
        .sum::<u64>();
    let lo = left.saturating_sub(capacity.min(u32::MAX.into()) as u32);
    let hi = left.min(d.available[k].saturating_sub(d.required[k]));
    for x in lo..=hi {
        p[k] = d.required[k] + x;
        payments(d, k + 1, left - x, p, out);
        if out.len() > LIMIT {
            break;
        }
    }
}

fn domains(v: &Observation, spell: bool) -> Vec<Domain> {
    use Values::*;
    let mut out = Vec::new();
    if let Some(d) = &v.x_choice {
        out.push(Domain {
            template: json!({"kind":"ChooseX","value":null}),
            field: "value",
            values: Intervals(
                d.intervals
                    .iter()
                    .map(|r| (r.minimum.into(), r.maximum.into()))
                    .collect(),
            ),
        });
    }
    if let Some(d) = &v.damage_assignment {
        out.push(Domain {
            template: json!({"kind":"AssignDamage","target":d.target,"amount":null}),
            field: "amount",
            values: Intervals(vec![(d.minimum, d.maximum)]),
        });
    }
    if let Some(d) = &v.target_amount {
        out.push(Domain {
            template: json!({"kind":"AllocateTargetAmount","amount":null}),
            field: "amount",
            values: Intervals(vec![(d.minimum.into(), d.maximum.into())]),
        });
    }
    if let Some(d) = &v.source_counter_choice {
        out.push(Domain {
            template: json!({"kind":"ChooseSourceCounterAmount","amount":null}),
            field: "amount",
            values: Intervals(vec![(0, d.maximum.into())]),
        });
    }
    if !spell && let Some(d) = &v.mana_lot_spend {
        out.push(Domain {
            template: json!({"kind":"ChooseManaLotSpend","amount":null}),
            field: "amount",
            values: d
                .values
                .clone()
                .map(Exact)
                .unwrap_or_else(|| Intervals(vec![(d.minimum.into(), d.maximum.into())])),
        });
    }
    let mut add = |mut t: V, d: ManaPaymentDomain| {
        t["payment"] = V::Array(vec![V::Null; 6]);
        let mut p = Vec::new();
        payments(d, 0, d.generic, &mut [0; 6], &mut p);
        out.push(Domain {
            template: t,
            field: "payment",
            values: Payment(d, p),
        });
    };
    if !spell && let Some(d) = v.mana_payment {
        add(json!({"kind":"PayCosts"}), d);
    }
    for d in &v.special_mana_payments {
        add(json!(d.action.action([0; 6])), d.domain);
    }
    out
}

pub struct Draw<'a> {
    pub policy: &'a Policy,
    pub rng: &'a mut Rng,
    pub scratch: &'a mut Scratch,
    pub greedy: bool,
    pub pending: Option<&'a mut crate::trace_rl::Pending>,
}
pub fn select(rng: &mut Rng, y: &[f32], greedy: bool) -> (usize, Vec<f64>) {
    let p = normalize(y, 0.5);
    let j = if greedy {
        (0..y.len())
            .rev()
            .max_by(|&i, &j| y[i].total_cmp(&y[j]))
            .unwrap()
    } else {
        rng.choose(&p)
    };
    (j, p)
}
impl Draw<'_> {
    fn factor(&mut self, v: &Observation, menu: &[V], ctx: V, digits: bool) -> Result<usize> {
        if menu.is_empty() {
            return Err("empty_factor".into());
        }
        if menu.len() == 1 {
            return Ok(0);
        }
        let mut q = self
            .policy
            .features
            .make(&crate::policy::metadata(v, menu), menu)?;
        q["context"]
            .as_object_mut()
            .unwrap()
            .extend(ctx.as_object().unwrap().clone());
        if digits {
            for (i, e) in q["extras"].as_array_mut().unwrap().iter_mut().enumerate() {
                e["digit"] = json!(i);
                e["ordinal"] = json!(i);
            }
        }
        let record = self.policy.codec.encode(
            &serde_json::to_vec(v).unwrap(),
            &serde_json::to_vec(&q).unwrap(),
        )?;
        let y = self.policy.actor.forward(&record, self.scratch);
        if y.len() != menu.len() || !y.iter().all(|z| z.is_finite()) {
            return Err("factor_scores".into());
        }
        let (chosen, probabilities) = select(self.rng, &y, self.greedy);
        if let Some(pending) = &mut self.pending {
            pending.factor(&record, chosen, &probabilities, Some(menu))?;
        }
        Ok(chosen)
    }
    fn integer(
        &mut self,
        v: &Observation,
        d: &Domain,
        lo: i128,
        hi: i128,
        color: Option<usize>,
    ) -> Result<i128> {
        if lo == hi {
            return Ok(lo);
        }
        if hi < lo || lo < 0 {
            return Err("bad_interval".into());
        }
        let max = hi - lo;
        let mut context = json!({});
        if let Some(i) = color {
            context = json!({"minimum":lo,"maximum":hi,"group_index":i,"selected_count":i});
        }
        let action = |n: i128| {
            let mut t = d.template.clone();
            if let Some(i) = color {
                t["payment"][i] = json!(n);
            } else {
                t[d.field] = json!(n);
            }
            t
        };
        if max < LIMIT as i128 {
            let q = (lo..=hi).map(action).collect::<Vec<_>>();
            return Ok(lo + self.factor(v, &q, context, false)? as i128);
        }
        let digits = max.ilog10() + 1;
        let mut prefix = 0i128;
        for i in 0..digits {
            let place = 10i128.pow(digits - i - 1);
            let highest = (max / place - prefix * 10).min(9);
            let menu = (0..=highest).map(action).collect::<Vec<_>>();
            let mut c = json!({"number_digit":true,"minimum":lo,"maximum":hi,"prefix":prefix,"remaining_digits":digits-i,"position":i});
            c.as_object_mut()
                .unwrap()
                .extend(context.as_object().unwrap().clone());
            prefix = prefix * 10 + self.factor(v, &menu, c, true)? as i128;
        }
        Ok(lo + prefix)
    }
    fn factored(&mut self, v: &Observation, mut d: Domain) -> Result<Action> {
        match &d.values {
            Values::Intervals(r) => {
                let menu: Vec<_> = r.iter().map(|(lo, _)| d.with(json!(lo))).collect();
                let (lo, hi) = r[self.factor(v, &menu, json!({}), false)?];
                d.template[d.field] = json!(self.integer(v, &d, lo, hi, None)?);
            }
            Values::Exact(numbers) => {
                let menu: Vec<_> = numbers.iter().map(|i| d.with(json!(i))).collect();
                d.template = menu[self.factor(v, &menu, json!({}), false)?].clone();
            }
            Values::Payment(m, _) => {
                let mut rem = m.generic;
                for i in 0..6 {
                    let cap = (i + 1..6)
                        .map(|j| m.available[j].saturating_sub(m.required[j]))
                        .fold(0, u32::saturating_add);
                    let lo = m.required[i] + rem.saturating_sub(cap);
                    let hi = m.available[i].min(m.required[i].saturating_add(rem));
                    let x = self.integer(v, &d, lo.into(), hi.into(), Some(i))? as u32;
                    d.template["payment"][i] = json!(x);
                    rem -= x - m.required[i];
                }
                if rem != 0 {
                    return Err("incomplete_special_payment".into());
                }
            }
        }
        to_action(d.template)
    }
}

fn to_action(t: V) -> Result<Action> {
    serde_json::from_value(t).map_err(|e| format!("numeric action: {e}"))
}
impl Domain {
    fn with(&self, x: V) -> V {
        let mut t = self.template.clone();
        t[self.field] = x;
        t
    }
    fn large(&self) -> bool {
        match &self.values {
            Values::Payment(_, p) => p.len() > LIMIT,
            Values::Exact(x) => x.len() > LIMIT,
            Values::Intervals(r) => {
                r.iter()
                    .map(|(lo, hi)| hi.saturating_sub(*lo).saturating_add(1))
                    .fold(0, i128::saturating_add)
                    > LIMIT as i128
            }
        }
    }
}

/// True means a policy decision was already drawn through several factors.
/// It counts as one decision but never as a one-candidate search root.
pub fn expand(
    v: &Observation,
    spell: bool,
    actions: &mut Vec<Action>,
    draw: &mut Draw,
    expanded: bool,
) -> Result<bool> {
    let mut ds = domains(v, spell);
    if ds.iter().any(Domain::large) && !(expanded && crate::world::searchable(v)) {
        let mut q: Vec<V> = actions
            .iter()
            .map(|a| json!(a))
            .filter(|x| !ds.iter().any(|d| d.template["kind"] == x["kind"]))
            .collect();
        let n = q.len();
        q.extend(ds.iter().map(|d| d.template.clone()));
        let i = draw.factor(v, &q, json!({}), false)?;
        actions.clear();
        actions.push(if i < n {
            to_action(q.swap_remove(i))?
        } else {
            draw.factored(v, ds.swap_remove(i - n))?
        });
        return Ok(true);
    }
    for d in ds {
        let mut push = |n: V| -> Result<()> {
            let act = to_action(d.with(n))?;
            if !actions.contains(&act) {
                actions.push(act);
            }
            Ok(())
        };
        match &d.values {
            Values::Intervals(r) => {
                for &(lo, hi) in r {
                    // Keep a scorable menu even for very large X. Retain the
                    // engine's suggestions and include both legal endpoints.
                    let span = hi - lo;
                    let steps = span.min((LIMIT - 1) as i128);
                    for i in 0..=steps {
                        let n = lo
                            + (span / steps.max(1)) * i
                            + (span % steps.max(1)) * i / steps.max(1);
                        push(json!(n))?;
                    }
                }
            }
            Values::Exact(x) => {
                for n in x {
                    push(json!(n))?;
                }
            }
            Values::Payment(_, p) => {
                for n in p {
                    push(json!(n))?;
                }
            }
        }
    }
    Ok(false)
}
