//! Shortlist in baseline-first order with deterministic policy tie breaks.
use crate::play::Menu;
use rustmage::{Action, Observation};
use serde_json::{Value, json};

pub fn top(m: &Menu, n: usize) -> Vec<usize> {
    shortlist(m, n, true)
}

pub fn within_steps(m: &Menu, n: usize, steps: u32) -> crate::Result<Vec<usize>> {
    let fits = m
        .attack_all
        .as_ref()
        .is_none_or(|plan| steps == 0 || plan.cards.len() < steps as usize);
    if !fits && m.is_all(m.base) {
        return Err("rollout_step_limit".into());
    }
    Ok(shortlist(m, n, fits))
}

fn shortlist(m: &Menu, n: usize, include_all: bool) -> Vec<usize> {
    let mut ids = vec![m.base];
    if n > 1
        && let Some(j) = m.actions.iter().position(|x| {
            matches!(
                x,
                Action::Pass | Action::FinishAttackers | Action::FinishBlockers
            )
        })
        && j != m.base
    {
        ids.push(j);
    }
    // Reserve a root slot for the complete attack, even when the old
    // policy gives this new option a low prior. Respect the width cap.
    if include_all && ids.len() < n && m.attack_all.is_some() && !m.is_all(m.base) {
        ids.push(m.actions.len());
    }
    let mut ranked: Vec<_> = (0..m.actions.len())
        .filter(|i| {
            !ids.contains(i)
                && (strategic(&m.actions[*i])
                    || m.expanded && crate::payment::is_source(&m.actions[*i]))
        })
        .collect();
    let cmp = |&i: &usize, &j: &usize| {
        m.prior[j].total_cmp(&m.prior[i]).then_with(|| {
            serde_json::to_vec(&m.actions[i])
                .unwrap()
                .cmp(&serde_json::to_vec(&m.actions[j]).unwrap())
        })
    };
    let k = n.saturating_sub(ids.len());
    if k < ranked.len() {
        ranked.select_nth_unstable_by(k, cmp);
        ranked.truncate(k);
    }
    ranked.sort_unstable_by(cmp);
    ids.extend(ranked);
    ids
}

pub fn best(q: &[f64], prior: &[f64]) -> usize {
    let mut winner = 0;
    for i in 1..q.len() {
        if q[i] > q[winner] || q[i] == q[winner] && winner != 0 && prior[i] > prior[winner] {
            winner = i;
        }
    }
    winner
}

pub fn meaningful(m: &Menu) -> bool {
    m.factored
        || m.expanded && m.actions.len() > 1
        || m.actions
            .iter()
            .filter(|x| !crate::payment::is_source(x))
            .nth(1)
            .is_some()
}

pub fn strategic(x: &Action) -> bool {
    !crate::payment::is_source(x)
        && !matches!(
            x,
            Action::Pass | Action::CancelBlockDeclaration | Action::CancelAttackDeclaration
        )
}
pub fn label(v: &Observation, x: &Action) -> String {
    let t = json!(x);
    let k = t["kind"].as_str().unwrap();
    let src = ["card", "object", "source", "blocker"]
        .iter()
        .find_map(|key| t.get(*key));
    let id = src.and_then(|y| y.as_u64().or_else(|| y["card"].as_u64()));
    let card = id.and_then(|n| v.objects.iter().find(|o| u64::from(o.id) == n));
    if let Some(o) = card {
        let name = if v
            .face_down_permanents
            .iter()
            .any(|f| f.object == o.reference)
        {
            "face down"
        } else {
            o.card.name()
        };
        if let Some(defender) = t
            .get("attacker")
            .and_then(Value::as_u64)
            .and_then(|n| v.objects.iter().find(|o| o.id as u64 == n))
        {
            return format!("{k} {name} against {}", defender.card.name());
        }
        format!("{k} {name}")
    } else {
        k.into()
    }
}

/// Seek meaningful combat, proactive plays and opposing responses.
pub fn tactical(v: &Observation, m: &Menu) -> bool {
    if matches!(v.decision, "attackers" | "blockers") {
        return true;
    }
    m.actions
        .iter()
        .any(|x| strategic(x) && !matches!(x, Action::PlayLand { .. }))
        && !matches!(m.actions.get(m.base), Some(Action::PlayLand { .. }))
        && (v.active == v.viewer
            || !v.stack.is_empty()
            || matches!(
                v.step,
                rustmage::Step::Attackers | rustmage::Step::Blockers | rustmage::Step::End
            ))
}
