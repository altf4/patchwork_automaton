//! Bounded speculation within a priority window and whole-declaration retry.
//! Guard state is per seat. A sampled world's controller owns a private copy.
use crate::Result;
use rustmage::{
    Action::{self, *},
    AttemptOutcome, Game, Observation, Player, Step,
};
use serde_json::{Value, json};
use std::collections::{HashSet, VecDeque};

fn reference(v: &Observation, x: &Value) -> Value {
    if let Some(n) = x.as_u64() {
        if let Some(o) = v.objects.iter().find(|o| u64::from(o.id) == n) {
            return json!(o.reference);
        }
        return json!({"card":n,"generation":null});
    }
    x.clone()
}

fn announcement(v: &Observation, x: &Value) -> Option<Value> {
    let kind = x["kind"].as_str()?;
    let special = matches!(
        kind,
        "AnnouncePlot"
            | "AnnounceLibraryTopPlot"
            | "AnnounceForetell"
            | "BeginFaceUp"
            | "BeginFaceUpX"
            | "BeginRoomUnlock"
    );
    if !special
        && kind != "PlayGraveyardPermanent"
        && !["Announce", "Activate", "BeginActivate", "Cast", "BeginCast"]
            .iter()
            .any(|s| kind.starts_with(s))
    {
        return None;
    }
    let src = reference(
        v,
        ["card", "object", "source", "grantor"]
            .iter()
            .find_map(|k| x.get(*k))?,
    );
    if src.is_null() {
        return None;
    }
    if x.get("ability").is_some()
        || matches!(
            kind,
            "AnnounceEmbalm"
                | "AnnounceExiledCopyGrant"
                | "AnnounceGrantedMana"
                | "AnnounceRetainedCopyAbility"
                | "AnnounceSelfGrantedAbility"
                | "AnnounceSelfGrantedMana"
                | "AnnounceInheritedAbility"
                | "AnnounceInheritedMana"
                | "ActivateInheritedMana"
        )
    {
        let family = if x.get("ability").is_none() {
            match kind
                .trim_start_matches("Announce")
                .trim_start_matches("Activate")
            {
                "InheritedAbility" | "InheritedMana" => "Inherited",
                name => name,
            }
        } else if kind == "AnnounceAttachedAbility" {
            kind
        } else {
            ""
        };
        let provider = ["grantor", "graveyard", "exiled"].map(|k| reference(v, &x[k]));
        let slot = ["ability", "slot", "grant_timestamp", "acquisition"]
            .iter()
            .find_map(|k| x.get(*k));
        Some(json!(["ability", src, family, provider, slot]))
    } else if special {
        Some(json!([kind, src]))
    } else {
        Some(json!(["spell", src]))
    }
}

#[derive(Clone, Default)]
pub struct Priority {
    window: Option<(u32, Step)>,
    holder: Option<Player>,
    failures: u32,
    failed: Vec<Value>,
    last_failure: Option<u64>,
    resets: Vec<(u64, u32)>,
    origins: Vec<(u64, Value)>,
}

impl Priority {
    pub fn at_root(&self) -> Self {
        Self {
            window: self.window,
            holder: self.holder,
            failures: self.failures,
            failed: self.failed.clone(),
            ..Default::default()
        }
    }
    pub fn clear(&mut self) {
        self.failed.clear();
        self.failures = 0;
    }
    pub fn observe(&mut self, v: &Observation) {
        let window = (v.turn, v.step);
        if self.window != Some(window) {
            self.clear();
            self.window = Some(window);
            self.holder = None;
        }
        if v.decision == "priority" && v.actor != self.holder {
            self.clear();
            self.holder = v.actor;
        }
        if let Some(last) = v.last_attempt_outcome
            && last.player == v.viewer
            && matches!(
                last.outcome,
                AttemptOutcome::Failed | AttemptOutcome::Completed
            )
        {
            let id = last.attempt_id;
            self.resets.retain(|p| p.0 != id);
            let failed = last.outcome == AttemptOutcome::Failed && self.last_failure != Some(id);
            if failed {
                self.last_failure = Some(id);
                self.failures += 1;
            }
            if let Some(i) = self.origins.iter().position(|x| x.0 == id) {
                let (_, origin) = self.origins.swap_remove(i);
                if failed {
                    self.failed.push(origin);
                }
            }
        }
    }
    pub fn record(&mut self, v: &Observation, x: &Value) {
        if x["kind"] == "ResetCostSelection"
            && let Some(t) = &v.attempt
        {
            if let Some(r) = self.resets.iter_mut().find(|r| r.0 == t.attempt_id) {
                r.1 += 1
            } else {
                self.resets.push((t.attempt_id, 1));
            }
        }
        if let Some(key) = announcement(v, x) {
            let id = v.revision + 1;
            self.origins.retain(|(k, _)| {
                v.attempt
                    .as_ref()
                    .is_some_and(|t| *k == t.attempt_id || Some(*k) == t.parent_attempt_id)
            });
            self.origins.push((id, key));
        }
    }
    pub fn filter(&self, v: &Observation, acts: &mut Vec<Action>) -> Result<()> {
        let priority = v.decision == "priority" && v.attempt.is_none();
        if priority && self.failures >= 5 {
            acts.retain(|a| *a == Pass);
            if acts.len() != 1 {
                return Err("missing_guard_pass".into());
            }
        } else if !self.failed.is_empty()
            && (priority
                || v.decision == "resolution_mana"
                || v.attempt.as_ref().is_some_and(|t| t.can_end_mana_window))
        {
            acts.retain(|a| {
                !announcement(v, &json!(a)).is_some_and(|key| self.failed.contains(&key))
            });
        }
        if let Some(t) = &v.attempt
            && self
                .resets
                .iter()
                .any(|&(id, n)| id == t.attempt_id && n >= 3)
            && acts.iter().any(|a| *a != ResetCostSelection)
        {
            acts.retain(|a| *a != ResetCostSelection);
        }
        Ok(())
    }
}

type Draft = Vec<(u32, String)>;
fn draft(v: &Observation) -> Draft {
    let mut d: Draft = if v.decision == "blockers" {
        v.blocks.iter().map(|&(a, b)| (a, b.to_string())).collect()
    } else {
        v.attack_declarations
            .iter()
            .map(|x| (x.card, format!("{:?}", x.defender)))
            .collect()
    };
    d.sort_unstable();
    d
}
fn pick(x: &Action) -> bool {
    matches!(
        x,
        Attack { .. } | AttackPlaneswalker { .. } | AttackBattle { .. } | Block { .. }
    )
}

// This is the existing rules recovery operation after two illegal drafts.
// It tests only the deciding player's own legal declaration extensions,
// stops at Finish, and never evaluates or observes any continuation.
fn recovery(
    g: &Game,
    v: &Observation,
    finish: &Action,
    visited: &mut HashSet<Draft>,
    left: &mut u32,
) -> Option<VecDeque<Action>> {
    if *left == 0 {
        return None;
    }
    *left -= 1;
    if v.actions.contains(finish) {
        return Some(VecDeque::from([finish.clone()]));
    }
    if !visited.insert(draft(v)) {
        return None;
    }
    for x in v.actions.iter().filter(|x| pick(x)) {
        if *left == 0 {
            break;
        }
        let mut probe = g.clone();
        probe.apply(v.viewer, x.clone()).ok()?;
        let next = probe.observe(v.viewer);
        if next.actor == Some(v.viewer)
            && next.decision == v.decision
            && let Some(mut tail) = recovery(&probe, &next, finish, visited, left)
        {
            tail.push_front(x.clone());
            return Some(tail);
        }
    }
    None
}

#[derive(Default, Clone)]
pub struct Combat {
    window: Option<(u32, Step)>,
    rejected: Vec<Draft>,
    failures: u32,
    plan: Option<VecDeque<Action>>,
    waiting: Option<&'static str>,
    clear: bool,
}

impl Combat {
    /// True while the guard, rather than the actor, supplies a recovery line.
    pub(crate) fn recovering(&self) -> bool {
        self.plan.is_some()
    }

    /// After a failed draft or an aborted payment, let the player pick a
    /// smaller subset without offering the same whole declaration again.
    pub(crate) fn fresh_declaration(&self) -> bool {
        self.failures == 0 && !self.recovering()
    }

    pub fn observe(&mut self, v: &Observation) -> Result<()> {
        let w = (v.turn, v.step);
        if self.window != Some(w) {
            *self = Self {
                window: Some(w),
                ..Self::default()
            };
        }
        if self.waiting == Some(v.decision) && v.actor == Some(v.viewer) {
            if self.plan.is_some() {
                return Err("combat_retry_payment".into());
            }
            self.clear = true;
            self.waiting = None;
            self.failures += 1;
            self.rejected.clear();
        }
        Ok(())
    }

    pub fn prepare(&mut self, g: &Game, v: &Observation, acts: &mut Vec<Action>) -> Result<()> {
        let blocking = v.decision == "blockers";
        let (finish, cancel) = if blocking {
            (FinishBlockers, CancelBlockDeclaration)
        } else {
            (FinishAttackers, CancelAttackDeclaration)
        };
        let current = draft(v);
        let forced = |acts: &mut Vec<Action>, x: Action| -> Result<()> {
            if !acts.contains(&x) {
                return Err("combat_recovery_unavailable".into());
            }
            acts.clear();
            acts.push(x);
            Ok(())
        };
        if std::mem::take(&mut self.clear) && !current.is_empty() {
            return forced(acts, cancel);
        }
        if self.failures >= 2 {
            if self.plan.is_none() {
                if !current.is_empty() {
                    return Err("combat_recovery_draft".into());
                }
                let mut left = 128;
                self.plan = recovery(g, v, &finish, &mut HashSet::new(), &mut left);
            }
            return forced(
                acts,
                self.plan
                    .as_mut()
                    .and_then(|p| p.pop_front())
                    .ok_or("no_combat_recovery")?,
            );
        }
        let mut options: Vec<_> = acts
            .iter()
            .filter(|x| pick(x) || **x == finish)
            .cloned()
            .collect();
        if blocking && !self.rejected.is_empty() {
            let allowed = |x: &Action| {
                if let Block { blocker, attacker } = x {
                    let mut d = current.clone();
                    d.push((*blocker, attacker.to_string()));
                    d.sort_unstable();
                    !self.rejected.contains(&d)
                } else {
                    true
                }
            };
            if options.iter().any(allowed) {
                options.retain(allowed);
            }
        }
        if !acts.contains(&finish) {
            if options.is_empty() {
                if current.is_empty() {
                    return Err("no_combat_action".into());
                }
                if self.rejected.contains(&current) {
                    self.failures = 2;
                } else {
                    self.failures += 1;
                    self.rejected.push(current);
                }
                return forced(acts, cancel);
            }
            if !blocking && !current.is_empty() && !self.rejected.contains(&current) {
                // A synthetic submit in the v6 player maps to a real cancel.
                // Never offer this UI control to the planner.
                options.push(finish);
            }
        }
        *acts = options;
        Ok(())
    }

    pub fn resolve(&mut self, v: &Observation, action: Action) -> Action {
        if action == FinishAttackers && !v.actions.contains(&action) {
            self.failures += 1;
            self.rejected.push(draft(v));
            return CancelAttackDeclaration;
        }
        if matches!(action, FinishAttackers | FinishBlockers) {
            self.waiting = Some(v.decision);
        }
        action
    }
}
