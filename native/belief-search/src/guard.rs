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

// A resolving spell can offer a cast again after RustMage rolls back a failed
// attempt. Only compare offers seen by this seat. The revision and attempt
// receipt advance on rollback even when every game choice is unchanged.
#[derive(Clone)]
struct ResolutionCasts {
    offer: Vec<u8>,
    pending: Option<(u64, Value)>,
    failed: Vec<Value>,
}

impl ResolutionCasts {
    fn key(v: &Observation) -> Vec<u8> {
        let mut offer = v.clone();
        offer.revision = 0;
        offer.last_attempt_outcome = None;
        serde_json::to_vec(&offer).expect("serializable cast offer")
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
    resolution: Option<Box<ResolutionCasts>>,
}

impl Priority {
    pub fn at_root(&self) -> Self {
        Self {
            window: self.window,
            holder: self.holder,
            failures: self.failures,
            failed: self.failed.clone(),
            resolution: self.resolution.clone(),
            ..Default::default()
        }
    }
    pub fn clear(&mut self) {
        self.resolution = None;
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
        if v.decision == "resolution_casts"
            && let Some(casts) = &mut self.resolution
        {
            if casts.offer != ResolutionCasts::key(v) {
                self.resolution = None;
            } else if let Some((id, action)) = casts.pending.take()
                && let Some(last) = v.last_attempt_outcome
                && last.player == v.viewer
                && last.attempt_id == id
                && last.outcome == AttemptOutcome::Failed
            {
                casts.failed.push(action);
            }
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
        if v.decision == "resolution_casts" {
            if x["kind"] == "FinishResolutionCasts" {
                self.resolution = None;
            } else {
                let casts = self.resolution.get_or_insert_with(|| {
                    Box::new(ResolutionCasts {
                        offer: ResolutionCasts::key(v),
                        pending: None,
                        failed: Vec::new(),
                    })
                });
                // The ordinary announcement key merges different faces and
                // alternative costs. Here only the exact failed action is spent.
                casts.pending = Some((v.revision + 1, x.clone()));
            }
            return;
        }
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
        if v.decision == "resolution_casts"
            && let Some(casts) = &self.resolution
            && acts.contains(&FinishResolutionCasts)
        {
            acts.retain(|x| *x == FinishResolutionCasts || !casts.failed.contains(&json!(x)));
        }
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

#[cfg(test)]
mod tests {
    use super::*;
    use rustmage::{Card, Config, DeckRules, Player::P0};

    // Spend all four Mountains to cast Chandra. Her first +1 then offers
    // Way of the Pyromancer from exile, with no mana left to pay for it.
    fn chandra_offer() -> Game {
        let land = Card::from_name("Mountain").unwrap();
        let chandra = Card::from_name("Chandra, Torch of Defiance").unwrap();
        let mut deck = vec![Card::from_name("Way of the Pyromancer").unwrap(); 11];
        deck[..4].fill(land);
        deck[4] = chandra;
        let mut game = Game::new_with_proposal_affordability(Config {
            decks: [deck, vec![land; 12]],
            seed: 0,
            starting_player: P0,
            deck_rules: DeckRules::Freeform,
        })
        .unwrap();
        for _ in 0..200 {
            let actor = game.actor().unwrap();
            let v = game.observe(actor);
            if v.decision == "resolution_casts" {
                assert_eq!(actor, P0);
                return game;
            }
            let x = v
                .actions
                .iter()
                .min_by_key(|a| match a {
                    Keep | FinishOpeningHand | FinishAttackers | FinishBlockers => 0,
                    PlayLand { .. } | PayCosts { .. } => 1,
                    Activate { ability: 0, .. } => 2,
                    AnnounceCast { card }
                        if v.objects.iter().any(|o| o.id == *card && o.card == chandra) =>
                    {
                        3
                    }
                    Pass => 4,
                    TapMana { .. } => 5,
                    _ => 6,
                })
                .unwrap()
                .clone();
            game.apply(actor, x).unwrap();
        }
        panic!("never got a resolution offer");
    }

    fn failed_cast() -> (Game, Priority, Action) {
        let mut g = chandra_offer();
        let mut priority = Priority::default();
        let offer = g.observe(P0);
        let cast = offer
            .actions
            .iter()
            .find(|a| matches!(a, CastExiledDuringResolution { .. }))
            .unwrap()
            .clone();
        for x in [cast.clone(), EndManaWindow, SubmitAttempt] {
            let v = g.observe(P0);
            priority.observe(&v);
            priority.record(&v, &json!(x));
            g.apply(P0, x).unwrap();
        }
        let v = g.observe(P0);
        assert_eq!(v.decision, "resolution_casts");
        assert_eq!(
            v.last_attempt_outcome.unwrap().outcome,
            AttemptOutcome::Failed
        );
        assert!(v.actions.contains(&cast));
        (g, priority, cast)
    }

    #[test]
    fn chandra_cannot_repeat_a_failed_cast_in_the_same_offer() {
        let (mut g, mut priority, _) = failed_cast();
        let v = g.observe(P0);
        priority.observe(&v);
        let mut actions = v.actions.clone();
        actions.retain(|a| *a != Concede); // Same menu as the pilot.
        priority.filter(&v, &mut actions).unwrap();
        assert_eq!(actions, [FinishResolutionCasts]);
        g.apply(P0, FinishResolutionCasts).unwrap();
        assert_eq!(g.observe(P0).decision, "priority");
    }

    #[test]
    fn only_the_failed_cast_is_removed_in_live_and_sampled_play() {
        let (g, mut priority, cast) = failed_cast();
        let v = g.observe(P0);
        let CastExiledDuringResolution { object, face } = cast.clone() else {
            unreachable!()
        };
        let free = CastFreeDuringResolution { object, face };
        let mut other = object;
        other.card += 1;
        let other_cast = CastExiledDuringResolution {
            object: other,
            face,
        };
        priority.observe(&v);
        for guard in [&priority, &priority.at_root()] {
            let mut actions = vec![
                cast.clone(),
                free.clone(),
                other_cast.clone(),
                FinishResolutionCasts,
            ];
            guard.filter(&v, &mut actions).unwrap();
            assert_eq!(
                actions,
                [free.clone(), other_cast.clone(), FinishResolutionCasts]
            );
        }
        priority.record(&v, &json!(FinishResolutionCasts));
        let mut actions = v.actions.clone();
        priority.filter(&v, &mut actions).unwrap();
        assert!(actions.contains(&cast));
    }

    #[test]
    fn a_new_mana_pool_or_unrelated_receipt_keeps_the_cast() {
        let (g, priority, cast) = failed_cast();
        let mut more_mana = g.observe(P0);
        more_mana.players[P0.index()].mana[3] += 1;
        let mut unrelated = g.observe(P0);
        unrelated.last_attempt_outcome.as_mut().unwrap().attempt_id += 1;
        let mut completed = g.observe(P0);
        completed.last_attempt_outcome.as_mut().unwrap().outcome = AttemptOutcome::Completed;
        for v in [more_mana, unrelated, completed] {
            let mut guard = priority.clone();
            guard.observe(&v);
            let mut actions = v.actions.clone();
            guard.filter(&v, &mut actions).unwrap();
            assert!(actions.contains(&cast));
        }
    }
}
