//! V6 automatic spell payments. Both real dispatch and imagined games enter
//! here before constructing a policy menu. Every successful native plan is one
//! transaction. No partial commit, inference, tree node, or horizon inside it.
use crate::Result;
use rustmage::{
    Action::{self, *},
    AttemptStage, AutoTapOptions, AutoTapStatus, CastCostClause, Game, Mana, ManaPaymentDomain,
    Observation, StackKind,
};
use std::cmp::Reverse;

pub fn is_source(a: &Action) -> bool {
    matches!(
        a,
        TapMana { .. }
            | TapGrantedMana { .. }
            | AnnounceGrantedMana { .. }
            | AnnounceGrantedManaTemplate { .. }
            | AnnounceSelfGrantedMana { .. }
            | AnnounceGraveyardBorrowedMana { .. }
            | ActivateGraveyardBorrowedMana { .. }
            | AnnounceBorrowedMana { .. }
            | ActivateBorrowedMana { .. }
            | AnnounceInheritedMana { .. }
            | ActivateInheritedMana { .. }
            | AnnounceMana { .. }
            | ActivateMana { .. }
    )
}

fn contributor(a: &Action) -> Option<(u32, Option<usize>)> {
    match a {
        ChooseConvoker {
            object,
            contribution,
        } => {
            let c = match contribution {
                rustmage::ConvokeContribution::White => Some(0),
                rustmage::ConvokeContribution::Blue => Some(1),
                rustmage::ConvokeContribution::Black => Some(2),
                rustmage::ConvokeContribution::Red => Some(3),
                rustmage::ConvokeContribution::Green => Some(4),
                _ => None,
            };
            Some((object.card, c))
        }
        ChooseImproviser { object }
        | ChooseDelver { object }
        | ChooseWaterbender { object }
        | ChooseCreatureTapPayment { object } => Some((object.card, None)),
        _ => None,
    }
}

// Order is strategic if another unpaid material clause could go first.
pub fn funding(v: &Observation, a: &Action) -> bool {
    if let ChooseCastCost { clause } = a {
        return v
            .cast_costs
            .as_ref()
            .and_then(|c| c.clauses.get(*clause as usize))
            .is_some_and(|c| c.clause == CastCostClause::Mana)
            && !v
                .actions
                .iter()
                .any(|x| matches!(x,ChooseCastCost{clause:i} if i!=clause));
    }
    is_source(a)
        || contributor(a).is_some()
        || matches!(
            a,
            BeginConvoke
                | BeginImprovise
                | BeginDelve
                | BeginWaterbend
                | BeginCreatureTapPayment
                | ChooseMana { .. }
                | PayCosts { .. }
                | ChooseManaLotSpend { .. }
                | ChooseManaRollback { .. }
                | EndManaWindow
                | SubmitAttempt
                | BeginOrderedCosts
                | ResetCostSelection
        )
}

fn payment(domain: &ManaPaymentDomain) -> Result<Action> {
    let mut paid = domain.required;
    let mut left = domain.generic;
    let mut order = [0, 1, 2, 3, 4, 5];
    order.sort_by_key(|&i| Reverse((i == 5, domain.available[i].saturating_sub(paid[i]))));
    for i in order {
        let add = domain.available[i]
            .checked_sub(paid[i])
            .ok_or("unpayable color")?
            .min(left);
        paid[i] += add;
        left -= add;
    }
    if left > 0 {
        return Err("unpayable generic".into());
    }
    Ok(PayCosts { payment: paid })
}

type Route = (Option<u64>, Option<u64>, Option<Mana>);
fn route(a: &Action) -> Route {
    // The fallback is rare. Use the stable wire schema for the many different
    // granted/borrowed/inherited variants. No enumeration in the fast path.
    let j = serde_json::to_value(a).unwrap();
    (
        j["card"].as_u64().or_else(|| j["source"]["card"].as_u64()),
        j["ability"].as_u64().or_else(|| j["slot"].as_u64()),
        serde_json::from_value(j["production"].clone()).ok(),
    )
}
fn rank(v: &Observation, x: &Action, required: Mana, pool: Mana) -> (u64, bool, bool, bool, i64) {
    let (source, _, output) = route(x);
    let mut out = output.unwrap_or_default();
    if let TapMana { .. } = x
        && let Some(o) = v.objects.iter().find(|o| Some(o.id as u64) == source)
        && let Some(k) = ["Plains", "Island", "Swamp", "Mountain", "Forest", "Wastes"]
            .iter()
            .position(|&s| s == o.card.name())
    {
        out[k] = 1;
    }
    let need = (0..6)
        .map(|i| u64::from(required[i].saturating_sub(pool[i]).min(out[i])))
        .sum();
    let direct = matches!(
        x,
        TapMana { .. }
            | TapGrantedMana { .. }
            | ActivateMana { .. }
            | ActivateGraveyardBorrowedMana { .. }
            | ActivateBorrowedMana { .. }
            | ActivateInheritedMana { .. }
    );
    let spent = match x {
        ActivateMana { payment, .. }
        | ActivateGraveyardBorrowedMana { payment, .. }
        | ActivateBorrowedMana { payment, .. }
        | ActivateInheritedMana { payment, .. } => payment.iter().map(|i| i64::from(*i)).sum(),
        _ => 0,
    };
    let tap = matches!(x, TapMana { .. });
    let gain = out
        .into_iter()
        .map(i64::from)
        .sum::<i64>()
        .max(i64::from(tap))
        - spent;
    (need, gain > 0, tap, direct, gain)
}

/// Only the owner of the current simulated attempt sees these fields.
#[derive(Default, Clone)]
pub struct Payment {
    root: Option<u64>,
    lineage: Vec<u64>,
    attempted: Vec<Route>,
    target: Option<Mana>,
    cast_start: Option<u64>,
    // Read only by the optional replay observer, after the transaction.
    #[cfg(feature = "attack-audit")]
    pub(crate) audit_sources: Vec<u32>,
}

#[derive(Clone, Copy, Debug)]
pub struct Span {
    pub steps: u32,
    pub native: bool,
}

impl Payment {
    pub fn record(&mut self, kind: &str, revision: u64) {
        if matches!(
            kind,
            "AnnounceCast"
                | "BeginCast"
                | "Cast"
                | "PlayGraveyardPermanent"
                | "CastExiledDuringResolution"
                | "CastFreeDuringResolution"
                | "AnnounceCounterGraveyard"
                | "AnnounceGraveyardAdditionalCosts"
                | "AnnounceGraveyardFinality"
                | "AnnounceSourceGraveyard"
                | "AnnounceSelectedOutsidePermanent"
                | "AnnounceGraveyardPaid"
                | "AnnounceGraveyardWithLife"
                | "AnnounceSelfGraveyardWithCounter"
                | "AnnounceLinkedFree"
                | "AnnounceLinkedPaid"
                | "AnnounceLinkedWaterbend"
                | "AnnounceLinkedExileCounterCost"
                | "AnnounceGraveyardBack"
                | "AnnounceGraveyardRoom"
                | "AnnounceFree"
                | "AnnounceFreeCounterGraveyard"
                | "AnnounceFreeGraveyardAdditionalCosts"
                | "AnnounceFreeGraveyardPermanent"
                | "AnnounceExileFree"
                | "AnnounceFreeFromPermission"
                | "AnnounceGrantedFlashback"
                | "AnnounceGrantedZeroFlashback"
                | "AnnounceGrantedFixedFlashback"
                | "AnnounceExile"
                | "AnnounceTaxedExile"
                | "AnnounceExileLife"
                | "AnnounceExileForZero"
                | "AnnounceCastWithManaAlternative"
                | "AnnounceCastWithEvidenceAlternative"
                | "AnnounceLibraryLife"
                | "AnnounceLibraryTop"
                | "AnnounceAirbend"
                | "AnnounceFlashSurcharge"
                | "AnnounceGraveyardFlashSurcharge"
                | "AnnounceWarp"
                | "AnnounceGrantedWarp"
                | "AnnounceDisguise"
                | "AnnounceLinkedAlternative"
                | "AnnounceDisguiseGraveyard"
                | "AnnounceSneak"
                | "AnnounceAdventure"
                | "AnnounceWebSlinging"
                | "AnnounceBeamMeUp"
                | "AnnounceOmen"
                | "AnnounceRoom"
                | "AnnounceSplit"
                | "AnnounceBack"
                | "AnnounceForetold"
                | "AnnouncePlotted"
                | "AnnouncePlottedFace"
                | "AnnounceFlashback"
                | "AnnounceHarmonize"
                | "AnnounceGrantedHarmonize"
                | "AnnounceMayhem"
                | "AnnounceGrantedMayhem"
        ) {
            self.cast_start = Some(revision + 1);
        }
    }
    pub fn observe(&mut self, v: &Observation) {
        let Some(t) = v.attempt.as_ref().filter(|t| t.player == v.viewer) else {
            self.root = None;
            self.lineage.clear();
            self.target = None;
            self.attempted.clear();
            return;
        };
        if t.parent_attempt_id.is_none() && self.root != Some(t.attempt_id) {
            self.root = None;
            self.lineage.clear();
            self.target = None;
            self.attempted.clear();
            if self.cast_start == Some(t.attempt_id)
                || v.announcing
                    .as_ref()
                    .is_some_and(|a| a.kind == StackKind::Spell && Some(a.id) == t.context)
            {
                self.root = Some(t.attempt_id);
                self.lineage.push(t.attempt_id);
            }
        } else if t
            .parent_attempt_id
            .is_some_and(|id| self.lineage.contains(&id))
            && !self.lineage.contains(&t.attempt_id)
        {
            self.lineage.push(t.attempt_id);
        }
    }
    pub fn owns(&self, v: &Observation) -> bool {
        v.attempt
            .as_ref()
            .is_some_and(|a| a.player == v.viewer && self.lineage.contains(&a.attempt_id))
    }
    pub fn advance(
        &mut self,
        g: &mut Game,
        v: &Observation,
        remaining: u32,
    ) -> Result<Option<Span>> {
        #[cfg(feature = "attack-audit")]
        self.audit_sources.clear();
        if !self.owns(v) {
            return Ok(None);
        }
        if remaining == 0 {
            return Err("step_limit".into());
        }
        let t = v.attempt.as_ref().unwrap();
        let window = t.locked_cost.is_some()
            && matches!(t.stage, AttemptStage::GenerateMana | AttemptStage::PayCosts);
        if v.decision == "pay_costs" && window && v.payment_request.is_some() && t.context.is_some()
        {
            let options = AutoTapOptions::default();
            // The native call plans and commits on its own fork. A cheap
            // copy-on-write handle also guards our primitive-step budget,
            // without running the autotapper twice near a rollout limit.
            let mut staged = g.clone();
            let plan = staged
                .auto_pay_mana(v.viewer, v.revision, t.attempt_id, &options)
                .map_err(|_| "payment_execution")?;
            let steps = u32::try_from(plan.actions.len()).map_err(|_| "payment_length")?;
            if steps > remaining {
                return Err("payment_step_limit".into());
            }
            if plan.revision != v.revision
                || plan.attempt_id != t.attempt_id
                || matches!(plan.status, AutoTapStatus::Completed | AutoTapStatus::Paid)
                    != (steps > 0)
                || staged.revision() != v.revision + u64::from(steps)
            {
                return Err("payment_contract".into());
            }
            if steps != 0 {
                #[cfg(feature = "attack-audit")]
                self.audit_sources.extend(
                    plan.actions
                        .iter()
                        .filter(|x| is_source(x))
                        .filter_map(|x| u32::try_from(route(x).0?).ok()),
                );
                *g = staged;
                return Ok(Some(Span {
                    steps,
                    native: true,
                }));
            }
        }
        if let Some(a) = self.fallback(v, window)? {
            if !funding(v, &a) {
                return Err("payment_claimed_strategy".into());
            }
            #[cfg(feature = "attack-audit")]
            if is_source(&a)
                && let Some(id) = route(&a).0
            {
                self.audit_sources.push(id as u32);
            }
            g.apply(v.viewer, a).map_err(|_| "payment_fallback")?;
            if g.revision() != v.revision + 1 {
                return Err("payment_revision".into());
            }
            return Ok(Some(Span {
                steps: 1,
                native: false,
            }));
        }
        Ok(None)
    }

    /// Recreate one controller action from the pre-dispatch controller for
    /// offline replays. A native span is repeated by the native autotapper.
    pub(crate) fn recorded_fallback(mut self, v: &Observation) -> Result<Action> {
        self.observe(v);
        if !self.owns(v) {
            return Err("missing payment attempt".into());
        }
        let t = v.attempt.as_ref().ok_or("absent payment context")?;
        let window = t.locked_cost.is_some()
            && matches!(t.stage, AttemptStage::GenerateMana | AttemptStage::PayCosts);
        self.fallback(v, window)?
            .ok_or_else(|| "missing payment action".into())
    }
    fn fallback(&mut self, v: &Observation, window: bool) -> Result<Option<Action>> {
        let acts = &v.actions;
        let t = v.attempt.as_ref().unwrap();
        if let Some(x) = acts
            .iter()
            .find(|a| matches!(a, ChooseManaRollback { keep: false }))
            .or_else(|| {
                acts.iter()
                    .rfind(|a| matches!(a, ChooseManaRollback { .. }))
            })
        {
            return Ok(Some(x.clone()));
        }
        if let Some(d) = &v.mana_lot_spend {
            return Ok(Some(ChooseManaLotSpend {
                amount: d
                    .values
                    .as_ref()
                    .and_then(|l| l.last())
                    .copied()
                    .unwrap_or(d.maximum),
            }));
        }
        if let Some(amount) = acts
            .iter()
            .filter_map(|a| {
                if let ChooseManaLotSpend { amount } = a {
                    Some(*amount)
                } else {
                    None
                }
            })
            .max()
        {
            return Ok(Some(ChooseManaLotSpend { amount }));
        }
        if let Some(d) = &v.mana_payment {
            return Ok(Some(payment(d)?));
        }
        if let Some(x) = acts.iter().rfind(|a| matches!(a, PayCosts { .. })) {
            return Ok(Some(x.clone()));
        }

        let (required, generic) = v
            .payment_request
            .as_ref()
            .map(|p| (p.required, p.generic))
            .or_else(|| t.locked_cost.map(|c| (c.colored, c.generic)))
            .unwrap_or_default();
        let pool = v.players[v.viewer.index()].mana;
        if let Some(x) = acts
            .iter()
            .rev()
            .filter(|x| matches!(x, ChooseMana { .. }))
            .max_by_key(|x| rank(v, x, self.target.unwrap_or(required), pool))
        {
            return Ok(Some(x.clone()));
        }
        if Some(t.attempt_id) == self.root && t.locked_cost.is_some() {
            self.target = Some(required);
        }
        let total = |x: Mana| x.into_iter().map(u64::from).sum::<u64>();
        let short = (0..6).any(|i| required[i] > pool[i])
            || total(pool) < total(required) + u64::from(generic);
        if window
            && !t.mana_window_closed
            && (short || v.decision == "pay_costs")
            && let Some(x) = acts
                .iter()
                .rev()
                .filter(|x| is_source(x) && !self.attempted.contains(&route(x)))
                .max_by_key(|x| rank(v, x, required, pool))
        {
            self.attempted.push(route(x));
            return Ok(Some(x.clone()));
        }
        let cost = v
            .convoke_choice
            .as_ref()
            .map(|c| c.remaining.colored)
            .unwrap_or(required);
        if let Some((x, _)) = acts
            .iter()
            .rev()
            .filter_map(|x| Some((x, contributor(x)?)))
            .max_by_key(|(_, (id, color))| {
                let gap = color.map_or(0, |i| cost[i].saturating_sub(pool[i]));
                let choices = acts
                    .iter()
                    .filter(|a| contributor(a).is_some_and(|p| p.0 == *id))
                    .count();
                (gap, Reverse(choices))
            })
        {
            return Ok(Some(x.clone()));
        }
        if acts.iter().any(|x| *x != Concede && !funding(v, x))
            || v.x_choice.is_some()
            || v.target_amount.is_some()
            || v.source_counter_choice.is_some()
            || v.damage_assignment.is_some()
        {
            return Ok(None);
        }
        let order = |x: &Action| match x {
            BeginConvoke => 0,
            BeginImprovise => 1,
            BeginDelve => 2,
            BeginWaterbend => 3,
            BeginCreatureTapPayment => 4,
            ChooseCastCost { .. } => 5,
            BeginOrderedCosts => 6,
            EndManaWindow => 7,
            SubmitAttempt => 8,
            ResetCostSelection => 9,
            _ => 10,
        };
        Ok(acts
            .iter()
            .rev()
            .filter(|x| order(x) < 10)
            .min_by_key(|x| order(x))
            .cloned())
    }
}
