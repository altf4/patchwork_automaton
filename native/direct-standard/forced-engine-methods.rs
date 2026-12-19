    /// Current turn without constructing a player observation.
    pub fn turn_number(&self) -> u32 {
        self.state.turn
    }

    /// Return a provably unique non-concession action, without an observation.
    /// This is opt-in: callers must already exclude conceding from their policy.
    /// Numeric prompts conservatively remain external because their concrete
    /// action menu can contain representatives of a larger parametric domain.
    /// The returned action must still be applied through the normal checked API.
    pub fn forced_action(&self) -> Option<Action> {
        let mut only = None;
        let mut multiple = false;
        self.visit_actions(|action| {
            if action == Action::Concede {
                return false;
            }
            match &only {
                None => only = Some(action),
                Some(first) if *first == action => {}
                Some(_) => {
                    multiple = true;
                    return true;
                }
            }
            false
        });
        if multiple {
            return None;
        }
        let action = only?;
        if matches!(
            action,
            Action::ChooseX { .. }
                | Action::AssignDamage { .. }
                | Action::AllocateTargetAmount { .. }
                | Action::ChooseSourceCounterAmount { .. }
                | Action::ChooseManaLotSpend { .. }
                | Action::PayCosts { .. }
        ) {
            return None;
        }
        Some(action)
    }
