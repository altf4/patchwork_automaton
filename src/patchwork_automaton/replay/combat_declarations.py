"""Bounded, whole-declaration retry for schema 227 neural playback."""
from collections import deque
from dataclasses import replace
import json

from ..core import Option


DECLARATIONS = {
    'attackers': ('FinishAttackers', 'CancelAttackDeclaration', 'attack_payment'),
    'blockers': ('FinishBlockers', 'CancelBlockDeclaration', 'block_payment'),
}
PICKS = frozenset(('Attack', 'AttackBattle', 'AttackPlaneswalker', 'Block'))
SUBMIT = 'combat:submit_draft'
FALLBACK_STATES = 128


def declaration(raw):
    if raw['decision'] == 'blockers':
        return tuple(sorted(tuple(pair) for pair in raw['blocks']))
    return tuple(sorted((attack['card'], json.dumps(attack['defender'], sort_keys=True))
                        for attack in raw['attack_declarations']))


def finite_actions(view):
    return [(option, option.constraints['action']) for option in view.decision.options
            if option.kind == 'finite']


def fallback_plan(match, raw, finish):
    """Find one engine-admitted finish on a private fork, at bounded cost."""
    visited = set()
    remaining = FALLBACK_STATES

    def find(probe, draft):
        nonlocal remaining
        if remaining == 0:
            return None
        remaining -= 1
        if any(action['kind'] == finish for action in draft['actions']):
            return [dict(kind=finish)]
        key = declaration(draft)
        if key in visited:
            return None
        visited.add(key)
        picks = [action for action in draft['actions'] if action['kind'] in PICKS]
        if not picks:
            return None
        checkpoint = probe.snapshot()
        try:
            for action in picks:
                tail = find(probe, probe.act(draft, action))
                if tail is not None:
                    return [action, *tail]
                if remaining == 0:
                    break
                probe.restore(checkpoint)
                draft = probe.observe(raw['actor'])
        finally:
            probe.drop_snapshot(checkpoint)
        return None

    with match.fork() as fork:
        plan = find(fork.native_game, fork._raw(raw['actor']))
    if plan is None:
        raise RuntimeError(f'RustMage provided no legal {raw["decision"]} fallback within {FALLBACK_STATES} drafts')
    return plan


class CombatDeclarationGuard:
    """Staged edge selection with a single commit boundary and at most one retry."""

    def __init__(self):
        self.window = None
        self.dead_end_block_cancel = False
        self.stats = dict(rejected_finishes=0, dead_end_drafts=0, repeat_drafts_prevented=0,
                          masked_dead_end_blocks=0, payment_rollbacks=0, fallbacks=0,
                          block_windows=0, forced_block_cancels=0)

    def observe(self, raw):
        window = raw['turn'], raw['step']
        if window != self.window:
            self.window = window
            self.rejected = set()
            self.failures = 0
            self.reason = ''
            self.plan = None
            self.payment = None
            self.clear_payment_draft = False
            self.saw_block_prompt = False
        new_block_window = (not self.saw_block_prompt and raw['decision'] == 'blockers'
                            and raw['actor'] == raw['viewer'])
        if new_block_window:
            self.saw_block_prompt = True
            self.stats['block_windows'] += 1
        if self.payment and raw['actor'] == raw['viewer'] and raw['decision'] == self.payment:
            self.payment = None
            self.stats['payment_rollbacks'] += 1
            if self.plan is not None:
                raise RuntimeError('Engine-admitted combat fallback could not complete payment')
            self.failures += 1
            self.reason = 'RustMage rolled back combat payment.'
            self.clear_payment_draft = True
            # Retained mana abilities can change which blockers are available.
            self.rejected.clear()
        return new_block_window

    def _reject(self, picks, cause):
        self.stats[cause] += 1
        self.rejected.add(picks)
        self.failures += 1
        self.reason = 'RustMage did not offer Finish for that declaration.'

    def prepare(self, view, match):
        """Return the learner menu and any engine choice forced by recovery."""
        finish, cancel, _ = DECLARATIONS[view.decision.kind]
        self.dead_end_block_cancel = False
        offered = finite_actions(view)
        by_kind = {action['kind']: option for option, action in offered}
        picks = declaration(view.native)

        if self.clear_payment_draft:
            self.clear_payment_draft = False
            if picks:
                return view, by_kind[cancel]
        if self.failures >= 2:
            if self.plan is None:
                if picks:
                    raise RuntimeError('Combat fallback requires a fresh declaration')
                self.stats['fallbacks'] += 1
                self.plan = deque([dict(kind=finish)] if finish in by_kind
                                  else fallback_plan(match, view.native, finish))
            target = self.plan.popleft()
            return view, next(option for option, action in offered if action == target)

        options = tuple(option for option, action in offered if action['kind'] in PICKS or action['kind'] == finish)
        if view.decision.kind == 'blockers' and self.rejected:
            # Only prune an edge that would recreate an entire known dead end.
            # The same blocker/attacker pair in another draft stays available.
            remaining = tuple(option for option in options
                              if not self._recreates_dead_end(picks, option.constraints['action']))
            if remaining:
                self.stats['masked_dead_end_blocks'] += len(options) - len(remaining)
                options = remaining
        if finish not in by_kind:
            if not options and not picks:
                raise RuntimeError('RustMage provided neither a legal finish nor a combat choice')
            self.dead_end_block_cancel = not options and view.decision.kind == 'blockers'
            if picks in self.rejected and not options:
                self.stats['repeat_drafts_prevented'] += 1
                self.failures = 2
                return view, by_kind[cancel]
            if not options:
                self._reject(picks, 'dead_end_drafts')
                return view, by_kind[cancel]
            # RustMage has already validated the entire block assignment. A
            # missing FinishBlockers leaves only extensions or a forced cancel.
            if view.decision.kind == 'attackers' and picks and picks not in self.rejected:
                options += (Option(SUBMIT, 'finite', finish, {'action': {'kind': finish}}),)
        decision = replace(view.decision, options=options, message=self.reason)
        return view._replace(decision=decision), None

    def _recreates_dead_end(self, picks, action):
        if action['kind'] != 'Block':
            return False
        pair = action['blocker'], action['attacker']
        return tuple(sorted((*picks, pair))) in self.rejected

    def resolve(self, view, option):
        if option.id != SUBMIT:
            return option
        self._reject(declaration(view.native), 'rejected_finishes')
        _, cancel, _ = DECLARATIONS[view.decision.kind]
        return next(o for o, action in finite_actions(view) if action['kind'] == cancel)

    def after_action(self, before, action, updated):
        if self.dead_end_block_cancel:
            self.dead_end_block_cancel = False
            if (action['kind'] != 'CancelBlockDeclaration' or updated['decision'] != 'blockers'
                    or updated['actor'] != before['actor'] or updated['blocks']):
                raise RuntimeError('RustMage did not reset the rejected block declaration')
            self.stats['forced_block_cancels'] += 1
            return True
        kind = before['decision']
        if kind in DECLARATIONS:
            finish, _, payment = DECLARATIONS[kind]
            if action['kind'] == finish and updated.get(payment) is not None:
                self.payment = kind
        return False
