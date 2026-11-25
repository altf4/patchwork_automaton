"""Use PR 687 rollback receipts to bound speculation in neural playback."""
from dataclasses import replace

from .runtime_227 import RUNTIME_SCHEMA


DEFAULT_FAILURE_BUDGET = 5

_UNNUMBERED_ABILITIES = frozenset({
    'AnnounceEmbalm', 'AnnounceExiledCopyGrant', 'AnnounceGrantedMana',
    'AnnounceRetainedCopyAbility', 'AnnounceSelfGrantedAbility', 'AnnounceSelfGrantedMana',
    'AnnounceInheritedAbility', 'AnnounceInheritedMana', 'ActivateInheritedMana',
})
_SPECIAL_ATTEMPTS = frozenset({
    'AnnouncePlot', 'AnnounceLibraryTopPlot', 'AnnounceForetell',
    'BeginFaceUp', 'BeginFaceUpX', 'BeginRoomUnlock',
})


def _reference(value, objects):
    if hasattr(value, 'get'):
        return value['card'], value.get('generation')
    if value is None:
        return None
    return value, objects.get(value, {}).get('generation')


def _announcement(action, objects):
    """Identity of a spell or ability, independent of its payment and targets."""
    kind = action['kind']
    if not (kind.startswith(('Announce', 'Activate', 'BeginActivate', 'Cast', 'BeginCast'))
            or kind in _SPECIAL_ATTEMPTS or kind == 'PlayGraveyardPermanent'):
        return None
    source = _reference(action.get('card', action.get('object', action.get('source', action.get('grantor')))), objects)
    if source is None:
        return None
    if 'ability' in action or kind in _UNNUMBERED_ABILITIES:
        family = kind if kind == 'AnnounceAttachedAbility' else None
        if 'ability' not in action:
            family = kind.removeprefix('Announce').removeprefix('Activate')
            if family in ('InheritedAbility', 'InheritedMana'):
                family = 'Inherited'
        provider = tuple(_reference(action.get(k), objects) for k in ('grantor', 'graveyard', 'exiled'))
        slot = action.get('ability', action.get('slot', action.get('grant_timestamp', action.get('acquisition'))))
        return 'ability', source, family, provider, slot
    if kind in _SPECIAL_ATTEMPTS:
        return kind, source
    return 'spell', source


def _objects(raw):
    return {o['id']: o['reference'] for o in raw['objects']}


class StagedPriorityGuard:
    """Per-seat protection for one actual priority window at a time."""

    def __init__(self, budget, *, payment_reset_limit=None):
        if payment_reset_limit is not None and (type(payment_reset_limit) is not int or payment_reset_limit < 1):
            raise ValueError('Payment reset limit must be a positive integer')
        self.payment_reset_limit = payment_reset_limit
        self.payment_resets = {}
        self.budget = budget
        self.step = None
        self.holder = None
        self.failed = set()
        self.remaining = budget
        self.origins = {}
        self.seen_failures = set()
        self.stats = dict(failed_attempts=0, forced_passes=0, suppressed_options=0)

        if payment_reset_limit is not None:
            self.stats.update(payment_resets=0, reset_options_hidden=0, unavoidable_reset_menus=0)

    def new_window(self):
        self.failed.clear()
        self.remaining = self.budget

    def observe(self, raw):
        step = raw['turn'], raw['step']
        if step != self.step:
            self.new_window()
            self.step = step
            self.holder = None
        if raw['decision'] == 'priority' and raw['actor'] != self.holder:
            self.new_window()
            self.holder = raw['actor']
        outcome = raw.get('last_attempt_outcome') or {}
        if outcome.get('player') != raw['viewer']:
            return
        attempt_id = outcome['attempt_id']
        if outcome['outcome'] in ('completed', 'failed'):
            self.payment_resets.pop(attempt_id, None)
        if outcome['outcome'] == 'completed':
            self.origins.pop(attempt_id, None)
        if outcome['outcome'] == 'failed' and attempt_id not in self.seen_failures:
            self.seen_failures.add(attempt_id)
            origin = self.origins.pop(attempt_id, None)
            if origin is not None:
                self.failed.add(origin)
            self.remaining -= 1
            self.stats['failed_attempts'] += 1

    def record_start(self, before, action, after):
        # Schema 227 starts an attempt with the next native revision. The
        # public receipt also covers a start that fails in the same action.
        if self.payment_reset_limit is not None and action['kind'] == 'ResetCostSelection':
            attempt = before.get('attempt') or {}
            if attempt.get('player') != before['actor'] or after['revision'] <= before['revision']:
                raise ValueError('Payment reset lacks an applied action in the acting seat’s native attempt')
            key = attempt['attempt_id']
            self.payment_resets[key] = self.payment_resets.get(key, 0) + 1
            self.stats['payment_resets'] += 1
        start_id = before['revision'] + 1
        for receipt in (after.get('attempt'), after.get('last_attempt_outcome')):
            if (receipt and receipt['attempt_id'] == start_id and receipt['player'] == before['actor']
                    and receipt.get('outcome') != 'completed'):
                identity = _announcement(action, _objects(before))
                if identity is not None:
                    self.origins[start_id] = identity
                return

    def restrict(self, obs):
        priority = obs.decision.kind == 'priority' and obs.native.get('attempt') is None
        attempt = obs.native.get('attempt') or {}
        mana_window = obs.decision.kind == 'resolution_mana' or attempt.get('can_end_mana_window')
        options = obs.decision.options
        if priority and self.budget and self.remaining <= 0:
            options = tuple(o for o in options if o.kind == 'finite' and o.constraints['action']['kind'] == 'Pass')
            if len(options) != 1:
                raise ValueError('PR 687 priority must offer exactly one Pass')
            self.stats['forced_passes'] += 1
        elif self.budget and self.failed and (priority or mana_window):
            objects = _objects(obs.native)
            options = tuple(o for o in options if o.kind != 'finite'
                            or _announcement(o.constraints['action'], objects) not in self.failed)
            self.stats['suppressed_options'] += len(obs.decision.options) - len(options)
        if (self.payment_reset_limit is not None and attempt.get('player') == obs.native['actor']
                and self.payment_resets.get(attempt.get('attempt_id'), 0) >= self.payment_reset_limit):
            remaining = tuple(o for o in options if o.kind != 'finite' or
                              o.constraints['action']['kind'] != 'ResetCostSelection')
            if len(remaining) < len(options):
                if any(o.kind != 'finite' or o.constraints['action']['kind'] != 'Concede' for o in remaining):
                    self.stats['reset_options_hidden'] += len(options) - len(remaining)
                    options = remaining
                else:
                    self.stats['unavoidable_reset_menus'] += 1
        if len(options) == len(obs.decision.options):
            return obs
        return obs._replace(decision=replace(obs.decision, options=options))
