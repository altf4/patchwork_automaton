"""Automatic mana execution scoped to a single player's announced spells.

The caller retains priority, declarations, targets and material selections. Native
transactions do the rules checking, including for the deterministic fallback.
"""
from collections import Counter
from dataclasses import replace

# Ordinary casts plus the casting methods which open a spell attempt. The
# live announcing packet is authoritative for delayed/protocol-created roots.
CAST_START = frozenset("""
AnnounceCast BeginCast Cast PlayGraveyardPermanent CastExiledDuringResolution CastFreeDuringResolution
AnnounceCounterGraveyard AnnounceGraveyardAdditionalCosts AnnounceGraveyardFinality AnnounceSourceGraveyard
AnnounceSelectedOutsidePermanent AnnounceGraveyardPaid AnnounceGraveyardWithLife AnnounceSelfGraveyardWithCounter
AnnounceLinkedFree AnnounceLinkedPaid AnnounceLinkedWaterbend AnnounceLinkedExileCounterCost
AnnounceGraveyardBack AnnounceGraveyardRoom AnnounceFree AnnounceFreeCounterGraveyard
AnnounceFreeGraveyardAdditionalCosts AnnounceFreeGraveyardPermanent AnnounceExileFree AnnounceFreeFromPermission
AnnounceGrantedFlashback AnnounceGrantedZeroFlashback AnnounceGrantedFixedFlashback AnnounceExile
AnnounceTaxedExile AnnounceExileLife AnnounceExileForZero AnnounceCastWithManaAlternative AnnounceCastWithEvidenceAlternative
AnnounceLibraryLife AnnounceLibraryTop AnnounceAirbend AnnounceFlashSurcharge AnnounceGraveyardFlashSurcharge
AnnounceWarp AnnounceGrantedWarp AnnounceDisguise AnnounceLinkedAlternative AnnounceDisguiseGraveyard AnnounceSneak
AnnounceAdventure AnnounceWebSlinging AnnounceBeamMeUp AnnounceOmen AnnounceRoom AnnounceSplit AnnounceBack
AnnounceForetold AnnouncePlotted AnnouncePlottedFace AnnounceFlashback AnnounceHarmonize AnnounceGrantedHarmonize
AnnounceMayhem AnnounceGrantedMayhem
""".split())
SOURCES = frozenset("""
TapMana TapGrantedMana AnnounceGrantedMana AnnounceGrantedManaTemplate AnnounceSelfGrantedMana
AnnounceGraveyardBorrowedMana ActivateGraveyardBorrowedMana AnnounceBorrowedMana ActivateBorrowedMana
AnnounceInheritedMana ActivateInheritedMana AnnounceMana ActivateMana
""".split())
CONTRIBUTION_START = ('BeginConvoke', 'BeginImprovise', 'BeginDelve', 'BeginWaterbend', 'BeginCreatureTapPayment')
CONTRIBUTION_PICK = frozenset(('ChooseConvoker', 'ChooseImproviser', 'ChooseDelver', 'ChooseWaterbender',
                               'ChooseCreatureTapPayment'))
FUNDING = SOURCES | set(CONTRIBUTION_START) | CONTRIBUTION_PICK | {'ChooseMana', 'PayCosts', 'ChooseManaLotSpend', 'ChooseManaRollback',
                    'EndManaWindow', 'SubmitAttempt', 'BeginOrderedCosts'}
HELPER_STATUSES = ('completed', 'paid', 'needs_decision', 'insufficient_supported_mana')
BASICS = ('Plains', 'Island', 'Swamp', 'Mountain', 'Forest', 'Wastes')


def _funding(raw, action):
    kind = action['kind']
    if kind in FUNDING:
        return True
    if kind == 'ResetCostSelection':
        # After committing to a concrete spell, the retry of a stranded payment
        # is an execution control. Material choice itself stays with the player.
        return True
    if kind == 'ChooseCastCost':
        costs = raw.get('cast_costs') or {}
        rows = costs.get('clauses') or ()
        if action['clause'] < len(rows) and rows[action['clause']]['clause'] == 'Mana':
            # With alternative unpaid clauses, choosing the order can change the
            # legal outcome (e.g. sacrificing a source before paying mana).
            return not any(a['kind'] == 'ChooseCastCost' and a['clause'] != action['clause']
                           for a in raw['actions'])
    return False


def _option_action(option):
    if option.kind == 'finite':
        return option.constraints['action']
    if option.id == 'domain:mana_payment':
        return {'kind': 'PayCosts'}
    if option.id == 'domain:mana_lot_spend':
        return {'kind': 'ChooseManaLotSpend'}
    return {'kind': option.id}


def _domain_payment(domain):
    paid = list(domain['required'])
    spare = [a - b for a, b in zip(domain['available'], paid)]
    left = domain['generic']
    for i in sorted(range(6), key=lambda i: (i == 5, spare[i]), reverse=True):
        add = min(spare[i], left)
        left -= add
        paid[i] += add
    if left or min(spare) < 0:
        raise RuntimeError('Invalid concrete mana-payment domain')
    return {'kind': 'PayCosts', 'payment': paid}


def _source_id(action):
    source = action.get('card', action.get('source'))
    return source['card'] if isinstance(source, dict) else source


def _source_key(action):
    # A failed staged source must not be announced repeatedly by a parent.
    # Production mode and ability distinguish genuine routes on the same card.
    return (_source_id(action), action.get('ability', action.get('slot')),
            tuple(action.get('production') or ()))


def _cost(raw):
    req = raw.get('payment_request') or {}
    if req:
        return req['required'], req['generic']
    locked = (raw.get('attempt') or {}).get('locked_cost') or {}
    return locked.get('colored', (0,) * 6), locked.get('generic', 0)


def _source(raw, candidates, required, pool):
    if not candidates:
        return None
    names = {o['id']: o['name'] for o in raw['objects']}
    def rank(a):
        output = list(a.get('production') or (0,) * 6)
        name = names.get(_source_id(a))
        if a['kind'] == 'TapMana' and name in BASICS:
            output[BASICS.index(name)] = 1
        needed = sum(min(max(0, n - h), x) for n, h, x in zip(required, pool, output))
        direct = a['kind'].startswith(('Tap', 'Activate'))
        # A positive net output is preferable to spending the same mana again.
        gain = max(1 if a['kind'] == 'TapMana' else 0, sum(output)) - sum(a.get('payment') or ())
        return (needed, gain > 0, a['kind'] == 'TapMana', direct, gain)
    return max(candidates, key=rank)


class SpellPaymentController:
    def __init__(self, automatic=True):
        self.automatic = automatic
        self.roots = {}
        self.groups = {}
        self.sources = {}
        self.mana_targets = {}
        self.last_helper = None
        self.report = {key: 0 for key in (
            'spell_roots', 'payment_roots', 'requested_spell_roots', 'helper_paid_spell_roots',
            'fallback_spell_roots', 'completed_spell_roots', 'failed_spell_roots', 'failed_payment_roots',
            'completed_payment_roots', 'helper_paid_then_completed_roots', 'helper_requests',
            'helper_primitives', 'capped_helper_plans', 'policy_payment_menus', 'filtered_policy_menus',
            'filtered_payment_options')}
        self.report.update(helper_status=dict.fromkeys(HELPER_STATUSES, 0), fallback_actions=Counter(),
                           policy_payment_actions=Counter(), policy_strategic_actions_in_spell=Counter())

    def _mark(self, root, group):
        seen = self.groups.setdefault(group, set())
        if root not in seen:
            seen.add(root)
            self.report[group] += 1

    def _root(self, raw):
        attempt = raw.get('attempt')
        if attempt and attempt['player'] == raw['viewer']:
            return self.roots.get(attempt['attempt_id'])
        return None

    def observe(self, raw):
        a = raw.get('attempt')
        if a and a['player'] == raw['viewer']:
            ident = a['attempt_id']
            announced = raw.get('announcing') or {}
            if a['parent_attempt_id'] is None and announced.get('kind') == 'Spell' and announced['id'] == a['context']:
                self.roots[ident] = ident
                self._mark(ident, 'spell_roots')
            elif a['parent_attempt_id'] in self.roots:
                self.roots[ident] = self.roots[a['parent_attempt_id']]
            root = self.roots.get(ident)
            if root is not None and a['locked_cost'] is not None and a['stage'] in ('generate_mana', 'pay_costs'):
                self._mark(root, 'payment_roots')
        receipt = raw.get('last_attempt_outcome')
        if receipt and receipt['player'] == raw['viewer']:
            root = self.roots.get(receipt['attempt_id'])
            if root is not None and root == receipt['attempt_id'] and receipt['outcome'] in ('completed', 'failed'):
                self._mark(root, receipt['outcome'] + '_spell_roots')
                if root in self.groups.get('payment_roots', ()):
                    self._mark(root, receipt['outcome'] + '_payment_roots')
                if receipt['outcome'] == 'completed' and root in self.groups.get('helper_paid_spell_roots', ()):
                    self._mark(root, 'helper_paid_then_completed_roots')

    def applied(self, before, action, after):
        if action['kind'] in CAST_START:
            ident = before['revision'] + 1
            for r in (after.get('attempt'), after.get('last_attempt_outcome')):
                if (r and r['attempt_id'] == ident and r['player'] == before['actor']
                        and r.get('parent_attempt_id') is None):
                    self.roots[ident] = ident
                    self._mark(ident, 'spell_roots')
        self.observe(after)

    def policy_view(self, view):
        raw = view.native
        if self._root(raw) is None:
            return view
        options = view.decision.options
        retained = tuple(o for o in options if not _funding(raw, _option_action(o)))
        if len(retained) == len(options):
            return view
        if not self.automatic:
            self.report['policy_payment_menus'] += 1
            return view
        if not any(_option_action(o)['kind'] != 'Concede' for o in retained):
            raise RuntimeError(f"Routine spell-payment menu escaped execution at {raw['decision']}")
        self.report['filtered_policy_menus'] += 1
        self.report['filtered_payment_options'] += len(options) - len(retained)
        return view._replace(decision=replace(view.decision, options=retained))

    def record_policy(self, raw, action):
        if self._root(raw) is None:
            return
        if _funding(raw, action):
            self.report['policy_payment_actions'][action['kind']] += 1
            if self.automatic:
                raise RuntimeError(f"Neural spell-payment action escaped routing: {action['kind']}")
        else:
            self.report['policy_strategic_actions_in_spell'][action['kind']] += 1

    def _helper(self, match, raw, root, remaining):
        a = raw['attempt']
        if (raw['decision'] != 'pay_costs' or raw.get('payment_request') is None
                or a['context'] is None or a['locked_cost'] is None
                or a['stage'] not in ('generate_mana', 'pay_costs')
                or self.last_helper == (a['attempt_id'], raw['revision'])):
            return ()
        self.last_helper = a['attempt_id'], raw['revision']
        self._mark(root, 'requested_spell_roots')
        self.report['helper_requests'] += 1
        # Near the resource limit, preview and apply a bounded prefix instead
        # of atomically advancing through a potentially over-budget plan.
        objects = len(raw['objects'])
        lots = len(raw.get('mana_lots', ()))
        if remaining <= 32 * (objects + lots + 1):
            plan = match.native_game.plan_mana_payment(raw)
            actions = plan['actions'][:remaining]
            current = raw
            for action in actions:
                current = match.native_game.act(current, action)
            after = current
            capped = len(actions) < len(plan['actions'])
        else:
            result = match.native_game.auto_pay_mana(raw)
            plan, after = result['auto_tap'], result['observation']
            actions = plan['actions']
            capped = False
        status = plan['status']
        if ((status in ('paid', 'completed')) != bool(plan['actions'])
                or after['revision'] - raw['revision'] != len(actions) or len(actions) > remaining
                or status not in HELPER_STATUSES or plan['attempt_id'] != a['attempt_id']):
            raise RuntimeError('Unexpected auto-payment status, revision or primitive budget')
        self.report['helper_status'][status] += 1
        self.report['helper_primitives'] += len(actions)
        if actions:
            match._after_action(after, raw['viewer'], raw['revision'])
            if capped:
                self.report['capped_helper_plans'] += 1
            else:
                self._mark(root, 'helper_paid_spell_roots')
            self.observe(after)
        return actions

    def _fallback(self, raw, root):
        actions = raw['actions']
        kinds = {a['kind']: a for a in actions}
        if 'ChooseManaRollback' in kinds:
            return next((a for a in actions if a['kind'] == 'ChooseManaRollback' and not a['keep']),
                        kinds['ChooseManaRollback'])
        if 'ChooseManaLotSpend' in kinds or raw.get('mana_lot_spend') is not None:
            domain = raw.get('mana_lot_spend')
            if domain:
                amount = max(domain['values']) if domain.get('values') else domain['maximum']
                return {'kind': 'ChooseManaLotSpend', 'amount': amount}
            return max((a for a in actions if a['kind'] == 'ChooseManaLotSpend'), key=lambda a: a['amount'])
        if raw.get('mana_payment') is not None:
            return _domain_payment(raw['mana_payment'])
        if 'PayCosts' in kinds:
            return kinds['PayCosts']

        required, generic = _cost(raw)
        pool = raw['players'][int(raw['viewer'][1])]['mana']
        short = any(n > h for n, h in zip(required, pool)) or sum(pool) < sum(required) + generic
        if 'ChooseMana' in kinds:
            # The nested mana source may itself have zero cost. Use the
            # suspended enclosing spell's cost for an output-choice decision.
            parent_cost = self.mana_targets.get(root, required)
            return _source(raw, [a for a in actions if a['kind'] == 'ChooseMana'], parent_cost, pool)
        a = raw['attempt']
        if a['attempt_id'] == root and a['locked_cost'] is not None:
            self.mana_targets[root] = required
        # Scope attempted fallback modes to the enclosing cast. A failed mana
        # ability can open a succession of child IDs for the same physical mode.
        seen = self.sources.setdefault(root, set())
        payment_window = a['locked_cost'] is not None and a['stage'] in ('generate_mana', 'pay_costs')
        if payment_window and not a['mana_window_closed'] and (short or raw['decision'] == 'pay_costs'):
            sources = [x for x in actions if x['kind'] in SOURCES and _source_key(x) not in seen]
            source = _source(raw, sources, required, pool)
            if source:
                seen.add(_source_key(source))
                return source
        # Begin contributor selection only after ordinary mana generation: it
        # closes that window. Once open, select offered objects until a real
        # payment is available, or submit the native failure if no object fits.
        picks = [x for x in actions if x['kind'] in CONTRIBUTION_PICK]
        if picks:
            choice = raw.get('convoke_choice') or {}
            colors = ('White', 'Blue', 'Black', 'Red', 'Green')
            remaining_cost = choice.get('remaining', {}).get('colored', required)
            groups = Counter(x['object']['card'] for x in picks)
            def rank_pick(x):
                color = x.get('contribution')
                gap = (max(0, remaining_cost[colors.index(color)] - pool[colors.index(color)])
                       if color in colors else 0)
                return (gap, -groups[x['object']['card']])
            return max(picks, key=rank_pick)

        # Material costs (sacrifice/discard, bargain, etc.) still belong to
        # the policy; they are distinct from these mana substitutions.
        if any(x['kind'] != 'Concede' and not _funding(raw, x) for x in actions):
            return None
        other_domains = ('x_choice', 'target_amount', 'source_counter_choice', 'damage_assignment')
        if any(raw.get(k) is not None for k in other_domains):
            return None
        for kind in (*CONTRIBUTION_START, 'ChooseCastCost', 'BeginOrderedCosts', 'EndManaWindow', 'SubmitAttempt', 'ResetCostSelection'):
            if kind in kinds:
                return kinds[kind]
        return None

    def advance(self, match, raw, remaining):
        if not self.automatic or raw['actor'] != raw['viewer']:
            return ()
        root = self._root(raw)
        if root is None:
            return ()
        if remaining < 1:
            raise ValueError('A positive remaining primitive budget is required')
        actions = self._helper(match, raw, root, remaining)
        if actions:
            return actions
        action = self._fallback(raw, root)
        if action is None:
            return ()
        after = match.native_game.act(raw, action)
        match._after_action(after, raw['viewer'], raw['revision'])
        if after['revision'] != raw['revision'] + 1:
            raise RuntimeError('Unexpected revision after deterministic payment action')
        self._mark(root, 'fallback_spell_roots')
        self.report['fallback_actions'][action['kind']] += 1
        self.applied(raw, action, after)
        return (action,)
