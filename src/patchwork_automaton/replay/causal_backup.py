"""Offline paired RustMage replays for a payment that was actually rewound."""
from types import SimpleNamespace

from ..backends.rustmage import _plain, action_options, load_binding
from ..baselines.standard_decks import standard_deck
from ..neural.standard_features import expand_standard_options
from .backup_events import MANA_ACTIONS, PAYMENT_GROUPS
from .hartford_native_policy import large
from .runtime_227 import FAILURES, RUNTIME_REVISION, RUNTIME_SCHEMA

MAX_ATTEMPTS = 4
MAX_PREFIX_STEPS = 2048
MAX_ATTEMPT_STEPS = 24
MAX_BRANCHES = 24
MAX_POLICY_OPTIONS = 256

# Try removing a voluntary mana production or changing the selected payment
# source/material. The objective, targets, X, and all later choices stay fixed.
PAYMENT_CHOICES = MANA_ACTIONS | {kind for kinds in PAYMENT_GROUPS.values() for kind in kinds}
IDENTITY = ('attempt_id', 'player', 'source', 'ability')


def _unknown(reason):
    return dict(status='unverified', reason=reason)


def _view(game, raw, actor):
    return raw if raw is not None and raw['viewer'] == actor else game.observe(actor)


def _same_decision(raw, row):
    return (raw['schema'] == RUNTIME_SCHEMA and raw['actor'] == row['actor']
            and raw['decision'] == row['decision'])


def _identity(observation, owner):
    return (observation.get('turn'), *(owner.get(k) for k in IDENTITY))


def _prompt(raw):
    # Nested native attempt IDs can shift by one when a prior action is omitted.
    # Source generation, ability, cost, stage and actor still identify the prompt.
    attempt = raw.get('attempt') or {}
    return (raw['turn'], raw['actor'], raw['decision'], attempt.get('player'), attempt.get('source'),
            attempt.get('ability'), attempt.get('stage'), attempt.get('locked_cost'),
            attempt.get('parent_attempt_id') is not None)


def _matches_outcome(outcome, expected):
    return (outcome and (outcome.get('turn'), *(outcome.get(k) for k in IDENTITY)) == expected)


def _options(raw):
    # Combat guard only changes declaration menus. The staged guard can remove
    # options; the consumer must verify this menu's cardinality and selected
    # index against the actual immutable policy sample before admission.
    options = action_options(raw)
    if any(large(o) for o in options):
        return []
    choices = expand_standard_options(SimpleNamespace(options=options), limit=MAX_POLICY_OPTIONS + 1)
    return [_plain(a) for _, a in choices] if len(choices) <= MAX_POLICY_OPTIONS else []


def _probe(game, raw, identity):
    """The same deterministic close/pay rule on both branches, no search."""
    if _identity(raw, raw.get('attempt') or {}) != identity:
        return None
    steps = []
    if any(a['kind'] == 'EndManaWindow' for a in raw['actions']):
        steps.append(dict(kind='EndManaWindow'))
        raw = game.act(raw, steps[-1])
    if not _matches_outcome(raw.get('last_attempt_outcome'), identity):
        if _identity(raw, raw.get('attempt') or {}) != identity:
            return None
        pay = next((a for a in raw['actions'] if a['kind'] == 'PayCosts'), None)
        submit = next((a for a in raw['actions'] if a['kind'] == 'SubmitAttempt'), None)
        if pay is None and raw.get('mana_payment') is not None:
            return None  # An unenumerated payment cannot establish a missing payment.
        if pay is None and submit is None:
            return None
        steps.append(pay or submit)
        raw = game.act(raw, steps[-1])
    outcome = raw.get('last_attempt_outcome')
    if not _matches_outcome(outcome, identity):
        return None
    return dict(outcome=outcome, steps=steps)


def _selectable(row, actor):
    span = row['raw_sample_range']
    return (row['actor'] == actor and not row['forced'] and row['requested'] == row['action']
            and span[1] - span[0] == 1 and row['action']['kind'] in PAYMENT_CHOICES)


def _counterfactual(start, raw, rows, candidate, alternate, omit, identity, anchor, prompts):
    with start.clone() as branch:
        if not omit:
            raw = branch.act(raw, alternate)
        for offset, row in enumerate(rows[candidate + 1:], candidate + 1):
            raw = _view(branch, raw, row['actor'])
            # Preserve the logged prompt, actor and concrete typed action on
            # every suffix step. A revision shift is expected after an omission.
            if _prompt(raw) != prompts[offset] or row['action'] not in raw['actions']:
                return None
            raw = branch.act(raw, row['action'])
        raw = _view(branch, raw, anchor['actor'])
        if _prompt(raw) != prompts[-1]:
            return None
        return _probe(branch, raw, identity)


def _verify(start, raw, rows, anchor, event, engine_error):
    actor = anchor['actor']
    owner = raw.get('attempt') or {}
    if owner.get('attempt_id') != event['evidence']['attempt_id'] or owner.get('player') != actor:
        return _unknown('original_attempt_mismatch')
    identity = _identity(raw, owner)
    prompts = []
    with start.clone() as original:
        state = raw
        for row in rows:
            state = _view(original, state, row['actor'])
            if not _same_decision(state, row) or state['revision'] != row['revision']:
                return _unknown('original_prefix_mismatch')
            prompts.append(_prompt(state))
            state = original.act(state, row['action'])
            if state['revision'] != row['next_revision']:
                return _unknown('original_prefix_mismatch')
        state = _view(original, state, actor)
        if (not _same_decision(state, anchor) or state['revision'] != anchor['revision']
                or anchor['action'] not in state['actions'] or _identity(state, state.get('attempt') or {}) != identity):
            return _unknown('original_backup_mismatch')
        prompts.append(_prompt(state))
        with original.clone() as actual:
            after = actual.act(state, anchor['action'])
            if after['revision'] != event['committed_revision']:
                return _unknown('original_backup_mismatch')
            if anchor['action']['kind'] == 'ResetCostSelection':
                witness = event['evidence'].get('native_reset') or {}
                if (_identity(after, after.get('attempt') or {}) != identity
                        or witness.get('before_decision') != state['decision']
                        or witness.get('after_decision') != after['decision']
                        or witness.get('before_attempt_id') != identity[1]
                        or witness.get('after_attempt_id') != (after.get('attempt') or {}).get('attempt_id')
                        or witness.get('before_revision') != state['revision']
                        or witness.get('after_revision') != after['revision']):
                    return _unknown('reset_witness_mismatch')
            elif ((outcome := after.get('last_attempt_outcome')) != event['evidence'].get('native_outcome')
                    or not _matches_outcome(outcome, identity)
                    or outcome.get('outcome') not in ('failed', 'recovering')):
                return _unknown('original_backup_mismatch')
        # A concrete, immediately offered payment at the reset state makes the
        # observed route an ambiguous failure, even if closing would change it.
        if any(a['kind'] == 'PayCosts' for a in state['actions']) or state.get('mana_payment') is not None:
            return _unknown('original_payment_available')
        failure = _probe(original, state, identity)
        if (failure is None or failure['outcome']['outcome'] not in ('failed', 'recovering')
                or failure['outcome'].get('reason') not in FAILURES):
            return _unknown('original_payment_failure_unproven')

    tried = 0
    with start.clone() as prefix:
        for index, row in enumerate(rows):
            raw = _view(prefix, raw, row['actor'])
            if _selectable(row, actor) and _identity(raw, raw.get('attempt') or {}) == identity:
                menu = _options(raw)
                picked = row['action']
                if picked in menu and len(menu) > 1:
                    next_action = rows[index + 1]['action'] if index + 1 < len(rows) else dict(kind='EndManaWindow')
                    variants = []
                    if picked['kind'] in MANA_ACTIONS and next_action in menu and next_action != picked:
                        variants.append((next_action, True))
                    variants.extend((a, False) for a in menu if a['kind'] == picked['kind'] and a != picked)
                    for alternate, omit in variants:
                        if tried >= MAX_BRANCHES:
                            return _unknown('counterfactual_branch_budget')
                        tried += 1
                        try:
                            result = _counterfactual(prefix, raw, rows, index, alternate, omit, identity, anchor, prompts)
                        except engine_error:
                            continue  # Native rejection in the altered suffix.
                        if result and result['outcome']['outcome'] == 'completed':
                            return dict(status='verified', reason='single_payment_choice_changed_outcome',
                                runtime_revision=RUNTIME_REVISION, schema=RUNTIME_SCHEMA, turn=raw['turn'],
                                attempt_id=owner['attempt_id'], actor=actor, revision=row['revision'],
                                decision=row['decision'], selected_action=picked, alternative_action=alternate,
                                before_revision=anchor['revision'], options=menu,
                                edit='omit' if omit else 'replace', unchanged_suffix_steps=len(rows)-index-1,
                                branches_tried=tried, original_outcome=failure['outcome'],
                                original_probe=failure['steps'], counterfactual_outcome=result['outcome'],
                                counterfactual_probe=result['steps'])
            raw = prefix.act(raw, row['action'])
    return _unknown('no_verified_single_payment_edit')


def verify_attempts(game, decisions, events):
    """Replay a seat's eligible attempts against its own policy decision audit.

    Result keys are (seat, attempt_id). Unsupported evidence or exhausted
    bounds carry no upstream training claim. Original execution is shared
    between attempts and repeated reset receipts are grouped before replay.
    """
    first = {}
    for event in events:
        aid = event['evidence'].get('attempt_id')
        if type(aid) is int:
            key = (event['seat'], aid)
            if key not in first or event['before_revision'] < first[key]['before_revision']:
                first[key] = event
    results, pending = {}, {}
    positions = {row['revision']: i for i, row in enumerate(decisions)}
    for (seat, aid), event in sorted(first.items(), key=lambda pair: pair[1]['before_revision']):
        key = (seat, aid)
        results[key] = _unknown('unsupported_backup_witness')
        actor = f'P{seat}'
        evidence = event['evidence']
        a = positions.get(aid)
        b = positions.get(event['before_revision'])
        if (event.get('seed') != game['seed'] or event.get('game_index') != game['index']
                or evidence.get('actor') != actor or a is None or b is None or a >= b
                or event['recovery_action']['kind'] not in ('ResetCostSelection', 'SubmitAttempt')
                or decisions[b]['action'] != event['recovery_action'] or decisions[b]['actor'] != actor
                or decisions[b]['next_revision'] != event['committed_revision']):
            continue
        origin = evidence.get('attempt_origin') or {}
        if (a == 0 or origin.get('revision') != decisions[a-1]['revision'] or origin.get('actor') != actor
                or origin.get('action') != decisions[a-1]['action'] or decisions[a-1]['next_revision'] != aid):
            continue
        if b > MAX_PREFIX_STEPS or b-a > MAX_ATTEMPT_STEPS:
            results[key] = _unknown('replay_step_budget')
        elif len(pending) >= MAX_ATTEMPTS:
            results[key] = _unknown('replay_attempt_budget')
        elif not any(_selectable(r, actor) for r in decisions[a:b]):
            results[key] = _unknown('no_voluntary_payment_choice')
        else:
            pending[a] = (key, b, event)
    if not pending:
        return results
    binding = load_binding()
    if binding.OBSERVATION_SCHEMA != RUNTIME_SCHEMA:
        raise ValueError('The payment verifier requires the schema-227 RustMage runtime')
    decks = [[c.name for c in standard_deck(d, catalog='hartford').cards for _ in range(c.quantity)]
             for d in game['decks']]
    with binding.Game(decks, seed=game['seed'], starting_player=game['starting_player']) as original:
        raw = None
        for i, row in enumerate(decisions):
            raw = _view(original, raw, row['actor'])
            if not _same_decision(raw, row) or raw['revision'] != row['revision']:
                raise ValueError('Saved decision audit does not match the native game prefix')
            if i in pending:
                key, end, event = pending.pop(i)
                results[key] = _verify(original, raw, decisions[i:end], decisions[end], event, binding.EngineError)
                if not pending:
                    break
            raw = original.act(raw, row['action'])
            if raw['revision'] != row['next_revision']:
                raise ValueError('Saved decision audit does not match native next revision')
    return results
