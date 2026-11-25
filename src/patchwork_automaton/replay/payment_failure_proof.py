"""Bounded offline certificates for the policy choices preceding native payment failures."""
from collections import defaultdict

from ..backends.rustmage import action_options, domain_action, load_binding
from ..baselines.standard_decks import standard_deck
from . import causal_backup as replay
from .backup_events import MANA_ACTIONS, card, _library_changed
from .runtime_227 import FAILURES, RUNTIME_REVISION, RUNTIME_SCHEMA

MAX_ATTEMPTS_PER_SEAT = 24
MAX_TRACE_STEPS = 2048
MAX_ATTEMPT_STEPS = 48
MAX_SEARCH_EDGES = 96
MAX_SEARCH_DEPTH = 16
MAX_EDITS = 24
MAX_EDGES_PER_SEAT = 768
WHOLE_CAUSES = ('unsatisfied_mana', 'unsatisfied_material')


class _Inconclusive(Exception):
    """An incomplete witness must never become a negative policy target."""


def _check(value, why):
    if not value:
        raise _Inconclusive(why)


def _genuine(row, actor):
    start, stop = row['raw_sample_range']
    return (row['actor'] == actor and not row['forced'] and row['action'] == row['requested']
            and stop == start + 1)


def _finite(raw):
    # Native numeric-domain representatives in raw.actions are not exhaustive.
    # Enumerate the complete six-color payment domain, including zero-cost
    # nested mana abilities whose domain contains precisely one allocation.
    menu = [action for action in raw['actions'] if action['kind'] != 'Concede']
    for option in action_options(raw):
        if option.kind == 'finite':
            continue
        if option.kind != 'mana_payment':
            raise _Inconclusive('native_domain_not_enumerated')
        c = option.constraints
        capacities = [a-r for a,r in zip(c['available'],c['required'],strict=True)]

        def allocations(index, remaining, values):
            if remaining < 0 or remaining > sum(capacities[index:]):
                return
            if index == 6:
                if remaining == 0:
                    action = domain_action(option, values)
                    if action not in menu:
                        menu.append(action)
                        _check(len(menu) <= MAX_SEARCH_EDGES, 'native_domain_search_budget')
                return
            low = max(0, remaining - sum(capacities[index + 1:]))
            for extra in range(low, min(capacities[index], remaining) + 1):
                allocations(index + 1, remaining - extra, [*values, c['required'][index] + extra])

        allocations(0, c['generic'], [])
    return menu


def _idempotent_submit(before, after, action):
    # In the pinned engine's submit_attempt, the incomplete path only seals
    # contributions and writes last_attempt_outcome. With both already set,
    # another submission repeats those assignments and leaves native state
    # intact. Compare the complete views as an additional replay invariant.
    if action != {'kind': 'SubmitAttempt'}:
        return None
    owner, last = before.get('attempt') or {}, before.get('last_attempt_outcome') or {}
    if (not owner.get('contributions_sealed') or not owner.get('can_submit')
            or last.get('outcome') != 'incomplete' or last.get('reason') != 'incomplete_payment'
            or not replay._matches_outcome(last,replay._identity(before,owner))):
        return None
    a = {k:v for k,v in before.items() if k != 'revision'}
    b = {k:v for k,v in after.items() if k != 'revision'}
    if a != b or after['revision'] <= before['revision']:
        return None
    return {'idempotent_submission': {'native_before': a, 'native_after': b,
            'before_revision': before['revision'], 'after_revision': after['revision']}}


def _unpayable(game, raw, identity, seat_budget, *, no_rewind=False):
    """A complete finite tree, including editable resets and mana rollback choices.

    A single success, loop, new prompt owner, hidden domain or exhausted budget
    invalidates the announcement certificate. No public-view state deduplication:
    identical observations can have different native continuations.

    Mana abilities open nested attempts. Their native parent links keep them in
    this search, and their completion does not imply completion of the spell.
    """
    edges = 0

    def visit(engine, state, depth, lineage):
        nonlocal edges
        last = state.get('last_attempt_outcome') or {}
        if replay._matches_outcome(last, identity):
            if last['outcome'] == 'completed':
                raise _Inconclusive('selected_payment_has_rescue' if no_rewind else 'announcement_has_successful_route')
            if last['outcome'] == 'failed' and last['reason'] in WHOLE_CAUSES:
                return {'failed': last}
            if no_rewind and last['outcome'] == 'recovering' and last['reason'] in WHOLE_CAUSES:
                return {'recovering': last}
        owner = state.get('attempt') or {}
        _check(state['actor'] == identity[2], 'unresolved_other_actor')
        current = owner.get('attempt_id')
        if current == identity[1]:
            _check(replay._identity(state, owner) == identity, 'root_attempt_identity_changed')
            lineage = (current,)
        elif current in lineage:
            lineage = lineage[:lineage.index(current) + 1]
        elif owner.get('parent_attempt_id') in lineage and type(current) is int:
            parent = lineage.index(owner['parent_attempt_id'])
            lineage = (*lineage[:parent + 1], current)
        else:
            raise _Inconclusive('unresolved_nested_attempt')
        _check(depth < MAX_SEARCH_DEPTH, 'no_rewind_depth_budget' if no_rewind else 'announcement_depth_budget')
        menu = _finite(state)
        _check(menu, 'missing_native_continuations')
        _check(len(menu) <= min(MAX_SEARCH_EDGES - edges, seat_budget['edges']),
               'no_rewind_search_budget' if no_rewind else 'announcement_search_budget')
        children = []
        for action in menu:
            _check(edges < MAX_SEARCH_EDGES and seat_budget['edges'] > 0, 'no_rewind_search_budget' if no_rewind else 'announcement_search_budget')
            edges += 1
            seat_budget['edges'] -= 1
            with engine.clone() as child:
                following = child.act(state, action)
                _check(not _library_changed(state, following), 'unresolved_hidden_library_transition')
                stalled = _idempotent_submit(state,following,action)
                if stalled is not None:
                    children.append(stalled)
                elif no_rewind and action['kind'] == 'ResetCostSelection':
                    _check(replay._identity(following, following.get('attempt') or {}) == identity,
                           'ambiguous_reset_identity')
                    children.append({'reset': identity[1]})
                else:
                    children.append(visit(child, following, depth + 1, lineage))
        return {'actions': menu, 'children': children}

    return visit(game, raw, 0, (identity[1],))


def _apply_trace(engine, state, row):
    state = replay._view(engine, state, row['actor'])
    if not replay._same_decision(state, row) or state['revision'] != row['revision']:
        raise ValueError('Native replay differs from the recorded decision')
    following = engine.act(state, row['action'])
    if following['revision'] != row['next_revision']:
        raise ValueError('Native replay differs from the recorded next revision')
    return following


def _fixed_finish(engine, state, rows, draws, candidate, alternate, omit, identity):
    """Keep every subsequent recorded selection up to the decisive submission."""
    with engine.clone() as child:
        if not omit:
            state = child.act(state, alternate)
        for i in range(candidate + 1, len(rows)-1):
            row = rows[i]
            if row['action']['kind'].startswith(('Reset', 'Abort', 'Cancel', 'Undo', 'ChooseManaRollback')):
                return None
            state = replay._view(child, state, row['actor'])
            if replay._prompt(state) != draws[i] or row['action'] not in state['actions']:
                return None
            state = child.act(state, row['action'])
        if rows[candidate]['action']['kind'] != 'EndManaWindow' and replay._prompt(state) != draws[-1]:
            return None
        # EndManaWindow itself can be premature: choosing a mana source instead
        # leaves the window open, so the same finish rule closes it on both sides.
        if state['actor'] != identity[2]:
            return None
        return replay._probe(child, state, identity)


def _paired(start, raw, rows, prompts, identity, final, event, error, seat_budget):
    tried = 0
    actor = identity[2]
    with start.clone() as prefix:
        for i, row in enumerate(rows[:-1]):
            state = replay._view(prefix, raw, row['actor'])
            picked = row['action']
            kind = picked['kind']
            if (_genuine(row, actor) and kind in (replay.PAYMENT_CHOICES | {'EndManaWindow'})
                    and replay._identity(state, state.get('attempt') or {}) == identity):
                menu = replay._options(state)
                if picked in menu and len(menu) > 1:
                    variants = []
                    following = rows[i + 1]['action']
                    if kind in MANA_ACTIONS and following in menu and following != picked:
                        variants.append((following, True))
                    for action in menu:
                        if action == picked:
                            continue
                        same_group = ((kind in MANA_ACTIONS or kind == 'EndManaWindow')
                                      and action['kind'] in MANA_ACTIONS)
                        if same_group or kind == action['kind']:
                            variants.append((action, False))
                    for alternate, omit in variants:
                        _check(tried < MAX_EDITS, 'single_edit_search_budget')
                        tried += 1
                        try:
                            witness = _fixed_finish(prefix, state, rows, prompts, i, alternate, omit, identity)
                        except error:
                            continue
                        if witness and witness['outcome']['outcome'] == 'completed':
                            proposal = dict(status='verified', proof_kind='single_payment_edit',
                                reason='single_payment_choice_changed_outcome',
                                schema=RUNTIME_SCHEMA, runtime_revision=RUNTIME_REVISION,
                                actor=actor, turn=identity[0], attempt_id=identity[1], revision=row['revision'],
                                decision=row['decision'], before_revision=event['before_revision'],
                                selected_action=picked, alternative_action=alternate, options=menu,
                                edit='omit' if omit else 'replace', unchanged_suffix_steps=len(rows)-i-2,
                                branches_tried=tried, original_probe=[rows[-1]['action']],
                                original_outcome=final, counterfactual_probe=witness['steps'],
                                counterfactual_outcome=witness['outcome'])
                            with prefix.clone() as chosen:
                                after = chosen.act(state, picked)
                                try:
                                    proposal['chosen_without_rewind'] = _unpayable(
                                        chosen, after, identity, seat_budget, no_rewind=True)
                                except (_Inconclusive, error):
                                    # Every alternate for this candidate has the same selected branch.
                                    # A later choice in the same attempt can still be provably decisive.
                                    break
                            return proposal
            raw = _apply_trace(prefix, state, row)
    return None


def _whole(origin_engine, origin_state, start, raw, rows, event, identity, error, seat_budget):
    """Reproduce the actual end receipt; retain the earlier failure transition for paired tests."""
    expected = event['evidence'].get('native_outcome') or {}
    _check(replay._matches_outcome(expected, identity) and expected['outcome'] == 'failed'
           and expected['reason'] in WHOLE_CAUSES and expected['reason'] == event['cause'],
           'unwitnessed_payment_failure')
    decisive = None
    prompts = []
    with start.clone() as original:
        state = raw
        for i, row in enumerate(rows[1:], 1):
            state = replay._view(original, state, row['actor'])
            prompts.append(replay._prompt(state))
            state = _apply_trace(original, state, row)
            outcome = state.get('last_attempt_outcome') or {}
            if (decisive is None and row['action']['kind'] == 'SubmitAttempt'
                    and replay._matches_outcome(outcome, identity) and outcome['reason'] == expected['reason']
                    and outcome['outcome'] in ('recovering', 'failed')):
                decisive = i
        _check(state.get('last_attempt_outcome') == expected and state['revision'] == event['committed_revision'],
               'terminal_receipt_mismatch')
    # First try a corrected payment. Replacing the entire cast with Pass would
    # otherwise "explain" any payment error, including a fully payable spell.
    paired_reason = 'no_verified_payment_edit'
    if decisive is not None:
        try:
            label = _paired(start, raw, rows[1:decisive + 1], prompts[:decisive], identity, expected, event, error, seat_budget)
        except _Inconclusive as e:
            paired_reason = str(e)
        else:
            if label:
                return label

    origin = rows[0]
    _check(origin['decision'] == 'priority' and origin_state.get('attempt') is None and _genuine(origin, identity[2]),
           paired_reason)
    _check(origin['action']['kind'].startswith(('Announce', 'BeginCast', 'BeginActivate'))
           and card(origin['action']) == expected['source']['card'], 'unsupported_announcement_source')
    menu = replay._options(origin_state)
    chosen, pass_action = origin['action'], {'kind': 'Pass'}
    _check(chosen in menu and chosen != pass_action and pass_action in menu, 'no_verified_pass_alternative')
    with origin_engine.clone() as alternative:
        after_pass = alternative.act(origin_state, pass_action)
        _check(after_pass['revision'] > origin['revision'] and
               (after_pass.get('attempt') or {}).get('attempt_id') != identity[1], 'pass_did_not_avoid_attempt')
    tree = _unpayable(start, raw, identity, seat_budget)
    return dict(status='verified', proof_kind='unpayable_announcement', reason='all_native_payment_routes_failed',
        schema=RUNTIME_SCHEMA, runtime_revision=RUNTIME_REVISION, turn=identity[0], actor=identity[2],
        revision=origin['revision'], attempt_id=identity[1], before_revision=event['before_revision'],
        decision=origin['decision'], selected_action=chosen, alternative_action=pass_action, options=menu,
        original_outcome=expected, exhaustive_search=tree, pass_next_revision=after_pass['revision'])


def _prove_no_rescue(start, raw, rows, proof, identity, seat_budget):
    # A different payment completing the recorded suffix is only a candidate.
    # If a player could still rescue the chosen payment without rewinding, an
    # earlier convenience is insufficient grounds to penalize it.
    with start.clone() as game:
        for row in rows:
            raw = _apply_trace(game, raw, row)
            if row['revision'] == proof['revision']:
                _check(row['action'] == proof['selected_action'], 'payment_proposal_mismatch')
                return _unpayable(game, raw, identity, seat_budget, no_rewind=True)
    raise ValueError('Proposed policy choice missing in original trace')


def _validate_tree(node, identity, counts, depth=0, *, no_rewind=False, entered_by=None):
    if depth > MAX_SEARCH_DEPTH or counts[0] > MAX_SEARCH_EDGES:
        raise ValueError('Invalid exhaustive native tree size')
    if set(node) == {'idempotent_submission'}:
        record = node['idempotent_submission']
        before, after = record['native_before'], record['native_after']
        left = dict(before,revision=record['before_revision'])
        right = dict(after,revision=record['after_revision'])
        if (entered_by != {'kind': 'SubmitAttempt'} or before.get('actor') != identity[2]
                or _idempotent_submit(left,right,entered_by) != node):
            raise ValueError('Invalid repeated incomplete native submission')
        return
    if no_rewind and set(node) == {'reset'}:
        if entered_by != {'kind': 'ResetCostSelection'} or node['reset'] != identity[1]:
            raise ValueError('Invalid native reset branch')
        return
    if no_rewind and set(node) == {'recovering'}:
        last = node['recovering']
        if not replay._matches_outcome(last, identity) or last['outcome'] != 'recovering' or last['reason'] not in WHOLE_CAUSES:
            raise ValueError('Invalid native recovery branch')
        return
    if set(node) == {'failed'}:
        last = node['failed']
        if not replay._matches_outcome(last, identity) or last['outcome'] != 'failed' or last['reason'] not in WHOLE_CAUSES:
            raise ValueError('Unconfirmed failed leaf')
        return
    if (set(node) != {'actions', 'children'} or not node['actions'] or
            len(node['actions']) != len(node['children']) or
            any(a['kind'] == 'Concede' for a in node['actions'])):
        raise ValueError('Incomplete native search certificate')
    counts[0] += len(node['actions'])
    for action, child in zip(node['actions'], node['children'], strict=True):
        _validate_tree(child, identity, counts, depth + 1, no_rewind=no_rewind, entered_by=action)


def validate_payment_proof(proof):
    original = proof['original_outcome']
    identity = (proof['turn'], proof['attempt_id'], proof['actor'], original['source'], original['ability'])
    if (proof['status'] != 'verified' or proof['runtime_revision'] != RUNTIME_REVISION or proof['schema'] != RUNTIME_SCHEMA
            or proof['actor'] not in ('P0', 'P1') or not 0 <= proof['revision'] <= proof['before_revision']
            or not replay._matches_outcome(original, identity) or original['outcome'] not in ('failed', 'recovering')
            or original.get('reason') not in FAILURES or not original['source']
            or proof['selected_action'] == proof['alternative_action']
            or proof['selected_action'] not in proof['options'] or proof['alternative_action'] not in proof['options']):
        raise ValueError('Invalid native payment witness')
    if proof['proof_kind'] == 'unpayable_announcement':
        if (proof['decision'] != 'priority' or proof['revision'] + 1 != proof['attempt_id']
                or proof['pass_next_revision'] <= proof['revision'] or proof['alternative_action'] != {'kind': 'Pass'}
                or not proof['selected_action']['kind'].startswith(('Announce', 'BeginCast', 'BeginActivate'))
                or card(proof['selected_action']) != original['source']['card']
                or original['outcome'] != 'failed' or original['reason'] not in WHOLE_CAUSES
                or not proof['exhaustive_search'].get('children')):
            raise ValueError('Invalid announcement proof')
        _validate_tree(proof['exhaustive_search'], identity, [0])
    elif proof['proof_kind'] == 'single_payment_edit':
        alternative = proof['counterfactual_outcome']
        if (not replay._matches_outcome(alternative, identity) or alternative['outcome'] != 'completed'
                or proof['selected_action']['kind'] not in (replay.PAYMENT_CHOICES | {'EndManaWindow'})
                or proof['revision'] < proof['attempt_id'] or proof['edit'] not in ('omit', 'replace')
                or proof['unchanged_suffix_steps'] < 0 or proof['branches_tried'] < 1
                or not proof['original_probe'] or not proof['counterfactual_probe']):
            raise ValueError('Invalid single-edit payment proof')
        _validate_tree(proof['chosen_without_rewind'], identity, [0], no_rewind=True)
    else:
        raise ValueError('Unknown native payment certificate')


def _receipt_positions(game, decisions, events):
    positions = {s['revision']: i for i, s in enumerate(decisions)}
    groups = defaultdict(dict)
    results = {}
    for event in events:
        aid = event['evidence'].get('attempt_id')
        if type(aid) is not int:
            continue
        key = (event['seat'], aid)
        results[key] = replay._unknown('unsupported_backup_witness')
        actor = f"P{event['seat']}"
        origin = event['evidence'].get('attempt_origin') or {}
        a = positions.get(origin.get('revision'))
        b = positions.get(event['before_revision'])
        if (event['seed'] != game['seed'] or event['game_index'] != game['index'] or event['evidence'].get('actor') != actor
                or a is None or b is None or a >= b or decisions[a]['actor'] != actor or decisions[a]['action'] != origin.get('action')
                or decisions[a]['next_revision'] != aid or decisions[b]['actor'] != actor
                or decisions[b]['action'] != event['recovery_action'] or decisions[b]['next_revision'] != event['committed_revision']):
            continue
        if b > MAX_TRACE_STEPS or b-a > MAX_ATTEMPT_STEPS:
            results[key] = replay._unknown('payment_trace_budget')
            continue
        kind = event['recovery_action']['kind']
        if kind == 'ResetCostSelection':
            category = 'reset'
        elif kind in ('SubmitAttempt', 'ChooseManaRollback') and event['cause'] in WHOLE_CAUSES:
            category = 'whole'
        else:
            continue
        pair = groups[a].get(category)
        if pair is None or b < pair[0]:
            groups[a][category] = (b, event)
    pending = {}
    used = defaultdict(int)
    for a, candidates in sorted(groups.items()):
        event = next(iter(candidates.values()))[1]
        key = event['seat'], event['evidence']['attempt_id']
        if used[key[0]] >= MAX_ATTEMPTS_PER_SEAT:
            results[key] = replay._unknown('payment_attempt_budget')
            continue
        used[key[0]] += 1
        pending[a] = (key, candidates)
    return results, pending


def _prove_attempt(original, state, decisions, start_index, candidates, key, error, seat_budget):
    row = decisions[start_index]
    proofs = []
    reasons = []
    diagnostic = None
    with original.clone() as start:
        opened = _apply_trace(start, state, row)
        identity = replay._identity(opened, opened.get('attempt') or {})
        if identity[1:3] != (key[1], row['actor']) or identity[3] is None:
            return replay._unknown('announcement_identity_mismatch')
        for category, (end_index, event) in candidates.items():
            rows = decisions[start_index:end_index + 1]
            try:
                if category == 'whole':
                    proof = _whole(original, state, start, opened, rows, event, identity, error, seat_budget)
                else:
                    proof = replay._verify(start, opened, rows[1:-1], rows[-1], event, error)
                    if proof['status'] == 'verified':
                        diagnostic = {k: proof[k] for k in (
                            'revision', 'selected_action', 'alternative_action', 'original_outcome',
                            'counterfactual_outcome', 'before_revision')}
                        proof = dict(proof, proof_kind='single_payment_edit',
                            chosen_without_rewind=_prove_no_rescue(start, opened, rows[1:], proof, identity, seat_budget))
                if proof['status'] == 'verified':
                    validate_payment_proof(proof)
                    proofs.append(proof)
                else:
                    reasons.append(proof['reason'])
            except _Inconclusive as exc:
                reasons.append(str(exc))
            except error:
                reasons.append('engine_declined_probe')
    if proofs:
        return min(proofs, key=lambda proof: proof['revision'])
    result = replay._unknown(';'.join(reasons))
    if diagnostic is not None:
        result['paired_route_diagnostic'] = diagnostic
    return result


def verify_payments(game, decisions, events):
    """Return at most one verified policy choice per seat/attempt, bound to its source receipt."""
    results, pending = _receipt_positions(game, decisions, events)
    if not pending:
        return results
    binding = load_binding()
    if binding.OBSERVATION_SCHEMA != RUNTIME_SCHEMA:
        raise ValueError('Payment witness requires native schema 227')
    decks = [[c.name for c in standard_deck(deck, catalog=game.get('deck_catalog', 'hartford')).cards
              for _ in range(c.quantity)] for deck in game['decks']]
    seat_budgets = defaultdict(lambda: {'edges': MAX_EDGES_PER_SEAT})
    with binding.Game(decks, seed=game['seed'], starting_player=game['starting_player']) as original:
        state = None
        for i, row in enumerate(decisions):
            state = replay._view(original, state, row['actor'])
            if i in pending:
                key, candidates = pending.pop(i)
                results[key] = _prove_attempt(original, state, decisions, i, candidates, key,
                                              binding.EngineError, seat_budgets[key[0]])
                if not pending:
                    break
            state = _apply_trace(original, state, row)
    return results
