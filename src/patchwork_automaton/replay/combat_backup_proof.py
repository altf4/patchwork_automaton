"""Verify a declaration mistake in its original game, using legal native continuations."""
from collections import defaultdict
from dataclasses import dataclass

from ..backends.rustmage import action_options, load_binding
from ..baselines.standard_decks import standard_deck
from .combat_declarations import DECLARATIONS, PICKS
from .runtime_227 import RUNTIME_REVISION, RUNTIME_SCHEMA

MAX_PREFIX = 2048
MAX_DRAFT_STEPS = 32
MAX_NATIVE_ACTIONS = 160
MAX_EVENTS = 8
REJECTED = 'rejected_combat_finish'
DEAD_END = 'avoidable_combat_dead_end'


def _unknown(reason):
    return dict(status='unverified', reason=reason)


@dataclass
class Budget:
    remaining: int

    def apply(self, game, raw, action):
        if self.remaining <= 0:
            raise _Exhausted
        self.remaining -= 1
        return game.act(raw, action)


class _Exhausted(Exception):
    pass


def _draft(raw):
    return raw['attack_declarations'] if raw['decision'] == 'attackers' else raw['blocks']


def _only_declaration_actions(raw, phase):
    finish, cancel, _ = DECLARATIONS[phase]
    allowed = ({'Block'} if phase == 'blockers' else PICKS - {'Block'}) | {finish, cancel, 'Concede'}
    return (all(o.kind == 'finite' for o in action_options(raw))
            and all(a['kind'] in allowed for a in raw['actions']))


def _completion(game, raw, first, phase, actor, budget, depth=0):
    """Return reached, dead, or unknown. A tax, output bound or uncertain stage can never prove dead."""
    if depth >= MAX_DRAFT_STEPS:
        return 'unknown', [], None
    with game.clone() as branch:
        after = budget.apply(branch, raw, first)
        finish, _, payment = DECLARATIONS[phase]
        if first['kind'] == finish:
            # A pending attacker/blocker tax does not establish a committed declaration.
            if (after['decision'] != phase and after['decision'] != payment and
                    not after.get(payment) and not after.get('attempt')):
                return 'reached', [first], None
            return 'unknown', [], None
        if (after['decision'] != phase or after['actor'] != actor or after['turn'] != raw['turn']
                or after['step'] != raw['step'] or len(_draft(after)) != len(_draft(raw))+1
                or not _only_declaration_actions(after, phase)):
            return 'unknown', [], None
        options = [a for a in after['actions'] if a['kind'] == finish or a['kind'] in PICKS]
        options.sort(key=lambda a: a['kind'] != finish)
        _, cancel, _ = DECLARATIONS[phase]
        if {'kind':cancel} not in after['actions']:
            return 'unknown', [], None
        children = []
        for option in options:
            result, path, subtree = _completion(branch, after, option, phase, actor, budget, depth+1)
            if result == 'reached':
                return result, [first, *path], None
            children.append(subtree)
        if any(node is None for node in children):
            return 'unknown', [], None
        return 'dead', [], dict(pick=first, native_after=after['actions'], children=children)


def _policy_choices(raw, evidence, row, synthetic):
    options = evidence.get('options') or []
    start, stop = row['raw_sample_range']
    if (row['forced'] or evidence['forced'] or evidence.get('factors') or stop != start+1
            or evidence.get('selected_option') != row['requested'] or row['requested'] not in options
            or len(options) != evidence['choices'] or len(options) < 2
            or not _only_declaration_actions(raw, row['decision'])):
        return []
    finish, _, _ = DECLARATIONS[row['decision']]
    # The original guard may have removed a previously rejected edge. Bind the exact recorded
    # ordered policy menu to a subsequence of the native options (plus the synthetic attack Finish).
    native = [a for a in raw['actions'] if a['kind'] in PICKS or a['kind']==finish]
    if synthetic:
        if row['decision'] != 'attackers' or {'kind':finish} in native or not _draft(raw):
            return []
        native.append({'kind':finish})
    if [a for a in native if a in options] != options:
        return []
    return options


def _witness(raw, game, event, rows, prefix, binding):
    phase = 'attackers' if event['family'] == 'attack' else 'blockers'
    actor = f"P{event['seat']}"
    finish, cancel, _ = DECLARATIONS[phase]
    synthetic = event['cause'] == 'rejected_finish'
    last = rows[-1]
    reason = event['cause']
    evidence = event['evidence']
    if (event['recovery_action'] != {'kind':cancel} or evidence.get('kind') != 'combat_cancel'
            or evidence.get('actor') != actor or evidence.get('family') != event['family']
            or evidence.get('reason') != reason or evidence.get('attempt_id') is not None
            or evidence.get('restored_declaration') != [] or not evidence.get('prior_declaration')
            or last['next_revision'] != event['committed_revision'] or last['action'] != {'kind':cancel}
            or last['forced'] != event['forced'] or last['forced'] == synthetic
            or last['requested'] != {'kind':finish if synthetic else cancel}
            or (synthetic and phase != 'attackers')):
        return _unknown('combat_receipt_mismatch')
    if (len(rows) != len(prefix) or any(r['actor'] != actor or r['decision'] != phase or
            any(r[k] != s[k] for k in ('revision','actor','decision','requested','action'))
            for r,s in zip(rows,prefix)) or any(r['action']['kind'] not in PICKS for r in rows[:-1])):
        return _unknown('declaration_changed')
    with game.clone() as witness:
        state = raw
        for r in rows[:-1]:
            if (state['revision'] != r['revision'] or state['actor'] != actor or
                    state['decision'] != phase or r['action'] not in state['actions']):
                return _unknown('combat_prefix_mismatch')
            state = witness.act(state, r['action'])
        if (state['revision'] != last['revision'] or state['actor'] != actor or state['decision'] != phase
                or _draft(state) != evidence['prior_declaration'] or last['action'] not in state['actions']
                or {'kind':finish} in state['actions'] or not _only_declaration_actions(state,phase)):
            return _unknown('combat_original_declaration_mismatch')
        if synthetic:
            # This is a request the guard translated into Cancel. Check the request itself.
            try:
                with witness.clone() as check:
                    check.act(state, last['requested'])
            except binding.EngineError as error:
                if str(error) != 'IllegalAction':
                    return _unknown('combat_rejection_unconfirmed')
            else:
                return _unknown('combat_finish_was_legal')
        elif any(a['kind'] in PICKS for a in state['actions']):
            return _unknown('combat_original_draft_can_extend')
        after = witness.act(state,last['action'])
        if (after['revision'] != event['committed_revision'] or after['decision'] != phase
                or after['actor'] != actor or _draft(after) != []):
            return _unknown('combat_original_rollback_mismatch')

    budget = Budget(MAX_NATIVE_ACTIONS)
    with game.clone() as candidates:
        state = raw
        for i,(r,s) in enumerate(zip(rows,prefix)):
            requested = r['requested']
            test = (synthetic and i == len(rows)-1) or (not synthetic and i < len(rows)-1)
            options = _policy_choices(state,s,r,synthetic) if test else []
            try:
                subtree = None
                if options and not synthetic:
                    _, _, subtree = _completion(candidates,state,requested,phase,actor,budget)
                if options and (synthetic or subtree is not None):
                    for alternative in options:
                        if alternative == requested or alternative not in state['actions']:
                            continue
                        status, continuation, _ = _completion(candidates,state,alternative,phase,actor,budget)
                        if status == 'reached':
                            result = dict(status='verified', proof_kind=REJECTED if synthetic else DEAD_END,
                                schema=RUNTIME_SCHEMA, runtime_revision=RUNTIME_REVISION, actor=actor,
                                turn=state['turn'], attempt_id=None, decision=phase, revision=r['revision'],
                                before_revision=last['revision'], committed_revision=event['committed_revision'],
                                options=options, selected_action=requested, alternative_action=alternative,
                                applied_action=r['action'], recovery_action=last['action'], cause=reason,
                                native_options=state['actions'], dead_end_tree=subtree,
                                selection_outcome='IllegalAction' if synthetic else 'exhausted_legal_extensions',
                                counterfactual_outcome='declaration_committed',
                                counterfactual_probe=continuation, states_checked=MAX_NATIVE_ACTIONS-budget.remaining)
                            validate_combat_proof(result)
                            return result
            except _Exhausted:
                return _unknown('combat_search_budget')
            except binding.EngineError:
                return _unknown('combat_probe_error')
            if i < len(rows)-1:
                state = candidates.act(state,r['action'])
    return _unknown('no_verified_avoidable_declaration_choice')


def _validate_dead_tree(node, action, picks, cancel, remaining, depth=0):
    if (not isinstance(node,dict) or node.get('pick') != action or depth >= MAX_DRAFT_STEPS
            or remaining[0] <= 0 or not isinstance(node.get('native_after'),list)
            or not isinstance(node.get('children'),list)):
        raise ValueError('Invalid combat dead-end certificate')
    remaining[0] -= 1
    options = node['native_after']
    children = node['children']
    if ({'kind':cancel} not in options or any(o['kind'] not in picks|{cancel,'Concede'} for o in options)
            or [c.get('pick') for c in children] != [o for o in options if o['kind'] in picks]):
        raise ValueError('Incomplete native declaration continuations')
    for child in children:
        _validate_dead_tree(child,child['pick'],picks,cancel,remaining,depth+1)


def validate_combat_proof(p):
    phase = p['decision']
    if phase not in DECLARATIONS:
        raise ValueError('Unknown combat proof decision')
    finish, cancel, _ = DECLARATIONS[phase]
    picks = {'Block'} if phase == 'blockers' else PICKS - {'Block'}
    action = p['selected_action']
    path = p['counterfactual_probe']
    if (p['status'] != 'verified' or p['schema'] != RUNTIME_SCHEMA or p['runtime_revision'] != RUNTIME_REVISION
            or p['attempt_id'] is not None or p['actor'] not in ('P0','P1') or not p['options']
            or not 0 <= p['revision'] <= p['before_revision'] < p['committed_revision']
            or action not in p['options'] or p['alternative_action'] not in p['options']
            or action == p['alternative_action'] or not path or path[0] != p['alternative_action']
            or path[-1] != {'kind':finish} or any(a['kind'] not in picks for a in path[:-1])
            or p['alternative_action'] not in p['native_options']
            or p['counterfactual_outcome'] != 'declaration_committed' or not 0 < p['states_checked'] <= MAX_NATIVE_ACTIONS
            or p['recovery_action'] != {'kind':cancel}):
        raise ValueError('Invalid combat proof')
    if p['proof_kind'] == REJECTED:
        if (phase != 'attackers' or p['cause'] != 'rejected_finish' or p['selection_outcome'] != 'IllegalAction'
                or action != {'kind':finish} or p['applied_action'] != {'kind':cancel}
                or action in p['native_options'] or p['dead_end_tree'] is not None
                or p['revision'] != p['before_revision']):
            raise ValueError('Invalid directly rejected combat Finish')
    elif p['proof_kind'] == DEAD_END:
        if (p['cause'] != 'forced_dead_end' or p['selection_outcome'] != 'exhausted_legal_extensions'
                or action['kind'] not in picks or action != p['applied_action'] or action not in p['native_options']
                or p['revision'] >= p['before_revision']):
            raise ValueError('Invalid avoidable combat dead end')
        _validate_dead_tree(p['dead_end_tree'],action,picks,cancel,[p['states_checked']])
    else:
        raise ValueError('Unsupported combat proof kind')


def verify_combat(game, decisions, events):
    """One original replay per seat, bounded branches, keyed by (seat, committed backup revision)."""
    results = {}
    starts = defaultdict(list)
    positions = {r['revision']:i for i,r in enumerate(decisions)}
    count = 0
    for event in sorted(events,key=lambda e:e['before_revision']):
        key=(event['seat'],event['committed_revision'])
        results[key]=_unknown('unproven_combat_or_recovery')
        if (event['family'] not in ('attack','block') or event['cause'] not in ('forced_dead_end','rejected_finish')
                or event['seed'] != game['seed'] or event['game_index'] != game['index']):
            continue
        prefix=event['evidence'].get('prefix') or []
        a = positions.get(prefix[0]['revision']) if prefix else None
        b = positions.get(event['before_revision'])
        if a is None or b is None or a>b:
            continue
        if count >= MAX_EVENTS or b > MAX_PREFIX or b-a >= MAX_DRAFT_STEPS:
            results[key]=_unknown('combat_replay_budget')
            continue
        starts[a].append((key,event,decisions[a:b+1],prefix))
        count += 1
    if not starts:
        return results
    binding=load_binding()
    if binding.OBSERVATION_SCHEMA != RUNTIME_SCHEMA:
        raise ValueError('Combat proof requires RustMage schema 227')
    decks=[[c.name for c in standard_deck(name,catalog=game['deck_catalog']).cards for _ in range(c.quantity)]
           for name in game['decks']]
    with binding.Game(decks,seed=game['seed'],starting_player=game['starting_player']) as original:
        raw=None
        for index,r in enumerate(decisions):
            if raw is None or raw['viewer'] != r['actor']:
                raw=original.observe(r['actor'])
            if (raw['schema'],raw['actor'],raw['revision'],raw['decision']) != (RUNTIME_SCHEMA,r['actor'],r['revision'],r['decision']):
                raise ValueError('Native game differs from original combat trace')
            for key,event,rows,prefix in starts.pop(index,()):
                results[key]=_witness(raw,original,event,rows,prefix,binding)
            if not starts:
                break
            raw=original.act(raw,r['action'])
            if raw['revision'] != r['next_revision']:
                raise ValueError('Native game differs from original next revision')
    return results
