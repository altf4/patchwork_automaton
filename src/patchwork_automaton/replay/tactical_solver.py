"""Minimax labels over native, combat-only RustMage continuations.

The horizon and public material/life tie-breaks define a short tactical exercise.
Only the winning terminal rank is itself evidence of a forced game win within
the horizon. Each accepted next pick has an equally good completed line.
"""
from dataclasses import dataclass, replace

from .combat_declarations import DECLARATIONS
from .tactical_setup import BASIC_LANDS, COMBAT_CREATURES, LEGACY_COMBAT_CREATURES, actor_view, apply_action


class _Ungraded(Exception):
    pass


class _UnfinishableBlockDraft(Exception):
    """Every extension of the current block selections requires a cancellation."""


@dataclass(frozen=True)
class _Step:
    action: dict
    next: object
    label: dict | None = None


@dataclass(frozen=True)
class _Line:
    score: tuple
    trace: _Step | None = None
    remaining: frozenset = frozenset()
    categories: frozenset = frozenset()


def _creatures(raw):
    return [obj for obj in raw['objects'] if obj['zone'] == 'Battlefield' and obj['kinds'] & 1]


def _check_board(raw):
    if raw['stack'] or raw.get('resolving') or raw.get('waiting_triggers'):
        raise _Ungraded('nonempty_stack_or_triggers')
    for obj in raw['objects']:
        if obj['zone'] == 'Battlefield' and obj['name'] not in BASIC_LANDS and obj['name'] not in COMBAT_CREATURES:
            raise _Ungraded('unsupported_battlefield_object')


def _check_hand(raw):
    if any(obj['zone'] == 'Hand' and obj['name'] not in BASIC_LANDS for obj in raw['objects']):
        raise _Ungraded('nonbasic_in_combat_only_hand')


def _actions(raw):
    """Return all strategic alternatives in the supported closed combat domain."""
    actions = [a for a in raw['actions'] if a['kind'] != 'Concede']
    decision = raw['decision']
    if decision in DECLARATIONS:
        finish, cancel, _ = DECLARATIONS[decision]
        pick = 'Attack' if decision == 'attackers' else 'Block'
        if decision == 'attackers' and not any(a['kind'] == finish for a in actions):
            # The production attacker menu can synthesize a retry/submit here.
            # A blocker draft instead exposes only its native extensions.
            raise _Ungraded('constrained_declaration')
        if any(a['kind'] not in (finish, pick, cancel) for a in actions):
            raise _Ungraded('unsupported_defender_or_declaration')
        return [a for a in actions if a['kind'] != cancel]
    if decision == 'damage':
        domain = raw.get('damage_assignment')
        if not domain or any(a['kind'] != 'AssignDamage' for a in actions):
            raise _Ungraded('unsupported_damage_assignment')
        low, high = domain['minimum'], domain['maximum']
        if high - low > 64 or low > high:
            raise _Ungraded('large_damage_assignment')
        return [dict(kind='AssignDamage', target=domain['target'], amount=i) for i in range(low, high + 1)]
    names = {obj['id']: obj['name'] for obj in raw['objects']}
    if decision == 'priority':
        _check_hand(raw)
        # The closed-combat catalogue excludes effects of extra lands or
        # floating mana. All meaningful priority choices must still be graded.
        for action in actions:
            if action['kind'] == 'Pass':
                continue
            if action['kind'] not in ('TapMana', 'PlayLand') or names.get(action['card']) not in BASIC_LANDS:
                raise _Ungraded('noncombat_priority_choice')
        if {'kind': 'Pass'} in actions:
            return [{'kind': 'Pass'}]
    if decision == 'discard' and actions and all(
        a['kind'] == 'Discard' and names.get(a['card']) in BASIC_LANDS for a in actions
    ):
        return actions[:1]
    raise _Ungraded('unsupported_decision:' + str(decision))


def _payoff(raw, actor):
    other = 'P1' if actor == 'P0' else 'P0'
    result = raw['outcome']
    creatures = _creatures(raw)
    remaining = frozenset(c['id'] for c in creatures)
    if result is not None:
        outcome = 0 if result == 'Draw' else (1 if result['Winner'] == actor else -1)
        return _Line((outcome, 0, 0), remaining=remaining)
    material = sum((c['power'] + c['toughness']) * (1 if c['controller'] == actor else -1) for c in creatures)
    life = raw['players'][int(actor[1])]['life'] - raw['players'][int(other[1])]['life']
    return _Line((0, material, life), remaining=remaining)


def _past_damage(raw):
    return (raw['step'] in ('EndCombat', 'Main2', 'End', 'Cleanup') and not raw['stack']
            and not raw.get('resolving') and not raw.get('waiting_triggers'))


class _CombatSearch:
    def __init__(self, raw, max_nodes, horizon):
        self.actor = raw['actor']
        self.root_turn = raw['turn']
        self.root_decision = raw['decision']
        self.last_turn = self.root_turn + (horizon == 'return_attack')
        self.max_nodes = max_nodes
        self.nodes = 0
        self.root = raw
        self.accepted = []
        self.attackers = {a['card'] for a in raw['actions'] if a['kind'] == 'Attack'}
        self.attackers.update(d['card'] for d in raw['attack_declarations'])
        # ETB effects and conditional abilities on newer catalogue entries can
        # distinguish two states with the same visible surviving creature stats.
        # Preserve the proven transposition only on the original passive cards.
        self.cache_postcombat = all(c['name'] in LEGACY_COMBAT_CREATURES for c in _creatures(raw))
        self.postcombat = {}

    def _category(self, raw, line):
        if raw['decision'] == 'attackers':
            count = len(raw['attack_declarations'])
            return {'attack_none' if not count else 'attack_all' if count == len(self.attackers) else 'attack_some'}
        blocks = raw['blocks']
        if not blocks:
            return {'take_damage'}
        defenders_per_attacker = {}
        result = set()
        for blocker, attacker in blocks:
            defenders_per_attacker.setdefault(attacker, []).append(blocker)
        for attacker, blockers in defenders_per_attacker.items():
            if len(blockers) > 1:
                result.add('combine_blocks')
            lost = any(b not in line.remaining for b in blockers)
            if attacker not in line.remaining:
                result.add('trade' if lost else 'win_block')
            else:
                result.add('chump' if lost else 'hold_block')
        return result

    def solve(self, game, raw, alpha=None, beta=None):
        if raw['outcome'] is not None or (raw['turn'] == self.last_turn and _past_damage(raw)):
            return _payoff(raw, self.actor)
        if raw['turn'] > self.last_turn:
            # With no attackers RustMage may skip the remainder of combat.
            raise _Ungraded('missed_combat_horizon')

        # Inert private libraries have the same order on every clone. At the
        # first Main2/EndCombat priority, these combat-keyword-only positions
        # depend solely on surviving creatures (including damage, tap and
        # counters), life and actor. Keep exact object IDs for witness replay.
        # Restrict to the first visit to a fixed step on the way to turn two:
        # the active seat has priority and no prior pass at this boundary.
        cache_key = None
        first_end = raw['turn'] == self.root_turn and _past_damage(raw)
        if (self.cache_postcombat and first_end and raw['step'] in ('EndCombat', 'Main2') and
                raw['actor'] == raw['active'] and raw['decision'] == 'priority'):
            creatures = _creatures(raw)
            cache_key = (raw['step'], tuple(p['life'] for p in raw['players']),
                         tuple((c['id'], c['power'], c['toughness'], c['tapped'], c['summoning_sick'],
                                c['damage'], tuple(sorted(c['counters'].items()))) for c in creatures))
            if cache_key in self.postcombat:
                return self.postcombat[cache_key]
        actions = _actions(raw)
        if not actions:
            if raw['decision'] == 'blockers' and raw['blocks']:
                raise _UnfinishableBlockDraft
            raise _Ungraded('empty_strategic_menu')
        original_alpha, original_beta = alpha, beta
        maximizing = raw['actor'] == self.actor
        options = []
        for action in actions:
            if self.nodes >= self.max_nodes:
                raise _Ungraded('search_budget')
            self.nodes += 1
            try:
                if len(actions) == 1:
                    child = self.solve(game, apply_action(game, raw, action), alpha, beta)
                else:
                    with game.clone() as branch:
                        child = self.solve(branch, apply_action(branch, raw, action), alpha, beta)
            except _UnfinishableBlockDraft:
                if action['kind'] != 'Block':
                    raise _Ungraded('no_complete_block_declaration')
                # Menace permits a first Block pick that cannot be submitted
                # until a second creature joins. Keep an incompletable pick
                # in the graded menu, but it cannot start an accepted line.
                continue
            if (raw['turn'] == self.root_turn and raw['decision'] == self.root_decision
                    and action['kind'] == DECLARATIONS[self.root_decision][0]):
                child = replace(child, categories=frozenset(self._category(raw, child)))
            options.append((action, child))
            # Strict bounds keep every tied continuation of an optimal prefix.
            # Pruned replies already lose to a choice available at an ancestor.
            if maximizing:
                if beta is not None and child.score > beta:
                    break
                alpha = child.score if alpha is None else max(alpha, child.score)
            else:
                if alpha is not None and child.score < alpha:
                    break
                beta = child.score if beta is None else min(beta, child.score)
        if not options:
            raise _UnfinishableBlockDraft
        best = (max if maximizing else min)(c.score for _, c in options)
        optimal = [(a, c) for a, c in options if c.score == best]
        action, child = optimal[0]
        accepted = [a for a, _ in optimal]
        label = None
        if raw['decision'] in DECLARATIONS and len(accepted) < len(actions):
            label = dict(actor=raw['actor'], decision=raw['decision'], graded_actions=actions, accepted_actions=accepted)
        result = replace(child, trace=_Step(action, child.trace, label),
                         categories=frozenset().union(*(c.categories for _, c in optimal)))
        if first_end:
            result = replace(result, remaining=frozenset(c['id'] for c in _creatures(raw)))
        if (cache_key is not None and (original_alpha is None or best >= original_alpha)
                and (original_beta is None or best <= original_beta)):
            self.postcombat[cache_key] = result
        if raw is self.root:
            self.accepted = accepted
        return result


def solve_combat(game, observation=None, *, max_nodes=6000, horizon='return_attack'):
    """Grade both seats' best play through current combat or the return attack.

    Accepts a native Game/DirectGame at an attacker or blocker declaration. Never
    modifies that game. Returns informative declaration labels on a principal
    variation, with every best next action at each such prefix. Completeness
    concerns strategic choices within the stated horizon and exercise objective.
    """
    if type(max_nodes) is not int or max_nodes < 1 or horizon not in ('current_combat', 'return_attack'):
        raise ValueError('Expected positive max_nodes and a supported combat horizon')
    raw = actor_view(game, observation if observation is not None else game.observe('P0'))
    if raw.get('schema') != 227 or raw['decision'] not in DECLARATIONS:
        return dict(status='ungraded', reason='unsupported_root', labels=[], nodes=0)
    search = _CombatSearch(raw, max_nodes, horizon)
    try:
        _check_board(raw)
        _check_hand(raw)
        _check_hand(game.observe('P1' if raw['actor'] == 'P0' else 'P0'))
        with game.clone() as branch:
            line = search.solve(branch, raw)
    except _UnfinishableBlockDraft:
        return dict(status='ungraded', reason='no_complete_block_declaration', labels=[], nodes=search.nodes)
    except _Ungraded as error:
        return dict(status='ungraded', reason=str(error), labels=[], nodes=search.nodes)
    witness, labels = [], []
    step = line.trace
    while step is not None:
        if step.label is not None:
            labels.append(dict(prefix=witness.copy(), **step.label))
        witness.append(step.action)
        step = step.next
    return dict(status='verified', actor=raw['actor'], decision=raw['decision'], horizon=horizon,
                objective='minimax_terminal_then_creature_power_plus_toughness_then_life_difference',
                score=list(line.score), offered_actions=_actions(raw), accepted_actions=search.accepted,
                categories=sorted(line.categories), labels=labels, witness=witness, nodes=search.nodes)


def sample_combat(game, raw, horizon, max_nodes, select):
    """Play a sampled line within the same boundaries and menus as exact search."""
    actor = raw['actor']
    last_turn = raw['turn'] + (horizon == 'return_attack')
    witness = []
    while not raw['outcome'] and not (raw['turn'] == last_turn and _past_damage(raw)):
        if len(witness) >= max_nodes or raw['turn'] > last_turn:
            raise ValueError('Sampled combat exceeded the verified horizon')
        try:
            moves = _actions(raw)
        except _Ungraded as error:
            # A policy can enter a branch pruned by the exact minimax search.
            return dict(status='ungraded', reason=str(error), witness=witness)
        if not moves and raw['decision'] == 'blockers' and raw['blocks']:
            return dict(status='incomplete', failure='unfinishable_block_draft',
                        failed_actor=raw['actor'], witness=witness)
        if not moves:
            raise ValueError('Sampled combat reached an empty strategic menu')
        move = moves[0] if len(moves) == 1 else select(raw, moves)
        witness.append(move)
        raw = apply_action(game, raw, move)
    return dict(status='sampled', score=list(_payoff(raw, actor).score), witness=witness, native_outcome=raw['outcome'])
