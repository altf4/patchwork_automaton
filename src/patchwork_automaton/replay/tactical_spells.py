"""Procedural combat-window spell and ability puzzles with native minimax grading."""
from __future__ import annotations

from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass
from functools import lru_cache
import random
import re

from .auto_payment import _funding
from .tactical_card_roles import LANDS, mana_sources, named_card
from .tactical_spell_roles import spell_bodies, spell_candidates
from .tactical_setup import AUTO_PAY, BASIC_LANDS, Setup, SetupRejected, apply_action, open_game, opening_decks, setup_choice

FAMILIES = ('stack', 'timing', 'removal')


def board(raw, seat):
    return [o for o in raw['objects'] if o['zone'] == 'Battlefield'
            and o['controller'] == seat and o['kinds'] & 1]


def _choose(actions, *kinds):
    return next((a for k in kinds for a in actions if a['kind'] == k), None)


def _target_card(action):
    target = action.get('target', {})
    return next((target[k] for k in ('Permanent', 'Creature', 'Object', 'Card') if k in target), None)


def generate_spell_setup(runtime, seed, family, *, variant='base'):
    """Drive two generated freeform decks to a verified native priority window."""
    if family not in FAMILIES:
        raise ValueError(f'Unknown spell family {family}')
    rng = random.Random(seed)
    attacker = rng.randrange(2)
    if variant not in ('base', 'pressure', 'seat_swap'):
        raise ValueError(f'Unknown spell variant {variant}')
    if variant == 'seat_swap':
        attacker = 1 - attacker
    defender = 1 - attacker
    offense, defense = f'P{attacker}', f'P{defender}'
    start = rng.choice((offense, defense))
    response = rng.choice(('damage', 'counter', 'destroy')) if family == 'stack' else 'damage'
    tactic = rng.choice(('offensive_pump', 'before_attack', 'wait_for_opponent')) if family == 'timing' else family
    bodies = [[], []]
    spells = [[], []]
    number = rng.choice((1, 2)) if family == 'removal' else 1
    bodies[attacker] = [c.name for c in rng.sample(spell_bodies(max_cost=5), number)]
    if tactic in ('before_attack', 'wait_for_opponent'):
        bodies[defender] = [rng.choice(spell_candidates('tap_creature')).name]
    elif family == 'stack' or rng.randrange(4):
        bodies[defender] = [rng.choice(spell_bodies(max_cost=5)).name]
    if family == 'stack' or tactic == 'offensive_pump':
        spells[attacker].append(rng.choice(spell_candidates('combat_pump')).name)
    if family in ('stack', 'removal'):
        role = rng.choice(('combat_burn', 'destroy', 'exile')) if family == 'removal' else {
            'damage': 'combat_burn', 'counter': 'counter', 'destroy': 'destroy'}[response]
        spells[defender].append(rng.choice(spell_candidates(role)).name)
    hands = [b + s for b, s in zip(bodies, spells)]
    lands = [mana_sources(cs, fallback=rng.choice(LANDS)) for cs in hands]
    # Build life pressure with actual prior attacks. Twins use the same turn,
    # decks, and development schedule, changing only how much damage is allowed.
    floor = rng.choice((1, 3, 6, 10, 15, 20))
    if variant == 'pressure':
        floor = 1 if floor >= 10 else 20
    extra_turns = 2 * rng.choice((1, 2, 3, 4))
    decks = opening_decks(runtime, seed, start, hands, lands)
    setup = Setup(seed, start, decks, [], dict(family=family, tactic=tactic, response=response,
                                                roles=hands, offense=offense, variant=variant))
    # Announce a creature by its ordinary casting action only. Adventure and
    # other casting modes remain available in the engine but are not setup moves.
    ready_turn = None
    with open_game(runtime, setup) as (game, raw):
        for _ in range(800):
            if raw['outcome'] is not None:
                break
            actor, step = raw['actor'], raw['step']
            actions = raw['actions']
            objs = {o['id']: o for o in raw['objects']}
            all_ready = all(set(cards) <= {o['name'] for o in board(raw, f'P{i}')}
                            for i, cards in enumerate(bodies))
            if all_ready and ready_turn is None:
                ready_turn = raw['turn']
            ready = (ready_turn is not None and raw['turn'] >= ready_turn + 3 + extra_turns
                     and all(not o['summoning_sick'] for o in board(raw, raw['active'])))
            if ready and raw['decision'] == 'priority':
                if (tactic == 'wait_for_opponent' and raw['active'] == defense and actor == defense
                        and step == 'End' and not raw['stack']):
                    break
                if raw['active'] == offense:
                    if tactic == 'before_attack' and actor == defense and step == 'BeginCombat' and not raw['stack']:
                        break
                    if family == 'removal' and actor == defense and step == 'Attackers' and not raw['stack']:
                        break
                    if tactic == 'offensive_pump' and actor == offense and step == 'Blockers' and not raw['stack']:
                        break
                    if family == 'stack' and actor == defense and raw['stack'] and step == 'Blockers':
                        pump = raw['stack'][-1]
                        attackers = {o['id'] for o in board(raw, offense) if o['attacking']}
                        if (pump['source']['card'] in spells[attacker] and
                                any(_target_card(t) in attackers for t in pump['targets'])):
                            break
            if raw['decision'] == 'pay_costs':
                move = AUTO_PAY
            elif raw['decision'] == 'priority':
                sources = [o['name'] for o in objs.values() if o['controller'] == actor
                           and o['zone'] == 'Battlefield' and o['name'] in BASIC_LANDS]
                move = min((a for a in actions if a['kind'] == 'PlayLand'),
                           key=lambda a: sources.count(objs[a['card']]['name']), default=None)
                if not move:
                    move = next((a for a in actions if a['kind'] == 'AnnounceCast'
                                 and objs[a['card']]['name'] in bodies[int(actor[-1])]), None)
                if (not move and ready and family == 'stack' and raw['active'] == offense
                        and actor == offense and step == 'Blockers' and not raw['stack']):
                    move = next((a for a in actions if a['kind'] == 'AnnounceCast'
                                 and objs[a['card']]['name'] in spells[attacker]), None)
                move = move or _choose(actions, 'Pass')
            elif raw['decision'] == 'targets':
                attackers = {o['id'] for o in board(raw, offense) if o['attacking']}
                move = next((a for a in actions if a['kind'] == 'ChooseTarget'
                             and _target_card(a) in attackers), None)
            elif raw['decision'] == 'attackers':
                attacking = ready and raw['active'] == offense and tactic != 'wait_for_opponent'
                move = _choose(actions, 'Attack') if attacking else None
                if not ready and actor == offense:
                    available = raw['players'][defender]['life'] - floor
                    available -= sum(objs[e['card']]['power'] for e in raw['attack_declarations'])
                    move = next((a for a in actions if a['kind'] == 'Attack'
                                 and objs[a['card']]['power'] <= available), None)
                move = move or _choose(actions, 'FinishAttackers')
            elif raw['decision'] == 'blockers':
                move = _choose(actions, 'Block', 'FinishBlockers') if ready else _choose(actions, 'FinishBlockers')
            else:
                move = _choose(actions, 'Keep', 'FinishOpeningHand', 'Discard')
            if move is None:
                move = setup_choice(raw)
            if move is None:
                raise SetupRejected(f'Unsupported spell setup stage {raw["decision"]} at {step}')
            setup.actions.append(move)
            raw = apply_action(game, raw, move)
        else:
            raise SetupRejected('Spell setup exceeded the legal-prefix budget')
        if not ready or raw.get('outcome') or raw['decision'] != 'priority':
            raise SetupRejected('Requested priority window was unreachable')
        expected_actor = offense if tactic == 'offensive_pump' else defense
        if raw['actor'] != expected_actor or not _choose(raw['actions'], 'AnnounceCast', 'AnnounceActivate', 'Activate'):
            raise SetupRejected('No strategic cast or ability at requested window')
        other = 'P1' if raw['actor'] == 'P0' else 'P0'
        if any(o['zone'] == 'Hand' and o['owner'] == other and o['name'] not in BASIC_LANDS
               for o in game.observe(other)['objects']):
            raise SetupRejected('An unknown opposing spell could affect the exact grade')
        setup.tags.update(window=step, life=[p['life'] for p in raw['players']], board_size=[len(board(raw,s)) for s in ('P0','P1')])
    return setup


class _Ungraded(Exception):
    pass


# Draft cancellations and floating mana are mechanical alternatives. Every
# strategic choice still has to be present and graded. Unknown mechanics fail closed.
_SKIP = {'Concede', 'TapMana', 'AnnounceMana', 'CancelAttackers', 'CancelBlocks', 'CancelBlockers',
         'CancelCast', 'CancelAnnounce', 'ResetMana', 'UndoMana', 'CancelActivation', 'CancelAttackDeclaration', 'CancelBlockDeclaration',
         'BackUp', 'UndoAttack', 'UndoBlock'}
MECHANICAL_ACTIONS = frozenset(_SKIP)
_PLAY = {'Pass', 'AnnounceCast', 'AnnounceActivate', 'Activate', 'ChooseTarget',
         'FinishTargets', 'Attack', 'Block', 'FinishAttackers', 'FinishBlockers',
         'OrderTrigger', 'ChooseTrigger', 'ChooseOptional', 'AssignDamage', 'FinishDamageAssignment'}


def is_strategic_action(raw, action):
    """Whether this native actor option contributes to a tactical label's loss."""
    return action['kind'] not in MECHANICAL_ACTIONS and not _funding(raw, action)


# Older admitted corpora used a narrower closed-board search. Their witnesses
# and node counts must remain reproducible when verifying a stored record.
MENU_VERSION = 2
_MENU_VERSION = ContextVar('tactical_menu_version', default=MENU_VERSION)


@contextmanager
def menu_version(version):
    if version not in (1, MENU_VERSION):
        raise ValueError(f'Unsupported tactical menu version {version}')
    token = _MENU_VERSION.set(version)
    try:
        yield
    finally:
        _MENU_VERSION.reset(token)


def legacy_menu():
    return _MENU_VERSION.get() == 1


@lru_cache(maxsize=None)
def _mana_profile(name):
    if name in BASIC_LANDS:
        return True, frozenset()
    try:
        card = named_card(name)
    except KeyError:
        # Tokens do not supply an independently certified mana ability.
        return False, frozenset()
    text = card.oracle_text.lower()
    mana_lines = [line.strip(' ()') for line in text.splitlines() if re.search(r'\badd\b', line)]
    simple = bool(mana_lines) and all(re.fullmatch(
        r'\{t\}: add (?:\{[wubrgc]\}(?: or \{[wubrgc]\})?|one mana of any color)\.', line)
        for line in mana_lines)
    # Check trigger conditions before the comma. An ETB that instructs its
    # controller to tap something has already triggered independently.
    text = re.sub(r'\([^()]*\)', '', text)
    triggers = re.findall(r'\bwhen(?:ever)? ([^,.\n]+)', text)
    relevant = [t for t in triggers if re.search(r'\b(?:taps?|becomes? tapped)\b', t)]
    sensitive = set()
    if any('permanent' in t or 'for mana' in t for t in relevant):
        sensitive.update(('land', 'creature', 'artifact'))
    for kind in ('land', 'creature', 'artifact'):
        if (any(kind in t for t in relevant) or re.search(r'\b(?:un)?tapped (?:permanents?|' + kind + r's?)\b', text)
                or (kind == 'creature' and re.search(r'\b(?:attacks?|blocks?) (?:each combat |this turn )?if able', text))):
            sensitive.add(kind)
    return simple, frozenset(sensitive)


def _check_priority_funding(raw):
    mana = [a for a in raw['actions'] if a['kind'] in ('AnnounceMana', 'TapMana')]
    if not mana:
        return
    objects = {o['id']: o for o in raw['objects'] if o['zone'] == 'Battlefield'}
    source_kinds = set()
    for a in mana:
        source = objects.get(a.get('card'))
        if source is None or not _mana_profile(source['name'])[0]:
            raise _Ungraded('Priority mana ability has an unverified cost or effect')
        source_kinds.update(k for mask, k in ((1, 'creature'), (2, 'land'), (16, 'artifact'))
                            if source['kinds'] & mask)
    if any(_mana_profile(o['name'])[1] & source_kinds for o in objects.values()):
        raise _Ungraded('Voluntarily tapping a mana source can affect the position')


def _basic_copy(view, move):
    if move['kind'] == 'PlayLand':
        land = next((o for o in view['objects'] if o['id'] == move.get('card')), None)
        if land and land['name'] in BASIC_LANDS and land['zone'] == 'Hand':
            return 'PlayLand', land['name']
    return None


def _moves(raw, extra_action_kinds=()):
    if raw['decision'] == 'pay_costs':
        return [AUTO_PAY]
    if raw['decision'] == 'damage':
        domain = raw.get('damage_assignment')
        if not domain or domain['maximum'] - domain['minimum'] > 64:
            raise _Ungraded('Unsupported damage assignment domain')
        return [dict(kind='AssignDamage', target=domain['target'], amount=i)
                for i in range(domain['minimum'], domain['maximum'] + 1)]
    legacy = legacy_menu()
    if not legacy and raw['decision'] == 'priority':
        _check_priority_funding(raw)
    result = []
    for a in raw['actions']:
        kind = a['kind']
        if kind in _SKIP:
            continue
        if kind == 'PlayLand':
            if not legacy or kind in extra_action_kinds:
                result.append(a)
            continue
        if kind not in _PLAY and kind not in extra_action_kinds:
            raise _Ungraded(f'Unsupported strategic menu action {kind}')
        result.append(a)
    if not result:
        raise _Ungraded(f'Empty strategic menu at {raw["decision"]}')
    return result


def _score(raw, actor):
    seat = int(actor[-1])
    other = 1 - seat
    outcome = raw.get('outcome')
    if outcome:
        win = outcome.get('winner') if isinstance(outcome, dict) else None
        if win is None and isinstance(outcome, dict):
            win = outcome.get('Winner')
        if win is None and isinstance(outcome, str) and outcome in ('P0', 'P1'):
            win = outcome
        if win is None and 'draw' not in str(outcome).lower():
            raise _Ungraded(f'Unsupported terminal outcome {outcome!r}')
        return (1 if win == actor else -1 if win else 0, 0, 0, 0)
    def resources(i):
        p = raw['players'][i]
        return p['hand_count'] + sum(o['zone'] == 'Battlefield' and o['controller'] == f'P{i}'
                                     for o in raw['objects'])
    return (0, resources(seat) - resources(other),
            raw['players'][seat]['life'] - raw['players'][other]['life'],
            raw['players'][seat]['hand_count'] - raw['players'][other]['hand_count'])


@dataclass
class _Line:
    score: tuple
    witness: list
    labels: list
    outcome: object = None


def solve_spell(game, raw, *, max_nodes=6000, stop=None, score=_score, extra_action_kinds=(), select_action=None, moves_fn=_moves, equivalent=None,
                objective='next postcombat main: result, card differential, life differential, cards in hand'):
    """Solve until the next postcombat main, including all opposing responses."""
    actor = raw['actor']
    start_turn = raw['turn']
    next_turn = raw['step'] == 'End'
    stop_turn = start_turn + int(next_turn)
    nodes = 0

    def walk(branch, view, depth):
        nonlocal nodes
        path = []
        while True:
            if view.get('outcome') or (stop(view) if stop is not None else
                                       view['turn'] == stop_turn and view['step'] == 'Main2'):
                return _Line(score(view, actor), path, [], view.get('outcome'))
            if (stop is None and view['turn'] > stop_turn) or depth + len(path) >= 160:
                raise _Ungraded('Combat horizon not reached within bound')
            moves = moves_fn(view, extra_action_kinds)
            if len(moves) > 1:
                if select_action is None:
                    break
                chosen_action = select_action(view, moves)
                if chosen_action not in moves:
                    raise ValueError('Policy selected a move outside the declared puzzle domain')
                moves = [chosen_action]
            nodes += 1
            if nodes > max_nodes:
                raise _Ungraded('Search budget exhausted')
            path.append(moves[0])
            view = apply_action(branch, view, moves[0])
        children = []
        interchangeable = {}
        for move in moves:
            # Each family that opts in proves the equivalence in its closed
            # card pool. Every interchangeable candidate retains its own label.
            group = equivalent(view, move) if equivalent is not None else None
            if group is None and not legacy_menu():
                group = _basic_copy(view, move)
            if group is not None and group in interchangeable:
                children.append(interchangeable[group])
                continue
            nodes += 1
            if nodes > max_nodes:
                raise _Ungraded('Search budget exhausted')
            with branch.clone() as child:
                after = apply_action(child, view, move)
                continuation = walk(child, after, depth + len(path) + 1)
                children.append(continuation)
                if group is not None:
                    interchangeable[group] = continuation
        best = (max if view['actor'] == actor else min)(c.score for c in children)
        accepted = [move for move, child in zip(moves, children) if child.score == best]
        chosen = next(i for i, child in enumerate(children) if child.score == best)
        child = children[chosen]
        prefix = path + [moves[chosen]]
        labels = []
        if view['actor'] == actor and len(accepted) < len(moves):
            labels.append(dict(prefix=path, actor=actor, decision=view['decision'],
                               accepted_actions=accepted, graded_actions=moves))
        labels.extend(dict(row, prefix=prefix + row['prefix']) for row in child.labels)
        return _Line(best, prefix + child.witness, labels, child.outcome)

    try:
        offered = moves_fn(raw, extra_action_kinds)
        if len(offered) < 2:
            raise _Ungraded('Forced priority decision')
        with game.clone() as fork:
            result = walk(fork, raw, 0)
        if select_action is not None:
            return dict(status='sampled', score=list(result.score), witness=result.witness, nodes=nodes,
                        native_outcome=result.outcome,
                        objective=objective)
        root = next((r for r in result.labels if not r['prefix']), None)
        accepted = root['accepted_actions'] if root else offered
        return dict(status='verified', actor=actor, decision=raw['decision'], offered_actions=offered,
                    accepted_actions=accepted, witness=result.witness, labels=result.labels,
                    score=result.score, nodes=nodes, categories=sorted({a['kind'] for a in accepted}),
                    objective=objective)
    except (_Ungraded, SetupRejected) as e:
        return dict(status='ungraded', reason=str(e), nodes=nodes)
