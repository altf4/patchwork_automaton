"""Native end-of-turn puzzles about expiring permissions and symmetrical effects."""
from __future__ import annotations

import random

from .tactical_setup import (
    AUTO_PAY, BASIC_LANDS, Setup, SetupRejected, _CREATURES_BY_LAND, _setup_attack,
    apply_action, open_game, opening_decks, replay_setup,
)
from .tactical_spells import _score, _target_card, solve_spell

FAMILIES = ('symmetry', 'expiring')
_SWEEPERS = {'Pyroclasm': 'Mountain', 'Day of Judgment': 'Plains', 'Deadly Brew': ('Swamp', 'Forest')}
_IMPULSE = ('Blazing Crescendo', 'Haste Magic')
_EXILE_THREATS = ('Hill Giant', 'Skyraker Giant', 'Brazen Scourge', 'Raging Redcap')


def _board(raw, side):
    return [o for o in raw['objects'] if o['zone'] == 'Battlefield' and o['controller'] == side]


def _first(actions, *kinds):
    return next((a for k in kinds for a in actions if a['kind'] == k), None)


def _resource_names(rng, family, side):
    opponent = 1 - side
    hands = [[], []]
    bodies = [[], []]
    lands = [[], []]
    other_land = rng.choice(tuple(_CREATURES_BY_LAND))
    handsize = rng.choice((1, 2, 3))
    bodies[opponent] = rng.choices(_CREATURES_BY_LAND[other_land], k=handsize)
    lands[opponent] = [other_land]
    if family == 'symmetry':
        strategic = rng.choice(tuple(_SWEEPERS))
        colors = _SWEEPERS[strategic]
        lands[side] = [colors] if isinstance(colors, str) else list(colors)
        body_land = rng.choice(lands[side])
        bodies[side] = rng.choices(_CREATURES_BY_LAND[body_land], k=rng.choice((0, 1, 2)))
        producer = exiled = None
    else:
        # Four mana on the last main phase is enough for either alternative.
        # The creature pools span both evasive and ground threats.
        body_land = rng.choice(('Mountain', 'Forest', 'Swamp', 'Plains'))
        lands[side] = list(dict.fromkeys(['Mountain', body_land]))
        bodies[side] = [rng.choice(('Goblin Piker', 'Swab Goblin'))]
        strategic = rng.choice(('Pyroclasm', {
            'Mountain': 'Hill Giant', 'Forest': 'Ordinary Bear',
            'Swamp': 'Highborn Vampire', 'Plains': 'Shrike Force',
        }[body_land]))
        producer, exiled = rng.choice(_IMPULSE), rng.choice(_EXILE_THREATS)
    for seat in (0, 1):
        hands[seat] = list(bodies[seat])
    hands[side].append(strategic)
    if producer:
        hands[side].append(producer)
    return hands, bodies, lands, strategic, producer, exiled


def generate_resource_setup(runtime, seed, family):
    if family not in FAMILIES:
        raise ValueError(f'Unknown resource family {family}')
    rng = random.Random(seed)
    side = rng.randrange(2)
    focal = f'P{side}'
    start = rng.choice(('P0', 'P1'))
    hands, bodies, palettes, strategic, producer, exiled = _resource_names(rng, family, side)
    engine_seed = rng.getrandbits(64)
    decks = opening_decks(runtime, engine_seed, start, hands, palettes)
    setup = Setup(engine_seed, start, decks, [], {'family': family, 'roles': sorted(sum(hands, [])),
                                                   'resource': strategic, 'producer': producer})
    # Random previous attacks make the next combat matter in different ways.
    life_floor = [rng.choice((1, 3, 6, 12, 20)) for _ in range(2)]
    producer_turn = None
    exile_slot = None
    with open_game(runtime, setup) as (game, raw):
        while raw.get('outcome') is None and raw['turn'] < 30:
            menu = raw['actions']
            seat = int(raw['actor'][1])
            by_id = {o['id']: o for o in raw['objects']}
            permanents = _board(raw, raw['actor'])
            board_ready = all(sum(bool(o['kinds'] & 1) for o in _board(raw, f'P{i}')) == len(bodies[i])
                              for i in (0, 1))
            main = raw['decision'] == 'priority' and raw['actor'] == raw['active'] and not raw['stack']
            decision_turn = (producer_turn is not None and raw['turn'] == producer_turn + 2
                             if producer else board_ready)
            casts = [a for a in menu if a['kind'] == 'AnnounceCast']
            if producer_turn and exile_slot is None:
                slots = [o['id'] for o in raw['objects'] if o['zone'] == 'Exile' and o['owner'] == focal]
                if slots:
                    if len(slots) != 1:
                        raise SetupRejected('Ambiguous exiled library card')
                    exile_slot = slots[0] - side * len(decks[0])
            if main and raw['step'] == 'Main2' and raw['actor'] == focal and decision_turn:
                if any(by_id[a['card']]['name'] == strategic for a in casts) and not _first(menu, 'PlayLand'):
                    break
            move = None
            if raw['decision'] == 'pay_costs' and raw.get('payment_request'):
                move = AUTO_PAY
            elif main and raw['step'] == 'Main1':
                lands = [a for a in menu if a['kind'] == 'PlayLand' and by_id[a['card']]['zone'] == 'Hand']
                current = [o['name'] for o in permanents if o['name'] in BASIC_LANDS]
                cap = 3 if producer and raw['actor'] == focal and not decision_turn else 40
                if lands and len(current) < cap:
                    move = min(lands, key=lambda a: (current.count(by_id[a['card']]['name']),
                                                      palettes[seat].index(by_id[a['card']]['name'])))
                move = move or next((a for a in casts if by_id[a['card']]['name'] in bodies[seat]), None)
            elif main and raw['step'] == 'Main2' and producer and raw['actor'] == focal and board_ready and producer_turn is None:
                move = next((a for a in casts if by_id[a['card']]['name'] == producer), None)
                if move is not None:
                    producer_turn = raw['turn']
            elif raw['decision'] == 'attackers':
                move = _setup_attack(raw, menu, life_floor[1-seat])
            elif raw.get('targeting_group') is not None or any(a['kind'] == 'ChooseTarget' for a in menu):
                own = {o['id'] for o in _board(raw, focal) if o['kinds'] & 1}
                move = next((a for a in menu if a['kind'] == 'ChooseTarget' and _target_card(a) in own), None)
            move = move or _first(menu, 'Keep', 'FinishOpeningHand', 'FinishAttackers', 'FinishBlockers', 'Pass',
                                 'FinishTargets', 'Discard')
            if move is None:
                raise SetupRejected(f'Unsupported resource setup decision {raw["decision"]}')
            setup.actions.append(move)
            raw = apply_action(game, raw, move)
        else:
            raise SetupRejected('Resource window was unreachable within setup budget')
    if producer:
        if exile_slot is None or not 0 <= exile_slot < len(decks[side]) or decks[side][exile_slot] not in BASIC_LANDS:
            raise SetupRejected('The impulse spell did not exile the expected library slot')
        # Replay the unchanged legal prefix with the intended card in the exiled
        # slot. The card was never drawn; policy observations see it only on exile.
        decks[side][exile_slot] = exiled
    with replay_setup(runtime, setup) as (_, root):
        if root['outcome'] or root['actor'] != focal or root['step'] != 'Main2':
            raise SetupRejected('Resource setup replay diverged')
        if _first(root['actions'], 'PlayLand'):
            raise SetupRejected('Resource setup did not use its last land drop')
        if producer and not _first(root['actions'], 'AnnounceExile'):
            raise SetupRejected('Exiled spell could not actually be cast at its deadline')
        board_sizes = [sum(bool(o['kinds'] & 1) for o in _board(root, f'P{i}')) for i in (side, 1-side)]
        setup.tags.update(structure=f'{board_sizes[0]} vs {board_sizes[1]}', board_size=board_sizes,
                          life=[p['life'] for p in root['players']], exiled=exiled)
    return setup


def solve_resource(game, raw, family, *, max_nodes=6000, select_action=None):
    if family not in FAMILIES:
        raise ValueError(f'Unknown resource family {family}')
    if raw['step'] != 'Main2' or raw['actor'] != raw['active'] or _first(raw['actions'], 'PlayLand'):
        raise SetupRejected('Expected the active player with their land drop already used')
    for o in game.observe('P1' if raw['actor'] == 'P0' else 'P0')['objects']:
        if o['zone'] == 'Hand' and o['name'] not in BASIC_LANDS:
            raise SetupRejected('Opponent holds a spell outside the verified scenario')
    turn = raw['turn']
    if family == 'symmetry':
        # The casting seat has used its land drop. All strategic actions until
        # the end step, including each player's own sacrifice selection, count.
        stop = lambda view: view['turn'] == turn and view['step'] == 'End' and not view['stack']
        objective = 'material exchange after the final main phase: result, cards, board power, life'
    else:
        # Any land played by the opponent cannot change combat: its hand and
        # remaining library are basics and its bodies have no mana abilities.
        stop = lambda view: view['turn'] == turn + 1 and view['step'] == 'Main2'
        objective = 'next postcombat main after permission expires: result, cards, life, board power'
    def score(view, actor):
        outcome, cards, life, _ = _score(view, actor)
        material = sum((1 if o['controller'] == actor else -1) * o['power']
                       for o in view['objects'] if o['zone'] == 'Battlefield' and o['kinds'] & 1)
        if view['outcome']:
            return outcome, 0, 0, 0
        return (outcome, cards, material, life) if family == 'symmetry' else (outcome, cards, life, material)
    return solve_spell(game, raw, max_nodes=max_nodes, stop=stop, score=score, objective=objective,
                       select_action=select_action,
                       extra_action_kinds={'AnnounceExile', 'ChooseSacrifice', 'ChooseEffect',
                                           'Sacrifice', 'ChoosePermanent', 'DeclineReturn', 'SelectGraveyardReturn',
                                           'FinishGraveyardReturn', 'Discard'})
